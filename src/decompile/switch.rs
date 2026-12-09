//! Switch statements from recovered jump tables.
//!
//! The graph records a jump table as evidence: the table's address, the
//! bytes of every entry and the destination each entry decodes to. The
//! HIR keeps the dispatch as an indirect jump through a computed address
//! with the destinations as its inferred successors. A dispatch becomes a
//! `switch` on a selector value when two things are shown:
//!
//! * The only way into the dispatch block is the in-range arm of a guard
//!   that compares the selector with a constant, so that on entry the
//!   selector is one of `0 ..= high` (unsigned).
//! * For each of those selector values, the dispatch's target expression,
//!   evaluated with the selector set to that value and every load served
//!   from the table's recorded bytes, is the destination the evidence
//!   records for that entry, and that destination starts one of the
//!   jump's inferred successors.
//!
//! The case labels are then exactly the values the guard admits, so the
//! switch needs no default: no other value reaches it. What the switch
//! takes for granted is what the jump table evidence does: memory at the
//! table holds the file's bytes when the jump runs. The bytes it read are
//! kept with the switch, so that evaluators can serve them as read-only
//! image memory.

use std::collections::{BTreeMap, HashMap};

use crate::ir::BinaryOp;
use crate::jump_table::{JumpTableEvidence, SelectorProof};

use super::hir::{BlockId, Function, Op, Pred, Terminator, ValueId};
use super::id_hash::IdMap;

/// Most selector values one recovered switch covers.
pub const MAX_CASES: u64 = 1024;
/// Most operations of a target expression evaluated per selector value.
const MAX_EXPRESSION_NODES: usize = 64;
/// Most bytes one load of a table entry reads.
const MAX_LOAD_BYTES: u64 = 16;

/// A dispatch recovered as a switch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Switch {
    /// The value compared at the guard, which the switch tests.
    pub sel: ValueId,
    /// The guard block whose in-range arm is the dispatch.
    pub guard: BlockId,
    /// Each selector value with the block it continues in, by value.
    pub cases: Vec<(u64, BlockId)>,
    /// Table bytes the target expression read, by address.
    pub image: Vec<(u64, u8)>,
    /// The evidence takes something beyond its bytes for granted.
    pub assumed: bool,
}

/// The switches of a function, by dispatch block.
pub type Switches = IdMap<BlockId, Switch>;

fn mask(bits: u16) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// The values of the selector's width for which the guard sends control to
/// the dispatch, as `0 ..= high`, when they are such an interval.
fn admitted(function: &Function, guard: BlockId, dispatch: BlockId) -> Option<(ValueId, u64)> {
    let Terminator::Branch { cond, then_, else_ } = &function.blocks.get(guard as usize)?.term
    else {
        return None;
    };
    if then_ == else_ {
        return None;
    }
    // Whether the dispatch is reached when the condition holds.
    let when = if *then_ == dispatch {
        true
    } else if *else_ == dispatch {
        false
    } else {
        return None;
    };
    let Op::Cmp { pred, a, b } = function.values.get(*cond as usize)?.op else {
        return None;
    };
    let constant = |id: ValueId| match function.values.get(id as usize)?.op {
        Op::Const(constant) => Some(constant),
        _ => None,
    };
    // `x pred c`, with the constant on the right.
    let (x, c, pred) = match (constant(a), constant(b)) {
        (None, Some(c)) => (a, c, pred),
        (Some(c), None) => (
            b,
            c,
            match pred {
                Pred::Ult => Pred::Ugt,
                Pred::Ule => Pred::Uge,
                Pred::Ugt => Pred::Ult,
                Pred::Uge => Pred::Ule,
                _ => return None,
            },
        ),
        _ => return None,
    };
    let bits = function.value(x).bits;
    if bits == 0 || bits > 64 {
        return None;
    }
    let c = c & mask(bits);
    // The predicate that holds exactly where the dispatch is reached.
    let pred = if when {
        pred
    } else {
        match pred {
            Pred::Ult => Pred::Uge,
            Pred::Ule => Pred::Ugt,
            Pred::Ugt => Pred::Ule,
            Pred::Uge => Pred::Ult,
            _ => return None,
        }
    };
    let high = match pred {
        // x < c: 0 ..= c - 1, empty for c = 0.
        Pred::Ult => c.checked_sub(1)?,
        // x <= c: 0 ..= c.
        Pred::Ule => c,
        _ => return None,
    };
    let high_u64 = u64::try_from(high).ok()?;
    // If the compared value is an extension of a narrower selector (e.g. R5900
    // `sltiu` comparing the 64-bit sign-extended result of 32-bit `addiu`),
    // and `high` fits as a non-negative value of the inner width, the inner
    // value itself is identically in `0..=high`.
    let mut sel = x;
    if let Op::Ext { signed, v: inner } = function.value(sel).op {
        let inner_bits = function.value(inner).bits;
        let limit_bits = inner_bits.saturating_sub(u16::from(signed));
        if limit_bits > 0 && limit_bits < 128 && high < (1u128 << limit_bits) {
            sel = inner;
        }
    }
    Some((sel, high_u64))
}

/// The table bytes, by address, from the evidence.
fn table_bytes(evidence: &JumpTableEvidence) -> Option<HashMap<u64, u8>> {
    let mut bytes = HashMap::new();
    if let Some(remap) = &evidence.index_remap {
        if remap.bytes.len() != evidence.entries.len().checked_mul(2)?
            || evidence.entries.len() > MAX_CASES as usize
        {
            return None;
        }
        insert_bytes(&mut bytes, remap.address, &remap.bytes, true)?;
    }
    for entry in &evidence.entries {
        if entry.bytes.len() > 32 {
            return None;
        }
        insert_bytes(
            &mut bytes,
            entry.entry_address,
            &entry.bytes,
            evidence.index_remap.is_some(),
        )?;
    }
    Some(bytes)
}

fn insert_bytes(
    image: &mut HashMap<u64, u8>,
    address: u64,
    text: &str,
    reject_conflicts: bool,
) -> Option<()> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    for (index, pair) in text.as_bytes().chunks_exact(2).enumerate() {
        let byte = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
        let address = address.checked_add(index as u64)?;
        if image.insert(address, byte).is_some_and(|old| old != byte) && reject_conflicts {
            return None;
        }
    }
    Some(())
}

/// Evaluates a target expression with the selector fixed and loads served
/// from the table.
struct Evaluate<'a> {
    function: &'a Function,
    sel: ValueId,
    value: u128,
    table: &'a HashMap<u64, u8>,
    /// The table bytes read so far, by address.
    read: BTreeMap<u64, u8>,
    nodes: usize,
    memo: IdMap<ValueId, u128>,
}

impl Evaluate<'_> {
    fn eval(&mut self, id: ValueId) -> Option<u128> {
        if id == self.sel {
            return Some(self.value & mask(self.function.value(id).bits));
        }
        // On wide-register ISAs (such as 128-bit R5900 GPRs), the guard may
        // compare `Extract(0..64, reg)` while the dispatch shifts
        // `Extract(0..32, reg)` from the same root value.
        if let Op::Extract { lo: 0, v } = self.function.value(id).op
            && let Op::Extract { lo: 0, v: sel_v } = self.function.value(self.sel).op
            && v == sel_v
            && self.function.value(id).bits <= self.function.value(self.sel).bits
        {
            return Some(self.value & mask(self.function.value(id).bits));
        }
        if let Some(&known) = self.memo.get(&id) {
            return Some(known);
        }
        self.nodes += 1;
        if self.nodes > MAX_EXPRESSION_NODES {
            return None;
        }
        let value = self.function.values.get(id as usize)?;
        let bits = value.bits;
        if bits == 0 || bits > 64 {
            return None;
        }
        let result = match &value.op {
            Op::Const(constant) => constant.get(),
            Op::Bin(op, a, b) => {
                let (a, b) = (self.eval(*a)?, self.eval(*b)?);
                match op {
                    BinaryOp::Add => a.wrapping_add(b),
                    BinaryOp::Subtract => a.wrapping_sub(b),
                    BinaryOp::Multiply => a.wrapping_mul(b),
                    BinaryOp::Xor => a ^ b,
                    BinaryOp::And => a & b,
                    BinaryOp::Or => a | b,
                    BinaryOp::ShiftLeft => {
                        if b >= u128::from(bits) {
                            0
                        } else {
                            a << b
                        }
                    }
                    BinaryOp::ShiftRight => {
                        if b >= u128::from(bits) {
                            0
                        } else {
                            a >> b
                        }
                    }
                    _ => return None,
                }
            }
            Op::Not(a) => !self.eval(*a)?,
            Op::Neg(a) => self.eval(*a)?.wrapping_neg(),
            Op::Ext { signed, v } => {
                let from = self.function.value(*v).bits;
                let operand = self.eval(*v)?;
                if *signed && from > 0 && from < 128 && (operand >> (from - 1)) & 1 == 1 {
                    operand | !mask(from)
                } else {
                    operand
                }
            }
            Op::Extract { lo, v } => self.eval(*v)?.checked_shr(u32::from(*lo))?,
            Op::Load { addr, .. } => {
                let address = u64::try_from(self.eval(*addr)?).ok()?;
                let size = u64::from(bits / 8);
                if bits % 8 != 0 || size == 0 || size > MAX_LOAD_BYTES {
                    return None;
                }
                let mut loaded = 0u128;
                for index in 0..size {
                    let at = address.checked_add(index)?;
                    let byte = *self.table.get(&at)?;
                    self.read.insert(at, byte);
                    loaded |= u128::from(byte) << (8 * index);
                }
                loaded
            }
            Op::Intrinsic { .. }
                if super::emit::power_float_rules(self.function)
                    && let Some(inner) = super::emit::whole_byte_swap(self.function, id) =>
            {
                let operand = self.eval(inner)? & mask(bits);
                match bits {
                    16 => u128::from((operand as u16).swap_bytes()),
                    32 => u128::from((operand as u32).swap_bytes()),
                    64 => u128::from((operand as u64).swap_bytes()),
                    _ => return None,
                }
            }
            _ => return None,
        };
        let result = result & mask(bits);
        self.memo.insert(id, result);
        Some(result)
    }
}

/// The switch of one dispatch block, if it is shown as described above.
fn recover_one(
    function: &Function,
    dispatch: BlockId,
    evidence: &JumpTableEvidence,
) -> Option<Switch> {
    // The HIR rule below proves a condition on an incoming branch.
    evidence.default_address?;
    let block = function.blocks.get(dispatch as usize)?;
    let Terminator::IndirectJump {
        target, targets, ..
    } = &block.term
    else {
        return None;
    };
    let &[mut guard] = block.preds.as_slice() else {
        return None;
    };
    let mut child = dispatch;
    // Follow single-predecessor linear fallthrough blocks (such as MIPS/R5900
    // delay-slot transfer blocks split by `mips_delay`) back to the guard.
    for _ in 0..4 {
        if guard == dispatch {
            return None;
        }
        match &function.blocks.get(guard as usize)?.term {
            Terminator::Branch { .. } => break,
            Terminator::Jump(target) if *target == child => {
                let &[prev] = function.blocks[guard as usize].preds.as_slice() else {
                    return None;
                };
                if prev == guard {
                    return None;
                }
                child = guard;
                guard = prev;
            }
            _ => return None,
        }
    }
    if guard == dispatch {
        return None;
    }
    let (sel, high) = admitted(function, guard, child)?;
    if high >= MAX_CASES {
        return None;
    }
    let rounded = match &evidence.selector_proof {
        Some(SelectorProof::RoundedUnsigned {
            input_upper_bound,
            addend,
            mask,
            shift,
            ..
        }) => {
            if *input_upper_bound != high {
                return None;
            }
            Some((*addend, *mask, u32::from(*shift)))
        }
        _ if high.checked_add(1)? > evidence.entries.len() as u64 => return None,
        _ => None,
    };
    let destination: HashMap<u64, u64> = evidence
        .entries
        .iter()
        .map(|entry| (u64::from(entry.index), entry.target_address))
        .collect();
    let table = table_bytes(evidence)?;
    let mut read = BTreeMap::new();
    let mut cases = Vec::new();
    for value in 0..=high {
        let row = match rounded {
            Some((addend, mask, shift)) => {
                (value.checked_add(addend)? & mask).checked_shr(shift)?
            }
            None => value,
        };
        let expected = *destination.get(&row)?;
        let mut evaluate = Evaluate {
            function,
            sel,
            value: u128::from(value),
            table: &table,
            read: std::mem::take(&mut read),
            nodes: 0,
            memo: Default::default(),
        };
        let address = evaluate.eval(*target)?;
        read = evaluate.read;
        if address != u128::from(expected) {
            return None;
        }
        let next = targets
            .iter()
            .copied()
            .find(|&next| function.blocks[next as usize].start == expected)?;
        cases.push((value, next));
    }
    Some(Switch {
        sel,
        guard,
        cases,
        image: read.into_iter().collect(),
        assumed: !evidence.assumptions.is_empty(),
    })
}

/// The switches of a function from the jump tables of its graph.
pub fn recover(function: &Function, jump_tables: &[(u64, JumpTableEvidence)]) -> Switches {
    let mut switches = Default::default();
    if jump_tables.is_empty() {
        return switches;
    }
    for (index, block) in function.blocks.iter().enumerate() {
        if !matches!(&block.term, Terminator::IndirectJump { targets, .. } if !targets.is_empty())
            || block.insn_count == 0
        {
            continue;
        }
        let last = block.first_insn + block.insn_count - 1;
        let Some(address) = function.insns.get(last as usize).map(|insn| insn.address) else {
            continue;
        };
        let Some((_, evidence)) = jump_tables.iter().find(|(jump, _)| *jump == address) else {
            continue;
        };
        if let Some(switch) = recover_one(function, index as BlockId, evidence) {
            switches.insert(index as BlockId, switch);
        }
    }
    switches
}

#[cfg(test)]
#[path = "switch_tests.rs"]
pub(crate) mod tests;
