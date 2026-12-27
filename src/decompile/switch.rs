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
//! Unoptimized code keeps the selector in memory: the guard compares the
//! variable there and the dispatch reads it again. Under the
//! unoptimized-switches layer (`PassSet::UNOPTIMIZED_SWITCHES`) a load of
//! the guard's selector, at the same width, from an address computed the
//! same way and in the same memory state (no store or call in between), is
//! the selector too: both loads read the same bytes. A load whose memory
//! state is a store of its width to an address computed the same way reads
//! the stored value (Clang keeps the selector in a frame slot it stores in
//! the guard's block). The dispatch's own read of the selector is then the
//! one the switch shows.
//!
//! Clang's hardened arm64e dispatch also clamps the row after the guard
//! (`cmp x16, #N; csel x16, x16, xzr, ls`). The guarded readers record
//! such a table with the guard's default; under the guarded clamp layer
//! (`PassSet::GUARDED_CLAMPS`, semantic profile bit 73) the comparison and
//! selection of the clamp are evaluated too, for each value the guard
//! admits, as they are for a table the clamped reader records. Without the
//! layer the dispatch stays an indirect jump, as every earlier profile
//! shows it.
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
    /// With the unoptimized-switches layer, the memory state and address of
    /// the selector when it is a load: another load of the same address in
    /// the same memory state reads the selector again.
    reload: Option<(ValueId, ValueId)>,
    /// The first load that read the selector again.
    reloaded: Option<ValueId>,
    /// With the layer, a load from the store that made its memory state
    /// reads the stored value.
    forward: bool,
    value: u128,
    table: &'a HashMap<u64, u8>,
    /// The table bytes read so far, by address.
    read: BTreeMap<u64, u8>,
    nodes: usize,
    memo: IdMap<ValueId, u128>,
    /// For a clamped table ([`crate::aarch64_jump_table::CLAMPED_ENCODING`])
    /// only: comparisons and selections are evaluated too, so that the
    /// clamp `sel <= N ? sel : 0` reads the row it picks.
    selects: bool,
}

/// Most operations compared when two address expressions are matched.
const MAX_SAME_NODES: usize = 16;

/// Whether `a` and `b` compute the same value: the same value, or the same
/// pure operation on operands that are the same, within `budget`
/// operations.
fn same_value(function: &Function, a: ValueId, b: ValueId, budget: &mut usize) -> bool {
    if a == b {
        return true;
    }
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    let (Some(x), Some(y)) = (
        function.values.get(a as usize),
        function.values.get(b as usize),
    ) else {
        return false;
    };
    if x.bits != y.bits {
        return false;
    }
    match (&x.op, &y.op) {
        (Op::Const(p), Op::Const(q)) => p == q,
        (Op::Bin(p, a1, b1), Op::Bin(q, a2, b2)) => {
            p == q
                && same_value(function, *a1, *a2, budget)
                && same_value(function, *b1, *b2, budget)
        }
        (Op::Ext { signed: p, v: u }, Op::Ext { signed: q, v: w }) => {
            p == q && same_value(function, *u, *w, budget)
        }
        (Op::Extract { lo: p, v: u }, Op::Extract { lo: q, v: w }) => {
            p == q && same_value(function, *u, *w, budget)
        }
        (Op::SlotAddr(p), Op::SlotAddr(q)) => p == q,
        // The same bytes: one memory state, one address.
        (Op::Load { mem: p, addr: u }, Op::Load { mem: q, addr: w }) => {
            p == q && same_value(function, *u, *w, budget)
        }
        _ => false,
    }
}

impl Evaluate<'_> {
    /// Whether `id` reads the selector again: a load of the selector's
    /// width from the address the selector was loaded from, in the memory
    /// state it was loaded in, so that nothing the function does can have
    /// changed the bytes between the two.
    fn reloads(&self, id: ValueId) -> bool {
        let Some((mem, addr)) = self.reload else {
            return false;
        };
        let Some(value) = self.function.values.get(id as usize) else {
            return false;
        };
        let Op::Load {
            mem: at,
            addr: from,
        } = value.op
        else {
            return false;
        };
        at == mem
            && value.bits == self.function.value(self.sel).bits
            && same_value(self.function, from, addr, &mut { MAX_SAME_NODES })
    }

    /// With the layer, the value a load reads straight from the store that
    /// made its memory state: a store of the load's width to an address
    /// computed the same way. Unoptimized code keeps the selector in a frame
    /// slot it stored just before the guard (Clang's `mov [rbp-0x10], rcx`).
    fn stored(&self, mem: ValueId, addr: ValueId, bits: u16) -> Option<ValueId> {
        if !self.forward {
            return None;
        }
        let Op::Store { addr: to, v, .. } = self.function.values.get(mem as usize)?.op else {
            return None;
        };
        (self.function.value(v).bits == bits
            && same_value(self.function, addr, to, &mut { MAX_SAME_NODES }))
        .then_some(v)
    }

    /// With the layer, the value of `id` when the selector fixes it: `id`
    /// computes the selector, or what the selector extends (a zero or sign
    /// extension keeps its operand in its low bits).
    fn fixed(&self, id: ValueId) -> Option<u128> {
        if !self.forward {
            return None;
        }
        let bits = self.function.values.get(id as usize)?.bits;
        let mut at = self.sel;
        for _ in 0..4 {
            if same_value(self.function, at, id, &mut { MAX_SAME_NODES }) {
                return Some(self.value & mask(bits));
            }
            let Op::Ext { v, .. } = self.function.values.get(at as usize)?.op else {
                return None;
            };
            at = v;
        }
        None
    }

    fn eval(&mut self, id: ValueId) -> Option<u128> {
        if id == self.sel {
            return Some(self.value & mask(self.function.value(id).bits));
        }
        if self.reloads(id) {
            self.reloaded.get_or_insert(id);
            return Some(self.value & mask(self.function.value(id).bits));
        }
        if let Some(value) = self.fixed(id) {
            return Some(value);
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
            Op::Cmp { pred, a, b } if self.selects => {
                let (a, b) = (self.eval(*a)?, self.eval(*b)?);
                u128::from(match pred {
                    Pred::Eq => a == b,
                    Pred::Ne => a != b,
                    Pred::Ult => a < b,
                    Pred::Ule => a <= b,
                    Pred::Ugt => a > b,
                    Pred::Uge => a >= b,
                    _ => return None,
                })
            }
            Op::Select { c, t, f } if self.selects => {
                if self.eval(*c)? != 0 {
                    self.eval(*t)?
                } else {
                    self.eval(*f)?
                }
            }
            Op::Load { mem, addr } if self.stored(*mem, *addr, bits).is_some() => {
                let stored = self.stored(*mem, *addr, bits)?;
                self.eval(stored)?
            }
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
/// With `reloads`, a load of the guard's selector from the same address in
/// the same memory state is the selector too: unoptimized code compares a
/// variable in memory and reads it again for the dispatch. With `clamps`
/// (the guarded clamp layer) a guarded table's target expression is
/// evaluated through comparisons and selections, as a clamped table's is.
fn recover_one(
    function: &Function,
    dispatch: BlockId,
    evidence: &JumpTableEvidence,
    reloads: bool,
    clamps: bool,
) -> Option<Switch> {
    // The HIR rule below proves a condition on an incoming branch; a table
    // without a default is bounded by a mask instead. A clamped table has
    // no default either (a row above its bound is row 0), and is shown as
    // a switch only where a guard before it admits no row above the bound,
    // with the clamp evaluated for each admitted value.
    let clamped = evidence.encoding == crate::aarch64_jump_table::CLAMPED_ENCODING;
    if evidence.default_address.is_none() && !clamped {
        return recover_masked(function, dispatch, evidence);
    }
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
    // An Xbox 360 guard compares the low word of a 64-bit register, and the
    // dispatch indexes the table by the register: an address has 32 bits,
    // so the upper word does not matter.
    // `switch (x - 1)`: the subtraction may be folded into the table's
    // address, which `x` then indexes.
    let (register, bias) = match function.value(sel).op {
        Op::Extract { v, lo: 0 } if evidence.encoding.starts_with("xenon_") => {
            let constant = |id| match function.value(id).op {
                Op::Const(constant) => Some(constant.get() as u64),
                _ => None,
            };
            match function.value(v).op {
                Op::Bin(BinaryOp::Add, x, by) if constant(by).is_some() => {
                    (x, constant(by).unwrap_or(0))
                }
                Op::Bin(BinaryOp::Subtract, x, by) if constant(by).is_some() => {
                    (x, constant(by).unwrap_or(0).wrapping_neg())
                }
                _ => (v, 0),
            }
        }
        _ => (sel, 0),
    };
    let reload = match function.value(sel).op {
        Op::Load { mem, addr } if reloads => Some((mem, addr)),
        _ => None,
    };
    let mut read = BTreeMap::new();
    let mut reloaded = None;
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
            sel: register,
            reload,
            reloaded,
            forward: reloads,
            value: if bias == 0 {
                u128::from(value)
            } else {
                u128::from(value.wrapping_sub(bias))
            },
            table: &table,
            read: std::mem::take(&mut read),
            nodes: 0,
            memo: Default::default(),
            selects: clamped || clamps,
        };
        let address = evaluate.eval(*target)?;
        read = evaluate.read;
        reloaded = evaluate.reloaded;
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
        // The dispatch's own read of the selector, which the dispatch shows
        // and nothing else reads: printed where the switch is, as the
        // source's `switch (x)` reads `x` there.
        sel: reloaded.unwrap_or(sel),
        guard,
        cases,
        image: read.into_iter().collect(),
        assumed: !evidence.assumptions.is_empty(),
    })
}

/// The switch of an x86-64 dispatch whose selector the code masks to its
/// low bits instead of guarding it (`jump_table::DispatchForms::masked`,
/// issue #16): `x & (2^k - 1)` takes each of `0 ..= 2^k - 1` and no other
/// value, whatever `x` is, and the table has a row for each, so the case
/// labels are those values and the switch needs no default.
///
/// The selector is the AND of the dispatch's target expression whose
/// constant is that mask; the evidence of such a table has no default and
/// exactly `2^k` rows. Every value is then checked as for a guarded table:
/// the target expression, evaluated with the selector set to it and loads
/// served from the table's bytes, is the destination of its row. Only the
/// masked readers (`general::infer_masked` and, on ELF, `unguarded::infer`
/// in `jump_table`) make x86-64 evidence without a default, and only in
/// graphs of analyzers that have them, so no earlier graph changes its text.
fn recover_masked(
    function: &Function,
    dispatch: BlockId,
    evidence: &JumpTableEvidence,
) -> Option<Switch> {
    if !evidence.encoding.starts_with("x86_64_")
        || evidence.index_remap.is_some()
        || evidence.selector_proof.is_some()
    {
        return None;
    }
    let count = evidence.entries.len() as u64;
    if count < 2 || !count.is_power_of_two() || count > MAX_CASES {
        return None;
    }
    let block = function.blocks.get(dispatch as usize)?;
    let Terminator::IndirectJump {
        target, targets, ..
    } = &block.term
    else {
        return None;
    };
    let sel = masked_selector(function, *target, count - 1)?;
    let destination: HashMap<u64, u64> = evidence
        .entries
        .iter()
        .map(|entry| (u64::from(entry.index), entry.target_address))
        .collect();
    let table = table_bytes(evidence)?;
    let mut read = BTreeMap::new();
    let mut cases = Vec::with_capacity(count as usize);
    for value in 0..count {
        let expected = *destination.get(&value)?;
        let mut evaluate = Evaluate {
            function,
            sel,
            reload: None,
            reloaded: None,
            forward: false,
            value: u128::from(value),
            table: &table,
            read: std::mem::take(&mut read),
            nodes: 0,
            memo: Default::default(),
            selects: false,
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
        // No guard: the dispatch block stands in, which no guard's arm is.
        guard: dispatch,
        cases,
        image: read.into_iter().collect(),
        assumed: !evidence.assumptions.is_empty(),
    })
}

/// The one value of the expression at `target` that is `x & low` for a
/// value `x` that is no constant, within `MAX_EXPRESSION_NODES` operations.
/// `None` when there is none, or more than one.
fn masked_selector(function: &Function, target: ValueId, low: u64) -> Option<ValueId> {
    let mut pending = vec![target];
    let mut seen = Vec::new();
    let mut found = None;
    while let Some(id) = pending.pop() {
        if seen.contains(&id) {
            continue;
        }
        if seen.len() == MAX_EXPRESSION_NODES {
            return None;
        }
        seen.push(id);
        let value = function.values.get(id as usize)?;
        let constant = |operand: ValueId| match function.values.get(operand as usize)?.op {
            Op::Const(constant) => Some(constant.get()),
            _ => None,
        };
        match &value.op {
            Op::Bin(BinaryOp::And, a, b) => {
                let masked = match (constant(*a), constant(*b)) {
                    (None, Some(c)) | (Some(c), None) => c & mask(value.bits) == u128::from(low),
                    _ => false,
                };
                if masked {
                    if found.is_some_and(|known| known != id) {
                        return None;
                    }
                    found = Some(id);
                } else {
                    pending.extend([*a, *b]);
                }
            }
            Op::Bin(_, a, b) => pending.extend([*a, *b]),
            Op::Not(a) | Op::Neg(a) => pending.push(*a),
            Op::Ext { v, .. } | Op::Extract { v, .. } => pending.push(*v),
            Op::Load { addr, .. } => pending.push(*addr),
            _ => {}
        }
    }
    found
}

/// The switches of a function from the jump tables of its graph.
pub fn recover(function: &Function, jump_tables: &[(u64, JumpTableEvidence)]) -> Switches {
    recover_with(function, jump_tables, false, false)
}

/// [`recover`], with `reloads` (the unoptimized-switches layer) also
/// accepting a dispatch that loads the guard's selector again, and
/// `clamps` (the guarded clamp layer) one that clamps its row after the
/// guard.
pub fn recover_with(
    function: &Function,
    jump_tables: &[(u64, JumpTableEvidence)],
    reloads: bool,
    clamps: bool,
) -> Switches {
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
        if let Some(switch) = recover_one(function, index as BlockId, evidence, reloads, clamps) {
            switches.insert(index as BlockId, switch);
        }
    }
    switches
}

#[cfg(test)]
#[path = "switch_tests.rs"]
pub(crate) mod tests;
