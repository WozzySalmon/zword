//! R5900 (PS2 Emotion Engine) jump-table recovery for dense `switch`
//! statements emitted by EE-GCC and ProDG:
//!
//! ```text
//!     sltiu  $cond, $sel, N           # or: li $tmp, N; sltu $cond, $sel, $tmp
//!     beq    $cond, $zero, default    # (or bne / beql / bnel)
//!     <delay slot>                    # often `lui $base, %hi(table)` or unrelated
//!   dispatch:
//!     lui    $base, %hi(table)        # if not already in the guard delay slot
//!     sll    $idx, $sel, 2            # or dsll
//!     addiu  $base, $base, %lo(table) # or ori, or folded into lw displacement
//!     addu   $ptr, $idx, $base        # or daddu (either operand order)
//!     lw     $target, disp($ptr)
//!     jr     $target
//!     nop                             # delay slot where the transfer commits
//! ```
//!
//! Because `mips_delay` begins a new basic block at every delay-slot transfer
//! (`beq`/`bne` and `jr`), the guard comparison typically sits at the end of
//! the branch block's unique predecessor, and `[jr, slot]` sits in the
//! dispatch setup block's single fallthrough successor.

use std::collections::HashMap;

use crate::analysis::{Block, FunctionGraph, InstructionRecord, MIPS_BEFORE_SLOT, MIPS_SLOT_END};
use crate::image::Image;
use crate::ir::decode_hex_into;
use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};

const MAX_ENTRIES: u64 = 512;
const MAX_GUARD_LOOKBACK: usize = 24;
const MAX_SETUP_INSNS: usize = 20;

fn word_of(record: &InstructionRecord) -> Option<u32> {
    let mut bytes = [0_u8; 4];
    (record.size == 4 && decode_hex_into(&record.bytes, &mut bytes) == Some(4))
        .then(|| u32::from_le_bytes(bytes))
}

fn gpr_name(index: u8) -> &'static str {
    const NAMES: [&str; 32] = [
        "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3",
        "$t4", "$t5", "$t6", "$t7", "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7", "$t8",
        "$t9", "$k0", "$k1", "$gp", "$sp", "$fp", "$ra",
    ];
    NAMES[usize::from(index & 31)]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sym {
    Unknown,
    Selector,
    Scaled,
    Upper(u32),
    Base(u32),
    Slot { table: u32 },
    Row { table: u32 },
}

/// Symbolic GPR state for the straight-line dispatch walk.
///
/// A call (`jal`, `jalr`, `bltzal`/`bgezal`/`bltzall`/`bgezall`) takes
/// effect only after its delay slot: the slot still reads the pre-call
/// values, and anything the slot writes is clobbered by the callee. So a
/// call word only marks the clobber as pending; the next stepped word (the
/// delay slot) applies its own effects and then every register is cleared.
#[derive(Clone, Copy, PartialEq, Eq)]
struct State {
    regs: [Sym; 32],
    pending_call: bool,
}

impl State {
    const fn new() -> Self {
        Self {
            regs: [Sym::Unknown; 32],
            pending_call: false,
        }
    }

    /// The value of `reg` once every stepped word has taken effect. A call
    /// whose delay slot has not been stepped yet still clobbers it.
    fn get(&self, reg: usize) -> Sym {
        if self.pending_call {
            Sym::Unknown
        } else {
            self.regs[reg]
        }
    }

    fn set(&mut self, reg: usize, value: Sym) {
        self.regs[reg] = value;
    }

    fn reset(&mut self) {
        *self = Self::new();
    }
}

fn is_call(word: u32) -> bool {
    let op = word >> 26;
    let rt = (word >> 16) & 31;
    op == 0x03 || (op == 0x00 && (word & 63) == 0x09) || (op == 0x01 && matches!(rt, 0x10..=0x13))
}

fn step(state: &mut State, word: u32) {
    let clobber_after = std::mem::take(&mut state.pending_call);
    step_registers(&mut state.regs, word);
    if clobber_after {
        // This word was a call's delay slot: the call now takes effect.
        state.regs = [Sym::Unknown; 32];
    }
    if is_call(word) {
        // Calls can clobber any GPR without a verified ABI summary; the
        // clobber lands after the delay slot.
        state.pending_call = true;
    }
}

fn step_registers(state: &mut [Sym; 32], word: u32) {
    let op = word >> 26;
    let rs = ((word >> 21) & 31) as usize;
    let rt = ((word >> 16) & 31) as usize;
    let rd = ((word >> 11) & 31) as usize;
    let sa = (word >> 6) & 31;
    let func = word & 63;
    let imm_u = word & 0xffff;
    let imm_s = i32::from(word as i16);

    // `jal` and `jalr` write the link register; the full call clobber is
    // applied by `step` after the delay slot.
    if op == 0x03 {
        state[31] = Sym::Unknown;
        return;
    }
    if op == 0x00 && func == 0x09 {
        if rd != 0 {
            state[rd] = Sym::Unknown;
        }
        return;
    }
    if op == 0x01 && matches!(rt, 0x10..=0x13) {
        state[31] = Sym::Unknown;
        return;
    }

    let (dest, value) = match op {
        // lui rt, imm
        0x0f => (rt, Sym::Upper(imm_u << 16)),
        // addiu / daddiu rt, rs, imm
        0x09 | 0x19 => {
            let val = if rs == 0 {
                Sym::Base(imm_s as u32)
            } else {
                match state[rs] {
                    Sym::Upper(hi) => Sym::Base(hi.wrapping_add_signed(imm_s)),
                    Sym::Base(b) => Sym::Base(b.wrapping_add_signed(imm_s)),
                    Sym::Slot { table } => Sym::Slot {
                        table: table.wrapping_add_signed(imm_s),
                    },
                    _ => Sym::Unknown,
                }
            };
            (rt, val)
        }
        // ori rt, rs, imm
        0x0d => {
            let val = if rs == 0 {
                Sym::Base(imm_u)
            } else {
                match state[rs] {
                    Sym::Upper(hi) => Sym::Base(hi | imm_u),
                    Sym::Base(b) => Sym::Base(b | imm_u),
                    _ => Sym::Unknown,
                }
            };
            (rt, val)
        }
        // SPECIAL
        0x00 => match func {
            // sll / dsll rd, rt, sa
            0x00 | 0x38 if rs == 0 => {
                let val = if sa == 2 && state[rt] == Sym::Selector {
                    Sym::Scaled
                } else if sa == 0 {
                    state[rt]
                } else {
                    Sym::Unknown
                };
                (rd, val)
            }
            // addu / daddu rd, rs, rt
            0x21 | 0x2d if sa == 0 => {
                let val = if rs == 0 {
                    state[rt]
                } else if rt == 0 {
                    state[rs]
                } else {
                    match (state[rs], state[rt]) {
                        (Sym::Scaled, Sym::Base(table))
                        | (Sym::Base(table), Sym::Scaled)
                        | (Sym::Scaled, Sym::Upper(table))
                        | (Sym::Upper(table), Sym::Scaled) => Sym::Slot { table },
                        (Sym::Base(a), Sym::Base(b)) => Sym::Base(a.wrapping_add(b)),
                        _ => Sym::Unknown,
                    }
                };
                (rd, val)
            }
            // or rd, rs, rt (move when one operand is $zero)
            0x25 if sa == 0 => {
                let val = if rs == 0 {
                    state[rt]
                } else if rt == 0 {
                    state[rs]
                } else {
                    Sym::Unknown
                };
                (rd, val)
            }
            // Any other SPECIAL writing rd
            0x02 | 0x03 | 0x04 | 0x06 | 0x07 | 0x0a | 0x0b | 0x10 | 0x12 | 0x14 | 0x16 | 0x17
            | 0x20 | 0x22 | 0x23 | 0x24 | 0x26 | 0x27 | 0x28 | 0x2a | 0x2b | 0x2c | 0x2e | 0x2f
            | 0x3a | 0x3b | 0x3c | 0x3e | 0x3f => (rd, Sym::Unknown),
            // mult/multu with rd != 0
            0x18 | 0x19 if sa == 0 => (rd, Sym::Unknown),
            _ => (0, Sym::Unknown),
        },
        // lw / lwu rt, offset(rs)
        0x23 | 0x27 => {
            let val = match state[rs] {
                Sym::Slot { table } => Sym::Row {
                    table: table.wrapping_add_signed(imm_s),
                },
                _ => Sym::Unknown,
            };
            (rt, val)
        }
        // Any other load or immediate ALU writing rt
        0x08 | 0x0a | 0x0b | 0x0c | 0x0e | 0x18 | 0x1a | 0x1b | 0x1e | 0x20 | 0x21 | 0x22
        | 0x24 | 0x25 | 0x26 | 0x37 => (rt, Sym::Unknown),
        // COP0 mfc0/cfc0
        0x10 if matches!((word >> 21) & 31, 0 | 2) => (rt, Sym::Unknown),
        // COP1 mfc1/cfc1
        0x11 if matches!((word >> 21) & 31, 0 | 2) => (rt, Sym::Unknown),
        // COP2 qmfc2/cfc2
        0x12 if matches!((word >> 21) & 31, 1 | 2) => (rt, Sym::Unknown),
        // MMI writing rd
        0x1c => (rd, Sym::Unknown),
        _ => (0, Sym::Unknown),
    };
    if dest != 0 {
        state[dest] = value;
    }
}

fn find_guard_bound(instructions: &[&InstructionRecord], cond_reg: u8) -> Option<(u8, u64, u64)> {
    // Walk backwards up to MAX_GUARD_LOOKBACK instructions for the last write
    // to `cond_reg`: `sltiu $cond, $sel, N` or `sltu $cond, $sel, $bound`.
    let start = instructions.len().saturating_sub(MAX_GUARD_LOOKBACK);
    let slice = &instructions[start..];
    for (idx, record) in slice.iter().enumerate().rev() {
        let word = word_of(record)?;
        let op = word >> 26;
        let rs = ((word >> 21) & 31) as u8;
        let rt = ((word >> 16) & 31) as u8;
        let rd = ((word >> 11) & 31) as u8;
        let func = word & 63;

        // sltiu rt, rs, imm
        if op == 0x0b && rt == cond_reg && rs != 0 {
            let bound = i64::from(word as i16) as u64;
            if (1..=MAX_ENTRIES).contains(&bound) && !reg_clobbered(&slice[idx + 1..], rs) {
                return Some((rs, bound, record.address));
            }
            return None;
        }
        // sltu rd, rs, rt
        if op == 0x00 && func == 0x2b && ((word >> 6) & 31) == 0 && rd == cond_reg && rs != 0 {
            let bound = find_const_before(&slice[..idx], rt)?;
            if (1..=MAX_ENTRIES).contains(&bound) && !reg_clobbered(&slice[idx + 1..], rs) {
                return Some((rs, bound, record.address));
            }
            return None;
        }
        // Stop if another instruction wrote cond_reg.
        if writes_gpr(word, cond_reg) {
            return None;
        }
    }
    None
}

fn find_const_before(slice: &[&InstructionRecord], reg: u8) -> Option<u64> {
    if reg == 0 {
        return Some(0);
    }
    for record in slice.iter().rev() {
        let word = word_of(record)?;
        let op = word >> 26;
        let rs = ((word >> 21) & 31) as u8;
        let rt = ((word >> 16) & 31) as u8;
        if matches!(op, 0x09 | 0x19) && rt == reg && rs == 0 {
            return Some(i64::from(word as i16) as u64);
        }
        if op == 0x0d && rt == reg && rs == 0 {
            return Some(u64::from(word & 0xffff));
        }
        if writes_gpr(word, reg) {
            return None;
        }
    }
    None
}

fn reg_clobbered(slice: &[&InstructionRecord], reg: u8) -> bool {
    slice
        .iter()
        .any(|record| word_of(record).is_none_or(|word| writes_gpr(word, reg)))
}

fn writes_gpr(word: u32, reg: u8) -> bool {
    if reg == 0 {
        return false;
    }
    let op = word >> 26;
    let rt = ((word >> 16) & 31) as u8;
    let rd = ((word >> 11) & 31) as u8;
    match op {
        0x00 => {
            let func = word & 63;
            if func == 0x09 {
                // `jalr` may clobber any register across the call.
                return true;
            }
            !matches!(
                func,
                0x08 | 0x0c | 0x0d | 0x0f | 0x11 | 0x13 | 0x1a | 0x1b | 0x29 | 0x30..=0x36
            ) && rd == reg
        }
        // `jal` and link-branches (`bltzal`/`bgezal`/`bltzall`/`bgezall`) may clobber any GPR.
        0x03 => true,
        0x01 if matches!(rt, 0x10..=0x13) => true,
        0x08..=0x0f | 0x18..=0x1b | 0x1e | 0x20..=0x27 | 0x37 => rt == reg,
        0x10 if matches!((word >> 21) & 31, 0 | 2) => rt == reg,
        0x11 if matches!((word >> 21) & 31, 0 | 2) => rt == reg,
        0x12 if matches!((word >> 21) & 31, 1 | 2) => rt == reg,
        0x1c => rd == reg,
        _ => false,
    }
}

pub(crate) fn infer_all(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    if image.info.format != "elf" || image.info.architecture != crate::mips::R5900_ARCHITECTURE {
        return Vec::new();
    }
    let block_index: HashMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.start, i))
        .collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); graph.blocks.len()];
    for (idx, block) in graph.blocks.iter().enumerate() {
        for &succ in &block.successors {
            if let Some(&target) = block_index.get(&succ) {
                preds[target].push(idx);
            }
        }
    }

    let mut out = Vec::new();
    for (guard_idx, block) in graph.blocks.iter().enumerate() {
        if let Some(dispatch) =
            infer_from_guard(image, graph, &block_index, &preds, guard_idx, block)
        {
            out.push(dispatch);
        }
    }
    out
}

fn infer_from_guard(
    image: &Image,
    graph: &FunctionGraph,
    block_index: &HashMap<u64, usize>,
    preds: &[Vec<usize>],
    guard_idx: usize,
    guard_block: &Block,
) -> Option<Dispatch> {
    // Pattern 1: normal delay-slot branch [..., branch (MIPS_BEFORE_SLOT), slot (MIPS_SLOT_END)]
    // Pattern 2: branch-likely [..., branch (conditional_branch)]
    let (branch_rec, delay_slot_rec, prefix_in_block, is_likely) =
        match guard_block.instructions.as_slice() {
            [prefix @ .., branch, slot]
                if branch.flow == MIPS_BEFORE_SLOT && slot.flow == MIPS_SLOT_END =>
            {
                (branch, Some(slot), prefix, false)
            }
            [prefix @ .., branch] if branch.flow == "conditional_branch" => {
                (branch, None, prefix, true)
            }
            _ => return None,
        };

    let branch_word = word_of(branch_rec)?;
    let op = branch_word >> 26;
    let rs = ((branch_word >> 21) & 31) as u8;
    let rt = ((branch_word >> 16) & 31) as u8;

    // Must test a condition register against $zero (beq/bne/beql/bnel).
    let (cond_reg, jump_on_zero) = match (op, rs, rt) {
        (0x04 | 0x14, r, 0) | (0x04 | 0x14, 0, r) if r != 0 => (r, true),
        (0x05 | 0x15, r, 0) | (0x05 | 0x15, 0, r) if r != 0 => (r, false),
        _ => return None,
    };

    let target = (branch_rec.address as u32)
        .wrapping_add(4)
        .wrapping_add_signed(i32::from(branch_word as i16) * 4) as u64;
    let fallthrough = branch_rec.address.checked_add(8)?;

    // For `sltiu $cond, $sel, N`, $cond == 1 means in-range, $cond == 0 means default.
    let (dispatch_start, default_address, run_guard_slot) = if jump_on_zero {
        // beq/beql $cond, $zero, default -> fallthrough is dispatch.
        (fallthrough, target, !is_likely)
    } else {
        // bne/bnel $cond, $zero, dispatch -> target is dispatch.
        if is_likely {
            // Taken slot at pc+4 runs then jumps to target.
            (branch_rec.address.checked_add(4)?, fallthrough, false)
        } else {
            (target, fallthrough, true)
        }
    };

    // Collect preceding instructions in guard block + unique predecessor (since mips_delay splits at branches).
    let mut lookback: Vec<&InstructionRecord> = Vec::new();
    if prefix_in_block.len() < MAX_GUARD_LOOKBACK
        && let &[pred_idx] = preds[guard_idx].as_slice()
        && pred_idx != guard_idx
    {
        for rec in &graph.blocks[pred_idx].instructions {
            lookback.push(rec);
        }
    }
    for rec in prefix_in_block {
        lookback.push(rec);
    }

    let (selector, count, compare_address) = find_guard_bound(&lookback, cond_reg)?;

    // Seed symbolic state across `lookback` (straight-line instructions from
    // the guard block's unique predecessor + guard prefix) so hoisted `lui`
    // table bases and pre-guard `sll $idx, $sel, 2` are tracked soundly.
    let mut state = State::new();
    let compare_idx = lookback
        .iter()
        .rposition(|rec| rec.address == compare_address)
        .unwrap_or(lookback.len());
    let sel_live_from = lookback[..compare_idx]
        .iter()
        .rposition(|rec| word_of(rec).is_none_or(|w| writes_gpr(w, selector)))
        .map_or(0, |idx| idx + 1);
    for (idx, rec) in lookback.iter().enumerate() {
        if idx == sel_live_from {
            state.set(usize::from(selector), Sym::Selector);
        }
        if let Some(word) = word_of(rec) {
            step(&mut state, word);
        } else {
            state.reset();
        }
    }
    if sel_live_from >= lookback.len() {
        state.set(usize::from(selector), Sym::Selector);
    }
    if state.get(usize::from(selector)) != Sym::Selector {
        return None;
    }

    if run_guard_slot && let Some(slot) = delay_slot_rec {
        let slot_word = word_of(slot)?;
        step(&mut state, slot_word);
    }

    let mut cur_addr = dispatch_start;
    let mut insns_seen = 0_usize;
    let mut visited = Vec::new();
    let (jr_rec, jr_slot_rec, table_addr) = loop {
        let &bidx = block_index.get(&cur_addr)?;
        if visited.contains(&bidx) {
            return None;
        }
        // Only the guard (or previous linear dispatch block) may enter the dispatch.
        if visited.is_empty() {
            if preds[bidx].as_slice() != [guard_idx] {
                return None;
            }
        } else if preds[bidx].len() != 1 {
            return None;
        }
        visited.push(bidx);
        let blk = &graph.blocks[bidx];
        match blk.instructions.as_slice() {
            [prefix @ .., jr, slot]
                if jr.flow == MIPS_BEFORE_SLOT
                    && slot.flow == MIPS_SLOT_END
                    && word_of(jr).is_some_and(|w| {
                        (w >> 26) == 0 && (w & 63) == 8 && ((w >> 21) & 31) != 31
                    }) =>
            {
                for rec in prefix {
                    insns_seen += 1;
                    if insns_seen > MAX_SETUP_INSNS {
                        return None;
                    }
                    step(&mut state, word_of(rec)?);
                }
                let jr_word = word_of(jr)?;
                let target_reg = ((jr_word >> 21) & 31) as usize;
                let Sym::Row { table } = state.get(target_reg) else {
                    return None;
                };
                // Delay slot of `jr` must not have control flow; any normal slot is fine
                // (target register was already latched before the slot).
                break (jr, slot, u64::from(table));
            }
            records => {
                for rec in records {
                    insns_seen += 1;
                    if insns_seen > MAX_SETUP_INSNS {
                        return None;
                    }
                    step(&mut state, word_of(rec)?);
                }
                // Follow single fallthrough/direct jump into `[jr, slot]`.
                let &[next] = blk.successors.as_slice() else {
                    return None;
                };
                cur_addr = next;
            }
        }
    };

    let guard_end = branch_rec
        .address
        .checked_add(if is_likely { 4 } else { 8 })?;
    let protected_ranges: Vec<(u64, u64)> = visited
        .iter()
        .filter_map(|&bidx| {
            let blk = &graph.blocks[bidx];
            let first = blk.instructions.first()?.address;
            let last = blk.instructions.last()?;
            Some((first, last.address.checked_add(u64::from(last.size))?))
        })
        .collect();
    let valid_destination = |address: u64| {
        address.is_multiple_of(4)
            && !(branch_rec.address..guard_end).contains(&address)
            && !protected_ranges
                .iter()
                .any(|&(start, end)| (start..end).contains(&address))
            && image.is_executable_address(address)
    };
    if !valid_destination(default_address) || !table_addr.is_multiple_of(4) {
        return None;
    }

    let (table_file_offset, bytes, table_writable) = image
        .read_r5900_static_table(table_addr, (count as usize).checked_mul(4)?)
        .ok()?;
    let mut entries = Vec::with_capacity(count as usize);
    for (index, row) in bytes.chunks_exact(4).enumerate() {
        let target_address = u64::from(u32::from_le_bytes([row[0], row[1], row[2], row[3]]));
        if !valid_destination(target_address) {
            return None;
        }
        let row_offset = (index * 4) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table_addr.checked_add(row_offset)?,
            file_offset: table_file_offset.checked_add(row_offset)?,
            bytes: row.iter().map(|byte| format!("{byte:02x}")).collect(),
            target_address,
        });
    }

    let mut assumptions = Vec::new();
    if table_writable {
        assumptions.push("table in writable segment assumed constant".to_owned());
    }
    let _ = jr_rec;
    Some(Dispatch {
        jump_address: jr_slot_rec.address,
        protected_start: dispatch_start,
        compare_address,
        evidence: JumpTableEvidence {
            encoding: "r5900_absolute_u32".to_owned(),
            selector: gpr_name(selector).to_owned(),
            guard_address: branch_rec.address,
            alternate_guard_address: None,
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address: table_addr,
            table_file_offset,
            target_base: None,
            entries,
            assumptions,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LUI_V0_0X12: u32 = 0x3c02_0012; // lui $v0, 0x12
    const ADDIU_V1_V0_0X34: u32 = 0x2443_0034; // addiu $v1, $v0, 0x34
    const JAL: u32 = 0x0c04_0000; // jal 0x100000
    const JALR_T9: u32 = 0x0320_f809; // jalr $t9
    const NOP: u32 = 0;

    fn run(words: &[u32]) -> State {
        let mut state = State::new();
        for &word in words {
            step(&mut state, word);
        }
        state
    }

    #[test]
    fn a_call_delay_slot_write_does_not_survive_the_call() {
        // `jal f; lui $v0, %hi(tbl)`: the slot runs before the callee, so the
        // callee may overwrite `$v0`.
        for call in [JAL, JALR_T9] {
            let state = run(&[call, LUI_V0_0X12]);
            assert!(state.get(2) == Sym::Unknown, "0x{call:08x}");
            // A later write is tracked again.
            let state = run(&[call, NOP, LUI_V0_0X12]);
            assert!(state.get(2) == Sym::Upper(0x0012_0000), "0x{call:08x}");
        }
    }

    #[test]
    fn a_call_delay_slot_reads_the_values_from_before_the_call() {
        // `lui $v0, 0x12; jal f; addiu $v1, $v0, 0x34`: the slot sees the
        // pre-call `$v0`. Its result is still clobbered by the call.
        let mut state = State::new();
        step(&mut state, LUI_V0_0X12);
        step(&mut state, JAL);
        // Until the slot is stepped, the pending call clobbers everything.
        assert!(state.get(2) == Sym::Unknown);
        assert!(state.regs[2] == Sym::Upper(0x0012_0000));
        let mut slot_only = state;
        slot_only.pending_call = false;
        step(&mut slot_only, ADDIU_V1_V0_0X34);
        assert!(slot_only.get(3) == Sym::Base(0x0012_0034));
        step(&mut state, ADDIU_V1_V0_0X34);
        assert!(state.get(2) == Sym::Unknown);
        assert!(state.get(3) == Sym::Unknown);
        assert!(!state.pending_call);
    }

    #[test]
    fn non_call_words_keep_tracked_values() {
        let state = run(&[LUI_V0_0X12, NOP, ADDIU_V1_V0_0X34]);
        assert!(state.get(3) == Sym::Base(0x0012_0034));
        assert!(state.get(2) == Sym::Upper(0x0012_0000));
    }
}
