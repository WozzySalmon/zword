//! 32-bit PowerPC jump tables in the shapes CodeWarrior (MWCC) and GCC emit
//! for a dense `switch`:
//!
//! ```text
//!     cmplwi crX, sel, N        # bound
//!     bgt    crX, default       # or: bge (N rows); ble/blt to the dispatch
//!     lis    b, table@ha        # or: addi b, r2|r13, table@sda (DOL)
//!     addi   b, b, table@l
//!     slwi   s, sel, 2          # rlwinm s, sel, 2, 0, 29
//!     lwzx   e, b, s            # or: add s, b, s; lwz e, 0(s)
//!     add    e, e, b            # only for table-relative rows
//!     mtctr  e
//!     bctr
//! ```
//!
//! The guard is the last two instructions of a block (`cmplwi` and the
//! conditional branch, with only constant set-up such as `lis` between
//! them); the dispatch is the block the bound check leads to when the
//! selector is in range, and every register is followed through the guard
//! block and the dispatch block alone. A `lis`, `addi` or `ori` in the guard
//! block before the compare may set up the table base (CodeWarrior
//! schedules it there). The rows are big-endian words read from file-backed
//! bytes; every destination must be 4-byte aligned, executable, and outside
//! the guard and dispatch. The traversal then checks that nothing else
//! enters the protected range.

use crate::analysis::{FunctionGraph, InstructionRecord};
use crate::image::Image;
use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};
use crate::power::Variant;

const MAX_ENTRIES: u64 = 512;
const MAX_SETUP: usize = 12;

pub(crate) fn infer_all(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    let variant = if image.info.architecture == crate::power::XENON_ARCHITECTURE {
        Variant::Xenon
    } else if image.info.architecture != crate::power::PPC32_ARCHITECTURE {
        return Vec::new();
    } else if image.info.format == crate::dol::FORMAT {
        Variant::Ppc32Gekko
    } else if image.info.format == "elf" {
        Variant::Ppc32
    } else {
        return Vec::new();
    };
    let sda = image.power_small_data_bases();
    graph
        .blocks
        .iter()
        .filter_map(|block| infer_guarded(image, graph, variant, sda, block))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Value {
    Unknown,
    Selector,
    /// The selector shifted left by 2.
    Scaled,
    /// A constant (the upper half from `lis`, a whole address after
    /// `addi`/`ori`, or a small-data base).
    Constant(u64),
    /// Table address plus the scaled selector.
    Slot(u64),
    /// A row of the table.
    Row(u64),
    /// A row plus the table base: a table-relative row.
    Relative {
        table: u64,
        base: u64,
    },
    /// The selector doubled (Xbox 360, for a table of halfwords).
    Doubled,
    /// Xbox 360: an unsigned row of `width` bytes shifted left by `shift`,
    /// which is added to a code address.
    Offset {
        table: u64,
        width: u8,
        shift: u8,
    },
    /// That row added to `base`.
    Based {
        table: u64,
        width: u8,
        shift: u8,
        base: u64,
    },
}

fn word(record: &InstructionRecord, variant: Variant) -> Option<u32> {
    if record.size != 4 || !record.address.is_multiple_of(4) {
        return None;
    }
    let (word, _) = crate::power::record_words(variant, &record.bytes.as_str())?;
    Some(word)
}

fn rt(word: u32) -> usize {
    ((word >> 21) & 31) as usize
}

fn ra(word: u32) -> usize {
    ((word >> 16) & 31) as usize
}

fn rb(word: u32) -> usize {
    ((word >> 11) & 31) as usize
}

fn simm(word: u32) -> i64 {
    i64::from(word as u16 as i16)
}

/// The compare `cmplwi crX, rA, UIMM`: field, selector and bound.
fn cmplwi(word: u32) -> Option<(u32, usize, u64)> {
    (word >> 26 == 10 && (word >> 21) & 3 == 0)
        .then(|| ((word >> 23) & 7, ra(word), u64::from(word & 0xffff)))
}

/// Track the registers through one instruction; `false` when the
/// instruction may have changed something this reader cannot follow.
fn step(registers: &mut [Value; 32], word: u32, wrap: impl Fn(u64) -> u64) -> bool {
    let primary = word >> 26;
    let constant = |register: usize, registers: &[Value; 32]| match registers[register] {
        Value::Constant(value) => Some(value),
        _ => None,
    };
    match primary {
        // addi / addis (li / lis when rA = 0).
        14 | 15 => {
            let shift = if primary == 15 { 16 } else { 0 };
            let immediate = simm(word) << shift;
            let base = if ra(word) == 0 {
                Some(0)
            } else {
                constant(ra(word), registers)
            };
            registers[rt(word)] = match base {
                Some(base) => Value::Constant(wrap(base.wrapping_add_signed(immediate))),
                None => Value::Unknown,
            };
            true
        }
        // ori rA, rS, UI
        24 => {
            // `nop` (`ori r0, r0, 0`) writes nothing.
            if word == 0x6000_0000 {
                return true;
            }
            registers[ra(word)] = match constant(rt(word), registers) {
                Some(value) => Value::Constant(value | u64::from(word & 0xffff)),
                None => Value::Unknown,
            };
            true
        }
        // rlwinm rA, rS, SH, MB, ME
        21 => {
            let (sh, mb, me) = ((word >> 11) & 31, (word >> 6) & 31, (word >> 1) & 31);
            registers[ra(word)] = match (registers[rt(word)], sh, mb, me) {
                (Value::Selector, 2, 0, 29) => Value::Scaled,
                (Value::Selector, 1, 0, 30) => Value::Doubled,
                (
                    Value::Offset {
                        table,
                        width,
                        shift: 0,
                    },
                    1 | 2,
                    0,
                    _,
                ) if me == 31 - sh => Value::Offset {
                    table,
                    width,
                    shift: sh as u8,
                },
                _ => Value::Unknown,
            };
            word & 1 == 0
        }
        // lwz rT, D(rA)
        32 => {
            registers[rt(word)] = if ra(word) == 0 {
                Value::Unknown
            } else {
                match registers[ra(word)] {
                    Value::Slot(table) if simm(word) == 0 => Value::Row(table),
                    _ => Value::Unknown,
                }
            };
            true
        }
        31 => {
            let xo = (word >> 1) & 0x3ff;
            let (t, a, b) = (rt(word), ra(word), rb(word));
            match xo {
                // lwzx rT, rA, rB
                23 => {
                    let slot = |x: Value, y: Value| match (x, y) {
                        (Value::Constant(table), Value::Scaled)
                        | (Value::Scaled, Value::Constant(table)) => Some(table),
                        _ => None,
                    };
                    let base = if a == 0 {
                        Value::Constant(0)
                    } else {
                        registers[a]
                    };
                    registers[t] = match slot(base, registers[b]) {
                        Some(table) => Value::Row(table),
                        None => Value::Unknown,
                    };
                    true
                }
                // lbzx, lhzx rT, rA, rB: a row of an Xbox 360 offset table.
                87 | 279 => {
                    let (index, width) = if xo == 87 {
                        (Value::Selector, 1)
                    } else {
                        (Value::Doubled, 2)
                    };
                    registers[t] = match (registers[a], registers[b]) {
                        (Value::Constant(table), other) | (other, Value::Constant(table))
                            if a != 0 && other == index =>
                        {
                            Value::Offset {
                                table,
                                width,
                                shift: 0,
                            }
                        }
                        _ => Value::Unknown,
                    };
                    true
                }
                // add rT, rA, rB
                266 if word & 0x401 == 0 => {
                    registers[t] = match (registers[a], registers[b]) {
                        (Value::Constant(table), Value::Scaled)
                        | (Value::Scaled, Value::Constant(table)) => Value::Slot(table),
                        (Value::Row(table), Value::Constant(base))
                        | (Value::Constant(base), Value::Row(table)) => {
                            Value::Relative { table, base }
                        }
                        (
                            Value::Offset {
                                table,
                                width,
                                shift,
                            },
                            Value::Constant(base),
                        )
                        | (
                            Value::Constant(base),
                            Value::Offset {
                                table,
                                width,
                                shift,
                            },
                        ) => Value::Based {
                            table,
                            width,
                            shift,
                            base,
                        },
                        _ => Value::Unknown,
                    };
                    true
                }
                // mtspr: only `mtctr` is followed (as CTR, slot 0 is never
                // a selector source after it: keep r0's own value).
                467 => {
                    let spr = ((word >> 16) & 31) | (((word >> 11) & 31) << 5);
                    spr == 9
                }
                // or rA, rS, rS (mr)
                444 if t == b && word & 1 == 0 => {
                    registers[a] = registers[t];
                    true
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// The CTR source of `mtctr rS`.
fn mtctr(word: u32) -> Option<usize> {
    let spr = ((word >> 16) & 31) | (((word >> 11) & 31) << 5);
    (word >> 26 == 31 && (word >> 1) & 0x3ff == 467 && spr == 9).then(|| rt(word))
}

fn is_bctr(word: u32) -> bool {
    // bcctr 20, 0 (bctr), no link.
    word & !(3 << 11) == 0x4e80_0420
}

fn infer_guarded(
    image: &Image,
    graph: &FunctionGraph,
    variant: Variant,
    sda: (Option<u64>, Option<u64>),
    guard: &crate::analysis::Block,
) -> Option<Dispatch> {
    let [before @ .., branch_record] = guard.instructions.as_slice() else {
        return None;
    };
    let branch = word(branch_record, variant)?;
    // bc BO, BI, BD with AA = LK = 0.
    if branch >> 26 != 16 || branch & 3 != 0 {
        return None;
    }
    let bo = (branch >> 21) & 31;
    let bi = (branch >> 16) & 31;
    // BO = 0b011zy: branch if the bit is set; 0b001zy: branch if clear.
    let when_set = match bo & 0b11100 {
        0b01100 => true,
        0b00100 => false,
        _ => return None,
    };
    let field = bi / 4;
    let target = branch_record
        .address
        .wrapping_add_signed(i64::from(((branch & 0xfffc) as u16 as i16) as i32));
    let target = variant.wrap(target);
    let fallthrough = branch_record
        .address
        .checked_add(u64::from(branch_record.size))?;
    // The compare that sets the field, the last instruction before the
    // branch that is not constant set-up.
    let wrap = |value: u64| variant.wrap(value);
    let mut registers = [Value::Unknown; 32];
    if let Some(r13) = sda.0 {
        registers[13] = Value::Constant(r13);
    }
    if let Some(r2) = sda.1 {
        registers[2] = Value::Constant(r2);
    }
    let mut compare = None;
    for record in before {
        let instruction = word(record, variant)?;
        if let Some((compared_field, selector, bound)) = cmplwi(instruction) {
            if compared_field == field {
                compare = Some((record.address, selector, bound));
                continue;
            }
        }
        // Anything but constant set-up after the compare is refused; before
        // it, an instruction this reader cannot follow clears what it may
        // write.
        let followed =
            matches!(instruction >> 26, 14 | 15 | 24) && step(&mut registers, instruction, wrap);
        if !followed {
            if compare.is_some() {
                return None;
            }
            registers[rt(instruction)] = Value::Unknown;
            registers[ra(instruction)] = Value::Unknown;
            // `lmw` writes `rt..32`; `lswx`/`lswi` can write arbitrary GPRs.
            if instruction >> 26 == 46 {
                for register in rt(instruction)..32 {
                    registers[register] = Value::Unknown;
                }
            } else if instruction >> 26 == 31 && matches!((instruction >> 1) & 0x3ff, 533 | 597) {
                registers.fill(Value::Unknown);
            }
            if matches!(record.flow.as_str(), "call" | "indirect_call") {
                for register in [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] {
                    registers[register] = Value::Unknown;
                }
            }
        } else if compare.is_some_and(|(_, selector, _)| {
            rt(instruction) == selector || ra(instruction) == selector && instruction >> 26 == 24
        }) {
            return None;
        }
    }
    let (compare_address, selector, limit) = compare?;
    if limit >= MAX_ENTRIES {
        return None;
    }
    // bgt: taken when sel > N (rows 0..=N), dispatch falls through.
    // ble: taken when sel <= N, the dispatch is the target.
    // bge: taken when sel >= N (rows 0..N); blt: taken when sel < N.
    let (count, dispatch_start, default_address) = match (bi % 4, when_set) {
        (1, true) => (limit + 1, fallthrough, target),
        (1, false) => (limit + 1, target, fallthrough),
        (0, false) => (limit, fallthrough, target),
        (0, true) => (limit, target, fallthrough),
        _ => return None,
    };
    if count == 0 || count > MAX_ENTRIES {
        return None;
    }
    registers[selector] = Value::Selector;
    let dispatch = graph
        .blocks
        .iter()
        .find(|block| block.start == dispatch_start)?;
    let [setup @ .., jump_record] = dispatch.instructions.as_slice() else {
        return None;
    };
    if setup.len() > MAX_SETUP {
        return None;
    }
    let mut ctr = Value::Unknown;
    let mut expected = dispatch_start;
    for record in setup {
        if record.address != expected {
            return None;
        }
        expected = record.address.checked_add(u64::from(record.size))?;
        let instruction = word(record, variant)?;
        if let Some(source) = mtctr(instruction) {
            ctr = registers[source];
            continue;
        }
        if !step(&mut registers, instruction, wrap) {
            return None;
        }
    }
    if jump_record.address != expected || !is_bctr(word(jump_record, variant)?) {
        return None;
    }
    let (table, base, encoding, width, shift) = match ctr {
        Value::Row(table) if variant == Variant::Xenon => (table, None, "xenon_absolute_u32", 4, 0),
        Value::Row(table) => (table, None, "ppc32_absolute_u32", 4_u8, 0_u8),
        Value::Relative { table, base } if base == table => {
            (table, Some(base), "ppc32_table_relative_i32", 4, 0)
        }
        Value::Based {
            table,
            width,
            shift,
            base,
        } if variant == Variant::Xenon => {
            let encoding = match (width, shift) {
                (1, 0) => "xenon_base_relative_u8",
                (1, 2) => "xenon_base_relative_u8_words",
                (2, 0) => "xenon_base_relative_u16",
                (2, 2) => "xenon_base_relative_u16_words",
                _ => return None,
            };
            (table, Some(base), encoding, width, shift)
        }
        _ => return None,
    };
    let width = usize::from(width);
    let dispatch_end = jump_record
        .address
        .checked_add(u64::from(jump_record.size))?;
    let protected_start = dispatch_start.min(branch_record.address);
    let protected_end = dispatch_end.max(fallthrough);
    let valid_destination = |address: u64| {
        address.is_multiple_of(4)
            && !(protected_start..protected_end).contains(&address)
            && image.is_executable_address(address)
    };
    if !valid_destination(default_address) || !table.is_multiple_of(width as u64) {
        return None;
    }
    let (table_file_offset, bytes) = image
        .read_static_jump_table(table, (count as usize).checked_mul(width)?)
        .ok()?;
    let mut entries = Vec::with_capacity(count as usize);
    for (index, row) in bytes.chunks_exact(width).enumerate() {
        let raw = row
            .iter()
            .fold(0_u32, |raw, &byte| raw << 8 | u32::from(byte));
        let target_address = match base {
            Some(base) if width != 4 => wrap(base.wrapping_add(u64::from(raw) << shift)),
            Some(base) => wrap(base.wrapping_add_signed(i64::from(raw as i32))),
            None => u64::from(raw),
        };
        if !valid_destination(target_address) {
            return None;
        }
        let row_offset = (index * width) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table.checked_add(row_offset)?,
            file_offset: table_file_offset.checked_add(row_offset)?,
            bytes: row.iter().map(|byte| format!("{byte:02x}")).collect(),
            target_address,
        });
    }
    Some(Dispatch {
        jump_address: jump_record.address,
        protected_start: dispatch_start,
        compare_address: if dispatch_start == fallthrough {
            branch_record.address
        } else {
            compare_address
        },
        evidence: JumpTableEvidence {
            encoding: encoding.to_owned(),
            selector: format!("r{selector}"),
            guard_address: branch_record.address,
            alternate_guard_address: None,
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address: table,
            table_file_offset,
            target_base: base,
            entries,
            assumptions: Vec::new(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_table_setup_in_both_orders() {
        let wrap = |value: u64| value & 0xffff_ffff;
        let mut registers = [Value::Unknown; 32];
        registers[3] = Value::Selector;
        // lis r4, 0x8000; addi r4, r4, 0x4000; slwi r0, r3, 2; lwzx r0, r4, r0
        for word in [0x3c80_8000_u32, 0x3884_4000, 0x5460_103a, 0x7c04_002e] {
            assert!(step(&mut registers, word, wrap), "{word:08x}");
        }
        assert_eq!(registers[4], Value::Constant(0x8000_4000));
        assert_eq!(registers[0], Value::Row(0x8000_4000));
        assert_eq!(mtctr(0x7c09_03a6), Some(0));
        assert!(is_bctr(0x4e80_0420));
        assert_eq!(cmplwi(0x2803_0004), Some((0, 3, 4)));
        // add r3, r4, r0 (slot), lwz r3, 0(r3), add r3, r3, r4 (relative).
        let mut registers = [Value::Unknown; 32];
        registers[3] = Value::Selector;
        for word in [
            0x3c80_8000_u32,
            0x3884_4000,
            0x5460_103a,
            0x7c64_0214,
            0x8063_0000,
            0x7c63_2214,
        ] {
            assert!(step(&mut registers, word, wrap), "{word:08x}");
        }
        assert_eq!(
            registers[3],
            Value::Relative {
                table: 0x8000_4000,
                base: 0x8000_4000
            }
        );
    }
}
