//! Strict little-endian Emotion Engine disassembly for ELF32 code addresses.
//!
//! The encodings here follow the R5900 and VU0 instruction formats used by
//! GNU binutils 2.42 and PCSX2. Shared MIPS-I encodings share textual decoding,
//! but the PS1 load-delay and register-width assumptions do not carry over.

use iced_x86::FlowControl;

use crate::mips::{self, BranchCondition, Control, Decoded, Operation};

#[path = "r5900/vector.rs"]
mod vector;

const OPAQUE: Operation = Operation::Opaque("R5900 instruction effects are not modeled");

#[derive(Clone, Copy)]
struct Word(u32);

impl Word {
    fn opcode(self) -> u32 {
        self.0 >> 26
    }

    fn rs(self) -> u8 {
        ((self.0 >> 21) & 31) as u8
    }

    fn rt(self) -> u8 {
        ((self.0 >> 16) & 31) as u8
    }

    fn rd(self) -> u8 {
        ((self.0 >> 11) & 31) as u8
    }

    fn sa(self) -> u8 {
        ((self.0 >> 6) & 31) as u8
    }

    fn function(self) -> u8 {
        (self.0 & 63) as u8
    }

    fn immediate(self) -> i16 {
        self.0 as i16
    }

    fn branch_target(self, pc: u32) -> u32 {
        pc.wrapping_add(4)
            .wrapping_add_signed(i32::from(self.immediate()) * 4)
    }
}

fn gpr(index: u8) -> &'static str {
    const NAMES: [&str; 32] = [
        "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3",
        "$t4", "$t5", "$t6", "$t7", "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7", "$t8",
        "$t9", "$k0", "$k1", "$gp", "$sp", "$fp", "$ra",
    ];
    NAMES[usize::from(index)]
}

fn effect(text: String, reads: u32, writes: u32) -> Decoded {
    Decoded {
        flow: FlowControl::Next,
        target: None,
        text,
        control: None,
        reads,
        writes,
        delayed_write: None,
        operation: OPAQUE,
    }
}

fn trap(text: String, reads: u32) -> Decoded {
    Decoded {
        flow: FlowControl::Exception,
        ..effect(text, reads, 0)
    }
}

fn gpr_effect(name: &str, destination: u8, left: u8, right: u8) -> Decoded {
    effect(
        format!("{name} {}, {}, {}", gpr(destination), gpr(left), gpr(right)),
        mips::register_mask(left) | mips::register_mask(right),
        mips::register_mask(destination),
    )
}

fn special(w: Word) -> Option<Decoded> {
    let rs = w.rs();
    let rt = w.rt();
    let rd = w.rd();
    let sh = w.sa();
    let function = w.function();
    Some(match function {
        0x0a | 0x0b if sh == 0 => {
            let name = if function == 0x0a { "movz" } else { "movn" };
            gpr_effect(name, rd, rs, rt)
        }
        0x0f if matches!(w.0, 0x0000_000f | 0x0000_040f) => {
            effect(if sh == 0 { "sync" } else { "sync.p" }.to_owned(), 0, 0)
        }
        0x14 | 0x16 | 0x17 if sh == 0 => {
            let name = match function {
                0x14 => "dsllv",
                0x16 => "dsrlv",
                _ => "dsrav",
            };
            gpr_effect(name, rd, rt, rs)
        }
        // EE supports a destination register in addition to HI and LO.
        0x18 | 0x19 if sh == 0 => {
            let name = if function == 0x18 { "mult" } else { "multu" };
            product(name, w)
        }
        0x28 if rs == 0 && rt == 0 && sh == 0 => {
            effect(format!("mfsa {}", gpr(rd)), 0, mips::register_mask(rd))
        }
        0x29 if rt == 0 && rd == 0 && sh == 0 => {
            effect(format!("mtsa {}", gpr(rs)), mips::register_mask(rs), 0)
        }
        0x2c..=0x2f if sh == 0 => {
            let name = ["dadd", "daddu", "dsub", "dsubu"][usize::from(function - 0x2c)];
            gpr_effect(name, rd, rs, rt)
        }
        0x30..=0x34 | 0x36 => {
            let name = match function {
                0x30 => "tge",
                0x31 => "tgeu",
                0x32 => "tlt",
                0x33 => "tltu",
                0x34 => "teq",
                0x36 => "tne",
                _ => return None,
            };
            let code = (w.0 >> 6) & 0x3ff;
            trap(
                format!("{name} {}, {}, {code:#x}", gpr(rs), gpr(rt)),
                mips::register_mask(rs) | mips::register_mask(rt),
            )
        }
        0x38 | 0x3a | 0x3b | 0x3c | 0x3e | 0x3f if rs == 0 => {
            let name = match function {
                0x38 => "dsll",
                0x3a => "dsrl",
                0x3b => "dsra",
                0x3c => "dsll32",
                0x3e => "dsrl32",
                _ => "dsra32",
            };
            effect(
                format!("{name} {}, {}, {sh:#x}", gpr(rd), gpr(rt)),
                mips::register_mask(rt),
                mips::register_mask(rd),
            )
        }
        _ => return None,
    })
}

fn product(name: &str, w: Word) -> Decoded {
    let left = gpr(w.rs());
    let right = gpr(w.rt());
    let destination = w.rd();
    let text = if destination == 0 {
        format!("{name} {left}, {right}")
    } else {
        format!("{name} {}, {left}, {right}", gpr(destination))
    };
    effect(
        text,
        mips::register_mask(w.rs()) | mips::register_mask(w.rt()),
        mips::register_mask(destination),
    )
}

fn likely_branch(w: Word, pc: u32) -> Option<Decoded> {
    use BranchCondition::*;
    let rs = w.rs();
    let rt = w.rt();
    let (name, condition, extra, link) = match w.opcode() {
        1 => match rt {
            2 => ("bltzl", LessThanZero(rs), None, None),
            3 => ("bgezl", GreaterEqualZero(rs), None, None),
            18 => ("bltzall", LessThanZero(rs), None, Some(31)),
            19 => ("bgezall", GreaterEqualZero(rs), None, Some(31)),
            _ => return None,
        },
        0x14 => ("beql", Equal(rs, rt), Some(rt), None),
        0x15 => ("bnel", NotEqual(rs, rt), Some(rt), None),
        0x16 if rt == 0 => ("blezl", LessEqualZero(rs), None, None),
        0x17 if rt == 0 => ("bgtzl", GreaterThanZero(rs), None, None),
        _ => return None,
    };
    let target = w.branch_target(pc);
    let (flow, control) = match condition {
        Equal(left, right) if left == right => {
            (FlowControl::UnconditionalBranch, Control::Direct { link })
        }
        GreaterEqualZero(0) if link.is_some() => (FlowControl::Call, Control::Direct { link }),
        _ => (
            FlowControl::ConditionalBranch,
            Control::Conditional { condition, link },
        ),
    };
    let first = gpr(rs);
    let text = match extra {
        Some(second) => format!("{name} {first}, {}, {target:#010x}", gpr(second)),
        None => format!("{name} {first}, {target:#010x}"),
    };
    Some(Decoded {
        flow,
        target: Some(u64::from(target)),
        text,
        control: Some(control),
        reads: mips::register_mask(rs) | extra.map_or(0, mips::register_mask),
        writes: link.map_or(0, mips::register_mask),
        delayed_write: None,
        operation: Operation::Transfer,
    })
}

pub(crate) fn is_branch_likely(word: u32) -> bool {
    let w = Word(word);
    match w.opcode() {
        1 => matches!(w.rt(), 2 | 3 | 18 | 19),
        0x14 | 0x15 => true,
        0x16 | 0x17 => w.rt() == 0,
        0x10..=0x12 => w.rs() == 8 && matches!(w.rt(), 2 | 3),
        _ => false,
    }
}

fn immediate_special(w: Word) -> Option<Decoded> {
    let name = match w.rt() {
        8 => "tgei",
        9 => "tgeiu",
        10 => "tlti",
        11 => "tltiu",
        12 => "teqi",
        14 => "tnei",
        24 | 25 => {
            let name = if w.rt() == 24 { "mtsab" } else { "mtsah" };
            return Some(effect(
                format!("{name} {}, {}", gpr(w.rs()), w.immediate()),
                mips::register_mask(w.rs()),
                0,
            ));
        }
        _ => return None,
    };
    Some(trap(
        format!("{name} {}, {}", gpr(w.rs()), w.immediate()),
        mips::register_mask(w.rs()),
    ))
}

fn wide_memory(w: Word) -> Option<Decoded> {
    let (name, load) = match w.opcode() {
        0x1a => ("ldl", true),
        0x1b => ("ldr", true),
        0x1e => ("lq", true),
        0x1f => ("sq", false),
        0x27 => ("lwu", true),
        0x2c => ("sdl", false),
        0x2d => ("sdr", false),
        0x37 => ("ld", true),
        0x3f => ("sd", false),
        _ => return None,
    };
    let base = mips::register_mask(w.rs());
    let register = mips::register_mask(w.rt());
    let reads_old = matches!(w.opcode(), 0x1a | 0x1b);
    Some(effect(
        format!("{name} {}, {}({})", gpr(w.rt()), w.immediate(), gpr(w.rs())),
        base | if !load || reads_old { register } else { 0 },
        if load { register } else { 0 },
    ))
}

fn cop_branch(w: Word, pc: u32) -> Decoded {
    let cop = w.opcode() - 0x10;
    let variant = ["f", "t", "fl", "tl"][usize::from(w.rt())];
    let target = w.branch_target(pc);
    Decoded {
        flow: FlowControl::ConditionalBranch,
        target: Some(u64::from(target)),
        text: format!("bc{cop}{variant} {target:#010x}"),
        control: Some(Control::Coprocessor {
            likely: w.rt() >= 2,
        }),
        reads: 0,
        writes: 0,
        delayed_write: None,
        operation: Operation::Transfer,
    }
}

fn cop0(w: Word) -> Option<Decoded> {
    let name = match w.0 {
        0x4200_0001 => "tlbr",
        0x4200_0002 => "tlbwi",
        0x4200_0006 => "tlbwr",
        0x4200_0008 => "tlbp",
        0x4200_0018 => return Some(trap("eret".to_owned(), 0)),
        0x4200_0038 => "ei",
        0x4200_0039 => "di",
        _ if matches!(w.rs(), 0 | 4) && w.0 & 0x7ff == 0 => {
            let register = mips::register_mask(w.rt());
            let read_cop = w.rs() == 0;
            let mnemonic = if read_cop { "mfc0" } else { "mtc0" };
            return Some(effect(
                format!("{mnemonic} {}, ${}", gpr(w.rt()), w.rd()),
                if read_cop { 0 } else { register },
                if read_cop { register } else { 0 },
            ));
        }
        _ => return None,
    };
    Some(effect(name.to_owned(), 0, 0))
}

fn cop1(w: Word) -> Option<Decoded> {
    enum Operands {
        ThreeRegisters,
        DestinationAndSource,
        DestinationAndTarget,
        TwoSources,
    }
    use Operands::*;
    let fd = w.sa();
    let fs = w.rd();
    let ft = w.rt();
    let (name, operands) = match w.rs() {
        0 | 2 | 4 | 6 if w.0 & 0x7ff == 0 => {
            let (name, reg) = match w.rs() {
                0 => ("mfc1", format!("$f{fs}")),
                2 => ("cfc1", format!("${fs}")),
                4 => ("mtc1", format!("$f{fs}")),
                _ => ("ctc1", format!("${fs}")),
            };
            let mask = mips::register_mask(w.rt());
            let read_cop = w.rs() < 4;
            return Some(effect(
                format!("{name} {}, {reg}", gpr(w.rt())),
                if read_cop { 0 } else { mask },
                if read_cop { mask } else { 0 },
            ));
        }
        0x14 if w.function() == 0x20 && ft == 0 => ("cvt.s.w", format!("$f{fd}, $f{fs}")),
        0x10 => {
            let function = w.function();
            let (name, form) = match function {
                0x00 => ("add.s", ThreeRegisters),
                0x01 => ("sub.s", ThreeRegisters),
                0x02 => ("mul.s", ThreeRegisters),
                0x03 => ("div.s", ThreeRegisters),
                // On the EE this operand is ft; fs is reserved. The generic
                // GCC toolchain disassembler can misclassify this encoding.
                0x04 if fs == 0 => ("sqrt.s", DestinationAndTarget),
                0x05 if ft == 0 => ("abs.s", DestinationAndSource),
                0x06 if ft == 0 => ("mov.s", DestinationAndSource),
                0x07 if ft == 0 => ("neg.s", DestinationAndSource),
                0x16 => ("rsqrt.s", ThreeRegisters),
                0x18 if fd == 0 => ("adda.s", TwoSources),
                0x19 if fd == 0 => ("suba.s", TwoSources),
                0x1a if fd == 0 => ("mula.s", TwoSources),
                0x1c => ("madd.s", ThreeRegisters),
                0x1d => ("msub.s", ThreeRegisters),
                0x1e if fd == 0 => ("madda.s", TwoSources),
                0x1f if fd == 0 => ("msuba.s", TwoSources),
                0x24 if ft == 0 => ("trunc.w.s", DestinationAndSource),
                0x28 => ("max.s", ThreeRegisters),
                0x29 => ("min.s", ThreeRegisters),
                0x30 if fd == 0 => ("c.f.s", TwoSources),
                0x32 if fd == 0 => ("c.eq.s", TwoSources),
                0x34 if fd == 0 => ("c.lt.s", TwoSources),
                0x36 if fd == 0 => ("c.le.s", TwoSources),
                _ => return None,
            };
            let operands = match form {
                ThreeRegisters => format!("$f{fd}, $f{fs}, $f{ft}"),
                DestinationAndSource => format!("$f{fd}, $f{fs}"),
                DestinationAndTarget => format!("$f{fd}, $f{ft}"),
                TwoSources => format!("$f{fs}, $f{ft}"),
            };
            (name, operands)
        }
        _ => return None,
    };
    Some(effect(format!("{name} {operands}"), 0, 0))
}

pub(crate) fn decode(address: u64, bytes: &[u8]) -> Option<Decoded> {
    let pc = u32::try_from(address).ok()?;
    if pc & 3 != 0 {
        return None;
    }
    let w = Word(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?));
    let mut decoded = match w.opcode() {
        0 => special(w).or_else(|| mips::decode(address, bytes))?,
        1 => likely_branch(w, pc)
            .or_else(|| immediate_special(w))
            .or_else(|| mips::decode(address, bytes))?,
        2..=15 | 0x20..=0x26 | 0x28..=0x2b | 0x2e => mips::decode(address, bytes)?,
        0x10..=0x12 if w.rs() == 8 && w.rt() <= 3 => cop_branch(w, pc),
        0x10 => cop0(w)?,
        0x11 => cop1(w)?,
        0x12 => vector::cop2(w)?,
        0x14..=0x17 => likely_branch(w, pc)?,
        0x18 | 0x19 => {
            let name = if w.opcode() == 0x18 {
                "daddi"
            } else {
                "daddiu"
            };
            effect(
                format!("{name} {}, {}, {}", gpr(w.rt()), gpr(w.rs()), w.immediate()),
                mips::register_mask(w.rs()),
                mips::register_mask(w.rt()),
            )
        }
        0x1a | 0x1b | 0x1e | 0x1f | 0x27 | 0x2c | 0x2d | 0x37 | 0x3f => wide_memory(w)?,
        0x1c => vector::mmi(w)?,
        0x2f | 0x33 => {
            let name = if w.opcode() == 0x2f { "cache" } else { "pref" };
            effect(
                format!("{name} {:#x}, {}({})", w.rt(), w.immediate(), gpr(w.rs())),
                mips::register_mask(w.rs()),
                0,
            )
        }
        0x31 | 0x39 => {
            let name = if w.opcode() == 0x31 { "lwc1" } else { "swc1" };
            effect(
                format!("{name} $f{}, {}({})", w.rt(), w.immediate(), gpr(w.rs())),
                mips::register_mask(w.rs()),
                0,
            )
        }
        0x36 | 0x3e => {
            let name = if w.opcode() == 0x36 { "lqc2" } else { "sqc2" };
            effect(
                format!("{name} $vf{}, {}({})", w.rt(), w.immediate(), gpr(w.rs())),
                mips::register_mask(w.rs()),
                0,
            )
        }
        _ => return None,
    };
    // The R5900 interlocks loads. Shared control encodings retain their
    // registers and target; the PS1 operation model must never be reused.
    decoded.delayed_write = None;
    if decoded.control.is_none() && !matches!(decoded.operation, Operation::Nop) {
        decoded.operation = OPAQUE;
    }
    Some(decoded)
}

/// Standard Emotion Engine non-leaf function prologue at the start of `bytes`:
/// `addiu $sp, $sp, -N` (negative 8-byte-aligned frame `>= 16`) followed within
/// five instructions by `sd`, `sq`, or `sw` of `$ra` at a non-negative offset
/// from `$sp`.
///
/// Returns the byte offset of the `$ra` save instruction so the scanner
/// advances past it without emitting duplicate candidates inside the frame.
pub(crate) fn frame_sequence(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 8 {
        return None;
    }
    let word = |index: usize| -> Option<u32> {
        let start = index * 4;
        Some(u32::from_le_bytes(
            bytes.get(start..start + 4)?.try_into().ok()?,
        ))
    };
    let w0 = word(0)?;
    // addiu $sp, $sp, -N where N >= 16 and 8-byte aligned.
    if (w0 & 0xffff_8007) != 0x27bd_8000 || (w0 & 0xffff) > 0xfff0 {
        return None;
    }
    for index in 1..=5 {
        let Some(wk) = word(index) else {
            break;
        };
        let op = wk >> 26;
        let rs = (wk >> 21) & 31;
        let rt = (wk >> 16) & 31;
        let offset = (wk as u16) as i16;
        if rs == 29 && rt == 31 && matches!(op, 0x3f | 0x1f | 0x2b) && offset >= 0 {
            return Some(index * 4);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(word: u32) -> Decoded {
        decode(0x0010_00f4, &word.to_le_bytes()).unwrap()
    }

    #[test]
    fn sony_quadword_and_vector_encodings_select_the_r5900_mnemonics() {
        let store = at(0x7c40_0000);
        assert_eq!(store.text, "sq $zero, 0($v0)");
        assert_eq!(store.reads, mips::register_mask(2));
        assert!(matches!(store.operation, Operation::Opaque(_)));
        let load = at(0x7ba8_0010);
        assert_eq!(load.text, "lq $t0, 16($sp)");
        assert_eq!(load.delayed_write, None);
        assert_eq!(at(0x4bc6_2118).text, "vmulx.xyz $vf4xyz, $vf4xyz, $vf6x");
        assert_eq!(at(0x4a00_03bf).text, "vwaitq");
        assert_eq!(at(0x4a04_03bd).text, "vsqrt $Q, $vf4x");
        assert_eq!(at(0x7043_1489).text, "pand $v0, $v0, $v1");
        assert_eq!(at(0x0107_6018).text, "mult $t4, $t0, $a3");
    }

    #[test]
    fn r5900_sqrt_draws_its_source_from_ft_not_fs() {
        assert_eq!(at(0x4602_0084).text, "sqrt.s $f2, $f2");
        assert!(decode(0, &0x4600_0804u32.to_le_bytes()).is_none());
    }

    #[test]
    fn likely_encodings_and_always_taken_cases_keep_branch_targets() {
        let word = 0x5108_0002;
        assert!(is_branch_likely(word));
        let branch = at(word);
        assert_eq!(branch.flow, FlowControl::UnconditionalBranch);
        assert_eq!(branch.target, Some(0x0010_0100));
        let branch = at(0x4503_fffe);
        assert_eq!(branch.target, Some(0x0010_00f0));
        assert_eq!(branch.control, Some(Control::Coprocessor { likely: true }));
        assert!(is_branch_likely(0x4503_fffe));
        assert!(!is_branch_likely(0x4501_fffe));
        assert!(!is_branch_likely(0x58c1_0004));
        assert!(!is_branch_likely(0x4507_0004));
    }

    #[test]
    fn recognizes_r5900_non_leaf_frame_prologues() {
        let encode =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        // addiu $sp, $sp, -0x30; sd $s0, 0x10($sp); sd $ra, 0x20($sp)
        let sd_prologue = encode(&[0x27bd_ffd0, 0xffb0_0010, 0xffbf_0020]);
        assert_eq!(frame_sequence(&sd_prologue), Some(8));
        // addiu $sp, $sp, -0x40; sq $ra, 0x20($sp)
        let sq_prologue = encode(&[0x27bd_ffc0, 0x7fbf_0020]);
        assert_eq!(frame_sequence(&sq_prologue), Some(4));
        // Positive stack adjustment (epilogue) is rejected.
        let epilogue = encode(&[0x27bd_0030, 0xffbf_0020]);
        assert_eq!(frame_sequence(&epilogue), None);
        // Unaligned frame or missing $ra save is rejected.
        let unaligned = encode(&[0x27bd_ffec, 0xffbf_0010]);
        assert_eq!(frame_sequence(&unaligned), None);
        let no_ra = encode(&[0x27bd_ffd0, 0xffb0_0010, 0x0000_0000]);
        assert_eq!(frame_sequence(&no_ra), None);
    }
}
