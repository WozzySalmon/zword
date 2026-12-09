//! Fixed-width little-endian MIPS-I decoding for the PlayStation executable
//! profile. The IDT R30xx Family Software Reference Manual describes the
//! original instruction formats, unlike later MIPS32 releases.

use iced_x86::FlowControl;
use std::{fs::File, io::Read, path::Path};

pub(crate) const R5900_ARCHITECTURE: &str = "mips-r5900";
pub(crate) const R5900_ABI2: u32 = 0x0000_0020;

/// Select the little-endian ELF32 Emotion Engine instruction profile.
/// EABI64 and N32 declarations both use this instruction profile. Calling
/// conventions remain unresolved.
pub(crate) fn is_r5900_elf_header(header: &[u8]) -> bool {
    // PS2Dev binutils, include/elf/mips.h.
    const ISA_III: u32 = 0x2000_0000;
    const MACH_5900: u32 = 0x0092_0000;
    const EABI64: u32 = 0x0000_4000;
    const LINK_FLAGS: u32 = 0x7; // NOREORDER, PIC, CPIC.
    header.starts_with(b"\x7fELF\x01\x01\x01")
        && header.get(16..20) == Some(&[2, 0, 8, 0])
        && header.get(36..40).is_some_and(|bytes| {
            let flags = u32::from_le_bytes(bytes.try_into().expect("four ELF flag bytes"));
            let profile = flags & !LINK_FLAGS;
            let r5900 = ISA_III | MACH_5900;
            profile == r5900 | EABI64 || profile == r5900 | R5900_ABI2
        })
}

pub(crate) fn is_r5900_file(path: &Path) -> bool {
    let mut header = [0; 40];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut header))
        .is_ok()
        && is_r5900_elf_header(&header)
}

/// PS2 EE BIOS syscalls invoked via `addiu $v1, $zero, N; syscall`. Most
/// positive (0..=255) and negative interrupt-safe (-255..=-1) syscalls return
/// to the following instruction; process/thread exits (`Exit` 4,
/// `ResumeIntrDispatch` 5, `LoadExecPS2` 6, `ExecPS2` 7, `ExitThread` 35,
/// `ExitDeleteThread` 36, `ExecOSD` 0x7b, and their negative interrupt-safe
/// aliases) do not.
pub(crate) fn r5900_setup_syscall(previous: u32, current: u32) -> Option<i16> {
    if current != 0x0000_000c || previous >> 16 != 0x2403 {
        return None;
    }
    let imm = (previous as u16) as i16;
    let abs = imm.unsigned_abs();
    if abs <= 255 && !matches!(abs, 4 | 5 | 6 | 7 | 35 | 36 | 0x7b) {
        Some(imm)
    } else {
        None
    }
}

/// `addiu $v1, $zero, N; syscall` for a PS2 kernel call that never
/// returns (`Exit` 4, `LoadExecPS2` 6, `ExecPS2` 7, `ExitThread` 35,
/// `ExitDeleteThread` 36, `ExecOSD` 0x7b): `N`.
pub(crate) fn r5900_exit_syscall(previous: u32, current: u32) -> Option<u16> {
    if current != 0x0000_000c || previous >> 16 != 0x2403 {
        return None;
    }
    let number = previous as u16;
    matches!(number, 4 | 6 | 7 | 35 | 36 | 0x7b).then_some(number)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BranchCondition {
    Equal(u8, u8),
    NotEqual(u8, u8),
    LessThanZero(u8),
    GreaterEqualZero(u8),
    LessEqualZero(u8),
    GreaterThanZero(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Control {
    Direct {
        link: Option<u8>,
    },
    Indirect {
        register: u8,
        link: Option<u8>,
    },
    Conditional {
        condition: BranchCondition,
        link: Option<u8>,
    },
    Coprocessor {
        likely: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operand {
    Register(u8),
    SignedImmediate(i16),
    UnsignedImmediate(u16),
}

impl Operand {
    fn register_mask(self) -> u32 {
        match self {
            Self::Register(index) => register_mask(index),
            _ => 0,
        }
    }
}

impl std::fmt::Display for Operand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Register(index) => f.write_str(register(*index)),
            Self::SignedImmediate(value) => write!(f, "{value}"),
            Self::UnsignedImmediate(value) => write!(f, "{value:#x}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AluOp {
    Add,
    Subtract,
    TrappingAdd,
    TrappingSubtract,
    ShiftLeft,
    ShiftRight,
    ShiftArithmeticRight,
    And,
    Or,
    Xor,
    Nor,
    LessThanSigned,
    LessThanUnsigned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryOp {
    Load { bits: u16, signed: bool },
    Store { bits: u16 },
    UnalignedLoad,
    UnalignedStore,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operation {
    Nop,
    Alu {
        op: AluOp,
        destination: u8,
        left: u8,
        right: Operand,
    },
    LoadUpper {
        destination: u8,
        immediate: u16,
    },
    Memory {
        op: MemoryOp,
        register: u8,
        base: u8,
        offset: i16,
    },
    ReadProductRegister {
        destination: u8,
        high: bool,
    },
    WriteProductRegister {
        source: u8,
        high: bool,
    },
    Multiply {
        left: u8,
        right: u8,
        signed: bool,
    },
    Divide {
        left: u8,
        right: u8,
        signed: bool,
    },
    Transfer,
    Opaque(&'static str),
}

#[derive(Clone, Debug)]
pub(crate) struct Decoded {
    pub(crate) flow: FlowControl,
    /// The encoded destination, with the 32-bit virtual address region of PC+4.
    pub(crate) target: Option<u64>,
    pub(crate) text: String,
    /// Present for a transfer that executes one architectural delay slot.
    pub(crate) control: Option<Control>,
    /// Bit sets of GPR inputs and writes. GPR zero can never carry a hazard.
    pub(crate) reads: u32,
    pub(crate) writes: u32,
    /// A GPR result unavailable to the next instruction on the R3000.
    pub(crate) delayed_write: Option<u8>,
    pub(crate) operation: Operation,
}

fn register(index: u8) -> &'static str {
    const NAMES: [&str; 32] = [
        "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3",
        "$t4", "$t5", "$t6", "$t7", "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7", "$t8",
        "$t9", "$k0", "$k1", "$gp", "$sp", "$fp", "$ra",
    ];
    NAMES[usize::from(index)]
}

pub(crate) fn register_mask(index: u8) -> u32 {
    if index == 0 { 0 } else { 1 << index }
}

impl Decoded {
    fn data(text: String, reads: u32, writes: u32, operation: Operation) -> Self {
        Self {
            flow: FlowControl::Next,
            target: None,
            text,
            control: None,
            reads,
            writes,
            delayed_write: None,
            operation,
        }
    }

    fn transfer(
        text: String,
        flow: FlowControl,
        target: Option<u32>,
        control: Control,
        reads: u32,
        link: Option<u8>,
    ) -> Self {
        Self {
            flow,
            target: target.map(u64::from),
            text,
            control: Some(control),
            reads,
            writes: link.map_or(0, register_mask),
            delayed_write: None,
            operation: Operation::Transfer,
        }
    }
}

fn alu(name: &str, op: AluOp, destination: u8, left: u8, right: Operand) -> Decoded {
    Decoded::data(
        format!(
            "{name} {}, {}, {right}",
            register(destination),
            register(left)
        ),
        register_mask(left) | right.register_mask(),
        register_mask(destination),
        Operation::Alu {
            op,
            destination,
            left,
            right,
        },
    )
}

fn indirect(name: &str, source: u8, destination: Option<u8>) -> Decoded {
    let instruction = match destination {
        Some(destination) => format!("{name} {}, {}", register(destination), register(source)),
        None => format!("{name} {}", register(source)),
    };
    let link = destination.filter(|&index| index != 0);
    let flow = match (link, source) {
        (Some(_), _) => FlowControl::IndirectCall,
        (None, 31) => FlowControl::Return,
        (None, _) => FlowControl::IndirectBranch,
    };
    Decoded::transfer(
        instruction,
        flow,
        None,
        Control::Indirect {
            register: source,
            link,
        },
        register_mask(source),
        link,
    )
}

fn branch(name: &str, condition: BranchCondition, target: u32, link: Option<u8>) -> Decoded {
    use BranchCondition::*;
    let (first, second) = match condition {
        Equal(a, b) | NotEqual(a, b) => (a, Some(b)),
        LessThanZero(a) | GreaterEqualZero(a) | LessEqualZero(a) | GreaterThanZero(a) => (a, None),
    };
    let text = if let Some(second) = second {
        format!(
            "{name} {}, {}, {target:#010x}",
            register(first),
            register(second)
        )
    } else {
        format!("{name} {}, {target:#010x}", register(first))
    };
    let (flow, control) = match condition {
        GreaterEqualZero(0) if link.is_some() => (FlowControl::Call, Control::Direct { link }),
        Equal(a, b) if a == b => (FlowControl::UnconditionalBranch, Control::Direct { link }),
        _ => (
            FlowControl::ConditionalBranch,
            Control::Conditional { condition, link },
        ),
    };
    Decoded::transfer(
        text,
        flow,
        Some(target),
        control,
        register_mask(first) | second.map_or(0, register_mask),
        link,
    )
}

pub(crate) fn is_hi_lo_arithmetic(word: u32) -> bool {
    // SPECIAL has opcode zero, and these four functions reserve rd and shamt.
    word & 0xfc00_ffc0 == 0 && matches!(word & 63, 0x18..=0x1b)
}

fn special(word: u32, rs: u8, rt: u8, rd: u8, shift: u8) -> Option<Decoded> {
    use AluOp::*;
    let fixed = Operand::UnsignedImmediate(u16::from(shift));
    let function = word & 63;
    Some(match function {
        _ if word == 0 => Decoded::data("nop".into(), 0, 0, Operation::Nop),
        0x00 if rs == 0 => alu("sll", ShiftLeft, rd, rt, fixed),
        0x02 if rs == 0 => alu("srl", ShiftRight, rd, rt, fixed),
        0x03 if rs == 0 => alu("sra", ShiftArithmeticRight, rd, rt, fixed),
        0x04 if shift == 0 => alu("sllv", ShiftLeft, rd, rt, Operand::Register(rs)),
        0x06 if shift == 0 => alu("srlv", ShiftRight, rd, rt, Operand::Register(rs)),
        0x07 if shift == 0 => alu("srav", ShiftArithmeticRight, rd, rt, Operand::Register(rs)),
        0x08 if rt == 0 && rd == 0 && shift == 0 => indirect("jr", rs, None),
        0x09 if rt == 0 && shift == 0 && rd != rs => indirect("jalr", rs, Some(rd)),
        0x0c | 0x0d => {
            let name = if function == 0x0c { "syscall" } else { "break" };
            let mut decoded = Decoded::data(
                format!("{name} {:#x}", (word >> 6) & 0xfffff),
                0,
                0,
                Operation::Opaque("MIPS exception handler state is not modeled"),
            );
            decoded.flow = FlowControl::Exception;
            decoded
        }
        0x10 | 0x12 if rs == 0 && rt == 0 && shift == 0 => {
            let high = function == 0x10;
            let name = if high { "mfhi" } else { "mflo" };
            Decoded::data(
                format!("{name} {}", register(rd)),
                0,
                register_mask(rd),
                Operation::ReadProductRegister {
                    destination: rd,
                    high,
                },
            )
        }
        0x11 | 0x13 if rt == 0 && rd == 0 && shift == 0 => {
            let high = function == 0x11;
            let name = if high { "mthi" } else { "mtlo" };
            Decoded::data(
                format!("{name} {}", register(rs)),
                register_mask(rs),
                0,
                Operation::WriteProductRegister { source: rs, high },
            )
        }
        0x18..=0x1b if is_hi_lo_arithmetic(word) => {
            let name = ["mult", "multu", "div", "divu"][(function - 0x18) as usize];
            let signed = function & 1 == 0;
            let operation = if function < 0x1a {
                Operation::Multiply {
                    left: rs,
                    right: rt,
                    signed,
                }
            } else {
                Operation::Divide {
                    left: rs,
                    right: rt,
                    signed,
                }
            };
            Decoded::data(
                format!("{name} {}, {}", register(rs), register(rt)),
                register_mask(rs) | register_mask(rt),
                0,
                operation,
            )
        }
        _ if shift == 0 => {
            let (name, op) = match function {
                0x20 => ("add", TrappingAdd),
                0x21 => ("addu", Add),
                0x22 => ("sub", TrappingSubtract),
                0x23 => ("subu", Subtract),
                0x24 => ("and", And),
                0x25 => ("or", Or),
                0x26 => ("xor", Xor),
                0x27 => ("nor", Nor),
                0x2a => ("slt", LessThanSigned),
                0x2b => ("sltu", LessThanUnsigned),
                _ => return None,
            };
            alu(name, op, rd, rs, Operand::Register(rt))
        }
        _ => return None,
    })
}

fn memory(opcode: u32, rt: u8, base: u8, offset: i16) -> Option<Decoded> {
    use MemoryOp::*;
    let (name, op) = match opcode {
        0x20 => (
            "lb",
            Load {
                bits: 8,
                signed: true,
            },
        ),
        0x21 => (
            "lh",
            Load {
                bits: 16,
                signed: true,
            },
        ),
        0x22 => ("lwl", UnalignedLoad),
        0x23 => (
            "lw",
            Load {
                bits: 32,
                signed: false,
            },
        ),
        0x24 => (
            "lbu",
            Load {
                bits: 8,
                signed: false,
            },
        ),
        0x25 => (
            "lhu",
            Load {
                bits: 16,
                signed: false,
            },
        ),
        0x26 => ("lwr", UnalignedLoad),
        0x28 => ("sb", Store { bits: 8 }),
        0x29 => ("sh", Store { bits: 16 }),
        0x2a => ("swl", UnalignedStore),
        0x2b => ("sw", Store { bits: 32 }),
        0x2e => ("swr", UnalignedStore),
        _ => return None,
    };
    let is_load = matches!(op, Load { .. } | UnalignedLoad);
    let mut reads = register_mask(base);
    if !matches!(op, Load { .. }) {
        reads |= register_mask(rt);
    }
    let mut decoded = Decoded::data(
        format!("{name} {}, {offset}({})", register(rt), register(base)),
        reads,
        if is_load { register_mask(rt) } else { 0 },
        Operation::Memory {
            op,
            register: rt,
            base,
            offset,
        },
    );
    decoded.delayed_write = (is_load && rt != 0).then_some(rt);
    Some(decoded)
}

fn coprocessor(opcode: u32, word: u32, rs: u8, rt: u8, rd: u8) -> Option<Decoded> {
    let cop = opcode - 0x10;
    let opaque = Operation::Opaque("MIPS coprocessor state is not lifted");
    if (cop == 0 && word == 0x4200_0010) || (cop == 2 && rs >= 16) {
        let text = if cop == 0 {
            "rfe".to_owned()
        } else {
            format!("cop2 {:#x}", word & 0x01ff_ffff)
        };
        return Some(Decoded::data(text, 0, 0, opaque));
    }
    if (word & 0x7ff) != 0 {
        return None;
    }
    let (name, from_cop) = match rs {
        0 => ("mfc", true),
        2 if cop == 2 => ("cfc", true),
        4 => ("mtc", false),
        6 if cop == 2 => ("ctc", false),
        _ => return None,
    };
    let gpr = register_mask(rt);
    let mut decoded = Decoded::data(
        format!("{name}{cop} {}, ${rd}", register(rt)),
        if from_cop { 0 } else { gpr },
        if from_cop { gpr } else { 0 },
        opaque,
    );
    decoded.delayed_write = (from_cop && rt != 0).then_some(rt);
    Some(decoded)
}

pub(crate) fn decode(address: u64, bytes: &[u8]) -> Option<Decoded> {
    use AluOp::*;
    use BranchCondition::*;
    let pc = u32::try_from(address).ok()?;
    if pc & 3 != 0 {
        return None;
    }
    let word = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?);
    let opcode = word >> 26;
    let rs = ((word >> 21) & 31) as u8;
    let rt = ((word >> 16) & 31) as u8;
    let rd = ((word >> 11) & 31) as u8;
    let shift = ((word >> 6) & 31) as u8;
    let immediate = word as u16;
    let signed = immediate as i16;
    let signed_operand = Operand::SignedImmediate(signed);
    let unsigned_operand = Operand::UnsignedImmediate(immediate);
    let next = pc.wrapping_add(4);
    let branch_target = next.wrapping_add_signed(i32::from(signed) * 4);
    Some(match opcode {
        0 => return special(word, rs, rt, rd, shift),
        1 => {
            let (name, condition, link) = match rt {
                0 => ("bltz", LessThanZero(rs), None),
                1 => ("bgez", GreaterEqualZero(rs), None),
                16 => ("bltzal", LessThanZero(rs), Some(31)),
                17 => ("bgezal", GreaterEqualZero(rs), Some(31)),
                _ => return None,
            };
            branch(name, condition, branch_target, link)
        }
        2 | 3 => {
            let target = (next & 0xf000_0000) | ((word & 0x03ff_ffff) << 2);
            let (name, flow, link) = if opcode == 2 {
                ("j", FlowControl::UnconditionalBranch, None)
            } else {
                ("jal", FlowControl::Call, Some(31))
            };
            Decoded::transfer(
                format!("{name} {target:#010x}"),
                flow,
                Some(target),
                Control::Direct { link },
                0,
                link,
            )
        }
        4 => branch("beq", Equal(rs, rt), branch_target, None),
        5 => branch("bne", NotEqual(rs, rt), branch_target, None),
        6 if rt == 0 => branch("blez", LessEqualZero(rs), branch_target, None),
        7 if rt == 0 => branch("bgtz", GreaterThanZero(rs), branch_target, None),
        8 => alu("addi", TrappingAdd, rt, rs, signed_operand),
        9 => alu("addiu", Add, rt, rs, signed_operand),
        10 => alu("slti", LessThanSigned, rt, rs, signed_operand),
        11 => alu("sltiu", LessThanUnsigned, rt, rs, signed_operand),
        12 => alu("andi", And, rt, rs, unsigned_operand),
        13 => alu("ori", Or, rt, rs, unsigned_operand),
        14 => alu("xori", Xor, rt, rs, unsigned_operand),
        15 if rs == 0 => Decoded::data(
            format!("lui {}, {immediate:#x}", register(rt)),
            0,
            register_mask(rt),
            Operation::LoadUpper {
                destination: rt,
                immediate,
            },
        ),
        0x10 | 0x12 => return coprocessor(opcode, word, rs, rt, rd),
        0x32 | 0x3a => {
            let name = if opcode == 0x32 { "lwc2" } else { "swc2" };
            Decoded::data(
                format!("{name} ${rt}, {signed}({})", register(rs)),
                register_mask(rs),
                0,
                Operation::Opaque("MIPS coprocessor memory transfers are not lifted"),
            )
        }
        _ => return memory(opcode, rt, rs, signed),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r5900_requires_a_single_recognized_abi_and_exact_machine_flags() {
        let mut header = [0; 40];
        header[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
        header[16..20].copy_from_slice(&[2, 0, 8, 0]);
        let eabi64 = 0x2092_4000_u32;
        let n32 = 0x2092_0020_u32;
        for profile in [eabi64, n32] {
            for link_flags in 0..8 {
                header[36..40].copy_from_slice(&(profile | link_flags).to_le_bytes());
                assert!(is_r5900_elf_header(&header));
            }
        }
        for rejected in [
            0x2092_4021_u32, // Two conflicting ABI declarations.
            0x2092_0001,     // No supported ABI declaration.
            0x2092_1021,     // O32 and ABI2.
            0x2000_0021,     // Standard MIPS III with no R5900 machine flag.
            0x3092_0021,     // MIPS IV instead of MIPS III.
            0x2292_0021,     // microMIPS extension.
            0x2092_0121,     // 32-bit machine register mode.
        ] {
            header[36..40].copy_from_slice(&rejected.to_le_bytes());
            assert!(!is_r5900_elf_header(&header), "{rejected:#010x}");
        }

        header[36..40].copy_from_slice(&0x2092_0021_u32.to_le_bytes());
        assert!(!is_r5900_elf_header(&header[..39]));
        for (offset, invalid) in [(4, 2), (5, 2), (16, 3), (18, 7)] {
            let mut wrong_header = header;
            wrong_header[offset] = invalid;
            assert!(!is_r5900_elf_header(&wrong_header));
        }
    }

    fn at(address: u64, word: u32) -> Decoded {
        decode(address, &word.to_le_bytes()).unwrap()
    }

    #[test]
    fn jump_region_and_relative_branch_use_pc_plus_four() {
        let jump = at(0x8fff_fffc, 0x0c00_0040);
        assert_eq!(jump.target, Some(0x9000_0100));
        assert_eq!(jump.flow, FlowControl::Call);
        assert_eq!(jump.writes, register_mask(31));
        assert_eq!(jump.control, Some(Control::Direct { link: Some(31) }));

        let branch = at(0x8001_0090, 0x1420_fff9);
        assert_eq!(branch.target, Some(0x8001_0078));
        assert_eq!(branch.reads, register_mask(1));
        assert_eq!(
            branch.control,
            Some(Control::Conditional {
                condition: BranchCondition::NotEqual(1, 0),
                link: None,
            })
        );
    }

    #[test]
    fn return_and_load_delay_evidence_use_register_masks() {
        let load = at(0x8001_00fc, 0x8fbf_0024);
        assert_eq!(load.delayed_write, Some(31));
        assert_eq!(load.reads, register_mask(29));
        let ret = at(0x8001_0104, 0x03e0_0008);
        assert_eq!(ret.flow, FlowControl::Return);
        assert_eq!(ret.reads, load.writes);
        assert_eq!(at(0, 0x8fa0_0024).delayed_write, None);
        assert_eq!(at(0, 0x4003_6000).delayed_write, Some(3));
    }

    #[test]
    fn truncated_unaligned_and_later_isa_encodings_are_rejected() {
        assert!(decode(0x1000, &[0; 3]).is_none());
        assert!(decode(0x1002, &[0; 4]).is_none());
        // BEQL uses a different delay-slot contract and postdates MIPS-I.
        assert!(decode(0x1000, &0x5000_0000u32.to_le_bytes()).is_none());
        // MIPS32 rotates overlay an otherwise reserved SRL field.
        assert!(decode(0x1000, &0x0022_1842u32.to_le_bytes()).is_none());
    }

    #[test]
    fn product_operations_decode_operands_and_reject_reserved_fields() {
        for (function, mnemonic, expected) in [
            (
                0x18,
                "mult",
                Operation::Multiply {
                    left: 5,
                    right: 6,
                    signed: true,
                },
            ),
            (
                0x19,
                "multu",
                Operation::Multiply {
                    left: 5,
                    right: 6,
                    signed: false,
                },
            ),
            (
                0x1a,
                "div",
                Operation::Divide {
                    left: 5,
                    right: 6,
                    signed: true,
                },
            ),
            (
                0x1b,
                "divu",
                Operation::Divide {
                    left: 5,
                    right: 6,
                    signed: false,
                },
            ),
        ] {
            let word: u32 = (5 << 21) | (6 << 16) | function;
            assert!(is_hi_lo_arithmetic(word));
            let decoded = at(0, word);
            assert_eq!(decoded.operation, expected);
            assert_eq!(decoded.text, format!("{mnemonic} $a1, $a2"));
            assert_eq!(decoded.reads, register_mask(5) | register_mask(6));
            assert_eq!(decoded.writes, 0);
            assert_eq!(decoded.flow, FlowControl::Next);
            assert_eq!(decoded.delayed_write, None);
            for reserved in [1 << 6, 1 << 11] {
                assert!(decode(0, &(word | reserved).to_le_bytes()).is_none());
                assert!(!is_hi_lo_arithmetic(word | reserved));
            }
            assert!(!is_hi_lo_arithmetic(word | 1 << 26));
        }
    }
}
