//! Checked Emotion Engine effects. Scalar destinations update only the low
//! 64 bits of the 128-bit GPR; quadword transfers use all 128 bits.
//! This profile makes no EABI call assumption.

use iced_x86::FlowControl;

use crate::analysis::{Block, InstructionRecord, MIPS_BEFORE_SLOT, MIPS_SLOT_END};
use crate::ir::{
    Aarch64TrapKind, BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress,
    EffectiveAddressParts, InstructionIr, LiftStatus, Location, MipsPredicate,
    R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION, R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION,
    R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION, R5900FloatOp, R5900UnalignedOp, RegisterSlice,
    SelectCondition, Value, decode_hex_into, opaque, r5900_gpr_slice as slice,
};
use crate::mips::{BranchCondition, Control, Decoded};

fn constant(value: u64, bits: u16) -> Value {
    Value::Constant { value, bits }
}

fn read(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

fn reg(index: u8, bits: u8) -> Value {
    if index == 0 {
        constant(0, u16::from(bits))
    } else {
        read(Location::Register {
            slice: slice(index, bits),
        })
    }
}

fn write(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

fn put(index: u8, value: Value) -> Effect {
    if index == 0 {
        Effect::Nop
    } else {
        write(
            Location::Register {
                slice: slice(index, 64),
            },
            value,
        )
    }
}

fn binary(op: BinaryOp, left: Value, right: Value, bits: u16) -> Value {
    Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
    }
}

fn extend(value: Value, bits: u16, signed: bool) -> Value {
    Value::Extend {
        value: Box::new(value),
        bits,
        signed,
    }
}

fn less_than(left: Value, right: Value, signed: bool) -> Value {
    Value::Select {
        condition: SelectCondition::Compare {
            predicate: if signed {
                MipsPredicate::Lt
            } else {
                MipsPredicate::Ltu
            },
            operands: Box::new([left, right]),
        },
        when_true: Box::new(constant(1, 64)),
        when_false: Box::new(constant(0, 64)),
        bits: 64,
    }
}

fn reg_hi64(index: u8) -> Value {
    if index == 0 {
        constant(0, 64)
    } else {
        read(Location::Register {
            slice: RegisterSlice {
                root: format!("r5900_r{index}").into(),
                low_bit: 64,
                bits: 64,
            },
        })
    }
}

fn put128(index: u8, value: Value) -> Effect {
    if index == 0 {
        Effect::Nop
    } else {
        write(
            Location::Register {
                slice: slice(index, 128),
            },
            value,
        )
    }
}

fn mmi_vector_op(word: u32) -> Option<Effect> {
    let rs = ((word >> 21) & 31) as u8;
    let rt = ((word >> 16) & 31) as u8;
    let rd = ((word >> 11) & 31) as u8;
    match word & 0x7ff {
        // por: 128-bit bitwise OR (`por rd, rs, $zero` is a 128-bit move).
        0x4a9 => Some(if rt == 0 {
            put128(rd, reg(rs, 128))
        } else if rs == 0 {
            put128(rd, reg(rt, 128))
        } else {
            put128(rd, binary(BinaryOp::Or, reg(rs, 128), reg(rt, 128), 128))
        }),
        // pand: 128-bit bitwise AND.
        0x489 => Some(put128(
            rd,
            binary(BinaryOp::And, reg(rs, 128), reg(rt, 128), 128),
        )),
        // pxor: 128-bit bitwise XOR.
        0x4c9 => Some(put128(
            rd,
            binary(BinaryOp::Xor, reg(rs, 128), reg(rt, 128), 128),
        )),
        // pnor: 128-bit bitwise NOR.
        0x4e9 => {
            let all_ones = extend(constant(u64::MAX, 64), 128, true);
            Some(put128(
                rd,
                binary(
                    BinaryOp::Xor,
                    binary(BinaryOp::Or, reg(rs, 128), reg(rt, 128), 128),
                    all_ones,
                    128,
                ),
            ))
        }
        // pcpyld: rd[127:64] = rs[63:0], rd[63:0] = rt[63:0].
        0x389 => {
            let hi = binary(
                BinaryOp::ShiftLeft,
                extend(reg(rs, 64), 128, false),
                constant(64, 128),
                128,
            );
            let lo = extend(reg(rt, 64), 128, false);
            Some(put128(rd, binary(BinaryOp::Or, hi, lo, 128)))
        }
        // pcpyud: rd[127:64] = rt[127:64], rd[63:0] = rs[127:64].
        0x3a9 => {
            let hi = binary(
                BinaryOp::ShiftLeft,
                extend(reg_hi64(rt), 128, false),
                constant(64, 128),
                128,
            );
            let lo = extend(reg_hi64(rs), 128, false);
            Some(put128(rd, binary(BinaryOp::Or, hi, lo, 128)))
        }
        _ => None,
    }
}

fn address(base: u8, offset: i16) -> EffectiveAddress {
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base: (base != 0).then(|| slice(base, 32)),
        index: None,
        index_signed: false,
        scale: 1,
        displacement: if base == 0 { 0 } else { i64::from(offset) },
        address_bits: 32,
        absolute: (base == 0).then(|| u64::from(i32::from(offset) as u32)),
    })
}

fn instruction(
    record: &InstructionRecord,
    status: LiftStatus,
    effects: Vec<Effect>,
) -> InstructionIr {
    InstructionIr {
        address: record.address,
        size: record.size,
        bytes: record.bytes.as_str().into(),
        status,
        effects,
        pe_import: None,
    }
}

fn decode(record: &InstructionRecord) -> Option<(u32, Decoded)> {
    let mut bytes = [0; 4];
    (record.size == 4 && decode_hex_into(&record.bytes, &mut bytes) == Some(4))
        .then(|| crate::r5900::decode(record.address, &bytes))
        .flatten()
        .map(|decoded| (u32::from_le_bytes(bytes), decoded))
}

fn fpr_slice(index: u8) -> RegisterSlice {
    RegisterSlice {
        root: format!("r5900_f{index}").into(),
        low_bit: 0,
        bits: 32,
    }
}

fn read_fpr(index: u8) -> Value {
    read(Location::Register {
        slice: fpr_slice(index),
    })
}

fn acc_slice() -> RegisterSlice {
    RegisterSlice {
        root: "r5900_acc".into(),
        low_bit: 0,
        bits: 32,
    }
}

fn fp_cc_slice() -> RegisterSlice {
    RegisterSlice {
        root: "r5900_fp_cc".into(),
        low_bit: 0,
        bits: 1,
    }
}

fn hilo_loc(name: &'static str) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: name.into(),
            low_bit: 0,
            bits: 64,
        },
    }
}

fn multiply_effects(
    lo_name: &'static str,
    hi_name: &'static str,
    rs: u8,
    rt: u8,
    rd: u8,
    signed: bool,
    accumulate: bool,
) -> Vec<Effect> {
    let product = binary(
        BinaryOp::Multiply,
        extend(reg(rs, 32), 64, signed),
        extend(reg(rt, 32), 64, signed),
        64,
    );
    let total = if accumulate {
        let acc_hi = binary(
            BinaryOp::ShiftLeft,
            read(hilo_loc(hi_name)),
            constant(32, 64),
            64,
        );
        let acc_lo = binary(
            BinaryOp::And,
            read(hilo_loc(lo_name)),
            constant(u64::from(u32::MAX), 64),
            64,
        );
        binary(
            BinaryOp::Add,
            binary(BinaryOp::Or, acc_hi, acc_lo, 64),
            product,
            64,
        )
    } else {
        product
    };
    let lo = binary(
        BinaryOp::ShiftArithmeticRight,
        binary(BinaryOp::ShiftLeft, total.clone(), constant(32, 64), 64),
        constant(32, 64),
        64,
    );
    let hi = binary(BinaryOp::ShiftArithmeticRight, total, constant(32, 64), 64);
    let mut effects = vec![
        write(hilo_loc(lo_name), lo.clone()),
        write(hilo_loc(hi_name), hi),
    ];
    if rd != 0 {
        effects.push(put(rd, lo));
    }
    effects
}

fn divide_effects(
    lo_name: &'static str,
    hi_name: &'static str,
    rs: u8,
    rt: u8,
    signed: bool,
) -> Vec<Effect> {
    let half = |remainder| {
        extend(
            Value::MipsDivide {
                left: Box::new(reg(rs, 32)),
                right: Box::new(reg(rt, 32)),
                signed,
                remainder,
            },
            64,
            true,
        )
    };
    vec![
        write(hilo_loc(lo_name), half(false)),
        write(hilo_loc(hi_name), half(true)),
    ]
}

fn cop1_scalar(word: u32) -> Option<Effect> {
    let rs = ((word >> 21) & 31) as u8;
    let rt = ((word >> 16) & 31) as u8;
    let rd = ((word >> 11) & 31) as u8;
    let fd = ((word >> 6) & 31) as u8;
    let function = word & 63;
    match rs {
        0 if word & 0x7ff == 0 => Some(put(rt, extend(read_fpr(rd), 64, true))),
        4 if word & 0x7ff == 0 => Some(write(
            Location::Register {
                slice: fpr_slice(rd),
            },
            reg(rt, 32),
        )),
        0x14 if function == 0x20 && rt == 0 => Some(Effect::R5900Float {
            op: R5900FloatOp::CvtSW,
            destination: fpr_slice(fd),
            sources: vec![read_fpr(rd)],
        }),
        0x10 => {
            if function == 0x06 && rt == 0 {
                return Some(write(
                    Location::Register {
                        slice: fpr_slice(fd),
                    },
                    read_fpr(rd),
                ));
            }
            let (op, destination, sources) = match function {
                0x00 => (
                    R5900FloatOp::Add,
                    fpr_slice(fd),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x01 => (
                    R5900FloatOp::Sub,
                    fpr_slice(fd),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x02 => (
                    R5900FloatOp::Mul,
                    fpr_slice(fd),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x03 => (
                    R5900FloatOp::Div,
                    fpr_slice(fd),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                // On the EE, sqrt.s reads ft (not fs).
                0x04 if rd == 0 => (R5900FloatOp::Sqrt, fpr_slice(fd), vec![read_fpr(rt)]),
                0x05 if rt == 0 => (R5900FloatOp::Abs, fpr_slice(fd), vec![read_fpr(rd)]),
                0x07 if rt == 0 => (R5900FloatOp::Neg, fpr_slice(fd), vec![read_fpr(rd)]),
                0x16 => (
                    R5900FloatOp::Rsqrt,
                    fpr_slice(fd),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x18 if fd == 0 => (
                    R5900FloatOp::AddA,
                    acc_slice(),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x19 if fd == 0 => (
                    R5900FloatOp::SubA,
                    acc_slice(),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x1a if fd == 0 => (
                    R5900FloatOp::MulA,
                    acc_slice(),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x1c => (
                    R5900FloatOp::Madd,
                    fpr_slice(fd),
                    vec![
                        read(Location::Register { slice: acc_slice() }),
                        read_fpr(rd),
                        read_fpr(rt),
                    ],
                ),
                0x1d => (
                    R5900FloatOp::Msub,
                    fpr_slice(fd),
                    vec![
                        read(Location::Register { slice: acc_slice() }),
                        read_fpr(rd),
                        read_fpr(rt),
                    ],
                ),
                0x1e if fd == 0 => (
                    R5900FloatOp::MaddA,
                    acc_slice(),
                    vec![
                        read(Location::Register { slice: acc_slice() }),
                        read_fpr(rd),
                        read_fpr(rt),
                    ],
                ),
                0x1f if fd == 0 => (
                    R5900FloatOp::MsubA,
                    acc_slice(),
                    vec![
                        read(Location::Register { slice: acc_slice() }),
                        read_fpr(rd),
                        read_fpr(rt),
                    ],
                ),
                0x24 if rt == 0 => (R5900FloatOp::TruncWS, fpr_slice(fd), vec![read_fpr(rd)]),
                0x28 => (
                    R5900FloatOp::Max,
                    fpr_slice(fd),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x29 => (
                    R5900FloatOp::Min,
                    fpr_slice(fd),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x30 if fd == 0 => (
                    R5900FloatOp::CmpFalse,
                    fp_cc_slice(),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x32 if fd == 0 => (
                    R5900FloatOp::CmpEq,
                    fp_cc_slice(),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x34 if fd == 0 => (
                    R5900FloatOp::CmpLt,
                    fp_cc_slice(),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                0x36 if fd == 0 => (
                    R5900FloatOp::CmpLe,
                    fp_cc_slice(),
                    vec![read_fpr(rd), read_fpr(rt)],
                ),
                _ => return None,
            };
            Some(Effect::R5900Float {
                op,
                destination,
                sources,
            })
        }
        _ => None,
    }
}

const R5900_SYSCALL_CLOBBERED: &[&str] = &[
    "r5900_r1",
    "r5900_r2",
    "r5900_r3",
    "r5900_r4",
    "r5900_r5",
    "r5900_r6",
    "r5900_r7",
    "r5900_r8",
    "r5900_r9",
    "r5900_r10",
    "r5900_r11",
    "r5900_r12",
    "r5900_r13",
    "r5900_r14",
    "r5900_r15",
    "r5900_r24",
    "r5900_r25",
    "r5900_r26",
    "r5900_r27",
    "r5900_hi",
    "r5900_lo",
    "r5900_hi1",
    "r5900_lo1",
    "r5900_f0",
    "r5900_f1",
    "r5900_f2",
    "r5900_f3",
    "r5900_f4",
    "r5900_f5",
    "r5900_f6",
    "r5900_f7",
    "r5900_f8",
    "r5900_f9",
    "r5900_f10",
    "r5900_f11",
    "r5900_f12",
    "r5900_f13",
    "r5900_f14",
    "r5900_f15",
    "r5900_f16",
    "r5900_f17",
    "r5900_f18",
    "r5900_f19",
];

fn bounded_opaque(
    record: &InstructionRecord,
    reason: String,
    registers: Vec<String>,
    memory: bool,
) -> InstructionIr {
    instruction(
        record,
        LiftStatus::Partial,
        vec![Effect::BoundedOpaque {
            reason,
            registers,
            segment_bases: Vec::new(),
            flags: false,
            direction_flag: false,
            memory,
        }],
    )
}

fn vf_slice(index: u8) -> RegisterSlice {
    RegisterSlice {
        root: format!("r5900_vf{index}").into(),
        low_bit: 0,
        bits: 128,
    }
}

fn vf0_constant() -> Value {
    // VU0 `$vf0` is hardwired to (x=0.0, y=0.0, z=0.0, w=1.0f).
    binary(
        BinaryOp::ShiftLeft,
        extend(constant(0x3f80_0000, 32), 128, false),
        constant(96, 128),
        128,
    )
}

fn read_vf(index: u8) -> Value {
    if index == 0 {
        vf0_constant()
    } else {
        read(Location::Register {
            slice: vf_slice(index),
        })
    }
}

fn read_vf_lane(index: u8, lane: u8) -> Value {
    if index == 0 {
        constant(if lane == 3 { 0x3f80_0000 } else { 0 }, 32)
    } else {
        read(Location::Register {
            slice: RegisterSlice {
                root: format!("r5900_vf{index}").into(),
                low_bit: lane * 32,
                bits: 32,
            },
        })
    }
}

fn vi_slice(index: u8) -> RegisterSlice {
    RegisterSlice {
        root: format!("r5900_vi{index}").into(),
        low_bit: 0,
        bits: 16,
    }
}

fn vu_scalar_slice(root: &'static str) -> RegisterSlice {
    RegisterSlice {
        root: root.into(),
        low_bit: 0,
        bits: 32,
    }
}

fn vu0_all_registers() -> Vec<String> {
    let mut regs = Vec::with_capacity(50);
    for index in 1..32_u8 {
        regs.push(format!("r5900_vf{index}"));
    }
    for index in 1..16_u8 {
        regs.push(format!("r5900_vi{index}"));
    }
    regs.extend([
        "r5900_vu_acc".to_owned(),
        "r5900_vu_q".to_owned(),
        "r5900_vu_r".to_owned(),
        "r5900_vu_i".to_owned(),
    ]);
    regs
}

fn gprs_from_mask(mask: u32) -> Vec<String> {
    let mut regs = Vec::new();
    for index in 1..32_u8 {
        if mask & (1 << index) != 0 {
            regs.push(format!("r5900_r{index}"));
        }
    }
    regs
}

fn vu0_q_float_op(word: u32) -> Option<Effect> {
    if word & 63 < 0x3c {
        return None;
    }
    let subopcode = word & 0x7ff;
    let fs = ((word >> 11) & 31) as u8;
    let ft = ((word >> 16) & 31) as u8;
    let mask = ((word >> 21) & 15) as u8;
    let fs_lane = mask & 3;
    let ft_lane = (mask >> 2) & 3;
    let (op, sources) = match subopcode {
        0x3bc => (
            R5900FloatOp::Div,
            vec![read_vf_lane(fs, fs_lane), read_vf_lane(ft, ft_lane)],
        ),
        0x3bd if fs == 0 => (R5900FloatOp::Sqrt, vec![read_vf_lane(ft, ft_lane)]),
        0x3be => (
            R5900FloatOp::Rsqrt,
            vec![read_vf_lane(fs, fs_lane), read_vf_lane(ft, ft_lane)],
        ),
        _ => return None,
    };
    Some(Effect::R5900Float {
        op,
        destination: vu_scalar_slice("r5900_vu_q"),
        sources,
    })
}

fn vu0_written_registers_and_memory(word: u32) -> (Vec<String>, bool) {
    let function = word & 63;
    let subopcode = word & 0x7ff;
    let fs = ((word >> 11) & 31) as u8;
    let ft = ((word >> 16) & 31) as u8;
    let fd = ((word >> 6) & 31) as u8;
    if (0x30..=0x39).contains(&function) {
        return match function {
            0x30 | 0x31 | 0x34 | 0x35 if fd != 0 => (vec![format!("r5900_vi{fd}")], false),
            0x32 if ft != 0 => (vec![format!("r5900_vi{ft}")], false),
            0x38 | 0x39 => (vu0_all_registers(), true),
            _ => (Vec::new(), false),
        };
    }
    if function < 0x3c {
        let regs = if fd != 0 {
            vec![format!("r5900_vf{fd}")]
        } else {
            Vec::new()
        };
        return (regs, false);
    }
    match subopcode {
        0x03c..=0x03f
        | 0x07c..=0x07f
        | 0x0bc..=0x0bf
        | 0x0fc..=0x0ff
        | 0x1bc..=0x1bf
        | 0x1fc
        | 0x1fe
        | 0x23c..=0x23f
        | 0x27c..=0x27f
        | 0x2bc..=0x2be
        | 0x2fc..=0x2fe => (vec!["r5900_vu_acc".to_owned()], false),
        0x3bc..=0x3be => (vec!["r5900_vu_q".to_owned()], false),
        0x43e | 0x43f => (vec!["r5900_vu_r".to_owned()], false),
        0x43c => {
            let mut regs = vec!["r5900_vu_r".to_owned()];
            if ft != 0 {
                regs.push(format!("r5900_vf{ft}"));
            }
            (regs, false)
        }
        0x37c | 0x37e => {
            let mut regs = Vec::new();
            if ft != 0 {
                regs.push(format!("r5900_vf{ft}"));
            }
            if fs != 0 {
                regs.push(format!("r5900_vi{fs}"));
            }
            (regs, false)
        }
        0x37d | 0x37f => {
            let regs = if ft != 0 {
                vec![format!("r5900_vi{ft}")]
            } else {
                Vec::new()
            };
            (regs, true)
        }
        0x3ff => (Vec::new(), true),
        0x3fc | 0x3fe => {
            let regs = if ft != 0 {
                vec![format!("r5900_vi{ft}")]
            } else {
                Vec::new()
            };
            (regs, false)
        }
        0x13c..=0x13f | 0x17c..=0x17f | 0x1fd | 0x33c | 0x33d | 0x3fd | 0x43d => {
            let regs = if ft != 0 {
                vec![format!("r5900_vf{ft}")]
            } else {
                Vec::new()
            };
            (regs, false)
        }
        _ => (Vec::new(), false),
    }
}

fn scalar(record: &InstructionRecord, schema_version: u32) -> InstructionIr {
    let extended_ee = schema_version >= R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION;
    if record.flow == "r5900_syscall_resume" {
        if extended_ee {
            return bounded_opaque(
                record,
                "R5900 kernel syscall effects and return are unverified".to_owned(),
                R5900_SYSCALL_CLOBBERED
                    .iter()
                    .map(|&name| name.to_owned())
                    .collect(),
                true,
            );
        }
        return opaque(
            record,
            "R5900 kernel syscall effects and return are unverified",
        );
    }
    let Some((word, decoded)) = decode(record) else {
        return opaque(record, "unrecognized R5900 instruction");
    };
    let op = word >> 26;
    if extended_ee && op == 0 && (word & 63) == 0x0d {
        return instruction(
            record,
            LiftStatus::Exact,
            vec![Effect::Aarch64Trap {
                trap: Aarch64TrapKind::Breakpoint,
                immediate: ((word >> 16) & 0x3ff) as u16,
            }],
        );
    }
    if decoded.control.is_some() || decoded.flow != FlowControl::Next {
        return opaque(record, "R5900 control effect or exception is unresolved");
    }
    let rs = ((word >> 21) & 31) as u8;
    let rt = ((word >> 16) & 31) as u8;
    let rd = ((word >> 11) & 31) as u8;
    let sa = ((word >> 6) & 31) as u64;
    let imm = word as u16;
    let signed = i64::from(imm as i16) as u64;
    let conditional_moves = schema_version >= R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION;
    if extended_ee {
        match op {
            0 => match word & 63 {
                0x0f if rs == 0 && rt == 0 && rd == 0 => {
                    return instruction(record, LiftStatus::Exact, vec![Effect::Nop]);
                }
                0x28 if rs == 0 && rt == 0 && sa == 0 => {
                    return bounded_opaque(
                        record,
                        format!("R5900 {}", decoded.text),
                        gprs_from_mask(decoded.writes),
                        false,
                    );
                }
                0x29 if rt == 0 && rd == 0 && sa == 0 => {
                    return bounded_opaque(
                        record,
                        format!("R5900 {}", decoded.text),
                        Vec::new(),
                        false,
                    );
                }
                0x10 if rs == 0 && rt == 0 && sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        vec![put(rd, read(hilo_loc("r5900_hi")))],
                    );
                }
                0x11 if rt == 0 && rd == 0 && sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        vec![write(hilo_loc("r5900_hi"), reg(rs, 64))],
                    );
                }
                0x12 if rs == 0 && rt == 0 && sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        vec![put(rd, read(hilo_loc("r5900_lo")))],
                    );
                }
                0x13 if rt == 0 && rd == 0 && sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        vec![write(hilo_loc("r5900_lo"), reg(rs, 64))],
                    );
                }
                0x18 | 0x19 if sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        multiply_effects(
                            "r5900_lo",
                            "r5900_hi",
                            rs,
                            rt,
                            rd,
                            word & 63 == 0x18,
                            false,
                        ),
                    );
                }
                0x1a | 0x1b if rd == 0 && sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Partial,
                        divide_effects("r5900_lo", "r5900_hi", rs, rt, word & 63 == 0x1a),
                    );
                }
                _ => {}
            },
            0x01 if matches!(rt, 24 | 25) => {
                // mtsab / mtsah: updates only the EE shift-amount register SA.
                return bounded_opaque(
                    record,
                    format!("R5900 {}", decoded.text),
                    Vec::new(),
                    false,
                );
            }
            0x10 => {
                // COP0 instructions (ei, di, mfc0, mtc0, tlb*).
                return bounded_opaque(
                    record,
                    format!("R5900 COP0: {}", decoded.text),
                    gprs_from_mask(decoded.writes),
                    false,
                );
            }
            0x11 => {
                if let Some(effect) = cop1_scalar(word) {
                    return instruction(record, LiftStatus::Exact, vec![effect]);
                }
                if matches!(rs, 2 | 6) && word & 0x7ff == 0 {
                    // cfc1 / ctc1: `ctc1 rt, $31` (FCR31) updates the FP condition bit.
                    let mut regs = gprs_from_mask(decoded.writes);
                    if rs == 6 && rd == 31 {
                        regs.push("r5900_fp_cc".to_owned());
                    }
                    return bounded_opaque(
                        record,
                        format!("R5900 COP1 control: {}", decoded.text),
                        regs,
                        false,
                    );
                }
            }
            0x12 => {
                // COP2 / VU0 macro mode.
                if matches!(word, 0x4a00_02ff | 0x4a00_03bf) {
                    // vnop / vwaitq
                    return instruction(record, LiftStatus::Exact, vec![Effect::Nop]);
                }
                if rs < 16 && matches!(word & 0x7ff, 0 | 1) {
                    match rs {
                        // qmfc2 rt, $vf{rd}
                        1 => {
                            return instruction(
                                record,
                                LiftStatus::Exact,
                                vec![put128(rt, read_vf(rd))],
                            );
                        }
                        // cfc2 rt, $vi{rd}
                        2 => {
                            let value = match rd {
                                0 => constant(0, 64),
                                1..=15 => extend(
                                    read(Location::Register {
                                        slice: vi_slice(rd),
                                    }),
                                    64,
                                    false,
                                ),
                                20 => extend(
                                    read(Location::Register {
                                        slice: vu_scalar_slice("r5900_vu_r"),
                                    }),
                                    64,
                                    true,
                                ),
                                21 => extend(
                                    read(Location::Register {
                                        slice: vu_scalar_slice("r5900_vu_i"),
                                    }),
                                    64,
                                    true,
                                ),
                                22 => extend(
                                    read(Location::Register {
                                        slice: vu_scalar_slice("r5900_vu_q"),
                                    }),
                                    64,
                                    true,
                                ),
                                _ => {
                                    // Status/MAC/clip flags and VPU hardware control registers
                                    // (e.g. VPU-STAT $vi29) are volatile/side-effecting reads.
                                    let regs = if rt != 0 {
                                        vec![format!("r5900_r{rt}")]
                                    } else {
                                        Vec::new()
                                    };
                                    return bounded_opaque(
                                        record,
                                        format!("R5900 VU0 control read: {}", decoded.text),
                                        regs,
                                        false,
                                    );
                                }
                            };
                            return instruction(record, LiftStatus::Exact, vec![put(rt, value)]);
                        }
                        // qmtc2 rt, $vf{rd}
                        5 => {
                            let eff = if rd == 0 {
                                Effect::Nop
                            } else {
                                write(
                                    Location::Register {
                                        slice: vf_slice(rd),
                                    },
                                    reg(rt, 128),
                                )
                            };
                            return instruction(record, LiftStatus::Exact, vec![eff]);
                        }
                        // ctc2 rt, $vi{rd}
                        6 => {
                            let eff = match rd {
                                0 => Effect::Nop,
                                1..=15 => write(
                                    Location::Register {
                                        slice: vi_slice(rd),
                                    },
                                    reg(rt, 16),
                                ),
                                20 => write(
                                    Location::Register {
                                        slice: vu_scalar_slice("r5900_vu_r"),
                                    },
                                    reg(rt, 32),
                                ),
                                21 => write(
                                    Location::Register {
                                        slice: vu_scalar_slice("r5900_vu_i"),
                                    },
                                    reg(rt, 32),
                                ),
                                22 => write(
                                    Location::Register {
                                        slice: vu_scalar_slice("r5900_vu_q"),
                                    },
                                    reg(rt, 32),
                                ),
                                _ => {
                                    // Hardware control writes (e.g. FBRST $vi28, CMSAR0/1) have
                                    // external side effects and must not be dead-code eliminated.
                                    let regs = if rd == 28 {
                                        vu0_all_registers()
                                    } else {
                                        Vec::new()
                                    };
                                    return bounded_opaque(
                                        record,
                                        format!("R5900 VU0 control write: {}", decoded.text),
                                        regs,
                                        true,
                                    );
                                }
                            };
                            return instruction(record, LiftStatus::Exact, vec![eff]);
                        }
                        _ => {}
                    }
                }
                if rs >= 16 {
                    if let Some(effect) = vu0_q_float_op(word) {
                        return instruction(record, LiftStatus::Exact, vec![effect]);
                    }
                    let (regs, memory) = vu0_written_registers_and_memory(word);
                    return bounded_opaque(
                        record,
                        format!("R5900 VU0: {}", decoded.text),
                        regs,
                        memory,
                    );
                }
            }
            0x2f => {
                // cache: cache maintenance op (hit-invalidate can alter visible memory).
                return bounded_opaque(record, format!("R5900 {}", decoded.text), Vec::new(), true);
            }
            0x33 => {
                // pref: memory prefetch hint, architectural no-op.
                return instruction(record, LiftStatus::Exact, vec![Effect::Nop]);
            }
            0x36 | 0x3e => {
                // lqc2 / sqc2: 128-bit VU0 vector load/store.
                let offset = imm as i16;
                let memory = Location::Memory {
                    address: address(rs, offset),
                    bits: 128,
                };
                let eff = if op == 0x36 {
                    if rt == 0 {
                        Effect::DiscardLoad {
                            address: address(rs, offset),
                            bits: 128,
                        }
                    } else {
                        write(
                            Location::Register {
                                slice: vf_slice(rt),
                            },
                            read(memory),
                        )
                    }
                } else {
                    write(memory, read_vf(rt))
                };
                return instruction(record, LiftStatus::Partial, vec![eff]);
            }
            0x1c => match word & 63 {
                0x00 | 0x01 if sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        multiply_effects(
                            "r5900_lo",
                            "r5900_hi",
                            rs,
                            rt,
                            rd,
                            word & 63 == 0x00,
                            true,
                        ),
                    );
                }
                0x10 if rs == 0 && rt == 0 && sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        vec![put(rd, read(hilo_loc("r5900_hi1")))],
                    );
                }
                0x11 if rt == 0 && rd == 0 && sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        vec![write(hilo_loc("r5900_hi1"), reg(rs, 64))],
                    );
                }
                0x12 if rs == 0 && rt == 0 && sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        vec![put(rd, read(hilo_loc("r5900_lo1")))],
                    );
                }
                0x13 if rt == 0 && rd == 0 && sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        vec![write(hilo_loc("r5900_lo1"), reg(rs, 64))],
                    );
                }
                0x18 | 0x19 if sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        multiply_effects(
                            "r5900_lo1",
                            "r5900_hi1",
                            rs,
                            rt,
                            rd,
                            word & 63 == 0x18,
                            false,
                        ),
                    );
                }
                0x1a | 0x1b if rd == 0 && sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Partial,
                        divide_effects("r5900_lo1", "r5900_hi1", rs, rt, word & 63 == 0x1a),
                    );
                }
                0x20 | 0x21 if sa == 0 => {
                    return instruction(
                        record,
                        LiftStatus::Exact,
                        multiply_effects(
                            "r5900_lo1",
                            "r5900_hi1",
                            rs,
                            rt,
                            rd,
                            word & 63 == 0x20,
                            true,
                        ),
                    );
                }
                _ => {}
            },
            _ => {}
        }
    }
    let register_binary = |operator, bits: u8| {
        let value = binary(operator, reg(rs, bits), reg(rt, bits), u16::from(bits));
        put(
            rd,
            if bits == 32 {
                extend(value, 64, true)
            } else {
                value
            },
        )
    };
    let immediate = |operator, bits: u8, value| {
        let value = binary(
            operator,
            reg(rs, bits),
            constant(value, u16::from(bits)),
            u16::from(bits),
        );
        put(
            rt,
            if bits == 32 {
                extend(value, 64, true)
            } else {
                value
            },
        )
    };
    let mut status = LiftStatus::Exact;
    let effect = match op {
        0 => match word & 63 {
            function @ (0x0a | 0x0b) if conditional_moves && sa == 0 => put(
                rd,
                Value::Select {
                    condition: SelectCondition::R5900 {
                        register: rt,
                        nonzero: function == 0x0b,
                    },
                    when_true: Box::new(reg(rs, 64)),
                    when_false: Box::new(reg(rd, 64)),
                    bits: 64,
                },
            ),
            0x20 if extended_ee => {
                status = LiftStatus::Partial;
                register_binary(BinaryOp::Add, 32)
            }
            0x21 => register_binary(BinaryOp::Add, 32),
            0x22 if extended_ee => {
                status = LiftStatus::Partial;
                register_binary(BinaryOp::Subtract, 32)
            }
            0x23 => register_binary(BinaryOp::Subtract, 32),
            0x2c if extended_ee => {
                status = LiftStatus::Partial;
                register_binary(BinaryOp::Add, 64)
            }
            0x2d => register_binary(BinaryOp::Add, 64),
            0x2e if extended_ee => {
                status = LiftStatus::Partial;
                register_binary(BinaryOp::Subtract, 64)
            }
            0x2f => register_binary(BinaryOp::Subtract, 64),
            0x24 => register_binary(BinaryOp::And, 64),
            0x25 => register_binary(BinaryOp::Or, 64),
            0x26 => register_binary(BinaryOp::Xor, 64),
            0x27 => put(
                rd,
                binary(
                    BinaryOp::Xor,
                    binary(BinaryOp::Or, reg(rs, 64), reg(rt, 64), 64),
                    constant(u64::MAX, 64),
                    64,
                ),
            ),
            0x2a | 0x2b => put(rd, less_than(reg(rs, 64), reg(rt, 64), word & 63 == 0x2a)),
            shift @ (0 | 2 | 3 | 4 | 6 | 7 | 0x14 | 0x16 | 0x17 | 0x38 | 0x3a | 0x3b | 0x3c
            | 0x3e | 0x3f) => {
                let bits = if shift < 8 { 32 } else { 64 };
                let operator = match shift & 3 {
                    0 => BinaryOp::ShiftLeft,
                    2 => BinaryOp::ShiftRight,
                    _ => BinaryOp::ShiftArithmeticRight,
                };
                let count = if matches!(shift, 4 | 6 | 7 | 0x14 | 0x16 | 0x17) {
                    binary(
                        BinaryOp::And,
                        reg(rs, bits),
                        constant(u64::from(bits - 1), u16::from(bits)),
                        u16::from(bits),
                    )
                } else {
                    constant(sa + if shift >= 0x3c { 32 } else { 0 }, u16::from(bits))
                };
                let value = binary(operator, reg(rt, bits), count, u16::from(bits));
                put(
                    rd,
                    if bits == 32 {
                        extend(value, 64, true)
                    } else {
                        value
                    },
                )
            }
            _ => return opaque(record, "R5900 instruction effects are unmodeled"),
        },
        0x08 if extended_ee => {
            status = LiftStatus::Partial;
            immediate(BinaryOp::Add, 32, signed & u64::from(u32::MAX))
        }
        0x09 => immediate(BinaryOp::Add, 32, signed & u64::from(u32::MAX)),
        0x0a | 0x0b => put(rt, less_than(reg(rs, 64), constant(signed, 64), op == 0x0a)),
        0x18 if extended_ee => {
            status = LiftStatus::Partial;
            immediate(BinaryOp::Add, 64, signed)
        }
        0x19 => immediate(BinaryOp::Add, 64, signed),
        0x0c => immediate(BinaryOp::And, 64, u64::from(imm)),
        0x0d => immediate(BinaryOp::Or, 64, u64::from(imm)),
        0x0e => immediate(BinaryOp::Xor, 64, u64::from(imm)),
        0x0f => put(
            rt,
            constant(((u32::from(imm) << 16) as i32 as i64) as u64, 64),
        ),
        0x1c if schema_version >= R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION => {
            if let Some(effect) = mmi_vector_op(word) {
                effect
            } else {
                let mut regs = gprs_from_mask(decoded.writes);
                let sub = word & 0x7ff;
                if matches!(
                    sub,
                    0x009
                        | 0x029
                        | 0x031
                        | 0x109
                        | 0x229
                        | 0x269
                        | 0x309
                        | 0x329
                        | 0x349
                        | 0x369
                        | 0x409
                        | 0x449
                        | 0x509
                        | 0x549
                        | 0x709
                        | 0x749
                ) {
                    regs.extend([
                        "r5900_lo".to_owned(),
                        "r5900_hi".to_owned(),
                        "r5900_lo1".to_owned(),
                        "r5900_hi1".to_owned(),
                    ]);
                }
                return bounded_opaque(record, format!("R5900 MMI: {}", decoded.text), regs, false);
            }
        }
        0x1a | 0x1b | 0x22 | 0x26 | 0x2a | 0x2c | 0x2d | 0x2e
            if schema_version >= R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION =>
        {
            let unaligned = match op {
                0x22 => R5900UnalignedOp::Lwl,
                0x26 => R5900UnalignedOp::Lwr,
                0x2a => R5900UnalignedOp::Swl,
                0x2e => R5900UnalignedOp::Swr,
                0x1a => R5900UnalignedOp::Ldl,
                0x1b => R5900UnalignedOp::Ldr,
                0x2c => R5900UnalignedOp::Sdl,
                _ => R5900UnalignedOp::Sdr,
            };
            Effect::R5900Unaligned {
                op: unaligned,
                address: address(rs, imm as i16),
                register: rt,
            }
        }
        0x1e | 0x1f if schema_version >= R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION => {
            // The EE masks the low four bits after forming the address.
            // This effect describes the successful memory access.
            let effective = Value::Address {
                address: address(rs, imm as i16),
                bits: 32,
            };
            Effect::R5900Quadword {
                address: Box::new(binary(
                    BinaryOp::And,
                    effective,
                    constant(0xffff_fff0, 32),
                    32,
                )),
                register: rt,
                store: op == 0x1f,
            }
        }
        0x31 | 0x39 if schema_version >= R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION => {
            let offset = imm as i16;
            if rs == 0 && offset % 4 != 0 {
                return opaque(record, "R5900 COP1 memory address is statically misaligned");
            }
            // Describe the nonfaulting transfer while leaving COP1
            // availability and the exceptional memory path unresolved.
            status = LiftStatus::Partial;
            let memory = Location::Memory {
                address: address(rs, offset),
                bits: 32,
            };
            let register = Location::Register {
                slice: RegisterSlice {
                    root: format!("r5900_f{rt}").into(),
                    low_bit: 0,
                    bits: 32,
                },
            };
            if op == 0x31 {
                write(register, read(memory))
            } else {
                write(memory, read(register))
            }
        }
        0x20 | 0x21 | 0x23 | 0x24 | 0x25 | 0x27 | 0x28 | 0x29 | 0x2b | 0x37 | 0x3f => {
            let bits = match op {
                0x20 | 0x24 | 0x28 => 8,
                0x21 | 0x25 | 0x29 => 16,
                0x23 | 0x27 | 0x2b => 32,
                _ => 64,
            };
            let offset = imm as i16;
            // Ordinary memory effects describe the nonfaulting continuation.
            if bits > 8 && (rs != 0 || i32::from(offset) % i32::from(bits / 8) != 0) {
                status = LiftStatus::Partial;
            }
            let address = address(rs, offset);
            let memory = Location::Memory {
                address: address.clone(),
                bits,
            };
            if matches!(op, 0x28 | 0x29 | 0x2b | 0x3f) {
                write(memory, reg(rt, bits as u8))
            } else if rt == 0 {
                Effect::DiscardLoad { address, bits }
            } else {
                let value = read(memory);
                put(
                    rt,
                    if bits == 64 {
                        value
                    } else {
                        extend(value, 64, op <= 0x23)
                    },
                )
            }
        }
        _ => return opaque(record, "R5900 instruction effects are unmodeled"),
    };
    instruction(record, status, vec![effect])
}

fn comparison(condition: BranchCondition) -> (MipsPredicate, u8, u8) {
    match condition {
        BranchCondition::Equal(a, b) => (MipsPredicate::Eq, a, b),
        BranchCondition::NotEqual(a, b) => (MipsPredicate::Ne, a, b),
        BranchCondition::LessThanZero(a) => (MipsPredicate::Lt, a, 0),
        BranchCondition::GreaterEqualZero(a) => (MipsPredicate::Ge, a, 0),
        BranchCondition::LessEqualZero(a) => (MipsPredicate::Le, a, 0),
        BranchCondition::GreaterThanZero(a) => (MipsPredicate::Gt, a, 0),
    }
}

fn scratch(root: &str, bits: u8) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: root.into(),
            low_bit: 0,
            bits,
        },
    }
}

fn jump(address: u64) -> Effect {
    Effect::Branch {
        target: ControlTarget::Direct { address },
        condition: None,
    }
}

fn pair(
    record: &InstructionRecord,
    slot: &InstructionRecord,
    schema_version: u32,
) -> [InstructionIr; 2] {
    let mut after = scalar(slot, schema_version);
    let unknown = || {
        [
            opaque(
                record,
                "R5900 delay-slot control or conditional link is unmodeled",
            ),
            scalar(slot, schema_version),
        ]
    };
    let (Some((word, decoded)), Some((_, slot_decoded))) = (decode(record), decode(slot)) else {
        return unknown();
    };
    if slot_decoded.control.is_some() || slot_decoded.flow != FlowControl::Next {
        return unknown();
    }
    let eabi64_calls = schema_version >= R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION;
    let mut before = Vec::new();
    let (commit, link) = match decoded.control {
        Some(Control::Direct { link }) => {
            let Some(address) = decoded.target else {
                return unknown();
            };
            (
                if link.is_some() {
                    Effect::Call {
                        target: ControlTarget::Direct { address },
                    }
                } else {
                    jump(address)
                },
                link,
            )
        }
        Some(Control::Indirect { register, link }) => {
            let location = scratch("r5900_latched_target", 32);
            before.push(write(location.clone(), reg(register, 32)));
            let value = read(location);
            let target = ControlTarget::Indirect {
                value: value.clone(),
            };
            (
                match decoded.flow {
                    FlowControl::Return => Effect::MipsReturn { target: value },
                    FlowControl::IndirectCall => Effect::Call { target },
                    _ => Effect::Branch {
                        target,
                        condition: None,
                    },
                },
                link,
            )
        }
        Some(Control::Conditional {
            condition,
            link: None,
        }) => {
            let Some(target) = decoded.target else {
                return unknown();
            };
            let (predicate, lhs, rhs) = comparison(condition);
            let left = scratch("r5900_latched_left", 64);
            let right = scratch("r5900_latched_right", 64);
            before.push(write(left.clone(), reg(lhs, 64)));
            before.push(write(right.clone(), reg(rhs, 64)));
            (
                Effect::MipsBranch {
                    target,
                    predicate,
                    left: read(left),
                    right: Box::new(read(right)),
                },
                None,
            )
        }
        Some(Control::Coprocessor { likely: false })
            if schema_version >= R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION
                && (word >> 26) == 0x11
                && ((word >> 21) & 31) == 8
                && matches!((word >> 16) & 31, 0 | 1) =>
        {
            let Some(target) = decoded.target else {
                return unknown();
            };
            let latched = scratch("r5900_latched_fp_cc", 1);
            before.push(write(
                latched.clone(),
                read(Location::Register {
                    slice: fp_cc_slice(),
                }),
            ));
            let predicate = if ((word >> 16) & 31) == 0 {
                MipsPredicate::Eq
            } else {
                MipsPredicate::Ne
            };
            (
                Effect::MipsBranch {
                    target,
                    predicate,
                    left: extend(read(latched), 64, false),
                    right: Box::new(constant(0, 64)),
                },
                None,
            )
        }
        _ => return unknown(),
    };
    if let Some(link) = link {
        let return_pc = (record.address as u32).wrapping_add(8);
        if return_pc > i32::MAX as u32 {
            return unknown();
        }
        // Under PS2 EABI64, emit the delay slot's effects on `record` and
        // place `Effect::AbiCall` alone on `slot` (matching `mips64_ir`),
        // provided the delay slot does not touch `$ra`.
        if eabi64_calls
            && link == 31
            && (slot_decoded.reads | slot_decoded.writes) & (1 << 31) == 0
            && let Effect::Call { target } = commit
        {
            let slot_status = after.status;
            let mut slot_effects = before;
            if slot_status == LiftStatus::Opaque {
                slot_effects.retain(|effect| !matches!(effect, Effect::Nop));
            }
            slot_effects.extend(after.effects);
            return [
                instruction(record, slot_status, slot_effects),
                instruction(
                    slot,
                    LiftStatus::Partial,
                    vec![Effect::AbiCall {
                        target,
                        convention: CallConvention::R5900Eabi64,
                        link_address: Some(u64::from(return_pc)),
                        go_evidence: None,
                    }],
                ),
            ];
        }
        before.push(put(link, constant(u64::from(return_pc), 64)));
        after.status = LiftStatus::Partial;
    }
    after.effects.insert(
        0,
        Effect::MipsDelaySlot {
            transfer_address: record.address,
        },
    );
    after.effects.push(commit);
    [instruction(record, LiftStatus::Exact, before), after]
}

/// A partial R5900 instruction whose effects describe its success path
/// exactly, so it does not make the function's IR coverage partial:
///
/// - the PS2 EABI64 call slot (`Effect::AbiCall` alone);
/// - divisions, whose results are exact on the defined domain (no zero
///   divisor);
/// - scalar, COP1 and `lqc2`/`sqc2` memory accesses, exact on their
///   non-faulting (aligned, mapped) path;
/// - trapping `add`/`addi`/`sub`/`dadd`/`daddi`/`dsub`, exact on their
///   non-overflowing path.
///
/// `BoundedOpaque` (VU0 macro arithmetic, COP0, MMI fallback, syscalls,
/// VU control registers) and every other partial lift still leave the
/// coverage partial.
pub(crate) fn r5900_defined_domain_partial(instruction: &InstructionIr) -> bool {
    instruction.status == LiftStatus::Partial
        && (matches!(
            instruction.effects.as_slice(),
            [Effect::AbiCall {
                convention: CallConvention::R5900Eabi64,
                ..
            }]
        ) || crate::ir::mips_divide_partial(instruction)
            || crate::ir::r5900_float_memory_partial(instruction)
            || crate::ir::r5900_scalar_memory_partial(instruction))
}

/// Memory an instruction word may touch, relative to its base register,
/// for the unaligned-pair merge below.
#[derive(Clone, Copy)]
enum WordMemory {
    /// No memory access (register-only, or `pref`).
    None,
    /// A load or store through GPR `base`, covering bytes
    /// `base + start .. base + end` when the range is known.
    Access {
        base: u8,
        range: Option<(i64, i64)>,
        store: bool,
    },
    /// Anything an unaligned pair must never move across.
    Barrier,
}

fn word_memory(word: u32) -> WordMemory {
    let op = word >> 26;
    let base = ((word >> 21) & 31) as u8;
    let offset = i64::from(word as i16);
    let span = |size: i64| Some((offset, offset + size));
    // `lwl`/`ldl` touch the bytes from the aligned unit's start up to the
    // address; `lwr`/`ldr` from the address up to the unit's end.
    let left = |width: i64| Some((offset - (width - 1), offset + 1));
    let right = |width: i64| Some((offset, offset + width));
    let (range, store) = match op {
        0x20 | 0x24 => (span(1), false),
        0x21 | 0x25 => (span(2), false),
        0x23 | 0x27 | 0x31 => (span(4), false),
        0x37 => (span(8), false),
        0x36 => (span(16), false),
        0x22 => (left(4), false),
        0x26 => (right(4), false),
        0x1a => (left(8), false),
        0x1b => (right(8), false),
        // `lq`/`sq` clear the low four address bits.
        0x1e => (None, false),
        0x28 => (span(1), true),
        0x29 => (span(2), true),
        0x2b | 0x39 => (span(4), true),
        0x3f => (span(8), true),
        0x3e => (span(16), true),
        0x2a => (left(4), true),
        0x2e => (right(4), true),
        0x2c => (left(8), true),
        0x2d => (right(8), true),
        0x1f => (None, true),
        0x33 => return WordMemory::None,
        // `cache`, COP0 and COP2 (VU0 may load or store, and VU state is
        // shared), traps, `syscall`, `break` and `sync`.
        0x2f | 0x10 | 0x12 => return WordMemory::Barrier,
        0x01 if matches!((word >> 16) & 31, 0x08..=0x0f) => return WordMemory::Barrier,
        0x00 if matches!(word & 63, 0x0c | 0x0d | 0x0f | 0x30..=0x36) => {
            return WordMemory::Barrier;
        }
        _ => return WordMemory::None,
    };
    WordMemory::Access { base, range, store }
}

/// One unaligned half of a pair, as lifted on its own.
#[derive(Clone)]
struct UnalignedHalf {
    op: R5900UnalignedOp,
    address: EffectiveAddress,
    register: u8,
    base: u8,
    offset: i64,
}

fn unaligned_half(record: &InstructionRecord, lifted: &InstructionIr) -> Option<UnalignedHalf> {
    let [
        Effect::R5900Unaligned {
            op,
            address,
            register,
        },
    ] = lifted.effects.as_slice()
    else {
        return None;
    };
    let (word, decoded) = decode(record)?;
    // The record's own word must be this transfer (a call record also
    // carries its delay slot's effects).
    let expected = match op {
        R5900UnalignedOp::Lwl => 0x22,
        R5900UnalignedOp::Lwr => 0x26,
        R5900UnalignedOp::Swl => 0x2a,
        R5900UnalignedOp::Swr => 0x2e,
        R5900UnalignedOp::Ldl => 0x1a,
        R5900UnalignedOp::Ldr => 0x1b,
        R5900UnalignedOp::Sdl => 0x2c,
        R5900UnalignedOp::Sdr => 0x2d,
    };
    if lifted.status != LiftStatus::Exact
        || word >> 26 != expected
        || ((word >> 16) & 31) as u8 != *register
        || decoded.control.is_some()
        || decoded.flow != FlowControl::Next
    {
        return None;
    }
    Some(UnalignedHalf {
        op: *op,
        address: address.clone(),
        register: *register,
        base: ((word >> 21) & 31) as u8,
        offset: i64::from(word as i16),
    })
}

/// The ordinary access that a left/right pair performs together, or
/// `None` when the two halves do not cover exactly one unit.
fn merged_unaligned(first: &UnalignedHalf, second: &UnalignedHalf) -> Option<(Effect, i64)> {
    let (left, right) = if first.op.is_left() {
        (first, second)
    } else {
        (second, first)
    };
    let width: i64 = if first.op.is_64() { 8 } else { 4 };
    if !left.op.is_left()
        || right.op.is_left()
        || left.op.is_64() != right.op.is_64()
        || left.op.is_store() != right.op.is_store()
        || left.register != right.register
        || left.base != right.base
        || left.offset != right.offset + (width - 1)
    {
        return None;
    }
    let register = right.register;
    let bits = (width * 8) as u16;
    let address = right.address.clone();
    let effect = if right.op.is_store() {
        write(
            Location::Memory { address, bits },
            reg(register, bits as u8),
        )
    } else {
        // A load must not overwrite its own base between the halves, and a
        // load into `$zero` has no value to show.
        if register == 0 || register == right.base {
            return None;
        }
        let value = read(Location::Memory { address, bits });
        put(
            register,
            if width == 8 {
                value
            } else {
                extend(value, 64, true)
            },
        )
    };
    Some((effect, right.offset))
}

/// Instructions an unaligned pair may look past for its other half.
const UNALIGNED_PAIR_WINDOW: usize = 16;

/// Merge little-endian `lwl`+`lwr`, `ldl`+`ldr`, `swl`+`swr` and
/// `sdl`+`sdr` pairs on one base register and register, at `off + w - 1`
/// and `off` (either order), into one ordinary 32-bit (sign-extended) or
/// 64-bit load or store of the unit at `off`.
///
/// The merged access is placed on the later half and the earlier half
/// becomes a no-op. That moves the earlier half's effect down to the later
/// one, so each instruction in between must commute with it: no control
/// flow or barrier, no write of the register or the base, no read of a
/// load's register (it would see a partial value), and no memory access
/// that may overlap the unit unless both are loads.
fn merge_unaligned_pairs(block: &Block, lifted: &mut [InstructionIr]) {
    if block.instructions.len() != lifted.len() {
        return;
    }
    let halves: Vec<Option<UnalignedHalf>> = block
        .instructions
        .iter()
        .zip(lifted.iter())
        .map(|(record, lifted)| unaligned_half(record, lifted))
        .collect();
    // Per index: a merged unit's range (relative to its base) or a removed
    // half, which later checks must see instead of the original word.
    let mut merged_range: Vec<Option<(u8, i64, i64, bool)>> = vec![None; lifted.len()];
    let mut removed = vec![false; lifted.len()];
    for first in 0..lifted.len() {
        let Some(head) = halves[first].as_ref() else {
            continue;
        };
        if removed[first] || merged_range[first].is_some() {
            continue;
        }
        let width: i64 = if head.op.is_64() { 8 } else { 4 };
        let store = head.op.is_store();
        let guarded =
            crate::mips::register_mask(head.register) | crate::mips::register_mask(head.base);
        let last = (first + 1 + UNALIGNED_PAIR_WINDOW).min(lifted.len());
        for second in first + 1..last {
            if let Some(tail) = halves[second].as_ref()
                && !removed[second]
                && merged_range[second].is_none()
                && let Some((effect, offset)) = merged_unaligned(head, tail)
            {
                lifted[second].effects = vec![effect];
                lifted[second].status = LiftStatus::Exact;
                lifted[first].effects = vec![Effect::Nop];
                lifted[first].status = LiftStatus::Exact;
                merged_range[second] = Some((head.base, offset, offset + width, store));
                removed[first] = true;
                break;
            }
            // `second` lies between the halves: it must commute with `head`.
            if removed[second] {
                continue;
            }
            let Some((word, decoded)) = decode(&block.instructions[second]) else {
                break;
            };
            if decoded.control.is_some()
                || decoded.flow != FlowControl::Next
                || decoded.writes & guarded != 0
                || (!store && decoded.reads & crate::mips::register_mask(head.register) != 0)
            {
                break;
            }
            let access = match merged_range[second] {
                Some((base, start, end, store)) => WordMemory::Access {
                    base,
                    range: Some((start, end)),
                    store,
                },
                None => word_memory(word),
            };
            let commutes = match access {
                WordMemory::None => true,
                WordMemory::Barrier => false,
                WordMemory::Access {
                    store: other_store, ..
                } if !store && !other_store => true,
                WordMemory::Access {
                    base,
                    range: Some((start, end)),
                    ..
                } => {
                    let (unit_start, unit_end) = if head.op.is_left() {
                        (head.offset - (width - 1), head.offset + 1)
                    } else {
                        (head.offset, head.offset + width)
                    };
                    base == head.base && (end <= unit_start || unit_end <= start)
                }
                WordMemory::Access { range: None, .. } => false,
            };
            if !commutes {
                break;
            }
        }
    }
}

pub(super) fn lift_block(block: &Block, schema_version: u32) -> Vec<InstructionIr> {
    let mut lifted = Vec::with_capacity(block.instructions.len());
    let mut rows = block.instructions.iter().peekable();
    while let Some(record) = rows.next() {
        if record.flow == MIPS_BEFORE_SLOT
            && let Some(slot) = rows.peek()
            && slot.flow == MIPS_SLOT_END
            && record.address.checked_add(4) == Some(slot.address)
        {
            lifted.extend(pair(
                record,
                rows.next().expect("checked slot"),
                schema_version,
            ));
        } else if record.flow == "conditional_branch"
            && let Some((word, decoded)) = decode(record)
            && crate::r5900::is_branch_likely(word)
            && let Some(Control::Conditional {
                condition,
                link: None,
            }) = decoded.control
            && let Some(slot) = record.address.checked_add(4)
            && record.successors.contains(&slot)
        {
            let (predicate, lhs, rhs) = comparison(condition);
            lifted.push(instruction(
                record,
                LiftStatus::Exact,
                vec![Effect::MipsBranch {
                    target: slot,
                    predicate,
                    left: reg(lhs, 64),
                    right: Box::new(reg(rhs, 64)),
                }],
            ));
        } else if record.flow == "conditional_branch"
            && schema_version >= R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION
            && let Some((word, decoded)) = decode(record)
            && crate::r5900::is_branch_likely(word)
            && let Some(Control::Coprocessor { likely: true }) = decoded.control
            && (word >> 26) == 0x11
            && ((word >> 21) & 31) == 8
            && matches!((word >> 16) & 31, 2 | 3)
            && let Some(slot) = record.address.checked_add(4)
            && record.successors.contains(&slot)
        {
            let predicate = if ((word >> 16) & 31) == 2 {
                MipsPredicate::Eq
            } else {
                MipsPredicate::Ne
            };
            lifted.push(instruction(
                record,
                LiftStatus::Exact,
                vec![Effect::MipsBranch {
                    target: slot,
                    predicate,
                    left: extend(
                        read(Location::Register {
                            slice: fp_cc_slice(),
                        }),
                        64,
                        false,
                    ),
                    right: Box::new(constant(0, 64)),
                }],
            ));
        } else {
            let mut result = scalar(record, schema_version);
            // A branch-likely taken slot forms its own block.
            if record.flow == MIPS_SLOT_END
                && let [target] = record.successors.as_slice()
            {
                result.effects.push(jump(*target));
            }
            lifted.push(result);
        }
    }
    if schema_version >= R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION {
        merge_unaligned_pairs(block, &mut lifted);
    }
    lifted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::eval::{Exit, Machine, run_ir};
    use crate::decompile::ssa_build::tests::function;
    use crate::ir::IrBlock;

    const PRE_CONDITIONAL_MOVES: u32 = R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION - 1;

    fn record(word: u32) -> InstructionRecord {
        InstructionRecord {
            address: 0x100000,
            size: 4,
            bytes: format!("{:08x}", word.swap_bytes()),
            text: String::new(),
            flow: "next".to_owned(),
            successors: vec![0x100004],
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    #[test]
    fn scalar_addition_distinguishes_word_sign_extension_and_doubleword() {
        for seed in 0..100 {
            let machine = Machine::new(seed);
            let input = machine.register("r5900_r3").unwrap() as u64;
            for (word, expected) in [
                (
                    0x2462_ffff,
                    (input as u32).wrapping_sub(1) as i32 as i64 as u64,
                ),
                (0x6462_ffff, input.wrapping_sub(1)),
                (0x3c02_ffff, 0xffff_ffff_ffff_0000),
            ] {
                let lifted = scalar(&record(word), PRE_CONDITIONAL_MOVES);
                let [
                    Effect::Write {
                        destination: Location::Register { slice },
                        value,
                        zero_extend_upper: false,
                    },
                ] = lifted.effects.as_slice()
                else {
                    panic!("0x{word:08x} did not preserve the scalar GPR slice");
                };
                assert_eq!(lifted.status, LiftStatus::Exact);
                assert_eq!((slice.root_bits(), slice.low_bit, slice.bits), (128, 0, 64));
                assert_eq!(machine.value(value).unwrap(), Some(u128::from(expected)));
            }
        }
    }

    #[test]
    fn unresolved_alignment_and_quad_memory_remain_explicit() {
        let row = scalar(&record(0xfc62_0008), PRE_CONDITIONAL_MOVES); // sd v0,8(v1)
        assert_eq!(row.status, LiftStatus::Partial);
        assert!(matches!(row.effects.as_slice(), [Effect::Write {
            destination: Location::Memory { address, bits: 64 }, .. }]
            if address.base.as_ref().is_some_and(|slice| slice.bits == 32)));
        let row = scalar(&record(0x7c40_0000), PRE_CONDITIONAL_MOVES); // sq zero,0(v0)
        assert_eq!(row.status, LiftStatus::Opaque);
    }

    #[test]
    fn comparison_uses_the_full_low_doubleword() {
        for seed in 0..100 {
            let machine = Machine::new(seed);
            let lhs = machine.register("r5900_r3").unwrap() as u64;
            let rhs = machine.register("r5900_r4").unwrap() as u64;
            for (word, expected) in [
                (0x0064_102a, (lhs as i64) < (rhs as i64)),
                (0x0064_102b, lhs < rhs),
                (0x2c62_ffff, lhs < u64::MAX),
            ] {
                let lifted = scalar(&record(word), PRE_CONDITIONAL_MOVES);
                let [Effect::Write { value, .. }] = lifted.effects.as_slice() else {
                    panic!("0x{word:08x} did not lower a comparison");
                };
                assert_eq!(lifted.status, LiftStatus::Exact);
                assert_eq!(machine.value(value).unwrap(), Some(u128::from(expected)));
            }
        }
    }

    #[test]
    fn original_conditional_moves_use_only_the_low_doubleword() {
        // Original HOEPS2 words at the recorded addresses, including a
        // zero source and a destination that aliases the condition.
        for (word, address, destination, source, test, nonzero) in [
            (0x0082_180a, 0x1011d4, 3, 4, 2, false),
            (0x0043_400b, 0x1007f4, 8, 2, 3, true),
            (0x0005_180a, 0x10765c, 3, 0, 5, false),
            (0x0050_800a, 0x13bec4, 16, 2, 16, false),
        ] {
            let mut raw = record(word);
            raw.address = address;
            let lifted = scalar(&raw, R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION);
            assert_eq!(lifted.status, LiftStatus::Exact);
            let old = scalar(&raw, PRE_CONDITIONAL_MOVES);
            assert_eq!(old.status, LiftStatus::Opaque);
            assert!(matches!(
                old.effects.as_slice(),
                [Effect::Opaque { reason }] if reason == "R5900 instruction effects are unmodeled"
            ));
            assert_eq!(
                scalar(
                    &record(word | 0x40),
                    R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION,
                )
                .status,
                LiftStatus::Opaque
            );

            let seed = 3;
            let initial = Machine::new(seed);
            let destination_root = format!("r5900_r{destination}");
            let initial_destination = initial.register(&destination_root).unwrap();
            let high = initial_destination & (u128::MAX << 64);
            let copied = if source == 0 {
                0
            } else {
                initial.register(&format!("r5900_r{source}")).unwrap() as u64
            };
            assert_ne!(high, 0);
            assert_ne!(
                initial.register(&format!("r5900_r{test}")).unwrap() >> 64,
                0
            );
            for value in [0, 1 << 63] {
                let mut setup = record(0);
                setup.address = address - 4;
                let mut ir = function(vec![IrBlock {
                    start: setup.address,
                    successors: vec![],
                    instructions: vec![
                        instruction(
                            &setup,
                            LiftStatus::Exact,
                            vec![put(test, constant(value, 64))],
                        ),
                        lifted.clone(),
                    ],
                }]);
                ir.entry = setup.address;
                ir.schema_version = R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION;
                let trace = run_ir(&ir, seed, 4).unwrap();
                let low = if (value != 0) == nonzero {
                    copied
                } else if destination == test {
                    value
                } else {
                    initial_destination as u64
                };
                assert_eq!(
                    trace.machine.register(&destination_root),
                    Some(high | u128::from(low))
                );
            }
        }

        let null_destination = scalar(
            &record(0x0082_000a),
            R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION,
        );
        assert_eq!(null_destination.status, LiftStatus::Exact);
        assert!(matches!(null_destination.effects.as_slice(), [Effect::Nop]));
    }

    #[test]
    fn conditional_move_in_delay_slot_uses_latched_branch_and_retains_high_half() {
        let mut branch = record(0x1100_0003); // beq t0,zero,+3
        branch.flow = MIPS_BEFORE_SLOT.to_owned();
        let mut slot = record(0x0043_400b); // movn t0,v0,v1
        slot.address = branch.address + 4;
        slot.flow = MIPS_SLOT_END.to_owned();
        let taken = branch.address + 16;
        let fallthrough = branch.address + 8;
        slot.successors = vec![taken, fallthrough];
        let code = Block {
            start: branch.address,
            instructions: vec![branch, slot.clone()],
            successors: slot.successors.clone(),
        };
        let legacy = lift_block(&code, PRE_CONDITIONAL_MOVES);
        assert_eq!(legacy[1].status, LiftStatus::Opaque);
        let mut current = lift_block(&code, R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION);
        assert_eq!(current[1].status, LiftStatus::Exact);

        let mut setup = record(0);
        setup.address = code.start - 4;
        current.insert(
            0,
            instruction(
                &setup,
                LiftStatus::Exact,
                vec![put(8, constant(0, 64)), put(3, constant(1 << 63, 64))],
            ),
        );
        let mut ir = function(vec![IrBlock {
            start: setup.address,
            successors: code.successors,
            instructions: current,
        }]);
        ir.entry = setup.address;
        ir.schema_version = R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION;
        let seed = 3;
        let initial = Machine::new(seed);
        let high = initial.register("r5900_r8").unwrap() & (u128::MAX << 64);
        let low = initial.register("r5900_r2").unwrap() as u64;
        assert_ne!(high, 0);
        assert_ne!(low, 0);
        let trace = run_ir(&ir, seed, 4).unwrap();
        assert_eq!(trace.exit, Exit::Leave { target: taken });
        assert_eq!(
            trace.machine.register("r5900_r8"),
            Some(high | u128::from(low))
        );

        // A branch-likely taken slot is a separate block.
        slot.successors = vec![taken];
        let standalone = Block {
            start: slot.address,
            successors: slot.successors.clone(),
            instructions: vec![slot],
        };
        assert_eq!(
            lift_block(&standalone, PRE_CONDITIONAL_MOVES)[0].status,
            LiftStatus::Opaque
        );
        let lifted = lift_block(&standalone, R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(
            lifted[0].effects.as_slice(),
            [Effect::Write { value: Value::Select { .. }, .. }, Effect::Branch {
                target: ControlTarget::Direct { address }, condition: None
            }] if *address == taken
        ));
    }

    #[test]
    fn original_cop1_memory_words_move_raw_fpr_bits_on_nonfaulting_paths() {
        // HOEPS2 LWC1 f0,-32748(gp) and SWC1 f20,380(sp).
        for (word, pc, base, offset, fpr, load) in [
            (0xc780_8014, 0x10067c, "r5900_r28", -32748, "r5900_f0", true),
            (0xe7b4_017c, 0x10039c, "r5900_r29", 380, "r5900_f20", false),
        ] {
            let mut original = record(word);
            original.address = pc;
            for schema in [
                PRE_CONDITIONAL_MOVES,
                R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION,
            ] {
                let legacy = scalar(&original, schema);
                assert_eq!(legacy.status, LiftStatus::Opaque);
                assert!(matches!(
                    legacy.effects.as_slice(),
                    [Effect::Opaque { reason }] if reason == "R5900 instruction effects are unmodeled"
                ));
            }
            let lifted = scalar(&original, R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION);
            assert_eq!(lifted.status, LiftStatus::Partial);
            assert_eq!(
                (lifted.address, lifted.bytes.as_str()),
                (pc, original.bytes.as_str())
            );
            let [
                Effect::Write {
                    destination,
                    value: Value::Read { location: source },
                    zero_extend_upper: false,
                },
            ] = lifted.effects.as_slice()
            else {
                panic!("expected a 32-bit COP1 transfer");
            };
            let (register, memory) = if load {
                (destination, source.as_ref())
            } else {
                (source.as_ref(), destination)
            };
            assert!(matches!(register, Location::Register { slice }
                if slice.root == fpr && slice.root_bits() == 32
                    && slice.low_bit == 0 && slice.bits == 32));
            assert!(matches!(memory, Location::Memory { address, bits: 32 }
                if address.address_bits == 32 && address.displacement == offset
                    && address.absolute.is_none()
                    && address.base.as_ref().is_some_and(|slice|
                        slice.root == base && slice.low_bit == 0 && slice.bits == 32)));
        }
    }

    #[test]
    fn cop1_absolute_addresses_wrap_at_32_bits_and_require_word_alignment() {
        let aligned = scalar(&record(0xc400_fffc), R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION);
        assert_eq!(aligned.status, LiftStatus::Partial);
        assert!(matches!(aligned.effects.as_slice(), [
            Effect::Write { value: Value::Read { location }, .. }
        ] if matches!(location.as_ref(), Location::Memory { address, bits: 32 }
            if address.address_bits == 32 && address.base.is_none()
                && address.absolute == Some(0xffff_fffc))));

        for word in [0xc400_fffe, 0xe400_0003] {
            let misaligned = scalar(&record(word), R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION);
            assert_eq!(misaligned.status, LiftStatus::Opaque);
            assert!(matches!(
                misaligned.effects.as_slice(),
                [Effect::Opaque { reason }] if reason == "R5900 COP1 memory address is statically misaligned"
            ));
        }
    }

    #[test]
    fn original_swc1_delay_slot_retains_store_and_pending_call() {
        // Original HOEPS2 JAL at 0x100694 and SWC1 f0,0(sp) at 0x100698.
        let mut caller = record(0x0c05_a8bc);
        caller.address = 0x100694;
        caller.flow = MIPS_BEFORE_SLOT.to_owned();
        let mut slot = record(0xe7a0_0000);
        slot.address = 0x100698;
        slot.flow = MIPS_SLOT_END.to_owned();
        slot.successors = vec![0x10069c];
        let code = Block {
            start: caller.address,
            successors: slot.successors.clone(),
            instructions: vec![caller, slot],
        };
        let rows = lift_block(&code, R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION);
        assert_eq!(rows[1].status, LiftStatus::Partial);
        assert!(matches!(
            rows[1].effects.as_slice(),
            [
                Effect::MipsDelaySlot { transfer_address: 0x100694 },
                Effect::Write {
                    destination: Location::Memory { bits: 32, .. },
                    value: Value::Read { location },
                    ..
                },
                Effect::Call { target: ControlTarget::Direct { address: 0x16a2f0 } }
            ] if matches!(location.as_ref(), Location::Register { slice } if slice.root == "r5900_f0")
        ));
    }

    #[test]
    fn original_quadword_memory_words_use_the_new_schema_only() {
        // Original HOEPS2 SQ zero,0(v0) and LQ s0,0(a0) in the EE .text.
        for (word, pc, base, rt, store) in [
            (0x7c40_0000, 0x10001c, 2, 0, true),
            (0x7890_0000, 0x1df424, 4, 16, false),
        ] {
            let mut original = record(word);
            original.address = pc;
            for schema in [
                PRE_CONDITIONAL_MOVES,
                R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION,
                R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION,
            ] {
                let legacy = scalar(&original, schema);
                assert_eq!(legacy.status, LiftStatus::Opaque);
                assert!(matches!(
                    legacy.effects.as_slice(),
                    [Effect::Opaque { reason }] if reason == "R5900 instruction effects are unmodeled"
                ));
            }
            let current = scalar(&original, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
            assert_eq!(current.status, LiftStatus::Exact);
            assert_eq!(
                (current.address, current.bytes.as_str()),
                (pc, original.bytes.as_str())
            );
            let [
                Effect::R5900Quadword {
                    address: effective,
                    register,
                    store: transfer_is_store,
                },
            ] = current.effects.as_slice()
            else {
                panic!("expected an EE quadword transfer");
            };
            assert_eq!((*register, *transfer_is_store), (rt, store));
            assert!(matches!(effective.as_ref(), Value::Binary {
                op: BinaryOp::And, left, right, bits: 32,
            } if matches!(left.as_ref(), Value::Address { address, bits: 32 }
                if address.address_bits == 32 && address.displacement == 0
                    && address.absolute.is_none()
                    && address.base.as_ref().is_some_and(|actual| *actual == slice(base, 32)))
                && matches!(right.as_ref(), Value::Constant { value: 0xffff_fff0, bits: 32 })));
        }
    }

    #[test]
    fn quadword_address_masks_the_wrapping_sum() {
        for (word, base_value, expected) in [
            (0x7884_001f, 0xaaaa_bbbb_ffff_fff2, 0x0000_0010), // lq a0,31(a0)
            (0x7c80_fffd, 0xbbbb_aaaa_0000_0002, 0xffff_fff0), // sq zero,-3(a0)
            (0x7800_ffff, 0x1234_5678_9abc_def0, 0xffff_fff0), // lq zero,-1(zero)
        ] {
            let setup = record(0);
            let mut ir = function(vec![IrBlock {
                start: setup.address,
                successors: vec![],
                instructions: vec![instruction(
                    &setup,
                    LiftStatus::Exact,
                    vec![put(4, constant(base_value, 64))],
                )],
            }]);
            ir.entry = setup.address;
            ir.schema_version = R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION;
            let trace = run_ir(&ir, 3, 2).unwrap();
            let current = scalar(&record(word), R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
            let [Effect::R5900Quadword { address, .. }] = current.effects.as_slice() else {
                panic!("expected a quadword access, including for GPR zero");
            };
            assert_eq!(current.status, LiftStatus::Exact);
            assert_eq!(trace.machine.value(address).unwrap(), Some(expected));
        }
    }

    #[test]
    fn original_quadword_load_remains_in_the_taken_likely_slot() {
        // Original HOEPS2 BEQL v0,zero and LQ v1,0(a1) in its taken slot.
        let mut branch = record(0x5040_001a);
        branch.address = 0x1eaec4;
        branch.flow = "conditional_branch".to_owned();
        branch.successors = vec![0x1eaec8, 0x1eaecc];
        let conditional = Block {
            start: branch.address,
            successors: branch.successors.clone(),
            instructions: vec![branch],
        };
        let branch = lift_block(&conditional, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
        assert!(matches!(
            branch[0].effects.as_slice(),
            [Effect::MipsBranch {
                target: 0x1eaec8,
                ..
            }]
        ));

        let mut slot = record(0x78a3_0000);
        slot.address = 0x1eaec8;
        slot.flow = MIPS_SLOT_END.to_owned();
        slot.successors = vec![0x1eaf30];
        let taken_slot = Block {
            start: slot.address,
            successors: slot.successors.clone(),
            instructions: vec![slot],
        };
        let lifted = lift_block(&taken_slot, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(
            lifted[0].effects.as_slice(),
            [
                Effect::R5900Quadword {
                    register: 3,
                    store: false,
                    ..
                },
                Effect::Branch {
                    target: ControlTarget::Direct { address: 0x1eaf30 },
                    condition: None
                },
            ]
        ));
    }

    #[test]
    fn quadword_load_in_an_indirect_jump_slot_keeps_the_latched_target() {
        let mut jump = record(0x0040_0008); // jr v0
        jump.flow = MIPS_BEFORE_SLOT.to_owned();
        let mut slot = record(0x78a2_0000); // lq v0,0(a1)
        slot.address = jump.address + 4;
        slot.flow = MIPS_SLOT_END.to_owned();
        let block = Block {
            start: jump.address,
            successors: vec![],
            instructions: vec![jump, slot],
        };
        let lifted = lift_block(&block, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert_eq!(lifted[1].status, LiftStatus::Exact);
        assert!(matches!(
            lifted[0].effects.as_slice(),
            [Effect::Write { destination: Location::Register { slice }, .. }]
                if slice.root == "r5900_latched_target"
        ));
        assert!(matches!(
            lifted[1].effects.as_slice(),
            [
                Effect::MipsDelaySlot { transfer_address: 0x100000 },
                Effect::R5900Quadword { register: 2, store: false, .. },
                Effect::Branch { target: ControlTarget::Indirect { value: Value::Read { location } }, condition: None },
            ] if matches!(location.as_ref(), Location::Register { slice } if slice.root == "r5900_latched_target")
        ));
    }

    #[test]
    fn eabi64_call_preserves_saved_registers_and_recovers_args_and_return() {
        // addiu $sp, $sp, -0x20; sd $s0, 0($sp); sd $ra, 0x10($sp);
        // move $s0, $a0; jal 0x102000; addiu $a0, $a0, 1;
        // addu $v0, $v0, $s0; ld $ra, 0x10($sp); ld $s0, 0($sp);
        // jr $ra; addiu $sp, $sp, 0x20
        let raw: &[(u32, &str, Vec<u64>)] = &[
            (0x27bd_ffe0, "next", vec![0x100004]),
            (0xffb0_0000, "next", vec![0x100008]),
            (0xffbf_0010, "next", vec![0x10000c]),
            (0x0080_802d, "next", vec![0x100010]),
            (0x0c04_0800, MIPS_BEFORE_SLOT, vec![0x100014]),
            (0x2484_0001, MIPS_SLOT_END, vec![0x100018]),
            (0x0050_1021, "next", vec![0x10001c]),
            (0xdfbf_0010, "next", vec![0x100020]),
            (0xdfb0_0000, "next", vec![0x100024]),
            (0x03e0_0008, MIPS_BEFORE_SLOT, vec![0x100028]),
            (0x27bd_0020, MIPS_SLOT_END, vec![]),
        ];
        let instructions: Vec<InstructionRecord> = raw
            .iter()
            .enumerate()
            .map(|(idx, (word, flow, succs))| {
                let mut rec = record(*word);
                rec.address = 0x100000 + 4 * idx as u64;
                rec.flow = (*flow).to_owned();
                rec.successors = succs.clone();
                rec
            })
            .collect();
        let block = Block {
            start: 0x100000,
            instructions: instructions.clone(),
            successors: vec![],
        };
        let lifted = lift_block(&block, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
        assert!(matches!(
            lifted[5].effects.as_slice(),
            [Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x102000 },
                convention: CallConvention::R5900Eabi64,
                link_address: Some(0x100018),
                ..
            }]
        ));
        let graph = crate::analysis::FunctionGraph {
            schema_version: 1,
            stage: "reachable_disassembly".into(),
            format: "elf".into(),
            architecture: crate::mips::R5900_ARCHITECTURE.into(),
            arm_mode: None,
            entry: 0x100000,
            limits: crate::analysis::Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: crate::analysis::AnalysisStatus::Complete,
            boundary_confidence: crate::analysis::BoundaryConfidence::Unknown,
            instruction_count: instructions.len(),
            blocks: vec![block],
            exception_cleanup: None,
            call_targets: vec![0x102000],
            warnings: vec![],
        };
        let output = crate::decompile::pipeline::run(
            &graph,
            &crate::decompile::pipeline::Context::current(),
        );
        let text = output.decompilation.text();
        assert!(
            !text.contains("__opaque"),
            "unexpected opaque in R5900 EABI64 decompilation:\n{text}"
        );
        assert!(
            text.contains("sub_102000("),
            "expected recovered call to sub_102000:\n{text}"
        );
        assert!(
            text.contains("return"),
            "expected recovered return value:\n{text}"
        );
        let body = text.split_once('{').map_or(text.as_str(), |(_, rest)| rest);
        assert!(
            !body.contains("r5900_r16") && !body.contains("r5900_r31"),
            "expected callee-saved $s0/$ra stores hidden:\n{text}"
        );
    }

    #[test]
    fn r5900_mul_div_cop1_float_and_bc1_lift_and_evaluate() {
        // 3-operand EE mult $t4, $t0, $a3 (0x0107_6018) writes lo, hi, and rd.
        let mult3 = scalar(
            &record(0x0107_6018),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(mult3.status, LiftStatus::Exact);
        assert_eq!(mult3.effects.len(), 3);

        // div $a0, $a1 (0x0085_001a) is a recognized partial divide writing r5900_lo/hi.
        let div = scalar(
            &record(0x0085_001a),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(div.status, LiftStatus::Partial);
        assert!(crate::ir::mips_divide_partial(&div));

        // div1 $a0, $a1 (0x7085_001a) writes r5900_lo1/hi1.
        let div1 = scalar(
            &record(0x7085_001a),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(div1.status, LiftStatus::Partial);
        assert!(crate::ir::mips_divide_partial(&div1));

        // COP1: add.s $f0, $f12, $f13 (0x460d_6000) and c.lt.s $f12, $f13 (0x460d_6034).
        let adds = scalar(
            &record(0x460d_6000),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(adds.status, LiftStatus::Exact);
        assert!(matches!(
            adds.effects.as_slice(),
            [Effect::R5900Float {
                op: R5900FloatOp::Add,
                destination,
                sources,
            }] if destination.root == "r5900_f0" && sources.len() == 2
        ));
        let clts = scalar(
            &record(0x460d_6034),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(clts.status, LiftStatus::Exact);
        assert!(matches!(
            clts.effects.as_slice(),
            [Effect::R5900Float {
                op: R5900FloatOp::CmpLt,
                destination,
                ..
            }] if destination.root == "r5900_fp_cc" && destination.bits == 1
        ));

        // IEEE-754 evaluation checks: (2.5 + 1.5) == 4.0, 2.5 < 1.5 == 0, madd(1.0 + 2.0*3.0) == 7.0.
        assert_eq!(
            R5900FloatOp::Add.eval(&[2.5_f32.to_bits(), 1.5_f32.to_bits()]),
            Some(4.0_f32.to_bits())
        );
        assert_eq!(
            R5900FloatOp::CmpLt.eval(&[2.5_f32.to_bits(), 1.5_f32.to_bits()]),
            Some(0)
        );
        assert_eq!(
            R5900FloatOp::CmpLt.eval(&[1.5_f32.to_bits(), 2.5_f32.to_bits()]),
            Some(1)
        );
        assert_eq!(
            R5900FloatOp::Madd.eval(&[1.0_f32.to_bits(), 2.0_f32.to_bits(), 3.0_f32.to_bits()]),
            Some(7.0_f32.to_bits())
        );
        assert_eq!(
            R5900FloatOp::CvtSW.eval(&[(-42_i32) as u32]),
            Some((-42.0_f32).to_bits())
        );
        assert_eq!(
            R5900FloatOp::TruncWS.eval(&[(-3.9_f32).to_bits()]),
            Some((-3_i32) as u32)
        );
        // Emotion Engine FPU semantics: sqrt(|x|), clamp div-by-0 to ±FMAX,
        // round-toward-zero (1.0/3.0 == 0x3eaaaaaa), finite exp=255 in TruncWS.
        assert_eq!(
            R5900FloatOp::Sqrt.eval(&[(-4.0_f32).to_bits()]),
            Some(2.0_f32.to_bits())
        );
        assert_eq!(
            R5900FloatOp::Div.eval(&[1.0_f32.to_bits(), 0.0_f32.to_bits()]),
            Some(0x7f7f_ffff)
        );
        assert_eq!(
            R5900FloatOp::Div.eval(&[1.0_f32.to_bits(), 3.0_f32.to_bits()]),
            Some(0x3eaa_aaaa)
        );
        assert_eq!(
            R5900FloatOp::TruncWS.eval(&[0xffc0_0000]),
            Some(i32::MIN as u32)
        );

        // bc1t +8 ; nop lifts using r5900_latched_fp_cc.
        let mut bc1t = record(0x4501_0002);
        bc1t.flow = MIPS_BEFORE_SLOT.to_owned();
        let mut slot = record(0x0000_0000);
        slot.address = bc1t.address + 4;
        slot.flow = MIPS_SLOT_END.to_owned();
        let block = Block {
            start: bc1t.address,
            successors: vec![bc1t.address + 8, bc1t.address + 12],
            instructions: vec![bc1t, slot],
        };
        let lifted = lift_block(&block, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert_eq!(lifted[1].status, LiftStatus::Exact);
        assert!(matches!(
            lifted[1].effects.last(),
            Some(Effect::MipsBranch {
                predicate: MipsPredicate::Ne,
                ..
            })
        ));
    }

    fn unaligned_word(op: u32, base: u8, rt: u8, offset: i16) -> u32 {
        (op << 26) | (u32::from(base) << 21) | (u32::from(rt) << 16) | u32::from(offset as u16)
    }

    fn straight_block(words: &[u32]) -> Block {
        let instructions = words
            .iter()
            .enumerate()
            .map(|(index, &word)| {
                let mut row = record(word);
                row.address = 0x100004 + 4 * index as u64;
                row.successors = vec![row.address + 4];
                row
            })
            .collect();
        Block {
            start: 0x100004,
            successors: Vec::new(),
            instructions,
        }
    }

    /// Run `lifted` after `$a0 = 0x2000 + skew`, `$a1 = 0x3000 + skew`.
    fn run_lifted(lifted: Vec<InstructionIr>, seed: u64, skew: u64) -> Machine {
        let setup = instruction(
            &record(0),
            LiftStatus::Exact,
            vec![
                put(4, constant(0x2000 + skew, 64)),
                put(5, constant(0x3000 + skew, 64)),
            ],
        );
        let mut instructions = vec![setup];
        instructions.extend(lifted);
        let mut ir = function(vec![IrBlock {
            start: 0x100000,
            successors: vec![],
            instructions,
        }]);
        ir.entry = 0x100000;
        ir.schema_version = R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION;
        run_ir(&ir, seed, 16).unwrap().machine
    }

    /// The pair-merged block and the same words lifted one at a time end in
    /// the same registers and memory.
    fn assert_merge_preserves_state(words: &[u32]) {
        let block = straight_block(words);
        let merged = lift_block(&block, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
        let separate: Vec<_> = block
            .instructions
            .iter()
            .map(|row| scalar(row, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION))
            .collect();
        for seed in 0..8 {
            for skew in 0..8 {
                let a = run_lifted(merged.clone(), seed, skew);
                let b = run_lifted(separate.clone(), seed, skew);
                for index in 1..32 {
                    let root = format!("r5900_r{index}");
                    assert_eq!(a.register(&root), b.register(&root), "{root} {words:08x?}");
                }
                for address in (0x1fe0..0x2040).chain(0x2fe0..0x3040) {
                    assert_eq!(a.load(address, 8), b.load(address, 8), "{address:#x}");
                }
            }
        }
    }

    fn unaligned_effects(lifted: &[InstructionIr]) -> usize {
        lifted
            .iter()
            .filter(|row| matches!(row.effects.as_slice(), [Effect::R5900Unaligned { .. }]))
            .count()
    }

    #[test]
    fn unaligned_pairs_merge_into_one_ordinary_access_at_every_offset() {
        // (left op, right op, width): ldl/ldr, lwl/lwr, sdl/sdr, swl/swr.
        for (left, right, width) in [
            (0x1a, 0x1b, 8_i16),
            (0x22, 0x26, 4),
            (0x2c, 0x2d, 8),
            (0x2a, 0x2e, 4),
        ] {
            let store = left >= 0x28;
            for offset in [-9_i16, 0, 1, 3, 8, 0x101] {
                let l = unaligned_word(left, 4, 6, offset + width - 1);
                let r = unaligned_word(right, 4, 6, offset);
                for words in [[l, r], [r, l]] {
                    let block = straight_block(&words);
                    let lifted = lift_block(&block, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
                    assert_eq!(unaligned_effects(&lifted), 0, "{words:08x?}");
                    assert!(matches!(lifted[0].effects.as_slice(), [Effect::Nop]));
                    let bits = (width * 8) as u16;
                    match &lifted[1].effects[..] {
                        [
                            Effect::Write {
                                destination: Location::Memory { address, bits: b },
                                ..
                            },
                        ] if store => {
                            assert_eq!(*b, bits);
                            assert_eq!(address.displacement, i64::from(offset));
                        }
                        [
                            Effect::Write {
                                destination: Location::Register { slice },
                                ..
                            },
                        ] if !store => assert_eq!(slice.root, "r5900_r6"),
                        other => panic!("{words:08x?}: {other:?}"),
                    }
                    assert!(lifted.iter().all(|row| row.status == LiftStatus::Exact));
                    assert_merge_preserves_state(&words);
                }
            }
        }
    }

    #[test]
    fn interleaved_struct_copy_pairs_merge() {
        // ldl t0,7(a0); ldl t1,15(a0); ldr t0,0(a0); ldr t1,8(a0);
        // sdl t0,7(a1); sdr t0,0(a1); sdl t1,15(a1); sdr t1,8(a1)
        let words = [
            unaligned_word(0x1a, 4, 8, 7),
            unaligned_word(0x1a, 4, 9, 15),
            unaligned_word(0x1b, 4, 8, 0),
            unaligned_word(0x1b, 4, 9, 8),
            unaligned_word(0x2c, 5, 8, 7),
            unaligned_word(0x2d, 5, 8, 0),
            unaligned_word(0x2c, 5, 9, 15),
            unaligned_word(0x2d, 5, 9, 8),
        ];
        let lifted = lift_block(
            &straight_block(&words),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(unaligned_effects(&lifted), 0);
        assert_merge_preserves_state(&words);
        // sdl t0,7(a1); sdl t1,15(a1); sdr t0,0(a1); sdr t1,8(a1): the
        // stores between the halves are on the same base and disjoint.
        let words = [
            unaligned_word(0x2c, 5, 8, 7),
            unaligned_word(0x2c, 5, 9, 15),
            unaligned_word(0x2d, 5, 8, 0),
            unaligned_word(0x2d, 5, 9, 8),
        ];
        let lifted = lift_block(
            &straight_block(&words),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(unaligned_effects(&lifted), 0);
        assert_merge_preserves_state(&words);
    }

    #[test]
    fn unaligned_pairs_stay_separate_when_merging_could_change_results() {
        let ldl = unaligned_word(0x1a, 4, 6, 7);
        let ldr = unaligned_word(0x1b, 4, 6, 0);
        let sdl = unaligned_word(0x2c, 4, 6, 7);
        let sdr = unaligned_word(0x2d, 4, 6, 0);
        for words in [
            // A store through another base may alias the loaded unit.
            vec![ldl, 0xaca7_0000, ldr], // sw a3,0(a1)
            // A store through the same base that overlaps the unit.
            vec![ldl, 0xac87_0004, ldr], // sw a3,4(a0)
            // A load between store halves may see the partial store.
            vec![sdl, 0x8ca7_0000, sdr], // lw a3,0(a1)
            // Reading the half-loaded register.
            vec![ldl, 0x00c0_3825, ldr], // or a3,a2,zero
            // Writing the register or the base between the halves.
            vec![ldl, 0x2406_0001, ldr], // addiu a2,zero,1
            vec![sdl, 0x2406_0001, sdr],
            vec![ldl, 0x2484_0010, ldr], // addiu a0,a0,16
            vec![sdl, 0x2484_0010, sdr],
            // A barrier (sync) between the halves.
            vec![ldl, 0x0000_000f, ldr],
            // Offsets that are not one unit apart, and mismatched registers.
            vec![unaligned_word(0x1a, 4, 6, 6), ldr],
            vec![unaligned_word(0x1a, 4, 7, 7), ldr],
            vec![unaligned_word(0x1a, 5, 6, 7), ldr],
            vec![unaligned_word(0x22, 4, 6, 7), ldr],
            // A load whose register is its base.
            vec![unaligned_word(0x1a, 6, 6, 7), unaligned_word(0x1b, 6, 6, 0)],
            // Two left halves.
            vec![ldl, ldl],
        ] {
            let lifted = lift_block(
                &straight_block(&words),
                R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
            );
            let expected = words
                .iter()
                .filter(|&&word| matches!(word >> 26, 0x1a | 0x1b | 0x22 | 0x2c | 0x2d))
                .count();
            assert_eq!(unaligned_effects(&lifted), expected, "{words:08x?}");
        }
        // A load through another base between load halves cannot alias a
        // store, so the halves merge.
        let words = [ldl, 0x8ca7_0000, ldr];
        let lifted = lift_block(
            &straight_block(&words),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(unaligned_effects(&lifted), 0);
        assert_merge_preserves_state(&words);
    }

    #[test]
    fn unaligned_pairs_round_trip_at_every_byte_offset_and_mmi_ops_lift() {
        // Test sdl/sdr followed by ldl/ldr at every byte offset 0..8.
        let value_64: u64 = 0x0123_4567_89ab_cdef;
        for align in 0_i16..8 {
            let base = 0x2000_u64;
            let sdl_word = (0x2c_u32 << 26) | (4 << 21) | (5 << 16) | (((align + 7) as u16) as u32);
            let sdr_word = (0x2d_u32 << 26) | (4 << 21) | (5 << 16) | ((align as u16) as u32);
            let ldl_word = (0x1a_u32 << 26) | (4 << 21) | (6 << 16) | (((align + 7) as u16) as u32);
            let ldr_word = (0x1b_u32 << 26) | (4 << 21) | (6 << 16) | ((align as u16) as u32);
            let setup = instruction(
                &record(0),
                LiftStatus::Exact,
                vec![put(4, constant(base, 64)), put(5, constant(value_64, 64))],
            );
            let mut insns = vec![setup];
            for (idx, word) in [sdl_word, sdr_word, ldl_word, ldr_word]
                .into_iter()
                .enumerate()
            {
                let mut rec = record(word);
                rec.address = 0x100004 + 4 * idx as u64;
                let lifted = scalar(&rec, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
                assert_eq!(lifted.status, LiftStatus::Exact);
                insns.push(lifted);
            }
            let mut ir = function(vec![IrBlock {
                start: 0x100000,
                successors: vec![],
                instructions: insns,
            }]);
            ir.entry = 0x100000;
            ir.schema_version = R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION;
            let trace = run_ir(&ir, 1, 16).unwrap();
            assert_eq!(trace.exit, Exit::Unresolved);
            assert_eq!(
                trace.machine.register("r5900_r6").unwrap() as u64,
                value_64,
                "unaligned 64-bit round-trip failed at offset {align}"
            );
        }

        // Test swl/swr followed by lwl/lwr (including sign-extension) at every offset 0..4.
        let value_32: u32 = 0x89ab_cdef;
        for align in 0_i16..4 {
            let base = 0x3000_u64;
            let swl_word = (0x2a_u32 << 26) | (4 << 21) | (5 << 16) | (((align + 3) as u16) as u32);
            let swr_word = (0x2e_u32 << 26) | (4 << 21) | (5 << 16) | ((align as u16) as u32);
            let lwl_word = (0x22_u32 << 26) | (4 << 21) | (6 << 16) | (((align + 3) as u16) as u32);
            let lwr_word = (0x26_u32 << 26) | (4 << 21) | (6 << 16) | ((align as u16) as u32);
            let setup = instruction(
                &record(0),
                LiftStatus::Exact,
                vec![
                    put(4, constant(base, 64)),
                    put(5, constant(u64::from(value_32), 64)),
                ],
            );
            let mut insns = vec![setup];
            for (idx, word) in [swl_word, swr_word, lwl_word, lwr_word]
                .into_iter()
                .enumerate()
            {
                let mut rec = record(word);
                rec.address = 0x100004 + 4 * idx as u64;
                let lifted = scalar(&rec, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
                assert_eq!(lifted.status, LiftStatus::Exact);
                insns.push(lifted);
            }
            let mut ir = function(vec![IrBlock {
                start: 0x100000,
                successors: vec![],
                instructions: insns,
            }]);
            ir.entry = 0x100000;
            ir.schema_version = R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION;
            let trace = run_ir(&ir, 1, 16).unwrap();
            assert_eq!(
                trace.machine.register("r5900_r6").unwrap() as u64,
                (value_32 as i32 as i64) as u64,
                "unaligned 32-bit round-trip failed at offset {align}"
            );
        }

        // MMI 128-bit pcpyld, pcpyud, por, pand, pxor, pnor all lift Exact.
        for word in [
            0x7085_1389_u32, // pcpyld $v0, $a0, $a1
            0x7085_13a9,     // pcpyud $v0, $a0, $a1
            0x7080_14a9,     // por $v0, $a0, $zero
            0x7043_1489,     // pand $v0, $v0, $v1
            0x7043_14c9,     // pxor $v0, $v0, $v1
            0x7043_14e9,     // pnor $v0, $v0, $v1
        ] {
            let lifted = scalar(&record(word), R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
            assert_eq!(lifted.status, LiftStatus::Exact, "MMI 0x{word:08x}");
        }
    }

    #[test]
    fn r5900_cop2_vu0_mmi_break_and_branch_likely_decompile_cleanly() {
        // vnop, vwaitq, pref lift Exact as Nop.
        for word in [0x4a00_02ff_u32, 0x4a00_03bf, 0xcc80_0000] {
            let lifted = scalar(&record(word), R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
            assert_eq!(lifted.status, LiftStatus::Exact, "0x{word:08x}");
            assert!(matches!(lifted.effects.as_slice(), [Effect::Nop]));
        }
        // break 7 lifts Exact as Aarch64Trap(Breakpoint).
        let brk = scalar(
            &record(0x0007_000d),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(brk.status, LiftStatus::Exact);
        assert!(matches!(
            brk.effects.as_slice(),
            [Effect::Aarch64Trap {
                trap: Aarch64TrapKind::Breakpoint,
                immediate: 7,
            }]
        ));
        // lqc2/sqc2 (including sqc2 $vf0) lift Partial and are whitelisted.
        for word in [0xd884_0000_u32, 0xf884_0000, 0xf880_0000] {
            let lifted = scalar(&record(word), R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
            assert_eq!(lifted.status, LiftStatus::Partial);
            assert!(crate::ir::r5900_scalar_memory_partial(&lifted));
        }
        // vsqrt/vdiv/vrsqrt lift Exact as R5900Float writing r5900_vu_q.
        let vsqrt = scalar(
            &record(0x4a04_03bd),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(vsqrt.status, LiftStatus::Exact);
        assert!(matches!(
            vsqrt.effects.as_slice(),
            [Effect::R5900Float {
                op: R5900FloatOp::Sqrt,
                destination,
                ..
            }] if destination.root == "r5900_vu_q"
        ));
        // cfc2 $v0, $vi22 reads r5900_vu_q; cfc2 $v0, $vi0 is 0; cfc2 $v0, $vi5 reads 16-bit vi5.
        let cfc_q = scalar(
            &record(0x4842_b000),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(cfc_q.status, LiftStatus::Exact);
        let cfc_zero = scalar(
            &record(0x4842_0000),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(cfc_zero.status, LiftStatus::Exact);
        let cfc_vi5 = scalar(
            &record(0x4842_2800),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert_eq!(cfc_vi5.status, LiftStatus::Exact);
        // cfc2 $v0, $vi29 (VPU-STAT) is BoundedOpaque writing r5900_r2;
        // ctc2 $a0, $vi28 (FBRST) is BoundedOpaque with memory=true and all VU0 regs.
        let cfc_vpu = scalar(
            &record(0x4842_e800),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert!(matches!(
            cfc_vpu.effects.as_slice(),
            [Effect::BoundedOpaque { registers, memory: false, .. }]
                if registers.as_slice() == ["r5900_r2"]
        ));
        let ctc_fbrst = scalar(
            &record(0x48c4_e000),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert!(matches!(
            ctc_fbrst.effects.as_slice(),
            [Effect::BoundedOpaque { registers, memory: true, .. }]
                if registers.len() >= 45 && registers.iter().any(|r| r == "r5900_vu_q")
        ));
        // vcallms clobbers all VU0 state + memory; cache has memory=true.
        let vcallms = scalar(
            &record(0x4a00_0038),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert!(matches!(
            vcallms.effects.as_slice(),
            [Effect::BoundedOpaque { registers, memory: true, .. }]
                if registers.len() >= 45
        ));
        let cache = scalar(
            &record(0xbc87_0000),
            R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        );
        assert!(matches!(
            cache.effects.as_slice(),
            [Effect::BoundedOpaque { memory: true, .. }]
        ));
        // Syscall exclusion list: 4, 5, 6, 7, 35, 36 (and negative forms) do NOT resume;
        // 53, 54, 100, -26 DO resume.
        for code in [4_i16, 5, 6, 7, 35, 36, -4, -5, -6, -7, -35, -36] {
            let prev = 0x2403_0000 | u32::from(code as u16);
            assert!(
                crate::mips::r5900_setup_syscall(prev, 0x0000_000c).is_none(),
                "syscall {code} must not resume"
            );
        }
        for code in [53_i16, 54, 100, -26] {
            let prev = 0x2403_0000 | u32::from(code as u16);
            assert_eq!(
                crate::mips::r5900_setup_syscall(prev, 0x0000_000c),
                Some(code),
                "syscall {code} should resume"
            );
        }
        // COP2/VU0 vector arithmetic (`vmul.xyz`), `ei`, and remaining MMI (`paddh`)
        // lift as BoundedOpaque with memory=false (preserving GPRs/stack).
        for word in [0x4be5_212a_u32, 0x4200_0038, 0x7085_1008] {
            let lifted = scalar(&record(word), R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION);
            assert_eq!(lifted.status, LiftStatus::Partial, "0x{word:08x}");
            assert!(matches!(
                lifted.effects.as_slice(),
                [Effect::BoundedOpaque { memory: false, .. }]
            ));
        }
        // End-to-end `qmtc2 $a0, $vf4; vsqrt $Q, $vf4x; vwaitq; cfc2 $v0, $vi22; jr $ra; nop`
        // connects Q from vsqrt to cfc2 and emits `__r5900_sqrts`.
        let sqrt_graph = crate::analysis::FunctionGraph {
            schema_version: 1,
            stage: "reachable_disassembly".into(),
            entry: 0x100000,
            format: "elf".to_owned(),
            architecture: crate::mips::R5900_ARCHITECTURE.to_owned(),
            arm_mode: None,
            status: crate::analysis::AnalysisStatus::Complete,
            boundary_confidence: crate::analysis::BoundaryConfidence::Unknown,
            limits: crate::analysis::Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            instruction_count: 6,
            warnings: Vec::new(),
            call_targets: Vec::new(),
            exception_cleanup: None,
            blocks: vec![Block {
                start: 0x100000,
                successors: Vec::new(),
                instructions: vec![
                    InstructionRecord {
                        address: 0x100000,
                        size: 4,
                        bytes: format!("{:08x}", 0x48a4_2000_u32.swap_bytes()), // qmtc2 $a0, $vf4
                        text: "qmtc2 $a0, $vf4".to_owned(),
                        flow: "next".to_owned(),
                        successors: vec![0x100004],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                    InstructionRecord {
                        address: 0x100004,
                        size: 4,
                        bytes: format!("{:08x}", 0x4a04_03bd_u32.swap_bytes()), // vsqrt $Q, $vf4x
                        text: "vsqrt $Q, $vf4x".to_owned(),
                        flow: "next".to_owned(),
                        successors: vec![0x100008],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                    InstructionRecord {
                        address: 0x100008,
                        size: 4,
                        bytes: format!("{:08x}", 0x4a00_03bf_u32.swap_bytes()), // vwaitq
                        text: "vwaitq".to_owned(),
                        flow: "next".to_owned(),
                        successors: vec![0x10000c],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                    InstructionRecord {
                        address: 0x10000c,
                        size: 4,
                        bytes: format!("{:08x}", 0x4842_b000_u32.swap_bytes()), // cfc2 $v0, $vi22
                        text: "cfc2 $v0, $vi22".to_owned(),
                        flow: "next".to_owned(),
                        successors: vec![0x100010],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                    InstructionRecord {
                        address: 0x100010,
                        size: 4,
                        bytes: format!("{:08x}", 0x03e0_0008_u32.swap_bytes()), // jr $ra
                        text: "jr $ra".to_owned(),
                        flow: MIPS_BEFORE_SLOT.to_owned(),
                        successors: vec![0x100014],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                    InstructionRecord {
                        address: 0x100014,
                        size: 4,
                        bytes: "00000000".to_owned(),
                        text: "nop".to_owned(),
                        flow: MIPS_SLOT_END.to_owned(),
                        successors: Vec::new(),
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                ],
            }],
        };
        let sqrt_out = crate::decompile::pipeline::run(
            &sqrt_graph,
            &crate::decompile::pipeline::Context::current(),
        );
        let sqrt_text = sqrt_out.decompilation.text();
        assert!(
            sqrt_text.contains("__r5900_sqrts"),
            "expected __r5900_sqrts from vsqrt+cfc2 $vi22:\n{sqrt_text}"
        );
        // Branch-likely (`bnel $a0, $zero, +8` -> taken slot at pc+4, fallthrough at pc+8)
        // lowers to a real conditional branch in SSA without `__unknown_continuation`.
        let graph = crate::analysis::FunctionGraph {
            schema_version: 1,
            stage: "reachable_disassembly".into(),
            entry: 0x100000,
            format: "elf".to_owned(),
            architecture: crate::mips::R5900_ARCHITECTURE.to_owned(),
            arm_mode: None,
            status: crate::analysis::AnalysisStatus::Complete,
            boundary_confidence: crate::analysis::BoundaryConfidence::Unknown,
            limits: crate::analysis::Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            instruction_count: 5,
            warnings: Vec::new(),
            call_targets: Vec::new(),
            exception_cleanup: None,
            blocks: vec![
                Block {
                    start: 0x100000,
                    successors: vec![0x100004, 0x100008],
                    instructions: vec![InstructionRecord {
                        address: 0x100000,
                        size: 4,
                        bytes: format!("{:08x}", 0x5480_0002_u32.swap_bytes()), // bnel $a0, $zero, 0x10000c
                        text: "bnel $a0, $zero, 0x0010000c".to_owned(),
                        flow: "conditional_branch".to_owned(),
                        successors: vec![0x100004, 0x100008],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    }],
                },
                Block {
                    start: 0x100004,
                    successors: vec![0x10000c],
                    instructions: vec![InstructionRecord {
                        address: 0x100004,
                        size: 4,
                        bytes: format!("{:08x}", 0x2402_0001_u32.swap_bytes()), // addiu $v0, $zero, 1
                        text: "addiu $v0, $zero, 1".to_owned(),
                        flow: MIPS_SLOT_END.to_owned(),
                        successors: vec![0x10000c],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    }],
                },
                Block {
                    start: 0x100008,
                    successors: vec![0x10000c],
                    instructions: vec![InstructionRecord {
                        address: 0x100008,
                        size: 4,
                        bytes: format!("{:08x}", 0x2402_0002_u32.swap_bytes()), // addiu $v0, $zero, 2
                        text: "addiu $v0, $zero, 2".to_owned(),
                        flow: "next".to_owned(),
                        successors: vec![0x10000c],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    }],
                },
                Block {
                    start: 0x10000c,
                    successors: Vec::new(),
                    instructions: vec![
                        InstructionRecord {
                            address: 0x10000c,
                            size: 4,
                            bytes: format!("{:08x}", 0x03e0_0008_u32.swap_bytes()), // jr $ra
                            text: "jr $ra".to_owned(),
                            flow: MIPS_BEFORE_SLOT.to_owned(),
                            successors: vec![0x100010],
                            thumb_it: None,
                            jump_table: None,
                            go_call: None,
                            pe_import: None,
                            xbe_kernel_import: None,
                        },
                        InstructionRecord {
                            address: 0x100010,
                            size: 4,
                            bytes: "00000000".to_owned(),
                            text: "nop".to_owned(),
                            flow: MIPS_SLOT_END.to_owned(),
                            successors: Vec::new(),
                            thumb_it: None,
                            jump_table: None,
                            go_call: None,
                            pe_import: None,
                            xbe_kernel_import: None,
                        },
                    ],
                },
            ],
        };
        let output = crate::decompile::pipeline::run(
            &graph,
            &crate::decompile::pipeline::Context::current(),
        );
        let text = output.decompilation.text();
        assert!(
            !text.contains("__unknown_continuation"),
            "branch-likely should lower cleanly without __unknown_continuation:\n{text}"
        );
        assert!(text.contains("if ("), "expected structured branch:\n{text}");
    }
}
