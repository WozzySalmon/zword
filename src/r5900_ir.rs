//! Checked Emotion Engine effects. Scalar destinations update only the low
//! 64 bits of the 128-bit GPR; quadword transfers use all 128 bits.
//! This profile makes no EABI call assumption.

use iced_x86::FlowControl;

use crate::analysis::{Block, InstructionRecord, MIPS_BEFORE_SLOT, MIPS_SLOT_END};
use crate::ir::{
    BinaryOp, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts, InstructionIr,
    LiftStatus, Location, MipsPredicate, R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION,
    R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
    R5900UnalignedOp, RegisterSlice, SelectCondition, Value, decode_hex_into, opaque,
    r5900_gpr_slice as slice,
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

fn scalar(record: &InstructionRecord, schema_version: u32) -> InstructionIr {
    if record.flow == "r5900_syscall_resume" {
        return opaque(
            record,
            "R5900 kernel syscall effects and return are unverified",
        );
    }
    let Some((word, decoded)) = decode(record) else {
        return opaque(record, "unrecognized R5900 instruction");
    };
    if decoded.control.is_some() || decoded.flow != FlowControl::Next {
        return opaque(record, "R5900 control effect or exception is unresolved");
    }
    let rs = ((word >> 21) & 31) as u8;
    let rt = ((word >> 16) & 31) as u8;
    let rd = ((word >> 11) & 31) as u8;
    let sa = ((word >> 6) & 31) as u64;
    let imm = word as u16;
    let signed = i64::from(imm as i16) as u64;
    let op = word >> 26;
    let conditional_moves = schema_version >= R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION;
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
            0x21 => register_binary(BinaryOp::Add, 32),
            0x23 => register_binary(BinaryOp::Subtract, 32),
            0x2d => register_binary(BinaryOp::Add, 64),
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
        0x09 => immediate(BinaryOp::Add, 32, signed & u64::from(u32::MAX)),
        0x0a | 0x0b => put(rt, less_than(reg(rs, 64), constant(signed, 64), op == 0x0a)),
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
                return opaque(record, "R5900 instruction effects are unmodeled");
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
    let (Some((_, decoded)), Some((_, slot_decoded))) = (decode(record), decode(slot)) else {
        return unknown();
    };
    if slot_decoded.control.is_some() || slot_decoded.flow != FlowControl::Next {
        return unknown();
    }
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
        _ => return unknown(),
    };
    if let Some(link) = link {
        let return_pc = (record.address as u32).wrapping_add(8);
        if return_pc > i32::MAX as u32 {
            return unknown();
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
}
