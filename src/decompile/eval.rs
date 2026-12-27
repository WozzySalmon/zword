//! Reference evaluator for translation validation.
//!
//! A concrete interpreter for the scalar-integer and memory subset of
//! `FunctionIr` effects, and one for HIR. Both run a function from the same
//! seeded initial state and record what an observer could see: stores, call
//! events, and the state at the exit. A pass is validated by comparing the
//! trace before it with the trace after it.
//!
//! Semantics follow the IR's own documentation: every effect of an
//! instruction reads the state before the instruction, and all of its writes
//! commit together. A value the IR does not determine (an undefined flag,
//! state changed by a call or an unmodeled instruction) is poison: it
//! propagates through arithmetic and stops the trace when control or a
//! store address depends on it.
//!
//! An effect this evaluator does not model is reported as `Unmodeled`, so a
//! caller can skip the function and count it. It is never treated as a no-op.

use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::ir::{
    Aarch64AesOp, Aarch64Condition, Arm32Condition, BinaryOp, CallConvention, ControlTarget,
    Effect, EffectiveAddress, FlagRule, FunctionIr, InstructionIr, IrBlock, LiftStatus, Location,
    PackedBinaryOp, RegisterSlice, SelectCondition, Value, X86BitCountOp, X86BitUpdate, X86Flag,
    X86Repeat, X86StringOp, X86SystemOp, r5900_gpr_slice,
};
use crate::ssa::Variable;

use super::calls::{ArgPlace, CallTable, RecoveredCall};
use super::emit::{
    Cond, Node, Stmt, Tree, VarIx, printed_operands_with_r5900, r5900_low64_insert,
    r5900_upper_observed_map, returned_at,
};
use super::hir::{
    self, BlockId, BlockKind, Class, CondCode, Flag, IntrinsicDef, Op, Pred, Target, Terminator,
    ValueId, X86Cc,
};
use super::id_hash::IdMap;
use super::origin::InsnIx;

/// An integer of up to 128 bits, or poison.
pub type Scalar = Option<u128>;

/// The evaluator met something outside its modeled subset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unmodeled(pub String);

fn unmodeled<T>(what: impl Into<String>) -> Result<T, Unmodeled> {
    Err(Unmodeled(what.into()))
}

pub fn mask(bits: u16) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn msb(value: u128, bits: u16) -> bool {
    bits > 0 && (value >> (bits - 1)) & 1 == 1
}

fn signed(value: u128, bits: u16) -> i128 {
    let value = value & mask(bits);
    if bits < 128 && msb(value, bits) {
        (value | !mask(bits)) as i128
    } else {
        value as i128
    }
}

fn even_parity(value: u128) -> bool {
    (value as u8).count_ones() % 2 == 0
}

/// Operators whose right operand is a count or control word rather than a
/// second operand of the result width.
pub fn right_is_count(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::ShiftLeft
            | BinaryOp::ShiftRight
            | BinaryOp::ShiftArithmeticRight
            | BinaryOp::RotateRight
            | BinaryOp::RotateLeft
            | BinaryOp::X86ShiftLeft
            | BinaryOp::X86ShiftRight
            | BinaryOp::X86ShiftArithmeticRight
            | BinaryOp::X86BitFieldExtract
            | BinaryOp::X86ZeroHighBits
    )
}

/// `Value::Binary` on operands already zero-extended to `bits`.
pub fn binary(op: BinaryOp, left: u128, right: u128, bits: u16) -> u128 {
    let width = u128::from(bits);
    let all = mask(bits);
    let left = left & all;
    let x86_count = right & if bits == 64 { 63 } else { 31 };
    let shift_left = |count: u128| {
        if count >= width { 0 } else { left << count }
    };
    let shift_right = |count: u128| {
        if count >= width { 0 } else { left >> count }
    };
    let shift_arithmetic = |count: u128| {
        let count = count.min(width.saturating_sub(1)) as u32;
        (signed(left, bits) >> count) as u128
    };
    let result = match op {
        BinaryOp::Add => left.wrapping_add(right & all),
        BinaryOp::Subtract => left.wrapping_sub(right & all),
        BinaryOp::Multiply => left.wrapping_mul(right & all),
        BinaryOp::Xor => left ^ (right & all),
        BinaryOp::And => left & right,
        BinaryOp::Or => left | (right & all),
        BinaryOp::ShiftLeft => shift_left(right),
        BinaryOp::ShiftRight => shift_right(right),
        BinaryOp::ShiftArithmeticRight => shift_arithmetic(right),
        BinaryOp::X86ShiftLeft => shift_left(x86_count),
        BinaryOp::X86ShiftRight => shift_right(x86_count),
        BinaryOp::X86ShiftArithmeticRight => shift_arithmetic(x86_count),
        BinaryOp::RotateLeft | BinaryOp::RotateRight => {
            let count = if width == 0 { 0 } else { right % width };
            if count == 0 {
                left
            } else if op == BinaryOp::RotateLeft {
                (left << count) | (left >> (width - count))
            } else {
                (left >> count) | (left << (width - count))
            }
        }
        BinaryOp::X86BitFieldExtract => {
            let start = right & 0xff;
            let length = (right >> 8) & 0xff;
            if start >= width || length == 0 {
                0
            } else {
                (left >> start) & mask(length as u16)
            }
        }
        BinaryOp::X86ZeroHighBits => {
            let index = right & 0xff;
            if index >= width {
                left
            } else {
                left & mask(index as u16)
            }
        }
        BinaryOp::BitDeposit => {
            let mut result = 0;
            let mut next = 0;
            for position in 0..u32::from(bits) {
                if (right >> position) & 1 == 1 {
                    result |= ((left >> next) & 1) << position;
                    next += 1;
                }
            }
            result
        }
        BinaryOp::BitExtract => {
            let mut result = 0;
            let mut next = 0;
            for position in 0..u32::from(bits) {
                if (right >> position) & 1 == 1 {
                    result |= ((left >> position) & 1) << next;
                    next += 1;
                }
            }
            result
        }
    };
    result & all
}

/// A flag tuple. The x86 arithmetic flags and NZCV are separate variables;
/// a value of either uses its own fields and leaves the others undefined.
/// `None` is an undefined flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FlagsValue {
    pub cf: Option<bool>,
    pub pf: Option<bool>,
    pub af: Option<bool>,
    pub zf: Option<bool>,
    pub sf: Option<bool>,
    pub of: Option<bool>,
    pub n: Option<bool>,
    pub z: Option<bool>,
    pub c: Option<bool>,
    pub v: Option<bool>,
}

impl FlagsValue {
    fn x86(cf: bool, pf: bool, af: bool, zf: bool, sf: bool, of: bool) -> Self {
        Self {
            cf: Some(cf),
            pf: Some(pf),
            af: Some(af),
            zf: Some(zf),
            sf: Some(sf),
            of: Some(of),
            ..Self::default()
        }
    }

    fn nzcv(n: bool, z: bool, c: bool, v: bool) -> Self {
        Self {
            n: Some(n),
            z: Some(z),
            c: Some(c),
            v: Some(v),
            ..Self::default()
        }
    }

    pub fn bit(&self, which: Flag) -> Option<bool> {
        match which {
            Flag::Carry => self.cf.or(self.c),
            Flag::Parity => self.pf,
            Flag::Adjust => self.af,
            Flag::Zero => self.zf.or(self.z),
            Flag::Sign => self.sf,
            Flag::Overflow => self.of.or(self.v),
            Flag::Negative => self.n,
        }
    }
}

fn x86_result(result: u128, bits: u16) -> FlagsValue {
    FlagsValue {
        pf: Some(even_parity(result)),
        zf: Some(result == 0),
        sf: Some(msb(result, bits)),
        ..FlagsValue::default()
    }
}

fn x86_add(left: u128, right: u128, carry: bool, bits: u16) -> FlagsValue {
    let wide = left + right + u128::from(carry);
    let result = wide & mask(bits);
    FlagsValue {
        cf: Some(wide >> bits != 0),
        af: Some((left ^ right ^ result) & 0x10 != 0),
        of: Some(msb((left ^ result) & (right ^ result), bits)),
        ..x86_result(result, bits)
    }
}

fn x86_subtract(left: u128, right: u128, borrow: bool, bits: u16) -> FlagsValue {
    let result = left.wrapping_sub(right).wrapping_sub(u128::from(borrow)) & mask(bits);
    FlagsValue {
        cf: Some(left < right + u128::from(borrow)),
        af: Some((left ^ right ^ result) & 0x10 != 0),
        of: Some(msb((left ^ right) & (left ^ result), bits)),
        ..x86_result(result, bits)
    }
}

fn nzcv_add(left: u128, right: u128, carry: bool, bits: u16) -> FlagsValue {
    let wide = left + right + u128::from(carry);
    let result = wide & mask(bits);
    FlagsValue::nzcv(
        msb(result, bits),
        result == 0,
        wide >> bits != 0,
        msb((left ^ result) & (right ^ result), bits),
    )
}

/// The tuple a flag rule produces. Operands are zero-extended to `bits`.
/// A poison operand, or a poison flag the rule needs, leaves the affected
/// result undefined.
pub fn flags(
    rule: FlagRule,
    op: BinaryOp,
    left: Scalar,
    right: Scalar,
    bits: u16,
    previous: Option<&FlagsValue>,
) -> Result<FlagsValue, Unmodeled> {
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return unmodeled(format!("flag rule at {bits} bits"));
    }
    let previous = previous.copied().unwrap_or_default();
    let (Some(left), Some(right)) = (left, right) else {
        return Ok(FlagsValue::default());
    };
    let all = mask(bits);
    let left = left & all;
    let count_mask = if bits == 64 { 63 } else { 31 };
    // BMI rules: PF and AF undefined, OF clear.
    let bmi = |result: u128, carry: bool, zero: Option<bool>, sign: Option<bool>| FlagsValue {
        cf: Some(carry),
        zf: Some(zero.unwrap_or(result == 0)),
        sf: sign,
        of: Some(false),
        ..FlagsValue::default()
    };
    Ok(match rule {
        FlagRule::X86Add => x86_add(left, right & all, false, bits),
        FlagRule::X86Subtract => x86_subtract(left, right & all, false, bits),
        FlagRule::X86AddCarry => match previous.cf {
            Some(carry) => x86_add(left, right & all, carry, bits),
            None => FlagsValue::default(),
        },
        FlagRule::X86SubtractBorrow => match previous.cf {
            Some(borrow) => x86_subtract(left, right & all, borrow, bits),
            None => FlagsValue::default(),
        },
        FlagRule::X86Increment => FlagsValue {
            cf: previous.cf,
            ..x86_add(left, right & all, false, bits)
        },
        FlagRule::X86Decrement => FlagsValue {
            cf: previous.cf,
            ..x86_subtract(left, right & all, false, bits)
        },
        FlagRule::X86Logic => FlagsValue {
            cf: Some(false),
            of: Some(false),
            af: None,
            ..x86_result(binary(op, left, right, bits), bits)
        },
        FlagRule::X86Shift => {
            let count = right & count_mask;
            if count == 0 {
                return Ok(FlagsValue {
                    n: None,
                    z: None,
                    c: None,
                    v: None,
                    ..previous
                });
            }
            let width = u128::from(bits);
            let result = binary(op, left, right, bits);
            let (carry, overflow) = match op {
                BinaryOp::X86ShiftLeft => {
                    let carry = (count < width).then(|| (left >> (width - count)) & 1 == 1);
                    (carry, carry.map(|carry| msb(result, bits) != carry))
                }
                BinaryOp::X86ShiftRight => (
                    (count < width).then(|| (left >> (count - 1)) & 1 == 1),
                    Some(msb(left, bits)),
                ),
                BinaryOp::X86ShiftArithmeticRight => (
                    Some(if count >= width {
                        msb(left, bits)
                    } else {
                        (left >> (count - 1)) & 1 == 1
                    }),
                    Some(false),
                ),
                other => return unmodeled(format!("shift flag rule with {other:?}")),
            };
            FlagsValue {
                cf: carry,
                of: if count == 1 { overflow } else { None },
                af: None,
                ..x86_result(result, bits)
            }
        }
        FlagRule::X86SignedMultiply => {
            let product = signed(left, bits).wrapping_mul(signed(right, bits));
            let fits = signed(product as u128, bits) == product;
            FlagsValue {
                cf: Some(!fits),
                of: Some(!fits),
                ..FlagsValue::default()
            }
        }
        FlagRule::X86Rotate => {
            let count = right & count_mask;
            let preserved = FlagsValue {
                n: None,
                z: None,
                c: None,
                v: None,
                ..previous
            };
            if count == 0 {
                return Ok(preserved);
            }
            let result = binary(op, left, right, bits);
            let (carry, overflow) = match op {
                BinaryOp::RotateLeft => (result & 1 == 1, msb(result, bits) != (result & 1 == 1)),
                BinaryOp::RotateRight => (
                    msb(result, bits),
                    msb(result, bits) != ((result >> (bits - 2)) & 1 == 1),
                ),
                other => return unmodeled(format!("rotate flag rule with {other:?}")),
            };
            FlagsValue {
                cf: Some(carry),
                of: (count == 1).then_some(overflow),
                ..preserved
            }
        }
        FlagRule::X86Andn => {
            let result = !left & right & all;
            bmi(result, false, None, Some(msb(result, bits)))
        }
        FlagRule::X86Blsi => {
            let result = left.wrapping_neg() & left & all;
            bmi(result, left != 0, None, Some(msb(result, bits)))
        }
        FlagRule::X86Blsr => {
            let result = left.wrapping_sub(1) & left & all;
            bmi(result, left == 0, None, Some(msb(result, bits)))
        }
        FlagRule::X86Blsmsk => {
            let result = (left.wrapping_sub(1) ^ left) & all;
            bmi(result, left == 0, Some(false), Some(msb(result, bits)))
        }
        FlagRule::X86Bextr => bmi(
            binary(BinaryOp::X86BitFieldExtract, left, right, bits),
            false,
            None,
            None,
        ),
        FlagRule::X86Bzhi => {
            let result = binary(BinaryOp::X86ZeroHighBits, left, right, bits);
            bmi(
                result,
                (right & 0xff) > u128::from(bits - 1),
                None,
                Some(msb(result, bits)),
            )
        }
        FlagRule::X86StoreAh => FlagsValue {
            cf: Some(left & 1 != 0),
            pf: Some(left & 4 != 0),
            af: Some(left & 0x10 != 0),
            zf: Some(left & 0x40 != 0),
            sf: Some(left & 0x80 != 0),
            of: previous.of,
            ..FlagsValue::default()
        },
        FlagRule::Aarch64Add | FlagRule::Arm32Add => nzcv_add(left, right & all, false, bits),
        FlagRule::Aarch64Subtract | FlagRule::Arm32Subtract => {
            nzcv_add(left, !right & all, true, bits)
        }
        FlagRule::Aarch64AddCarry => match previous.c {
            Some(carry) => nzcv_add(left, right & all, carry, bits),
            None => FlagsValue::default(),
        },
        FlagRule::Aarch64SubtractCarry => match previous.c {
            Some(carry) => nzcv_add(left, !right & all, carry, bits),
            None => FlagsValue::default(),
        },
        FlagRule::Aarch64Logic => {
            let result = binary(op, left, right, bits);
            FlagsValue::nzcv(msb(result, bits), result == 0, false, false)
        }
        // The count is 1 to 32; the last bit out is bit `bits - count` of
        // the operand for a left shift and bit `count - 1` for a right
        // shift (bit 31 again when an arithmetic shift fills by 32).
        FlagRule::Arm32ShiftCarry => {
            let count = right & all;
            if bits != 32 {
                return Ok(FlagsValue::default());
            }
            let negative = left >> 31 & 1 != 0;
            let (result, out) = match op {
                // A register count of 0 keeps the value and C; past 32 a
                // logical shift leaves 0 with C clear, and an arithmetic
                // shift the sign everywhere, C included.
                BinaryOp::ShiftLeft | BinaryOp::ShiftRight | BinaryOp::ShiftArithmeticRight
                    if count == 0 =>
                {
                    return Ok(FlagsValue {
                        n: Some(msb(left & all, bits)),
                        z: Some(left & all == 0),
                        c: previous.c,
                        v: previous.v,
                        ..FlagsValue::default()
                    });
                }
                BinaryOp::ShiftLeft | BinaryOp::ShiftRight if count > 32 => (0, 0),
                BinaryOp::ShiftArithmeticRight if count > 32 => {
                    if negative {
                        (all, 1)
                    } else {
                        (0, 0)
                    }
                }
                BinaryOp::ShiftLeft if count < 32 => ((left << count) & all, left >> (32 - count)),
                BinaryOp::ShiftLeft => (0, left),
                BinaryOp::ShiftRight if count < 32 => (left >> count, left >> (count - 1)),
                BinaryOp::ShiftRight => (0, left >> 31),
                BinaryOp::ShiftArithmeticRight if count < 32 => {
                    let fill = if negative { all & !(all >> count) } else { 0 };
                    ((left >> count) | fill, left >> (count - 1))
                }
                BinaryOp::ShiftArithmeticRight => (if negative { all } else { 0 }, left >> 31),
                _ => return Ok(FlagsValue::default()),
            };
            let out = out & 1;
            FlagsValue {
                n: Some(msb(result, bits)),
                z: Some(result == 0),
                c: Some(out != 0),
                v: previous.v,
                ..FlagsValue::default()
            }
        }
        FlagRule::Arm32LogicKeepCv | FlagRule::Arm32LogicClearC | FlagRule::Arm32LogicSetC => {
            let result = binary(op, left, right, bits);
            FlagsValue {
                n: Some(msb(result, bits)),
                z: Some(result == 0),
                c: match rule {
                    FlagRule::Arm32LogicKeepCv => previous.c,
                    FlagRule::Arm32LogicClearC => Some(false),
                    _ => Some(true),
                },
                v: previous.v,
                ..FlagsValue::default()
            }
        }
    })
}

/// A condition code on a flag tuple. Poison when a flag it reads is undefined.
pub fn condition(cc: CondCode, flags: &FlagsValue) -> Result<Option<bool>, Unmodeled> {
    Ok(match cc {
        CondCode::X86(code) => (|| {
            Some(match code {
                X86Cc::O => flags.of?,
                X86Cc::No => !flags.of?,
                X86Cc::B => flags.cf?,
                X86Cc::Ae => !flags.cf?,
                X86Cc::E => flags.zf?,
                X86Cc::Ne => !flags.zf?,
                X86Cc::Be => flags.cf? | flags.zf?,
                X86Cc::A => !(flags.cf? | flags.zf?),
                X86Cc::S => flags.sf?,
                X86Cc::Ns => !flags.sf?,
                X86Cc::P => flags.pf?,
                X86Cc::Np => !flags.pf?,
                X86Cc::L => flags.sf? != flags.of?,
                X86Cc::Ge => flags.sf? == flags.of?,
                X86Cc::Le => flags.zf? | (flags.sf? != flags.of?),
                X86Cc::G => !(flags.zf? | (flags.sf? != flags.of?)),
            })
        })(),
        CondCode::Aarch64(code) | CondCode::Arm32(code) => {
            if code >= 14 {
                return unmodeled(format!("condition code {code}"));
            }
            (|| {
                let base = match code >> 1 {
                    0 => flags.z?,
                    1 => flags.c?,
                    2 => flags.n?,
                    3 => flags.v?,
                    4 => flags.c? & !flags.z?,
                    5 => flags.n? == flags.v?,
                    _ => (flags.n? == flags.v?) & !flags.z?,
                };
                Some(base != (code & 1 == 1))
            })()
        }
    })
}

pub fn compare(pred: Pred, left: u128, right: u128, bits: u16) -> bool {
    let (a, b) = (left & mask(bits), right & mask(bits));
    match pred {
        Pred::Eq => a == b,
        Pred::Ne => a != b,
        Pred::Ult => a < b,
        Pred::Ule => a <= b,
        Pred::Ugt => a > b,
        Pred::Uge => a >= b,
        Pred::Slt => signed(a, bits) < signed(b, bits),
        Pred::Sle => signed(a, bits) <= signed(b, bits),
        Pred::Sgt => signed(a, bits) > signed(b, bits),
        Pred::Sge => signed(a, bits) >= signed(b, bits),
    }
}

/// Width of a register root, by the IR's naming rules.
pub fn root_bits(root: &str) -> u16 {
    u16::from(crate::ir::register_root_bits(root))
}

fn mix(seed: u64, text: &str, salt: u64) -> u64 {
    // FNV-1a over the name, then a SplitMix64 finalizer.
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ seed ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for byte in text.bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^ (hash >> 31)
}

/// Seeded initial value of a register root.
pub fn initial_register(seed: u64, root: &str) -> u128 {
    if root == "spu_lslr" {
        // The validation machine starts with a full 256 KiB local store.
        return 0x3ffff;
    }
    let low = u128::from(mix(seed, root, 1));
    let high = u128::from(mix(seed, root, 2));
    let register_mask = if root == "dit" {
        u128::from(crate::ir::AARCH64_DIT_BIT_MASK)
    } else {
        mask(root_bits(root))
    };
    ((high << 64) | low) & register_mask
}

pub fn initial_segment(seed: u64, segment: &str) -> u128 {
    u128::from(mix(seed, segment, 3))
}

pub fn initial_flags(seed: u64) -> FlagsValue {
    let bits = mix(seed, "flags", 4);
    let bit = |index: u32| (bits >> index) & 1 == 1;
    FlagsValue::x86(bit(0), bit(1), bit(2), bit(3), bit(4), bit(5))
}

pub fn initial_nzcv(seed: u64) -> FlagsValue {
    let bits = mix(seed, "nzcv", 5);
    let bit = |index: u32| (bits >> index) & 1 == 1;
    FlagsValue::nzcv(bit(0), bit(1), bit(2), bit(3))
}

pub fn initial_direction(seed: u64) -> u128 {
    u128::from(mix(seed, "df", 6) & 1)
}

fn initial_byte(seed: u64, address: u64) -> u8 {
    let mut z = seed ^ address.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as u8
}

/// A runtime value of a tracked variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V {
    Int(Scalar),
    Flags(FlagsValue),
    /// A memory state, named by a version counter.
    Mem(u32),
    Tuple(Vec<V>),
}

impl V {
    fn int(&self) -> Result<Scalar, Unmodeled> {
        match self {
            Self::Int(value) => Ok(*value),
            other => unmodeled(format!("expected an integer, found {other:?}")),
        }
    }

    fn flags(&self) -> Result<FlagsValue, Unmodeled> {
        match self {
            Self::Flags(value) => Ok(*value),
            other => unmodeled(format!("expected a flag tuple, found {other:?}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Store {
        address: u64,
        bits: u16,
        value: Scalar,
    },
    Call {
        instruction: u64,
        target: Scalar,
        /// Candidate argument registers and their values before the call.
        args: Vec<(String, Scalar)>,
    },
    Aarch64DitWrite {
        instruction: u64,
        value: Scalar,
    },
    /// An instruction whose effect is not modeled ran.
    Opaque {
        instruction: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    StepLimit,
    PoisonBranch,
    PoisonAddress,
    Fault,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Exit {
    Return {
        target: Option<Scalar>,
        stack_pop_bytes: u16,
    },
    IndirectJump {
        target: Scalar,
    },
    /// Control left the recovered blocks for a known address.
    Leave {
        target: u64,
    },
    /// The continuation is not determined by the last instruction.
    Unresolved,
    Trap,
    Stop(StopReason),
}

/// Plain stores whose bytes `Machine` remembers, so that a load the text
/// reads after them can be told whether they changed what it reads.
const MAX_LOGGED_WRITES: usize = 4_096;

/// Concrete machine state for the IR's tracked variables.
#[derive(Debug, Clone)]
pub struct Machine {
    seed: u64,
    registers: BTreeMap<String, Scalar>,
    /// Every register without an explicit value is poison.
    registers_clobbered: bool,
    /// Calls so far: a register without an explicit value is poison unless
    /// every one of these conventions preserves it.
    conventions: Vec<CallConvention>,
    /// The IR schema of the instructions, which decides whether a PowerPC
    /// call keeps `cr2` to `cr4`.
    schema: u32,
    segments: BTreeMap<String, Scalar>,
    segments_clobbered: bool,
    flags: FlagsValue,
    nzcv: FlagsValue,
    direction: Scalar,
    memory: HashMap<u64, Option<u8>>,
    memory_clobbered: bool,
    memory_version: u32,
    /// The bytes each recent plain store wrote: `(version after it, address,
    /// bytes)`, oldest first. A memory version missing here was made by
    /// something else, or is older than the log keeps.
    writes: VecDeque<(u32, u64, u64)>,
    /// Read-only bytes of the image, sorted by address: what memory holds
    /// where nothing has stored, even after a call. Jump tables a switch
    /// was recovered from are served from here.
    image: Vec<(u64, u8)>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Register(String),
    Segment(String),
    Flags,
    Nzcv,
    Direction,
    Memory,
}

/// Writes of one instruction, computed from the state before it.
#[derive(Debug, Default)]
struct Staged {
    registers: Vec<(String, Scalar)>,
    flags: Option<FlagsValue>,
    nzcv: Option<FlagsValue>,
    direction: Option<Scalar>,
    bytes: Vec<(u64, Option<u8>)>,
    written: Vec<(Key, usize)>,
    conflict: bool,
    stop: Option<StopReason>,
    events: Vec<Event>,
    controls: Vec<Control>,
    opaque: bool,
    bounded: Vec<Key>,
}

impl Staged {
    fn mark(&mut self, key: Key, effect: usize) {
        if self
            .written
            .iter()
            .any(|(written, by)| *written == key && *by != effect)
        {
            self.conflict = true;
        }
        if !self
            .written
            .iter()
            .any(|(written, by)| *written == key && *by == effect)
        {
            self.written.push((key, effect));
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Control {
    Jump(u64),
    Conditional { taken: Option<bool>, target: u64 },
    Indirect(Scalar),
    Return { target: Option<Scalar>, pop: u16 },
    Trap,
}

/// How an instruction leaves state the IR does not model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unknowns {
    None,
    All,
    Call(CallConvention),
    Bounded,
}

impl Machine {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            registers: BTreeMap::new(),
            registers_clobbered: false,
            conventions: Vec::new(),
            schema: 0,
            segments: BTreeMap::new(),
            segments_clobbered: false,
            flags: initial_flags(seed),
            nzcv: initial_nzcv(seed),
            direction: Some(initial_direction(seed)),
            memory: HashMap::new(),
            memory_clobbered: false,
            memory_version: 0,
            writes: VecDeque::new(),
            image: Vec::new(),
        }
    }

    /// This machine with `image` as read-only memory, by address.
    pub fn with_image(mut self, image: &[(u64, u8)]) -> Self {
        let mut image = image.to_vec();
        image.sort_unstable();
        image.dedup_by_key(|(address, _)| *address);
        self.image = image;
        self
    }

    fn image_byte(&self, address: u64) -> Option<u8> {
        self.image
            .binary_search_by_key(&address, |&(at, _)| at)
            .ok()
            .map(|index| self.image[index].1)
    }

    /// A machine whose registers and flags are all poison until set. Its
    /// memory still starts from the seed.
    fn scratch(seed: u64) -> Self {
        Self {
            registers_clobbered: true,
            segments_clobbered: true,
            flags: FlagsValue::default(),
            nzcv: FlagsValue::default(),
            direction: None,
            ..Self::new(seed)
        }
    }

    fn call_keeps(&self, convention: CallConvention, root: &str) -> bool {
        convention.preserves_register(root)
            || crate::power_ir::call_keeps_condition(convention, self.schema, root)
    }

    pub fn register(&self, root: &str) -> Scalar {
        if let Some(value) = self.registers.get(root) {
            return *value;
        }
        if self.registers_clobbered
            || self
                .conventions
                .iter()
                .any(|convention| !self.call_keeps(*convention, root))
        {
            None
        } else {
            Some(initial_register(self.seed, root))
        }
    }

    fn segment(&self, segment: &str) -> Scalar {
        if let Some(value) = self.segments.get(segment) {
            return *value;
        }
        if self.segments_clobbered
            || self
                .conventions
                .iter()
                .any(|convention| !convention.preserves_segment_base(segment))
        {
            None
        } else {
            Some(initial_segment(self.seed, segment))
        }
    }

    pub fn variable(&self, variable: &Variable) -> V {
        match variable {
            Variable::Register { root } => V::Int(self.register(root)),
            Variable::SegmentBase { segment } => V::Int(self.segment(segment)),
            Variable::Flags => V::Flags(self.flags),
            Variable::Nzcv => V::Flags(self.nzcv),
            Variable::Memory => V::Mem(self.memory_version),
            Variable::DirectionFlag => V::Int(self.direction),
        }
    }

    fn set_variable(&mut self, variable: &Variable, value: &V) -> Result<(), Unmodeled> {
        match variable {
            Variable::Register { root } => {
                self.registers.insert(root.clone(), value.int()?);
            }
            Variable::SegmentBase { segment } => {
                self.segments.insert(segment.clone(), value.int()?);
            }
            Variable::Flags => self.flags = value.flags()?,
            Variable::Nzcv => self.nzcv = value.flags()?,
            Variable::DirectionFlag => self.direction = value.int()?,
            Variable::Memory => {}
        }
        Ok(())
    }

    pub fn load(&self, address: u64, bits: u16) -> Scalar {
        let mut value = 0u128;
        for index in 0..u64::from(bits / 8) {
            let byte = match self.memory.get(&address.wrapping_add(index)) {
                Some(byte) => (*byte)?,
                None => match self.image_byte(address.wrapping_add(index)) {
                    Some(byte) => byte,
                    None if self.memory_clobbered => return None,
                    None => initial_byte(self.seed, address.wrapping_add(index)),
                },
            };
            value |= u128::from(byte) << (index * 8);
        }
        Some(value)
    }

    fn store(&mut self, address: u64, bits: u16, value: Scalar) {
        for (address, byte) in store_bytes(address, bits, value) {
            self.memory.insert(address, byte);
        }
        self.memory_version += 1;
        if self.writes.len() >= MAX_LOGGED_WRITES {
            // The oldest version then leaves the log: a load reading it, or
            // anything older, fails the strict check.
            self.writes.pop_front();
        }
        self.writes
            .push_back((self.memory_version, address, u64::from(bits.div_ceil(8))));
    }

    /// Whether memory now holds what it held at `version` in the `bytes`
    /// bytes at `address`: every version since was made by a plain store
    /// that wrote none of them. With no address (the evaluator does not
    /// know it, so the load reads poison either way), every version since
    /// must still be a logged plain store: nothing else, such as a call or
    /// a store to an unknown address, may have come between.
    fn unchanged_since(&self, version: u32, read: Option<(u64, u64)>) -> bool {
        if version > self.memory_version {
            return false;
        }
        let mut later = 0u32;
        // The log is in version order: only its tail is newer.
        for &(at, start, len) in self.writes.iter().rev() {
            if at <= version {
                break;
            }
            later += 1;
            if let Some((address, bytes)) = read {
                // Both ranges wrap at the end of the address space.
                let gap = start.wrapping_sub(address);
                if gap < bytes || (gap != 0 && gap.wrapping_neg() < len) {
                    return false;
                }
            }
        }
        later == self.memory_version - version
    }

    fn clobber_memory(&mut self) {
        self.memory.clear();
        self.memory_clobbered = true;
        self.memory_version += 1;
    }

    fn slice(&self, slice: &RegisterSlice) -> Result<Scalar, Unmodeled> {
        let root = root_bits(&slice.root);
        if slice.bits == 0 || u16::from(slice.low_bit) + u16::from(slice.bits) > root {
            return unmodeled("register slice outside its root");
        }
        Ok(self
            .register(&slice.root)
            .map(|value| (value >> slice.low_bit) & mask(u16::from(slice.bits))))
    }

    fn address(&self, address: &EffectiveAddress) -> Result<Scalar, Unmodeled> {
        if !matches!(address.address_bits, 16 | 32 | 64) {
            return unmodeled("effective address width");
        }
        let bits = u16::from(address.address_bits);
        let offset = match address.absolute {
            Some(absolute) => Some(u128::from(absolute)),
            None => {
                let base = match &address.base {
                    Some(slice) => self.slice(slice)?,
                    None => Some(0),
                };
                let index = match &address.index {
                    Some(slice) => self.slice(slice)?.map(|value| {
                        if address.index_signed {
                            signed(value, u16::from(slice.bits)) as u128
                        } else {
                            value
                        }
                    }),
                    None => Some(0),
                };
                match (base, index) {
                    (Some(base), Some(index)) => Some(
                        base.wrapping_add(index.wrapping_mul(u128::from(address.scale)))
                            .wrapping_add(address.displacement as i128 as u128),
                    ),
                    _ => None,
                }
            }
        };
        let offset = offset.map(|offset| offset & mask(bits));
        Ok(match &address.segment {
            None => offset,
            Some(segment) => {
                let linear = u16::from(address.linear_bits.unwrap_or(64));
                if !matches!(linear, 16 | 32 | 64) {
                    return unmodeled("linear address width");
                }
                match (self.segment(segment), offset) {
                    (Some(base), Some(offset)) => Some(base.wrapping_add(offset) & mask(linear)),
                    _ => None,
                }
            }
        })
    }

    fn value_bits(value: &Value) -> Result<u16, Unmodeled> {
        Ok(match value {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => u16::from(slice.bits),
                Location::Memory { bits, .. } => *bits,
            },
            Value::Constant { bits, .. }
            | Value::Address { bits, .. }
            | Value::Extend { bits, .. }
            | Value::Binary { bits, .. }
            | Value::ByteSwap { bits, .. }
            | Value::CountLeadingZeros { bits, .. }
            | Value::RepeatLane { bits, .. }
            | Value::PackedShiftLeft { bits, .. }
            | Value::Select { bits, .. } => *bits,
            Value::MultiplyHigh { .. } => 64,
            Value::MipsDivide { .. } => 32,
            Value::Aarch64Aes { .. } => 128,
            Value::Aarch64Intrinsic { op, .. } => op.result_bits(),
            Value::PowerVector { op, .. } => op.result_bits(),
            Value::PackedBinary {
                op: PackedBinaryOp::CompareEqual | PackedBinaryOp::AddPairs,
                bits,
                ..
            } => *bits,
            other => return unmodeled(value_name(other)),
        })
    }

    pub fn value(&self, value: &Value) -> Result<Scalar, Unmodeled> {
        self.value_at(value, 0)
    }

    fn value_at(&self, value: &Value, depth: usize) -> Result<Scalar, Unmodeled> {
        if depth > 64 {
            return unmodeled("value nesting");
        }
        let width = Self::value_bits(value)?;
        if width == 0 || width > 128 {
            return unmodeled("value width");
        }
        Ok(match value {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => self.slice(slice)?,
                Location::Memory { address, bits } => {
                    if *bits % 8 != 0 {
                        return unmodeled("load width");
                    }
                    match self.address(address)? {
                        Some(address) => self.load(address as u64, *bits),
                        None => None,
                    }
                }
            },
            Value::Constant { value, bits } => Some(u128::from(*value) & mask(*bits)),
            Value::Address { address, bits } => {
                self.address(address)?.map(|value| value & mask(*bits))
            }
            Value::Extend {
                value: inner,
                bits,
                signed: sign,
            } => {
                let inner_bits = Self::value_bits(inner)?;
                self.value_at(inner, depth + 1)?.map(|value| {
                    if *sign {
                        signed(value, inner_bits) as u128 & mask(*bits)
                    } else {
                        value & mask(*bits)
                    }
                })
            }
            Value::Binary {
                op,
                left,
                right,
                bits,
            } => {
                // The IR defines narrower inputs as zero-extended. A wider
                // left operand of a shift or rotate is not defined by it.
                if Self::value_bits(left)? > *bits && right_is_count(*op) {
                    return unmodeled("shifted operand wider than the result");
                }
                let left = self.value_at(left, depth + 1)?;
                let right = self.value_at(right, depth + 1)?;
                match (left, right) {
                    (Some(left), Some(right)) => Some(binary(*op, left, right, *bits)),
                    _ => None,
                }
            }
            Value::Select {
                condition: code,
                when_true,
                when_false,
                bits,
            } => {
                let choose_true = match code {
                    SelectCondition::X86 { code } => match X86Cc::parse(code) {
                        Some(cc) => condition(CondCode::X86(cc), &self.flags),
                        None => return unmodeled("x86 condition code"),
                    },
                    SelectCondition::Aarch64 { code } => {
                        condition(CondCode::Aarch64(*code), &self.nzcv)
                    }
                    SelectCondition::Arm32 { code } => {
                        condition(CondCode::Arm32(*code), &self.nzcv)
                    }
                    SelectCondition::R5900 {
                        register: 0,
                        nonzero,
                    } => Ok(Some(!*nonzero)),
                    SelectCondition::R5900 { register, nonzero } if *register < 32 => self
                        .slice(&r5900_gpr_slice(*register, 64))
                        .map(|value| value.map(|value| (value != 0) == *nonzero)),
                    SelectCondition::R5900 { .. } => unmodeled("R5900 select register"),
                    SelectCondition::Compare {
                        predicate,
                        operands,
                    } => {
                        let bits = Self::value_bits(&operands[0])?;
                        let left = self.value_at(&operands[0], depth + 1)?;
                        let right = self.value_at(&operands[1], depth + 1)?;
                        Ok(left
                            .zip(right)
                            .map(|(a, b)| compare_predicate_bits(*predicate, a, b, bits)))
                    }
                };
                let when_true = self.value_at(when_true, depth + 1)?;
                let when_false = self.value_at(when_false, depth + 1)?;
                match choose_true? {
                    Some(true) => when_true.map(|value| value & mask(*bits)),
                    Some(false) => when_false.map(|value| value & mask(*bits)),
                    None => None,
                }
            }
            Value::ByteSwap {
                value: inner,
                bits,
                lane_bits,
            } => match self.value_at(inner, depth + 1)? {
                Some(value) => Some(byte_swap(value, *bits, *lane_bits)?),
                None => None,
            },
            Value::CountLeadingZeros { value: inner, bits } => {
                self.value_at(inner, depth + 1)?.map(|value| {
                    let value = value & mask(*bits);
                    u128::from(value.leading_zeros()) - (128 - u128::from(*bits))
                })
            }
            Value::MultiplyHigh {
                left,
                right,
                signed: sign,
            } => {
                if Self::value_bits(left)? != 64 || Self::value_bits(right)? != 64 {
                    return unmodeled("multiply high operand width");
                }
                match (
                    self.value_at(left, depth + 1)?,
                    self.value_at(right, depth + 1)?,
                ) {
                    (Some(left), Some(right)) => Some(multiply_high(left, right, *sign)),
                    _ => None,
                }
            }
            Value::MipsDivide {
                left,
                right,
                signed,
                remainder,
            } => {
                if Self::value_bits(left)? != 32 || Self::value_bits(right)? != 32 {
                    return unmodeled("MIPS divide operand width");
                }
                match (
                    self.value_at(left, depth + 1)?,
                    self.value_at(right, depth + 1)?,
                ) {
                    (Some(left), Some(right)) => mips_divide(left, right, *signed, *remainder),
                    _ => None,
                }
            }
            Value::RepeatLane {
                value: inner,
                bits,
                lane_bits,
            } => match self.value_at(inner, depth + 1)? {
                Some(value) => Some(repeat_lane(value, *bits, *lane_bits)?),
                None => None,
            },
            Value::PackedShiftLeft {
                value: inner,
                bits,
                lane_bits,
                amount,
            } => match self.value_at(inner, depth + 1)? {
                Some(value) => Some(packed_shift_left(value, *bits, *lane_bits, *amount)?),
                None => None,
            },
            Value::Aarch64Intrinsic { op, operands } => {
                let widths = op.operand_bits();
                if operands.len() != widths.len() {
                    return unmodeled("AArch64 intrinsic operands");
                }
                let mut values = Vec::with_capacity(operands.len());
                for (operand, width) in operands.iter().zip(widths) {
                    values.push((self.value_at(operand, depth + 1)?, width));
                }
                aarch64_intrinsic(*op, &values)?
            }
            Value::Aarch64Aes {
                op,
                state,
                round_key,
            } => {
                if !op.valid_inputs(state, round_key.as_deref()) {
                    return unmodeled("AArch64 AES register operands");
                }
                let state = (self.slice(state)?, 128);
                if let Some(round_key) = round_key {
                    aarch64_aes(*op, &[state, (self.slice(round_key)?, 128)], width)?
                } else {
                    aarch64_aes(*op, &[state], width)?
                }
            }
            Value::PackedBinary {
                op: op @ (PackedBinaryOp::CompareEqual | PackedBinaryOp::AddPairs),
                left,
                right,
                bits,
                lane_bits,
            } => packed_compare_add(
                *op,
                &[
                    (self.value_at(left, depth + 1)?, Self::value_bits(left)?),
                    (self.value_at(right, depth + 1)?, Self::value_bits(right)?),
                ],
                *bits,
                *lane_bits,
            )?,
            other => return unmodeled(value_name(other)),
        })
    }

    fn stage_register(
        &self,
        staged: &mut Staged,
        effect: usize,
        slice: &RegisterSlice,
        value: Scalar,
        zero_upper: bool,
    ) -> Result<(), Unmodeled> {
        let root = root_bits(&slice.root);
        let bits = u16::from(slice.bits);
        if bits == 0 || u16::from(slice.low_bit) + bits > root {
            return unmodeled("register slice outside its root");
        }
        let full = slice.low_bit == 0 && bits == root;
        let new = if full {
            value.map(|value| value & mask(root))
        } else if zero_upper {
            if slice.low_bit != 0 {
                return unmodeled("upper-clearing write to an offset slice");
            }
            value.map(|value| value & mask(bits))
        } else {
            match (self.register(&slice.root), value) {
                (Some(old), Some(value)) => {
                    let field = mask(bits) << slice.low_bit;
                    Some((old & !field) | ((value & mask(bits)) << slice.low_bit))
                }
                _ => None,
            }
        };
        staged.mark(Key::Register(slice.root.as_str().to_owned()), effect);
        staged.registers.push((slice.root.as_str().to_owned(), new));
        Ok(())
    }

    fn stage_store(
        &self,
        staged: &mut Staged,
        effect: usize,
        address: Scalar,
        bits: u16,
        value: Scalar,
    ) -> Result<(), Unmodeled> {
        if bits == 0 || bits % 8 != 0 || bits > 128 {
            return unmodeled("store width");
        }
        staged.mark(Key::Memory, effect);
        let Some(address) = address else {
            staged.stop.get_or_insert(StopReason::PoisonAddress);
            return Ok(());
        };
        let address = address as u64;
        staged.bytes.extend(store_bytes(address, bits, value));
        staged.events.push(Event::Store {
            address,
            bits,
            value: value.map(|value| value & mask(bits)),
        });
        Ok(())
    }

    fn stage_write(
        &self,
        staged: &mut Staged,
        effect: usize,
        destination: &Location,
        value: Scalar,
        zero_upper: bool,
    ) -> Result<(), Unmodeled> {
        match destination {
            Location::Register { slice } => {
                self.stage_register(staged, effect, slice, value, zero_upper)
            }
            Location::Memory { address, bits } => {
                self.stage_store(staged, effect, self.address(address)?, *bits, value)
            }
        }
    }

    fn target(&self, target: &ControlTarget) -> Result<Scalar, Unmodeled> {
        match target {
            ControlTarget::Direct { address } => Ok(Some(u128::from(*address))),
            ControlTarget::Indirect { value } => self.value(value),
        }
    }

    /// Evaluate one effect against this (pre-instruction) state.
    fn stage(
        &self,
        instruction: &InstructionIr,
        index: usize,
        effect: &Effect,
        staged: &mut Staged,
        schema_version: u32,
    ) -> Result<(), Unmodeled> {
        match effect {
            Effect::Nop
            | Effect::X86Endbranch
            | Effect::Aarch64Bti { .. }
            | Effect::X86Lock
            | Effect::MipsDelaySlot { .. } => {}
            Effect::Write {
                destination,
                value,
                zero_extend_upper,
            } => {
                let value = self.value(value)?;
                if let Location::Register { slice } = destination
                    && slice.root == "dit"
                {
                    if slice.low_bit != 0
                        || slice.bits != 64
                        || value.is_some_and(|value| {
                            value & !u128::from(crate::ir::AARCH64_DIT_BIT_MASK) != 0
                        })
                    {
                        return unmodeled("malformed AArch64 DIT write");
                    }
                    staged.events.push(Event::Aarch64DitWrite {
                        instruction: instruction.address,
                        value,
                    });
                }
                self.stage_write(staged, index, destination, value, *zero_extend_upper)?;
            }
            Effect::StorePair {
                address,
                element_bits,
                first,
                second,
            } => {
                let base = self.address(address)?;
                let wrap = mask(u16::from(address.address_bits));
                let step = u128::from(*element_bits / 8);
                let (first, second) = (self.value(first)?, self.value(second)?);
                self.stage_store(staged, index, base, *element_bits, first)?;
                let next = base.map(|base| base.wrapping_add(step) & wrap);
                self.stage_store(staged, index, next, *element_bits, second)?;
            }
            Effect::SpuLocalStoreQuadword {
                address,
                lanes,
                store,
            } => {
                let base = self.value(address)?;
                if base.is_some_and(|address| address & !0x3fff0 != 0) {
                    return unmodeled("SPU quadword address outside aligned local store");
                }
                for (word, lane) in lanes.iter().enumerate() {
                    let at = base.map(|base| base + 4 * word as u128);
                    // The evaluator's scalar memory layout is little-endian.
                    let big_endian_word = |value: u128| u128::from((value as u32).swap_bytes());
                    if *store {
                        let value = self.slice(lane)?.map(big_endian_word);
                        self.stage_store(staged, index, at, 32, value)?;
                    } else {
                        let value = at.and_then(|at| self.load(at as u64, 32));
                        self.stage_register(
                            staged,
                            index,
                            lane,
                            value.map(big_endian_word),
                            false,
                        )?;
                    }
                }
            }
            Effect::R5900Quadword {
                address,
                register,
                store,
            } => {
                if schema_version < crate::ir::R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION
                    || *register >= 32
                    || !crate::ir::r5900_quadword_address_valid(address)
                {
                    return unmodeled("malformed R5900 quadword transfer");
                }
                let at = self.value(address)?;
                if *store {
                    let value = if *register == 0 {
                        Some(0)
                    } else {
                        self.slice(&r5900_gpr_slice(*register, 128))?
                    };
                    self.stage_store(staged, index, at, 128, value)?;
                } else {
                    let value = at.and_then(|at| self.load(at as u64, 128));
                    if *register != 0 {
                        self.stage_register(
                            staged,
                            index,
                            &r5900_gpr_slice(*register, 128),
                            value,
                            false,
                        )?;
                    }
                }
            }
            Effect::R5900Float {
                op,
                destination,
                sources,
            } => {
                let mut evaluated = Vec::with_capacity(sources.len());
                let mut all_known = true;
                for source in sources {
                    match self.value(source)? {
                        Some(v) => evaluated.push(v as u32),
                        None => {
                            all_known = false;
                            break;
                        }
                    }
                }
                let result = if all_known {
                    op.eval(&evaluated).map(u128::from)
                } else {
                    None
                };
                self.stage_register(staged, index, destination, result, false)?;
            }
            Effect::R5900Unaligned {
                op,
                address,
                register,
            } => {
                if *register >= 32 || address.address_bits != 32 {
                    return unmodeled("malformed R5900 unaligned transfer");
                }
                let ea = self.address(address)?;
                let width: usize = if op.is_64() { 8 } else { 4 };
                if op.is_store() {
                    let source = if *register == 0 {
                        Some(0_u64)
                    } else {
                        self.slice(&r5900_gpr_slice(*register, 64))?
                            .map(|v| v as u64)
                    };
                    if let Some(ea) = ea {
                        let ea = (ea as u32) as u64;
                        let k = (ea & (width as u64 - 1)) as usize;
                        let aligned = ea & !(width as u64 - 1);
                        let reg_bytes = source.map(u64::to_le_bytes);
                        if op.is_left() {
                            let count = k + 1;
                            for i in 0..count {
                                let byte = reg_bytes.map(|b| u128::from(b[width - count + i]));
                                self.stage_store(
                                    staged,
                                    index,
                                    Some(u128::from(aligned + i as u64)),
                                    8,
                                    byte,
                                )?;
                            }
                        } else {
                            let count = width - k;
                            for i in 0..count {
                                let byte = reg_bytes.map(|b| u128::from(b[i]));
                                self.stage_store(
                                    staged,
                                    index,
                                    Some(u128::from(ea + i as u64)),
                                    8,
                                    byte,
                                )?;
                            }
                        }
                    } else {
                        self.stage_store(staged, index, None, (width * 8) as u16, None)?;
                    }
                } else if *register != 0 {
                    let prev = self
                        .slice(&r5900_gpr_slice(*register, 64))?
                        .map(|v| v as u64);
                    let result = match (ea, prev) {
                        (Some(ea), Some(prev)) => {
                            let ea = (ea as u32) as u64;
                            let k = (ea & (width as u64 - 1)) as usize;
                            let aligned = ea & !(width as u64 - 1);
                            let mut bytes = prev.to_le_bytes();
                            let mut ok = true;
                            if op.is_left() {
                                let count = k + 1;
                                for i in 0..count {
                                    match self.load(aligned + i as u64, 8) {
                                        Some(b) => bytes[width - count + i] = b as u8,
                                        None => {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                            } else {
                                let count = width - k;
                                for i in 0..count {
                                    match self.load(ea + i as u64, 8) {
                                        Some(b) => bytes[i] = b as u8,
                                        None => {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            ok.then(|| {
                                let merged = u64::from_le_bytes(bytes);
                                let final_val = if !op.is_64() && (op.is_left() || k == 0) {
                                    (merged as u32 as i32 as i64) as u64
                                } else {
                                    merged
                                };
                                u128::from(final_val)
                            })
                        }
                        _ => None,
                    };
                    self.stage_register(
                        staged,
                        index,
                        &r5900_gpr_slice(*register, 64),
                        result,
                        false,
                    )?;
                }
            }
            Effect::StoreWords32 { address, values } => {
                if address.address_bits != 32 {
                    return unmodeled("word store address width");
                }
                let base = self.address(address)?;
                for (word, value) in values.iter().enumerate() {
                    let value = self.value(value)?;
                    let at = base.map(|base| base.wrapping_add(4 * word as u128) & mask(32));
                    self.stage_store(staged, index, at, 32, value)?;
                }
            }
            Effect::DiscardLoad { address, .. } => {
                self.address(address)?;
            }
            Effect::Flags {
                op,
                rule,
                left,
                right,
                bits,
            } => {
                let nzcv = rule.uses_nzcv();
                let previous = if nzcv { &self.nzcv } else { &self.flags };
                let result = flags(
                    *rule,
                    *op,
                    self.value(left)?,
                    self.value(right)?,
                    *bits,
                    rule.reads_previous().then_some(previous),
                )?;
                if nzcv {
                    staged.mark(Key::Nzcv, index);
                    staged.nzcv = Some(result);
                } else {
                    staged.mark(Key::Flags, index);
                    staged.flags = Some(result);
                }
            }
            Effect::Arm32GuardedFlags {
                condition: code,
                op,
                rule,
                left,
                right,
                bits,
            } => {
                if !rule.is_arm32() {
                    return unmodeled("guarded flag rule");
                }
                let computed = flags(
                    *rule,
                    *op,
                    self.value(left)?,
                    self.value(right)?,
                    *bits,
                    rule.reads_previous().then_some(&self.nzcv),
                )?;
                staged.mark(Key::Nzcv, index);
                staged.nzcv = Some(match condition(CondCode::Arm32(*code), &self.nzcv)? {
                    Some(true) => computed,
                    Some(false) => self.nzcv,
                    None => FlagsValue::default(),
                });
            }
            Effect::X86FlagUpdate { flag, update } => match flag {
                X86Flag::Carry => {
                    let carry = match update {
                        X86BitUpdate::Set => Some(true),
                        X86BitUpdate::Reset => Some(false),
                        X86BitUpdate::Complement => self.flags.cf.map(|carry| !carry),
                    };
                    staged.mark(Key::Flags, index);
                    staged.flags = Some(FlagsValue {
                        cf: carry,
                        ..self.flags
                    });
                }
                X86Flag::Direction => {
                    staged.mark(Key::Direction, index);
                    staged.direction = Some(match update {
                        X86BitUpdate::Set => Some(1),
                        X86BitUpdate::Reset => Some(0),
                        X86BitUpdate::Complement => self.direction.map(|value| value ^ 1),
                    });
                }
            },
            Effect::X86WideMultiply {
                multiplier,
                bits,
                signed: sign,
            } => {
                if !matches!(bits, 8 | 16 | 32 | 64) {
                    return unmodeled("wide multiply width");
                }
                let bits = *bits;
                let rax = self.register("rax");
                let multiplier = self.value(multiplier)?;
                let old_rdx = self.register("rdx");
                staged.mark(Key::Register("rax".to_owned()), index);
                if bits != 8 {
                    staged.mark(Key::Register("rdx".to_owned()), index);
                }
                staged.mark(Key::Flags, index);
                let product = match (rax, multiplier) {
                    (Some(rax), Some(multiplier)) => Some(if *sign {
                        signed(rax, bits).wrapping_mul(signed(multiplier, bits)) as u128
                    } else {
                        (rax & mask(bits)) * (multiplier & mask(bits))
                    }),
                    _ => None,
                };
                let low = product.map(|product| product & mask(bits));
                let high = product.map(|product| (product >> bits) & mask(bits));
                let overflow = product.map(|product| {
                    if *sign {
                        signed(product, bits) != product as i128
                    } else {
                        product >> bits != 0
                    }
                });
                staged.flags = Some(FlagsValue {
                    cf: overflow,
                    of: overflow,
                    ..FlagsValue::default()
                });
                let merge = |old: Scalar, new: Scalar, width: u16| match (old, new) {
                    (Some(old), Some(new)) => Some((old & !mask(width)) | new),
                    _ => None,
                };
                match bits {
                    8 => {
                        let ax = match (low, high) {
                            (Some(low), Some(high)) => Some(low | (high << 8)),
                            _ => None,
                        };
                        staged
                            .registers
                            .push(("rax".to_owned(), merge(rax, ax, 16)));
                    }
                    16 => {
                        staged
                            .registers
                            .push(("rax".to_owned(), merge(rax, low, 16)));
                        staged
                            .registers
                            .push(("rdx".to_owned(), merge(old_rdx, high, 16)));
                    }
                    32 => {
                        staged.registers.push(("rax".to_owned(), low));
                        staged.registers.push(("rdx".to_owned(), high));
                    }
                    _ => {
                        staged.registers.push(("rax".to_owned(), low));
                        staged.registers.push(("rdx".to_owned(), high));
                    }
                }
            }
            Effect::Branch {
                target,
                condition: code,
            } => {
                let control = match (target, code) {
                    (ControlTarget::Direct { address }, None) => Control::Jump(*address),
                    (ControlTarget::Direct { address }, Some(code)) => {
                        let Some(cc) = X86Cc::parse(code) else {
                            return unmodeled("x86 condition code");
                        };
                        Control::Conditional {
                            taken: condition(CondCode::X86(cc), &self.flags)?,
                            target: *address,
                        }
                    }
                    (ControlTarget::Indirect { value }, None) => {
                        Control::Indirect(self.value(value)?)
                    }
                    (ControlTarget::Indirect { .. }, Some(_)) => {
                        return unmodeled("conditional indirect branch");
                    }
                };
                staged.controls.push(control);
            }
            Effect::Aarch64Branch {
                target,
                condition: test,
            } => {
                let taken = match test {
                    Aarch64Condition::Nzcv { code } => {
                        condition(CondCode::Aarch64(*code), &self.nzcv)?
                    }
                    Aarch64Condition::Zero { value, negate } => {
                        self.value(value)?.map(|value| (value == 0) != *negate)
                    }
                    Aarch64Condition::Bit { value, bit, set } => self
                        .value(value)?
                        .map(|value| ((value >> bit) & 1 == 1) == *set),
                };
                staged.controls.push(Control::Conditional {
                    taken,
                    target: *target,
                });
            }
            Effect::Arm32Branch {
                target,
                condition: test,
            } => {
                let taken = match test {
                    Arm32Condition::Nzcv { code } => condition(CondCode::Arm32(*code), &self.nzcv)?,
                    Arm32Condition::Zero { value, negate } => {
                        self.value(value)?.map(|value| (value == 0) != *negate)
                    }
                };
                staged.controls.push(Control::Conditional {
                    taken,
                    target: *target,
                });
            }
            Effect::MipsBranch {
                target,
                predicate,
                left,
                right,
            } => {
                use crate::ir::MipsPredicate;
                let taken = self.value(left)?.zip(self.value(right)?).map(|(a, b)| {
                    let (a, b) = (a as u32 as i32, b as u32 as i32);
                    match predicate {
                        MipsPredicate::Eq => a == b,
                        MipsPredicate::Ne => a != b,
                        MipsPredicate::Lt => a < b,
                        MipsPredicate::Ge => a >= b,
                        MipsPredicate::Le => a <= b,
                        MipsPredicate::Gt => a > b,
                        MipsPredicate::Ltu => (a as u32) < (b as u32),
                        MipsPredicate::Geu => (a as u32) >= (b as u32),
                    }
                });
                staged.controls.push(Control::Conditional {
                    taken,
                    target: *target,
                });
            }
            Effect::RiscvBranch {
                target,
                predicate,
                left,
                right,
            } => {
                // RISC-V compares whole 64-bit registers; PowerPC also
                // compares 32-bit values, whose signed order is their own.
                let bits = Self::value_bits(left)?;
                let taken = self
                    .value(left)?
                    .zip(self.value(right)?)
                    .map(|(a, b)| compare_predicate_bits(*predicate, a, b, bits));
                staged.controls.push(Control::Conditional {
                    taken,
                    target: *target,
                });
            }
            Effect::X86CountBranch {
                target,
                counter,
                decrement,
                zero_flag,
            } => {
                let bits = u16::from(counter.bits);
                let value = self.slice(counter)?;
                let taken = if *decrement {
                    let nonzero = value.map(|value| value.wrapping_sub(1) & mask(bits) != 0);
                    match (nonzero, zero_flag) {
                        (nonzero, None) => nonzero,
                        // Poison in either input poisons the condition.
                        (Some(nonzero), Some(expected)) => {
                            self.flags.zf.map(|zf| nonzero && zf == *expected)
                        }
                        (None, Some(_)) => None,
                    }
                } else {
                    value.map(|value| value == 0)
                };
                staged.controls.push(Control::Conditional {
                    taken,
                    target: *target,
                });
            }
            Effect::Call { target } => {
                staged.events.push(Event::Call {
                    instruction: instruction.address,
                    target: self.target(target)?,
                    args: Vec::new(),
                });
            }
            Effect::AbiCall {
                target, convention, ..
            } => {
                let after_slot = *convention == CallConvention::MipsO32
                    && crate::ir::mips_o32_delay_call(instruction);
                let scalar_result = super::ssa_build::integer_return_register(*convention);
                let carried_result = scalar_result.iter().filter(|root| {
                    *convention != CallConvention::MipsO32
                        && *convention != CallConvention::R5900Eabi64
                        && !convention.input_registers().contains(root)
                });
                // The Microsoft x64 convention passes floating-point
                // arguments in XMM0 to XMM3 (semantic row 73 shows them),
                // and R5900 / schema-61+ PowerPC observe touched float args.
                let float_arguments: &[&str] = if *convention == CallConvention::MicrosoftX64 {
                    &super::ssa_build::MICROSOFT_X64_FLOAT_ARGUMENTS
                } else {
                    super::ssa_build::console_float_arguments(*convention, schema_version)
                };
                let args = if *convention == CallConvention::MipsO32 && !after_slot {
                    Vec::new()
                } else {
                    convention
                        .input_registers()
                        .iter()
                        .chain(carried_result)
                        .chain(float_arguments)
                        .chain(super::ssa_build::console_vector_arguments(*convention))
                        .map(|root| {
                            let value = if after_slot {
                                staged
                                    .registers
                                    .iter()
                                    .find(|(written, _)| written == *root)
                                    .map_or_else(|| self.register(root), |(_, value)| *value)
                            } else {
                                self.register(root)
                            };
                            ((*root).to_owned(), value)
                        })
                        .collect()
                };
                staged.events.push(Event::Call {
                    instruction: instruction.address,
                    target: self.target(target)?,
                    args,
                });
            }
            Effect::Return { stack_pop_bytes } => staged.controls.push(Control::Return {
                target: None,
                pop: *stack_pop_bytes,
            }),
            Effect::RegisterReturn { target }
            | Effect::Arm32Return { target }
            | Effect::MipsReturn { target } => {
                staged.controls.push(Control::Return {
                    target: Some(self.value(target)?),
                    pop: 0,
                });
            }
            Effect::Opaque { .. } => staged.opaque = true,
            Effect::BoundedOpaque {
                registers,
                segment_bases,
                flags,
                direction_flag,
                memory,
                ..
            } => {
                staged.events.push(Event::Opaque {
                    instruction: instruction.address,
                });
                staged
                    .bounded
                    .extend(registers.iter().cloned().map(Key::Register));
                staged
                    .bounded
                    .extend(segment_bases.iter().cloned().map(Key::Segment));
                if *flags {
                    staged.bounded.push(Key::Flags);
                }
                if *direction_flag {
                    staged.bounded.push(Key::Direction);
                }
                if *memory {
                    staged.bounded.push(Key::Memory);
                }
            }
            Effect::X86System { op } => match op {
                X86SystemOp::UndefinedOpcode | X86SystemOp::FastFail => {
                    staged.controls.push(Control::Trap)
                }
                X86SystemOp::Breakpoint | X86SystemOp::Halt => {}
                // The bounded opaque effect the lifter pairs with SYSCALL
                // lists every location the system call may change.
                X86SystemOp::Syscall => {}
                // What the kernel leaves in the registers its convention
                // lets it define is not determined by the IR.
                X86SystemOp::WindowsSystemCall | X86SystemOp::LinuxSystemCall => {
                    let windows = *op == X86SystemOp::WindowsSystemCall;
                    let roots: &[&str] = if windows {
                        &[
                            "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2",
                            "xmm3", "xmm4", "xmm5",
                        ]
                    } else {
                        &["rax", "rcx", "r11"]
                    };
                    for root in roots {
                        staged.mark(Key::Register((*root).to_owned()), index);
                        staged.registers.push(((*root).to_owned(), None));
                    }
                    // The flags are kernel-defined under both (see
                    // `X86SystemOp::LinuxSystemCall`).
                    staged.bounded.push(Key::Flags);
                    if !windows {
                        staged
                            .bounded
                            .extend(["fs", "gs"].map(|segment| Key::Segment(segment.to_owned())));
                    }
                    staged.bounded.push(Key::Memory);
                }
                // Processor identification data and the time-stamp counter
                // are not determined by the IR.
                X86SystemOp::Cpuid | X86SystemOp::Rdtsc => {
                    let roots: &[&str] = if *op == X86SystemOp::Cpuid {
                        &["rax", "rbx", "rcx", "rdx"]
                    } else {
                        &["rax", "rdx"]
                    };
                    for root in roots {
                        staged.mark(Key::Register((*root).to_owned()), index);
                        staged.registers.push(((*root).to_owned(), None));
                    }
                }
            },
            Effect::X86Divide {
                divisor,
                bits,
                signed,
            } => self.stage_x86_divide(staged, index, divisor, *bits, *signed)?,
            Effect::X86BitTest {
                target,
                index: bit,
                update,
                bits,
            } => self.stage_x86_bit_test(staged, index, target, bit, *update, *bits)?,
            Effect::X86BitCount {
                op,
                destination,
                source,
            } => self.stage_x86_bit_count(staged, index, *op, destination, source)?,
            Effect::X86CompareExchange {
                destination,
                source,
                bits,
            } => self.stage_x86_compare_exchange(staged, index, destination, source, *bits)?,
            Effect::X86RotateCarry {
                destination,
                count,
                left,
                bits,
            } => self.stage_x86_rotate_carry(staged, index, destination, count, *left, *bits)?,
            Effect::X86DoubleShift {
                destination,
                source,
                count,
                left,
                bits,
            } => self.stage_x86_double_shift(
                staged,
                index,
                destination,
                source,
                count,
                *left,
                *bits,
            )?,
            Effect::X86LoadAh => {
                let flags = self.flags;
                let ah = (|| {
                    Some(
                        (u128::from(flags.sf?) << 7)
                            | (u128::from(flags.zf?) << 6)
                            | (u128::from(flags.af?) << 4)
                            | (u128::from(flags.pf?) << 2)
                            | 2
                            | u128::from(flags.cf?),
                    )
                })();
                let slice = RegisterSlice {
                    root: "rax".into(),
                    low_bit: 8,
                    bits: 8,
                };
                self.stage_register(staged, index, &slice, ah, false)?;
            }
            Effect::X86String {
                op,
                element_bits,
                repeat,
            } => self.stage_x86_string(staged, index, *op, *element_bits, *repeat)?,
            Effect::Aarch64PointerAuth {
                pointer,
                modifier,
                modifier2,
                destination,
                ..
            } => {
                self.value(pointer)?;
                for modifier in modifier.iter().chain(modifier2) {
                    self.value(modifier)?;
                }
                // The code depends on a key, and the stripped pointer on
                // the configured address size: neither is IR state.
                if let Some(slice) = destination {
                    self.stage_register(staged, index, slice, None, false)?;
                }
            }
            Effect::Aarch64LoadTag { .. } => {
                return unmodeled("allocation tag memory is unavailable");
            }
            Effect::Aarch64Trap { .. } => staged.controls.push(Control::Trap),
            Effect::Aarch64Divide {
                destination,
                dividend,
                divisor,
                bits,
                signed: sign,
            } => {
                let quotient = match (self.value(dividend)?, self.value(divisor)?) {
                    (Some(dividend), Some(divisor)) => Some(aarch64_divide(
                        dividend & mask(*bits),
                        divisor & mask(*bits),
                        *bits,
                        *sign,
                    )),
                    _ => None,
                };
                self.stage_register(staged, index, destination, quotient, *bits == 32)?;
            }
            Effect::Aarch64ConditionalCompare {
                code,
                op,
                left,
                right,
                bits,
                fallback,
            } => {
                let rule = match op {
                    BinaryOp::Subtract => FlagRule::Aarch64Subtract,
                    BinaryOp::Add => FlagRule::Aarch64Add,
                    _ => return unmodeled("conditional compare operator"),
                };
                let result = match condition(CondCode::Aarch64(*code), &self.nzcv)? {
                    Some(true) => flags(
                        rule,
                        *op,
                        self.value(left)?,
                        self.value(right)?,
                        *bits,
                        None,
                    )?,
                    Some(false) => FlagsValue::nzcv(
                        fallback & 8 != 0,
                        fallback & 4 != 0,
                        fallback & 2 != 0,
                        fallback & 1 != 0,
                    ),
                    None => FlagsValue::default(),
                };
                staged.mark(Key::Nzcv, index);
                staged.nzcv = Some(result);
            }
            Effect::Aarch64CompareAndSwap {
                compare,
                value,
                address,
                bits,
            } => {
                let at = self.address(address)?;
                let old = match at {
                    Some(at) => self.load(at as u64, *bits),
                    None => None,
                };
                let expected = self.slice(compare)?.map(|value| value & mask(*bits));
                let new = self.value(value)?;
                let stored = match (old, expected) {
                    (Some(old), Some(expected)) if old == expected => new,
                    (Some(old), Some(_)) => Some(old),
                    _ => None,
                };
                self.stage_store(staged, index, at, *bits, stored)?;
                self.stage_register(staged, index, compare, old, compare.bits == 32)?;
            }
            Effect::Aarch64StoreExclusive {
                status,
                value,
                address,
                bits,
            } => {
                // Whether the monitor still holds the address is not IR
                // state: the element and the status are not determined.
                self.value(value)?;
                let at = self.address(address)?;
                self.stage_store(staged, index, at, *bits, None)?;
                self.stage_register(staged, index, status, None, true)?;
            }
            Effect::Aarch64ReverseBits {
                destination,
                source,
                bits,
            } => {
                let reversed = self.value(source)?.map(|value| {
                    let value = value & mask(*bits);
                    value.reverse_bits() >> (128 - u32::from(*bits))
                });
                self.stage_register(staged, index, destination, reversed, *bits == 32)?;
            }
            // IR schema 47. A system register's value and what a system call
            // returns are not determined by the IR.
            Effect::Aarch64System {
                op,
                name,
                immediate,
                source,
                destination,
            } => {
                if !op.valid(name, *immediate, source.as_ref(), destination.as_ref()) {
                    return unmodeled("malformed AArch64 system effect");
                }
                if let Some(source) = source {
                    self.value(source)?;
                }
                if let Some(destination) = destination {
                    self.stage_register(staged, index, destination, None, false)?;
                }
                for root in op.call_results() {
                    staged.mark(Key::Register((*root).to_owned()), index);
                    staged.registers.push(((*root).to_owned(), None));
                }
                if *op == crate::ir::Aarch64SystemOp::SupervisorCall {
                    staged.bounded.push(Key::Nzcv);
                }
                if op.writes_memory() {
                    staged.bounded.push(Key::Memory);
                }
            }
            // IR schema 61. A special register's value and what a
            // supervisor call returns are not determined by the IR.
            Effect::Arm32System {
                op,
                name,
                immediate,
                source,
                destination,
            } => {
                if !op.valid(name, *immediate, source.as_ref(), destination.as_ref()) {
                    return unmodeled("malformed ARM32 system effect");
                }
                if let Some(source) = source {
                    self.value(source)?;
                }
                if let Some(destination) = destination {
                    self.stage_register(staged, index, destination, None, false)?;
                }
                for root in op.results(name) {
                    staged.mark(Key::Register((*root).to_owned()), index);
                    staged.registers.push(((*root).to_owned(), None));
                }
                if op.writes_nzcv(name) {
                    staged.bounded.push(Key::Nzcv);
                }
                if op.writes_memory() {
                    staged.bounded.push(Key::Memory);
                }
            }
            Effect::R5900Vector {
                op,
                mask: lanes,
                destination,
                sources,
            } => {
                if !crate::ir::r5900_vector_valid(*op, *lanes, destination, sources) {
                    return unmodeled("malformed R5900 vector effect");
                }
                let mut known = Vec::with_capacity(sources.len());
                for source in sources {
                    let bits = crate::ir::r5900_vector_source_bits(source).unwrap_or(128);
                    known.push(self.value(source)?.map(|value| (value & mask(bits), bits)));
                }
                let old = if *lanes == 15 {
                    Some(0)
                } else {
                    self.slice(destination)?
                };
                let result = match (old, known.into_iter().collect::<Option<Vec<_>>>()) {
                    (Some(old), Some(sources)) => {
                        crate::ir::r5900_vector_eval(*op, *lanes, old, &sources)
                    }
                    _ => None,
                };
                self.stage_register(staged, index, destination, result, false)?;
            }
            // A kept side effect: the value written to a VU0 control register
            // or a kernel call's arguments. It writes no tracked state; a
            // `BoundedOpaque` or trap beside it says what else happens.
            Effect::R5900System {
                op,
                immediate,
                source,
            } => {
                if !op.valid(*immediate, source.as_ref()) {
                    return unmodeled("malformed R5900 system effect");
                }
                if let Some(source) = source {
                    self.value(source)?;
                }
            }
            other => return unmodeled(effect_name(other)),
        }
        Ok(())
    }

    /// Apply one instruction. Returns its events and control effects.
    fn step(
        &mut self,
        instruction: &InstructionIr,
        schema_version: u32,
    ) -> Result<Staged, Unmodeled> {
        self.schema = schema_version;
        let mut staged = Staged::default();
        for (index, effect) in instruction.effects.iter().enumerate() {
            self.stage(instruction, index, effect, &mut staged, schema_version)?;
        }
        let effects = instruction.effects.as_slice();
        let has = |test: fn(&Effect) -> bool| effects.iter().any(test);
        let bounded = has(|effect| matches!(effect, Effect::BoundedOpaque { .. }))
            && !has(|effect| {
                matches!(
                    effect,
                    Effect::Opaque { .. } | Effect::Call { .. } | Effect::AbiCall { .. }
                )
            });
        let kept = crate::callee_effects::kept_call(effects);
        let delayed_o32 = crate::ir::mips_o32_delay_call(instruction);
        let mut unknowns = match effects {
            _ if delayed_o32 => Unknowns::Call(CallConvention::MipsO32),
            [Effect::AbiCall { convention, .. }] if *convention != CallConvention::MipsO32 => {
                Unknowns::Call(*convention)
            }
            // A call and what its callee hands back (`crate::callee_effects`).
            _ if kept.is_some() => Unknowns::Call(kept.expect("checked")),
            // An authenticated call: the target check writes nothing.
            [checks @ .., Effect::AbiCall { convention, .. }]
                if *convention != CallConvention::MipsO32
                    && checks.iter().all(|effect| {
                        matches!(
                            effect,
                            Effect::Aarch64PointerAuth {
                                destination: None,
                                ..
                            }
                        )
                    }) =>
            {
                Unknowns::Call(*convention)
            }
            _ if bounded => Unknowns::Bounded,
            _ if instruction.status != LiftStatus::Exact
                && !crate::ir::mips_divide_partial(instruction)
                && !crate::ir::r5900_float_memory_partial(instruction) =>
            {
                Unknowns::All
            }
            _ => Unknowns::None,
        };
        if staged.conflict
            || has(|effect| matches!(effect, Effect::Opaque { .. } | Effect::Call { .. }))
            || (has(|effect| matches!(effect, Effect::AbiCall { .. }))
                && unknowns == Unknowns::None)
        {
            unknowns = Unknowns::All;
        }
        let exact_link = matches!(
            effects,
            [
                Effect::AbiCall {
                    convention: CallConvention::GoInternalArm64,
                    link_address: Some(_),
                    ..
                },
                ..
            ]
        ) && (effects.len() == 1 || kept.is_some());
        let keeps_writes = matches!(unknowns, Unknowns::None | Unknowns::Bounded)
            || (delayed_o32 && unknowns == Unknowns::Call(CallConvention::MipsO32));
        if !keeps_writes {
            // Only the call events of an instruction with unknown results
            // are observable; its modeled writes are not committed.
            staged
                .events
                .retain(|event| matches!(event, Event::Call { .. }));
            staged.stop = None;
        }
        if unknowns == Unknowns::All {
            staged.events.push(Event::Opaque {
                instruction: instruction.address,
            });
        }
        if staged.stop.is_some() {
            return Ok(staged);
        }
        let written: Vec<Key> = staged.written.iter().map(|(key, _)| key.clone()).collect();
        if keeps_writes {
            for (root, value) in std::mem::take(&mut staged.registers) {
                self.registers.insert(root, value);
            }
            if let Some(flags) = staged.flags {
                self.flags = flags;
            }
            if let Some(nzcv) = staged.nzcv {
                self.nzcv = nzcv;
            }
            if let Some(direction) = staged.direction {
                self.direction = direction;
            }
            if !staged.bytes.is_empty() {
                for (address, byte) in std::mem::take(&mut staged.bytes) {
                    self.memory.insert(address, byte);
                }
                self.memory_version += 1;
            }
        }
        match unknowns {
            // A modeled system call (IR schema 33) lists the flags, segment
            // bases and memory the kernel defines; nothing else does.
            Unknowns::None => {
                for key in std::mem::take(&mut staged.bounded) {
                    match key {
                        Key::Segment(segment) => {
                            self.segments.insert(segment, None);
                        }
                        Key::Flags => self.flags = FlagsValue::default(),
                        Key::Memory => self.clobber_memory(),
                        _ => {}
                    }
                }
            }
            Unknowns::All => {
                self.registers.clear();
                self.registers_clobbered = true;
                self.segments.clear();
                self.segments_clobbered = true;
                self.flags = FlagsValue::default();
                self.nzcv = FlagsValue::default();
                self.direction = None;
                self.clobber_memory();
            }
            Unknowns::Call(convention) => {
                let schema = self.schema;
                self.registers.retain(|root, _| {
                    convention.preserves_register(root)
                        || crate::power_ir::call_keeps_condition(convention, schema, root)
                });
                if !self.conventions.contains(&convention) {
                    self.conventions.push(convention);
                }
                self.segments
                    .retain(|segment, _| convention.preserves_segment_base(segment));
                self.flags = FlagsValue::default();
                self.nzcv = FlagsValue::default();
                // Both x86-64 conventions return with DF clear (System V
                // ABI 3.2.1; Microsoft x64 calling convention).
                self.direction = matches!(
                    convention,
                    CallConvention::SysvAmd64 | CallConvention::MicrosoftX64
                )
                .then_some(0);
                self.clobber_memory();
                if exact_link
                    && let [
                        Effect::AbiCall {
                            link_address: Some(link),
                            ..
                        },
                        ..,
                    ] = effects
                {
                    self.registers
                        .insert("x30".to_owned(), Some(u128::from(*link)));
                }
                if kept.is_some() {
                    // The registers the callee hands back hold what they
                    // held before the call.
                    for root in crate::callee_effects::kept_registers(effects) {
                        if let Some((_, value)) =
                            staged.registers.iter().rev().find(|(name, _)| name == root)
                        {
                            self.registers.insert(root.to_owned(), *value);
                        }
                    }
                }
            }
            Unknowns::Bounded => {
                for key in std::mem::take(&mut staged.bounded) {
                    if written.contains(&key) {
                        continue;
                    }
                    match key {
                        Key::Register(root) => {
                            self.registers.insert(root, None);
                        }
                        Key::Segment(segment) => {
                            self.segments.insert(segment, None);
                        }
                        Key::Flags => self.flags = FlagsValue::default(),
                        Key::Nzcv => self.nzcv = FlagsValue::default(),
                        Key::Direction => self.direction = None,
                        Key::Memory => self.clobber_memory(),
                    }
                }
            }
        }
        Ok(staged)
    }
}

/// Reverse the bytes within each `lane_bits` lane of a `bits`-wide value.
fn byte_swap(value: u128, bits: u16, lane_bits: u16) -> Result<u128, Unmodeled> {
    if lane_bits == 0 || lane_bits % 8 != 0 || bits % lane_bits != 0 || bits > 128 {
        return unmodeled("byte swap lane width");
    }
    let value = value & mask(bits);
    let bytes = lane_bits / 8;
    let mut result = 0u128;
    for lane in 0..bits / lane_bits {
        let shift = lane * lane_bits;
        for byte in 0..bytes {
            let from = shift + byte * 8;
            let to = shift + (bytes - 1 - byte) * 8;
            result |= ((value >> from) & 0xff) << to;
        }
    }
    Ok(result)
}

fn repeat_lane(value: u128, bits: u16, lane_bits: u16) -> Result<u128, Unmodeled> {
    if lane_bits == 0 || bits % lane_bits != 0 || bits > 128 {
        return unmodeled("repeat lane width");
    }
    let lane = value & mask(lane_bits);
    Ok((0..bits / lane_bits).fold(0, |result, index| result | (lane << (index * lane_bits))))
}

fn packed_shift_left(
    value: u128,
    bits: u16,
    lane_bits: u16,
    amount: u8,
) -> Result<u128, Unmodeled> {
    if lane_bits == 0 || bits % lane_bits != 0 || bits > 128 {
        return unmodeled("packed shift lane width");
    }
    let lane_mask = mask(lane_bits);
    Ok((0..bits / lane_bits).fold(0, |result, index| {
        let shift = index * lane_bits;
        let lane = (value >> shift) & lane_mask;
        let shifted = if u16::from(amount) >= lane_bits {
            0
        } else {
            (lane << amount) & lane_mask
        };
        result | (shifted << shift)
    }))
}

fn multiply_high(left: u128, right: u128, sign: bool) -> u128 {
    let (left, right) = (left & mask(64), right & mask(64));
    if sign {
        let product = i128::from(left as u64 as i64) * i128::from(right as u64 as i64);
        (product >> 64) as u128 & mask(64)
    } else {
        (left * right) >> 64
    }
}

/// 32-bit MIPS-I division on the domain where the arithmetic result is
/// determined. The checked operations reject zero and signed overflow.
pub(super) fn mips_divide(left: u128, right: u128, signed: bool, remainder: bool) -> Scalar {
    let (left, right) = (left as u32, right as u32);
    if signed {
        let (left, right) = (left as i32, right as i32);
        let result = if remainder {
            left.checked_rem(right)
        } else {
            left.checked_div(right)
        };
        result.map(|value| u128::from(value as u32))
    } else if remainder {
        left.checked_rem(right).map(u128::from)
    } else {
        left.checked_div(right).map(u128::from)
    }
}

/// Equality guards each lane independently. Pairwise addition reads both
/// sources in lane order, wraps within lanes, and places the reduced left
/// source in the low half. Both operations take pre-instruction values.
fn packed_compare_add(
    op: PackedBinaryOp,
    operands: &[(Scalar, u16)],
    bits: u16,
    lane_bits: u16,
) -> Result<Scalar, Unmodeled> {
    let [(left, left_width), (right, right_width)] = operands else {
        return unmodeled("packed compare or pairwise add arity");
    };
    if *left_width != bits || *right_width != bits || !op.supports_widths(bits, lane_bits) {
        return unmodeled("packed compare or pairwise add width");
    }
    let (Some(left), Some(right)) = (*left, *right) else {
        return Ok(None);
    };
    let lane_mask = mask(lane_bits);
    let lane = |source: u128, index| (source >> (index * lane_bits)) & lane_mask;
    let lanes = bits / lane_bits;
    let mut result = 0;
    match op {
        PackedBinaryOp::CompareEqual => {
            for index in 0..lanes {
                if lane(left, index) == lane(right, index) {
                    result |= lane_mask << (index * lane_bits);
                }
            }
        }
        PackedBinaryOp::AddPairs => {
            let pairs = lanes / 2;
            for index in 0..pairs {
                let left = (lane(left, 2 * index) + lane(left, 2 * index + 1)) & lane_mask;
                let right = (lane(right, 2 * index) + lane(right, 2 * index + 1)) & lane_mask;
                result |= (left << (index * lane_bits)) | (right << ((index + pairs) * lane_bits));
            }
        }
        _ => return unmodeled("packed compare or pairwise add operation"),
    }
    Ok(Some(result))
}

/// An A64 intrinsic (IR schema 47) on operands given with their widths: the
/// shared definition, undetermined when any operand is.
fn aarch64_intrinsic(
    op: crate::ir::Aarch64IntrinsicOp,
    operands: &[(Scalar, u16)],
) -> Result<Scalar, Unmodeled> {
    let widths = op.operand_bits();
    if !op.valid() || operands.len() != widths.len() {
        return unmodeled("AArch64 intrinsic operands");
    }
    let mut values = Vec::with_capacity(operands.len());
    for (&(value, _), width) in operands.iter().zip(widths) {
        let Some(value) = value else {
            return Ok(None);
        };
        values.push(value & mask(width));
    }
    match crate::ir::aarch64_intrinsic::evaluate(op, &values) {
        Some(value) => Ok(Some(value)),
        None => unmodeled("AArch64 intrinsic operands"),
    }
}

/// A HIR value intrinsic on operands given with their widths.
fn value_op(
    op: &super::hir::ValueOp,
    operands: &[(Scalar, u16)],
    bits: u16,
) -> Result<Scalar, Unmodeled> {
    use super::hir::ValueOp;
    let one = || match operands {
        [(value, _)] => Ok(*value),
        _ => unmodeled("value intrinsic arity"),
    };
    Ok(match op {
        ValueOp::ByteSwap { lane_bits } => match one()? {
            Some(value) => Some(byte_swap(value, bits, *lane_bits)?),
            None => None,
        },
        ValueOp::CountLeadingZeros => {
            let [(value, width)] = operands else {
                return unmodeled("value intrinsic arity");
            };
            value.map(|value| {
                let value = value & mask(*width);
                u128::from(value.leading_zeros()) - (128 - u128::from(*width))
            })
        }
        ValueOp::MultiplyHigh { signed: sign } => match operands {
            [(Some(left), 64), (Some(right), 64)] => Some(multiply_high(*left, *right, *sign)),
            [(_, 64), (_, 64)] => None,
            _ => return unmodeled("multiply high operand width"),
        },
        ValueOp::MipsDivide { signed, remainder } => match (operands, bits) {
            ([(Some(left), 32), (Some(right), 32)], 32) => {
                mips_divide(*left, *right, *signed, *remainder)
            }
            ([(_, 32), (_, 32)], 32) => None,
            _ => return unmodeled("MIPS divide operand width"),
        },
        ValueOp::RepeatLane { lane_bits } => match one()? {
            Some(value) => Some(repeat_lane(value, bits, *lane_bits)?),
            None => None,
        },
        ValueOp::PackedShiftLeft { lane_bits, amount } => match one()? {
            Some(value) => Some(packed_shift_left(value, bits, *lane_bits, *amount)?),
            None => None,
        },
        ValueOp::PowerSingle { widen } => one()?.map(|value| {
            if *widen {
                u128::from(crate::ir::power_widen_single(value as u32))
            } else {
                u128::from(crate::ir::power_narrow_single(value as u64))
            }
        }),
        ValueOp::Aarch64Aes { op } => aarch64_aes(*op, operands, bits)?,
        ValueOp::Aarch64Intrinsic { op } => aarch64_intrinsic(*op, operands)?,
        ValueOp::PowerVector { op } if !op.reads_memory() => {
            let values: Option<Vec<u128>> = operands.iter().map(|&(value, _)| value).collect();
            match values.map(|values| crate::ir::power_vector::evaluate(*op, &values)) {
                None => None,
                Some(Some(value)) => Some(value),
                Some(None) => return unmodeled("PowerPC vector operation"),
            }
        }
        ValueOp::PackedBinary {
            op: op @ (PackedBinaryOp::CompareEqual | PackedBinaryOp::AddPairs),
            lane_bits,
        } => packed_compare_add(*op, operands, bits, *lane_bits)?,
        other => return unmodeled(format!("value intrinsic {other:?}")),
    })
}

fn aarch64_aes(
    op: Aarch64AesOp,
    operands: &[(Scalar, u16)],
    bits: u16,
) -> Result<Scalar, Unmodeled> {
    if bits != 128 {
        return unmodeled("AArch64 AES result width");
    }
    Ok(match operands {
        [(state, 128), (key, 128)] if op.keyed() => state.zip(*key).map(|(state, key)| {
            let inverse = op == Aarch64AesOp::DecryptRound;
            u128::from_le_bytes(aes_shift_sub((state ^ key).to_le_bytes(), inverse))
        }),
        [(state, 128)] if !op.keyed() => state.map(|state| {
            let inverse = op == Aarch64AesOp::InverseMixColumns;
            u128::from_le_bytes(aes_mix_columns(state.to_le_bytes(), inverse))
        }),
        _ => return unmodeled("AArch64 AES operand width or arity"),
    })
}

const fn aes_field_product(mut left: u8, mut right: u8) -> u8 {
    let mut product = 0;
    while right != 0 {
        if right & 1 != 0 {
            product ^= left;
        }
        let high = left & 0x80 != 0;
        left <<= 1;
        if high {
            left ^= 0x1b;
        }
        right >>= 1;
    }
    product
}

const fn aes_substitution_tables() -> ([u8; 256], [u8; 256]) {
    let mut forward = [0; 256];
    let mut inverse = [0; 256];
    let mut index = 0;
    while index < 256 {
        // In GF(2^8), x^254 gives the inverse for nonzero x and
        // maps zero to zero here. The affine step is FIPS 197 SubBytes.
        let mut base = index as u8;
        let mut exponent = 254;
        let mut value = 1;
        while exponent != 0 {
            if exponent & 1 != 0 {
                value = aes_field_product(value, base);
            }
            base = aes_field_product(base, base);
            exponent >>= 1;
        }
        let mapped = value
            ^ value.rotate_left(1)
            ^ value.rotate_left(2)
            ^ value.rotate_left(3)
            ^ value.rotate_left(4)
            ^ 0x63;
        forward[index] = mapped;
        inverse[mapped as usize] = index as u8;
        index += 1;
    }
    (forward, inverse)
}

fn aes_shift_sub(state: [u8; 16], inverse: bool) -> [u8; 16] {
    const S_BOXES: ([u8; 256], [u8; 256]) = aes_substitution_tables();
    let table = if inverse { &S_BOXES.1 } else { &S_BOXES.0 };
    std::array::from_fn(|index| {
        let row = index % 4;
        let column = index / 4;
        let source_column = if inverse {
            column + 4 - row
        } else {
            column + row
        };
        table[usize::from(state[4 * (source_column % 4) + row])]
    })
}

fn aes_mix_columns(state: [u8; 16], inverse: bool) -> [u8; 16] {
    let coefficients = if inverse {
        [14, 11, 13, 9]
    } else {
        [2, 3, 1, 1]
    };
    std::array::from_fn(|index| {
        let row = index % 4;
        let column = index / 4;
        coefficients
            .into_iter()
            .enumerate()
            .fold(0, |value, (term, coefficient)| {
                value ^ aes_field_product(state[4 * column + (row + term) % 4], coefficient)
            })
    })
}

/// UDIV and SDIV on operands zero-extended to `bits`: the quotient rounded
/// toward zero, zero for a zero divisor, and the most negative value for
/// the signed overflow case (Arm DDI 0487, UDIV and SDIV pseudocode).
fn aarch64_divide(dividend: u128, divisor: u128, bits: u16, sign: bool) -> u128 {
    if divisor == 0 {
        return 0;
    }
    if sign {
        let (dividend, divisor) = (signed(dividend, bits), signed(divisor, bits));
        // i128 holds every 64-bit quotient, including MIN / -1.
        (dividend / divisor) as u128 & mask(bits)
    } else {
        dividend / divisor
    }
}

/// Upper bound on the iterations of one repeated string instruction the
/// evaluator runs. A larger count is reported as unmodeled.
const MAX_STRING_ITERATIONS: u128 = 4096;

impl Machine {
    fn location_value(&self, location: &Location) -> Result<(Scalar, Scalar), Unmodeled> {
        Ok(match location {
            Location::Register { slice } => (None, self.slice(slice)?),
            Location::Memory { address, bits } => {
                let at = self.address(address)?;
                (at, at.and_then(|at| self.load(at as u64, *bits)))
            }
        })
    }

    fn stage_location(
        &self,
        staged: &mut Staged,
        effect: usize,
        location: &Location,
        at: Scalar,
        value: Scalar,
    ) -> Result<(), Unmodeled> {
        match location {
            Location::Register { slice } => {
                self.stage_register(staged, effect, slice, value, slice.bits == 32)
            }
            Location::Memory { bits, .. } => self.stage_store(staged, effect, at, *bits, value),
        }
    }

    fn stage_flags(&self, staged: &mut Staged, effect: usize, flags: FlagsValue) {
        staged.mark(Key::Flags, effect);
        staged.flags = Some(flags);
    }

    /// DIV and IDIV as `Effect::X86Divide` documents them. A zero divisor
    /// or a quotient that does not fit raises #DE before any write.
    fn stage_x86_divide(
        &self,
        staged: &mut Staged,
        effect: usize,
        divisor: &Value,
        bits: u16,
        sign: bool,
    ) -> Result<(), Unmodeled> {
        if !matches!(bits, 8 | 16 | 32 | 64) {
            return unmodeled("divide width");
        }
        let rax = self.register("rax");
        let rdx = self.register("rdx");
        let divisor = self.value(divisor)?.map(|value| value & mask(bits));
        let dividend = match bits {
            8 => rax.map(|rax| rax & 0xffff),
            _ => match (rax, rdx) {
                (Some(rax), Some(rdx)) => Some(((rdx & mask(bits)) << bits) | (rax & mask(bits))),
                _ => None,
            },
        };
        let width = bits * 2;
        let outcome = match (dividend, divisor) {
            (Some(_), Some(0)) => Err(()),
            (Some(dividend), Some(divisor)) if sign => {
                let (dividend, divisor) = (signed(dividend, width), signed(divisor, bits));
                // Both fit in i128 for a 64-bit divisor: the dividend is at
                // most 128 bits wide and is only negated when it is not
                // the most negative 128-bit value.
                match dividend.checked_div(divisor) {
                    Some(quotient) if quotient == signed(quotient as u128, bits) => {
                        Ok(Some((quotient as u128, (dividend % divisor) as u128)))
                    }
                    _ => Err(()),
                }
            }
            (Some(dividend), Some(divisor)) => {
                let quotient = dividend / divisor;
                if quotient >> bits != 0 {
                    Err(())
                } else {
                    Ok(Some((quotient, dividend % divisor)))
                }
            }
            _ => Ok(None),
        };
        let Ok(result) = outcome else {
            staged.stop.get_or_insert(StopReason::Fault);
            return Ok(());
        };
        let quotient = result.map(|(quotient, _)| quotient & mask(bits));
        let remainder = result.map(|(_, remainder)| remainder & mask(bits));
        self.stage_flags(staged, effect, FlagsValue::default());
        let slice = |root: &str, low_bit: u8, bits: u8| RegisterSlice {
            root: root.into(),
            low_bit,
            bits,
        };
        match bits {
            8 => {
                let ax = match (quotient, remainder) {
                    (Some(quotient), Some(remainder)) => Some(quotient | (remainder << 8)),
                    _ => None,
                };
                self.stage_register(staged, effect, &slice("rax", 0, 16), ax, false)?;
            }
            _ => {
                let narrow = bits as u8;
                self.stage_register(
                    staged,
                    effect,
                    &slice("rax", 0, narrow),
                    quotient,
                    bits == 32,
                )?;
                self.stage_register(
                    staged,
                    effect,
                    &slice("rdx", 0, narrow),
                    remainder,
                    bits == 32,
                )?;
            }
        }
        Ok(())
    }

    fn stage_x86_bit_test(
        &self,
        staged: &mut Staged,
        effect: usize,
        target: &Location,
        bit: &Value,
        update: Option<X86BitUpdate>,
        bits: u16,
    ) -> Result<(), Unmodeled> {
        if !matches!(bits, 16 | 32 | 64) {
            return unmodeled("bit test width");
        }
        let (at, value) = self.location_value(target)?;
        let position = self.value(bit)?.map(|position| position % u128::from(bits));
        let old = match (value, position) {
            (Some(value), Some(position)) => Some((value >> position) & 1 == 1),
            _ => None,
        };
        self.stage_flags(
            staged,
            effect,
            FlagsValue {
                cf: old,
                zf: self.flags.zf,
                ..FlagsValue::default()
            },
        );
        if let Some(update) = update {
            let new = match (value, position) {
                (Some(value), Some(position)) => Some(match update {
                    X86BitUpdate::Set => value | (1 << position),
                    X86BitUpdate::Reset => value & !(1 << position),
                    X86BitUpdate::Complement => value ^ (1 << position),
                }),
                _ => None,
            };
            self.stage_location(staged, effect, target, at, new)?;
        }
        Ok(())
    }

    fn stage_x86_bit_count(
        &self,
        staged: &mut Staged,
        effect: usize,
        op: X86BitCountOp,
        destination: &RegisterSlice,
        source: &Value,
    ) -> Result<(), Unmodeled> {
        let bits = u16::from(destination.bits);
        if !matches!(bits, 16 | 32 | 64) {
            return unmodeled("bit count width");
        }
        let source = self.value(source)?.map(|value| value & mask(bits));
        let width = u128::from(bits);
        let leading = |value: u128| u128::from(value.leading_zeros()) - (128 - width);
        let trailing = |value: u128| {
            if value == 0 {
                width
            } else {
                u128::from(value.trailing_zeros())
            }
        };
        let (result, flags) = match source {
            None => (None, FlagsValue::default()),
            Some(value) => match op {
                X86BitCountOp::ForwardScan | X86BitCountOp::ReverseScan => {
                    let index = (value != 0).then(|| {
                        if op == X86BitCountOp::ForwardScan {
                            trailing(value)
                        } else {
                            width - 1 - leading(value)
                        }
                    });
                    (
                        index,
                        FlagsValue {
                            zf: Some(value == 0),
                            ..FlagsValue::default()
                        },
                    )
                }
                X86BitCountOp::Population => (
                    Some(u128::from(value.count_ones())),
                    FlagsValue::x86(false, false, false, value == 0, false, false),
                ),
                X86BitCountOp::LeadingZeros | X86BitCountOp::TrailingZeros => {
                    let count = if op == X86BitCountOp::LeadingZeros {
                        leading(value)
                    } else {
                        trailing(value)
                    };
                    (
                        Some(count),
                        FlagsValue {
                            cf: Some(value == 0),
                            zf: Some(count == 0),
                            ..FlagsValue::default()
                        },
                    )
                }
            },
        };
        self.stage_flags(staged, effect, flags);
        self.stage_register(staged, effect, destination, result, bits == 32)
    }

    fn stage_x86_compare_exchange(
        &self,
        staged: &mut Staged,
        effect: usize,
        destination: &Location,
        source: &Value,
        bits: u16,
    ) -> Result<(), Unmodeled> {
        if !matches!(bits, 8 | 16 | 32 | 64) {
            return unmodeled("compare exchange width");
        }
        let accumulator = self.register("rax").map(|rax| rax & mask(bits));
        let (at, old) = self.location_value(destination)?;
        let source = self.value(source)?.map(|value| value & mask(bits));
        let flags = flags(
            FlagRule::X86Subtract,
            BinaryOp::Subtract,
            accumulator,
            old,
            bits,
            None,
        )?;
        self.stage_flags(staged, effect, flags);
        let rax = RegisterSlice {
            root: "rax".into(),
            low_bit: 0,
            bits: bits as u8,
        };
        let same_register =
            matches!(destination, Location::Register { slice } if slice.root == "rax");
        match (accumulator, old) {
            (Some(accumulator), Some(old)) if accumulator == old => {
                self.stage_location(staged, effect, destination, at, source)?;
            }
            (Some(_), Some(old)) => {
                if let Location::Memory { .. } = destination {
                    self.stage_location(staged, effect, destination, at, Some(old))?;
                }
                self.stage_register(staged, effect, &rax, Some(old), bits == 32)?;
            }
            _ => {
                // Which of the two writes happens is not determined.
                self.stage_location(staged, effect, destination, at, None)?;
                if !same_register {
                    self.stage_register(staged, effect, &rax, None, bits == 32)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_x86_rotate_carry(
        &self,
        staged: &mut Staged,
        effect: usize,
        destination: &Location,
        count: &Value,
        left: bool,
        bits: u16,
    ) -> Result<(), Unmodeled> {
        if !matches!(bits, 8 | 16 | 32 | 64) {
            return unmodeled("rotate width");
        }
        let (at, value) = self.location_value(destination)?;
        let masked = self
            .value(count)?
            .map(|count| count & if bits == 64 { 63 } else { 31 });
        let value = value.map(|value| value & mask(bits));
        if masked == Some(0) {
            return self.stage_location(staged, effect, destination, at, value);
        }
        let (Some(value), Some(masked), Some(carry)) = (value, masked, self.flags.cf) else {
            self.stage_flags(
                staged,
                effect,
                FlagsValue {
                    cf: None,
                    of: None,
                    ..self.flags
                },
            );
            return self.stage_location(staged, effect, destination, at, None);
        };
        let ring_bits = u32::from(bits) + 1;
        let steps = (masked % u128::from(ring_bits)) as u32;
        let ring = (u128::from(carry) << bits) | value;
        let ring_mask = (1u128 << ring_bits) - 1;
        let rotated = if steps == 0 {
            ring
        } else if left {
            ((ring << steps) | (ring >> (ring_bits - steps))) & ring_mask
        } else {
            ((ring >> steps) | (ring << (ring_bits - steps))) & ring_mask
        };
        let result = rotated & mask(bits);
        let new_carry = (rotated >> bits) & 1 == 1;
        let overflow = (masked == 1).then(|| {
            if left {
                msb(result, bits) != new_carry
            } else {
                msb(value, bits) != carry
            }
        });
        self.stage_flags(
            staged,
            effect,
            FlagsValue {
                cf: Some(new_carry),
                of: overflow,
                ..self.flags
            },
        );
        self.stage_location(staged, effect, destination, at, Some(result))
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_x86_double_shift(
        &self,
        staged: &mut Staged,
        effect: usize,
        destination: &Location,
        source: &Value,
        count: &Value,
        left: bool,
        bits: u16,
    ) -> Result<(), Unmodeled> {
        if !matches!(bits, 16 | 32 | 64) {
            return unmodeled("double shift width");
        }
        let (at, value) = self.location_value(destination)?;
        let source = self.value(source)?.map(|value| value & mask(bits));
        let count = self
            .value(count)?
            .map(|count| count & if bits == 64 { 63 } else { 31 });
        let (Some(value), Some(source), Some(count)) = (value, source, count) else {
            self.stage_flags(staged, effect, FlagsValue::default());
            return self.stage_location(staged, effect, destination, at, None);
        };
        let value = value & mask(bits);
        let width = u128::from(bits);
        if count == 0 {
            return self.stage_location(staged, effect, destination, at, Some(value));
        }
        if count > width {
            self.stage_flags(staged, effect, FlagsValue::default());
            return self.stage_location(staged, effect, destination, at, None);
        }
        let (result, carry) = if left {
            (
                ((value << count) | (source >> (width - count))) & mask(bits),
                (value >> (width - count)) & 1 == 1,
            )
        } else {
            let combined = (source << bits) | value;
            (
                (combined >> count) & mask(bits),
                (combined >> (count - 1)) & 1 == 1,
            )
        };
        self.stage_flags(
            staged,
            effect,
            FlagsValue {
                cf: Some(carry),
                of: (count == 1).then(|| msb(result, bits) != msb(value, bits)),
                af: None,
                ..x86_result(result, bits)
            },
        );
        self.stage_location(staged, effect, destination, at, Some(result))
    }

    /// A string instruction run to completion on a private copy of the
    /// bytes it writes, so that later iterations read earlier ones.
    fn stage_x86_string(
        &self,
        staged: &mut Staged,
        effect: usize,
        op: X86StringOp,
        element_bits: u16,
        repeat: X86Repeat,
    ) -> Result<(), Unmodeled> {
        if !matches!(element_bits, 8 | 16 | 32 | 64) {
            return unmodeled("string element width");
        }
        let step = u128::from(element_bits / 8);
        let mut rsi = self.register("rsi");
        let mut rdi = self.register("rdi");
        let mut rcx = self.register("rcx");
        let mut rax = self.register("rax");
        let mut flags = self.flags;
        let mut written: HashMap<u64, Option<u8>> = HashMap::new();
        let mut order: Vec<(u64, u16, Scalar)> = Vec::new();
        let load = |written: &HashMap<u64, Option<u8>>, address: Scalar| -> Scalar {
            let address = address? as u64;
            let mut value = 0u128;
            for index in 0..u64::from(element_bits / 8) {
                let at = address.wrapping_add(index);
                let byte = match written.get(&at) {
                    Some(byte) => (*byte)?,
                    None => self.load(at, 8)? as u8,
                };
                value |= u128::from(byte) << (index * 8);
            }
            Some(value)
        };
        let iterations = if repeat == X86Repeat::None {
            Some(1)
        } else {
            rcx
        };
        let Some(iterations) = iterations else {
            // An unknown count leaves every written location unknown.
            staged.stop.get_or_insert(StopReason::PoisonAddress);
            return Ok(());
        };
        if iterations > MAX_STRING_ITERATIONS {
            return unmodeled("string repeat count");
        }
        let direction = match self.direction {
            Some(direction) => direction,
            None if iterations > 0 => {
                staged.stop.get_or_insert(StopReason::PoisonAddress);
                return Ok(());
            }
            // No iteration moves an index.
            None => 0,
        };
        let advance = |index: Scalar| {
            index.map(|index| {
                if direction == 0 {
                    index.wrapping_add(step) & mask(64)
                } else {
                    index.wrapping_sub(step) & mask(64)
                }
            })
        };
        let mut ran = 0;
        while ran < iterations {
            ran += 1;
            match op {
                X86StringOp::Move => {
                    if rsi.is_none() || rdi.is_none() {
                        staged.stop.get_or_insert(StopReason::PoisonAddress);
                        return Ok(());
                    }
                    let value = load(&written, rsi);
                    let at = rdi.expect("checked") as u64;
                    for (address, byte) in store_bytes(at, element_bits, value) {
                        written.insert(address, byte);
                    }
                    order.push((at, element_bits, value));
                }
                X86StringOp::Store => {
                    let Some(at) = rdi else {
                        staged.stop.get_or_insert(StopReason::PoisonAddress);
                        return Ok(());
                    };
                    let value = rax.map(|rax| rax & mask(element_bits));
                    for (address, byte) in store_bytes(at as u64, element_bits, value) {
                        written.insert(address, byte);
                    }
                    order.push((at as u64, element_bits, value));
                }
                X86StringOp::Load => {
                    if rsi.is_none() {
                        staged.stop.get_or_insert(StopReason::PoisonAddress);
                        return Ok(());
                    }
                    let value = load(&written, rsi);
                    rax = match (element_bits, value, rax) {
                        (32 | 64, value, _) => value,
                        (_, Some(value), Some(old)) => Some((old & !mask(element_bits)) | value),
                        _ => None,
                    };
                }
                X86StringOp::Compare | X86StringOp::Scan => {
                    let first = if op == X86StringOp::Compare {
                        if rsi.is_none() {
                            staged.stop.get_or_insert(StopReason::PoisonAddress);
                            return Ok(());
                        }
                        load(&written, rsi)
                    } else {
                        rax.map(|rax| rax & mask(element_bits))
                    };
                    if rdi.is_none() {
                        staged.stop.get_or_insert(StopReason::PoisonAddress);
                        return Ok(());
                    }
                    let second = load(&written, rdi);
                    flags = self::flags(
                        FlagRule::X86Subtract,
                        BinaryOp::Subtract,
                        first,
                        second,
                        element_bits,
                        None,
                    )?;
                }
            }
            if op.reads_source_index() {
                rsi = advance(rsi);
            }
            if op.reads_destination_index() {
                rdi = advance(rdi);
            }
            if repeat != X86Repeat::None {
                rcx = rcx.map(|count| count - 1);
                let stop = match repeat {
                    X86Repeat::WhileEqual => flags.zf.map(|zf| !zf),
                    X86Repeat::WhileNotEqual => flags.zf,
                    _ => Some(false),
                };
                match stop {
                    Some(true) => break,
                    Some(false) => {}
                    None => {
                        staged.stop.get_or_insert(StopReason::PoisonBranch);
                        return Ok(());
                    }
                }
            }
        }
        let register = |root: &str| RegisterSlice {
            root: root.into(),
            low_bit: 0,
            bits: 64,
        };
        for (at, bits, value) in order {
            self.stage_store(staged, effect, Some(u128::from(at)), bits, value)?;
        }
        if op.reads_source_index() {
            self.stage_register(staged, effect, &register("rsi"), rsi, false)?;
        }
        if op.reads_destination_index() {
            self.stage_register(staged, effect, &register("rdi"), rdi, false)?;
        }
        if repeat != X86Repeat::None {
            self.stage_register(staged, effect, &register("rcx"), rcx, false)?;
        }
        if op == X86StringOp::Load {
            self.stage_register(staged, effect, &register("rax"), rax, false)?;
        }
        if op.compares() && ran > 0 {
            self.stage_flags(staged, effect, flags);
        }
        Ok(())
    }
}

fn store_bytes(address: u64, bits: u16, value: Scalar) -> impl Iterator<Item = (u64, Option<u8>)> {
    (0..u64::from(bits / 8)).map(move |index| {
        (
            address.wrapping_add(index),
            value.map(|value| (value >> (index * 8)) as u8),
        )
    })
}

fn effect_name(effect: &Effect) -> String {
    let text = format!("{effect:?}");
    let end = text
        .find(|c: char| !c.is_ascii_alphanumeric())
        .unwrap_or(text.len());
    format!("effect {}", &text[..end])
}

fn value_name(value: &Value) -> String {
    let text = format!("{value:?}");
    let end = text
        .find(|c: char| !c.is_ascii_alphanumeric())
        .unwrap_or(text.len());
    format!("value {}", &text[..end])
}

/// What an evaluation observed.
#[derive(Debug, Clone)]
pub struct IrTrace {
    pub events: Vec<Event>,
    pub exit: Exit,
    /// State when the trace ended.
    pub machine: Machine,
}

/// Run the IR from its entry. `max_terminators` bounds executed control
/// decisions: instructions with a control effect, and block ends.
pub fn run_ir(ir: &FunctionIr, seed: u64, max_terminators: usize) -> Result<IrTrace, Unmodeled> {
    run_ir_with_image(ir, seed, max_terminators, &[])
}

/// As `run_ir`, with `image` as read-only memory: the jump tables an
/// emitted tree's switches were recovered from (`Tree::image`).
pub fn run_ir_with_image(
    ir: &FunctionIr,
    seed: u64,
    max_terminators: usize,
    image: &[(u64, u8)],
) -> Result<IrTrace, Unmodeled> {
    let blocks: HashMap<u64, &IrBlock> =
        ir.blocks.iter().map(|block| (block.start, block)).collect();
    if blocks.len() != ir.blocks.len() {
        return unmodeled("duplicate block");
    }
    let mut machine = Machine::new(seed).with_image(image);
    let mut events = Vec::new();
    let mut terminators = 0;
    let Some(mut block) = blocks.get(&ir.entry).copied() else {
        return unmodeled("missing entry block");
    };
    let mut index = 0;
    let exit = 'run: loop {
        let Some(instruction) = block.instructions.get(index) else {
            // An empty block has only its recorded continuation.
            if terminators == max_terminators {
                break Exit::Stop(StopReason::StepLimit);
            }
            terminators += 1;
            let mut successors = block.successors.clone();
            successors.sort_unstable();
            successors.dedup();
            match successors.as_slice() {
                [next] => match blocks.get(next) {
                    Some(next) => {
                        block = next;
                        index = 0;
                        continue;
                    }
                    None => break Exit::Leave { target: *next },
                },
                _ => break Exit::Unresolved,
            }
        };
        let last = index + 1 == block.instructions.len();
        let mut staged = machine.step(instruction, ir.schema_version)?;
        events.append(&mut staged.events);
        if let Some(reason) = staged.stop {
            break Exit::Stop(reason);
        }
        if staged.controls.is_empty() && !last {
            index += 1;
            continue;
        }
        if terminators == max_terminators {
            break Exit::Stop(StopReason::StepLimit);
        }
        terminators += 1;
        let next = instruction
            .address
            .wrapping_add(u64::from(instruction.size));
        // A decoded destination is an edge only when the graph recorded it,
        // and the end of a block must account for every recorded successor.
        let explained = |derived: &[u64]| {
            !last
                || block
                    .successors
                    .iter()
                    .all(|target| derived.contains(target))
        };
        let goto = match staged.controls.as_slice() {
            [] => {
                // A call without a recorded successor does not return.
                let trap = instruction.effects.iter().any(|effect| {
                    matches!(
                        effect,
                        Effect::X86System {
                            op: X86SystemOp::Breakpoint | X86SystemOp::Halt
                        } | Effect::Call { .. }
                            | Effect::AbiCall { .. }
                    )
                });
                let mut successors = block.successors.clone();
                successors.sort_unstable();
                successors.dedup();
                match successors.as_slice() {
                    [] if trap => break Exit::Trap,
                    [next] => *next,
                    _ => break Exit::Unresolved,
                }
            }
            [Control::Trap] if explained(&[]) => break Exit::Trap,
            [Control::Return { target, pop }] if explained(&[]) => {
                break Exit::Return {
                    target: *target,
                    stack_pop_bytes: *pop,
                };
            }
            [Control::Jump(target)] if explained(&[*target]) => *target,
            [Control::Conditional { taken, target }] if explained(&[*target, next]) => {
                match taken {
                    None => break Exit::Stop(StopReason::PoisonBranch),
                    Some(true) => *target,
                    Some(false) if !last => {
                        index += 1;
                        continue 'run;
                    }
                    Some(false) => next,
                }
            }
            [Control::Indirect(target)] => {
                let known = target.and_then(|target| {
                    let target = u64::try_from(target).ok()?;
                    (last && block.successors.contains(&target))
                        .then(|| blocks.get(&target).copied())
                        .flatten()
                });
                match known {
                    Some(next) => {
                        block = next;
                        index = 0;
                        continue 'run;
                    }
                    None => break Exit::IndirectJump { target: *target },
                }
            }
            _ => break Exit::Unresolved,
        };
        match blocks.get(&goto) {
            Some(next) if block.successors.contains(&goto) => {
                block = next;
                index = 0;
            }
            _ => break Exit::Leave { target: goto },
        }
    };
    Ok(IrTrace {
        events,
        exit,
        machine,
    })
}

/// What an HIR evaluation observed.
#[derive(Debug, Clone)]
pub struct HirTrace {
    pub events: Vec<Event>,
    pub exit: Exit,
    /// State the exit's terminator observes.
    pub observed: Vec<(Variable, V)>,
}

/// The HIR itself is inconsistent: a bug in the pass that produced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HirError {
    Unmodeled(Unmodeled),
    Invalid(String),
}

impl From<Unmodeled> for HirError {
    fn from(error: Unmodeled) -> Self {
        Self::Unmodeled(error)
    }
}

fn invalid<T>(what: impl Into<String>) -> Result<T, HirError> {
    Err(HirError::Invalid(what.into()))
}

struct HirRun<'a> {
    function: &'a hir::Function,
    seed: u64,
    /// Values of the live-in variables, by variable, instead of the seeded
    /// initial state.
    live_in: Option<Vec<V>>,
    values: Vec<Option<V>>,
    machine: Machine,
    /// Memory version after the latest run of a clobbering instruction.
    clobbered_at: IdMap<InsnIx, u32>,
    events: Vec<Event>,
    stop: Option<StopReason>,
}

impl HirRun<'_> {
    fn instruction_of(&self, id: ValueId) -> Option<InsnIx> {
        let origin = self.function.value(id).origin;
        self.function.origins.members(origin).first().copied()
    }

    fn get(&self, id: ValueId) -> Result<V, HirError> {
        let value = self
            .function
            .values
            .get(id as usize)
            .ok_or_else(|| HirError::Invalid(format!("value {id} out of range")))?;
        match &value.op {
            Op::Const(constant) => Ok(V::Int(Some(*constant & mask(value.bits)))),
            Op::LiveIn(var) => {
                if let Some(live_in) = &self.live_in {
                    return live_in
                        .get(usize::from(*var))
                        .cloned()
                        .ok_or_else(|| HirError::Invalid("live-in without a given value".into()));
                }
                let var =
                    self.function.vars.get(usize::from(*var)).ok_or_else(|| {
                        HirError::Invalid("live-in of an unknown variable".into())
                    })?;
                Ok(match &var.variable {
                    Variable::Register { root } => V::Int(Some(initial_register(self.seed, root))),
                    Variable::SegmentBase { segment } => {
                        V::Int(Some(initial_segment(self.seed, segment)))
                    }
                    Variable::Flags => V::Flags(initial_flags(self.seed)),
                    Variable::Nzcv => V::Flags(initial_nzcv(self.seed)),
                    Variable::Memory => V::Mem(0),
                    Variable::DirectionFlag => V::Int(Some(initial_direction(self.seed))),
                })
            }
            Op::Unknown { .. } => Ok(match value.class {
                Class::Int => V::Int(None),
                Class::Flags => V::Flags(FlagsValue::default()),
                // The memory left by the latest of its causes to run. An
                // unknown that merges several paths lists every cause.
                Class::Mem => match self
                    .function
                    .origins
                    .members(value.origin)
                    .iter()
                    .filter_map(|cause| self.clobbered_at.get(cause))
                    .max()
                {
                    Some(version) => V::Mem(*version),
                    None => return invalid("unknown memory whose cause has not run"),
                },
                Class::Tuple => return invalid("unknown tuple"),
            }),
            Op::SlotAddr(_) => Err(Unmodeled("stack slot address".into()).into()),
            _ => match self.values.get(id as usize).and_then(Option::as_ref) {
                Some(value) => Ok(value.clone()),
                None => invalid(format!("value {id} read before it was computed")),
            },
        }
    }

    fn int(&self, id: ValueId) -> Result<Scalar, HirError> {
        Ok(self.get(id)?.int()?)
    }

    fn memory(&self, id: ValueId) -> Result<(), HirError> {
        match self.get(id)? {
            V::Mem(version) if version == self.machine.memory_version => Ok(()),
            V::Mem(version) => invalid(format!(
                "value {id} names memory version {version}, current is {}",
                self.machine.memory_version
            )),
            other => invalid(format!("value {id} is not a memory state: {other:?}")),
        }
    }

    fn compute(&mut self, id: ValueId) -> Result<V, HirError> {
        let function = self.function;
        let value = function.value(id);
        let bits = value.bits;
        let width = |id: ValueId| function.value(id).bits;
        Ok(match &value.op {
            Op::Const(_) | Op::LiveIn(_) | Op::Unknown { .. } | Op::SlotAddr(_) => self.get(id)?,
            Op::Phi { .. } => return invalid("phi in a block body"),
            Op::Bin(op, a, b) => {
                if width(*a) != bits || (!right_is_count(*op) && width(*b) != bits) {
                    return invalid(format!("value {id}: operand width differs from the result"));
                }
                V::Int(match (self.int(*a)?, self.int(*b)?) {
                    (Some(a), Some(b)) => Some(binary(*op, a, b, bits)),
                    _ => None,
                })
            }
            Op::Not(v) => V::Int(self.int(*v)?.map(|v| !v & mask(bits))),
            Op::Neg(v) => V::Int(self.int(*v)?.map(|v| v.wrapping_neg() & mask(bits))),
            Op::Ext { signed: sign, v } => {
                if width(*v) >= bits {
                    return invalid(format!("value {id}: extension does not widen"));
                }
                V::Int(self.int(*v)?.map(|inner| {
                    if *sign {
                        signed(inner, width(*v)) as u128 & mask(bits)
                    } else {
                        inner
                    }
                }))
            }
            Op::Extract { lo, v } => {
                if u16::from(*lo) + bits > width(*v) {
                    return invalid(format!("value {id}: extract outside its operand"));
                }
                V::Int(self.int(*v)?.map(|inner| (inner >> lo) & mask(bits)))
            }
            Op::Insert { lo, into, v } => {
                if width(*into) != bits || u16::from(*lo) + width(*v) > bits {
                    return invalid(format!("value {id}: insert outside its operand"));
                }
                let field = mask(width(*v)) << lo;
                V::Int(match (self.int(*into)?, self.int(*v)?) {
                    (Some(into), Some(v)) => Some((into & !field) | (v << lo)),
                    _ => None,
                })
            }
            Op::Flags {
                rule,
                op,
                a,
                b,
                prev,
            } => {
                let previous = match prev {
                    Some(prev) => Some(self.get(*prev)?.flags()?),
                    None => None,
                };
                if rule.reads_previous() != previous.is_some() {
                    return invalid(format!("value {id}: previous flags do not match the rule"));
                }
                V::Flags(flags(
                    *rule,
                    *op,
                    self.int(*a)?,
                    self.int(*b)?,
                    bits,
                    previous.as_ref(),
                )?)
            }
            Op::FlagBit { which, flags } => {
                V::Int(self.get(*flags)?.flags()?.bit(*which).map(u128::from))
            }
            Op::Cond { cc, flags } => {
                V::Int(condition(*cc, &self.get(*flags)?.flags()?)?.map(u128::from))
            }
            Op::Cmp { pred, a, b } => {
                if width(*a) != width(*b) {
                    return invalid(format!("value {id}: compared widths differ"));
                }
                V::Int(match (self.int(*a)?, self.int(*b)?) {
                    (Some(left), Some(right)) => {
                        Some(u128::from(compare(*pred, left, right, width(*a))))
                    }
                    _ => None,
                })
            }
            Op::FloatCmp { .. } => {
                return Err(Unmodeled("floating-point comparison".into()).into());
            }
            Op::Select { c, t, f } => {
                let (t, f) = (self.get(*t)?, self.get(*f)?);
                match self.int(*c)? {
                    Some(1) => t,
                    Some(_) => f,
                    None => match value.class {
                        Class::Flags => V::Flags(FlagsValue::default()),
                        _ => V::Int(None),
                    },
                }
            }
            Op::Load { mem, addr } => {
                let address = self.int(*addr)?;
                // A load the text reads after plain stores that wrote none
                // of its bytes reads what it read where it stands.
                // A load whose address is unknown reads poison wherever it
                // stands, so it only needs every store since to be plain.
                let unchanged = match self.get(*mem)? {
                    V::Mem(version) => self.machine.unchanged_since(
                        version,
                        address.map(|address| (address as u64, u64::from(bits.div_ceil(8)))),
                    ),
                    _ => false,
                };
                if !unchanged {
                    self.memory(*mem)?;
                }
                V::Int(match address {
                    Some(address) => self.machine.load(address as u64, bits),
                    None => None,
                })
            }
            Op::Store { mem_in, addr, v } => {
                self.memory(*mem_in)?;
                let stored = self.int(*v)?;
                let store_bits = width(*v);
                match self.int(*addr)? {
                    Some(address) => {
                        let address = address as u64;
                        self.machine.store(address, store_bits, stored);
                        self.events.push(Event::Store {
                            address,
                            bits: store_bits,
                            value: stored,
                        });
                    }
                    None => {
                        self.stop.get_or_insert(StopReason::PoisonAddress);
                        self.machine.memory_version += 1;
                    }
                }
                V::Mem(self.machine.memory_version)
            }
            Op::Call(site) => {
                self.memory(site.mem)?;
                let target = match site.target {
                    Target::Direct { address } => Some(u128::from(address)),
                    Target::Indirect { value } => self.int(value)?,
                };
                let mut args = Vec::with_capacity(site.args.len());
                for arg in &site.args {
                    let hir::ArgLoc::Register(var) = arg.loc;
                    args.push((function.var_name(var), self.int(arg.value)?));
                }
                let instruction = self
                    .instruction_of(id)
                    .ok_or_else(|| HirError::Invalid("call without an origin".into()))?;
                self.events.push(Event::Call {
                    instruction: function.insns[instruction as usize].address,
                    target,
                    args,
                });
                self.machine.clobber_memory();
                self.clobbered_at
                    .insert(instruction, self.machine.memory_version);
                V::Tuple(Vec::new())
            }
            // What a callee returns is not modeled. Its memory result is the
            // memory the call left.
            Op::CallResult { call, .. } => match value.class {
                Class::Mem => match self
                    .instruction_of(*call)
                    .and_then(|instruction| self.clobbered_at.get(&instruction))
                {
                    Some(version) => V::Mem(*version),
                    None => return invalid("memory result of a call that has not run"),
                },
                Class::Flags => V::Flags(FlagsValue::default()),
                _ => V::Int(None),
            },
            Op::Aarch64DitWrite { value: source } => {
                let argument = self.int(*source)?;
                if width(*source) != 64
                    || argument.is_some_and(|value| {
                        value & !u128::from(crate::ir::AARCH64_DIT_BIT_MASK) != 0
                    })
                {
                    return invalid(format!("value {id}: malformed AArch64 DIT write"));
                }
                let instruction = self
                    .instruction_of(id)
                    .ok_or_else(|| HirError::Invalid("DIT write without an origin".into()))?;
                self.events.push(Event::Aarch64DitWrite {
                    instruction: function.insns[instruction as usize].address,
                    value: argument,
                });
                V::Tuple(Vec::new())
            }
            Op::OpaqueEffect { memory, .. } => {
                let instruction = self
                    .instruction_of(id)
                    .ok_or_else(|| HirError::Invalid("opaque effect without an origin".into()))?;
                self.events.push(Event::Opaque {
                    instruction: function.insns[instruction as usize].address,
                });
                if *memory {
                    self.machine.clobber_memory();
                    self.clobbered_at
                        .insert(instruction, self.machine.memory_version);
                }
                V::Tuple(Vec::new())
            }
            Op::Intrinsic { name, args } => match function.intrinsics.get(*name as usize) {
                Some(IntrinsicDef::Effect {
                    effect,
                    reads,
                    writes,
                    ..
                }) => {
                    if reads.len() != args.len() {
                        return invalid(format!("value {id}: intrinsic argument count"));
                    }
                    let mut machine =
                        std::mem::replace(&mut self.machine, Machine::scratch(self.seed));
                    machine.registers.clear();
                    machine.segments.clear();
                    machine.flags = FlagsValue::default();
                    machine.nzcv = FlagsValue::default();
                    machine.direction = None;
                    let mut result = Ok(());
                    for (&var, &arg) in reads.iter().zip(args.iter()) {
                        let variable = &function.vars[usize::from(var)].variable;
                        if *variable == Variable::Memory {
                            result = result.and(self.memory_of(&machine, arg));
                        } else {
                            let value = self.get(arg)?;
                            machine.set_variable(variable, &value)?;
                        }
                    }
                    let instruction = InstructionIr {
                        address: 0,
                        size: 0,
                        bytes: Default::default(),
                        status: LiftStatus::Exact,
                        effects: vec![effect.as_ref().clone()],
                        pe_import: None,
                    };
                    let staged = machine.step(&instruction, function.source_schema_version);
                    let outputs = writes
                        .iter()
                        .map(|&var| machine.variable(&function.vars[usize::from(var)].variable))
                        .collect();
                    self.machine = machine;
                    result?;
                    let mut staged = staged?;
                    self.events.append(&mut staged.events);
                    if let Some(reason) = staged.stop {
                        self.stop.get_or_insert(reason);
                    }
                    V::Tuple(outputs)
                }
                Some(IntrinsicDef::Value { op }) => {
                    let mut operands = Vec::with_capacity(args.len());
                    for &arg in args.iter() {
                        operands.push((self.int(arg)?, width(arg)));
                    }
                    V::Int(value_op(op, &operands, bits)?)
                }
                None => return invalid(format!("value {id}: unknown intrinsic")),
            },
            Op::Result { of, index } => match self.get(*of)? {
                V::Tuple(mut values) if usize::from(*index) < values.len() => {
                    values.swap_remove(usize::from(*index))
                }
                _ => return invalid(format!("value {id}: result index out of range")),
            },
        })
    }

    fn memory_of(&self, machine: &Machine, id: ValueId) -> Result<(), HirError> {
        match self.get(id)? {
            V::Mem(version) if version == machine.memory_version => Ok(()),
            other => invalid(format!("value {id} is not the current memory: {other:?}")),
        }
    }
}

/// Run HIR from its entry block with the same bound and initial state as
/// `run_ir`.
pub fn run_hir(
    function: &hir::Function,
    seed: u64,
    max_terminators: usize,
) -> Result<HirTrace, HirError> {
    run_hir_from(function, seed, max_terminators, None)
}

/// As `run_hir`, with the live-in variables holding `live_in`, by variable,
/// instead of the seeded initial state. Memory still starts from the seed.
pub fn run_hir_from(
    function: &hir::Function,
    seed: u64,
    max_terminators: usize,
    live_in: Option<&[V]>,
) -> Result<HirTrace, HirError> {
    let mut run = HirRun {
        function,
        seed,
        live_in: live_in.map(<[V]>::to_vec),
        values: vec![None; function.values.len()],
        machine: Machine::scratch(seed),
        clobbered_at: Default::default(),
        events: Vec::new(),
        stop: None,
    };
    if function.blocks.is_empty() {
        return invalid("function has no blocks");
    }
    let mut terminators = 0;
    let mut current: BlockId = 0;
    let mut previous: Option<BlockId> = None;
    let mut observed = Vec::new();
    let exit = loop {
        let block = &function.blocks[current as usize];
        // Phis read their inputs together, before any of them is assigned.
        let mut incoming = Vec::with_capacity(block.phis.len());
        for &phi in &block.phis {
            let Op::Phi { inputs, .. } = &function.value(phi).op else {
                return invalid("phi list holds a non-phi value");
            };
            let Some(previous) = previous else {
                return invalid("entry block has phis");
            };
            let Some(&(_, input)) = inputs.iter().find(|(from, _)| *from == previous) else {
                return invalid(format!("phi {phi} lacks an input for block {previous}"));
            };
            incoming.push((phi, run.get(input)?));
        }
        for (phi, value) in incoming {
            run.values[phi as usize] = Some(value);
        }
        for &id in &block.body {
            let value = run.compute(id)?;
            run.values[id as usize] = Some(value);
            if run.stop.is_some() {
                break;
            }
        }
        if let Some(reason) = run.stop {
            break Exit::Stop(reason);
        }
        if block.kind == BlockKind::Code {
            if terminators == max_terminators {
                break Exit::Stop(StopReason::StepLimit);
            }
            terminators += 1;
        }
        let mut observe = |run: &HirRun<'_>, values: &[(hir::RetLoc, ValueId)]| {
            for &(loc, value) in values {
                let variable = function.vars[usize::from(loc.var())].variable.clone();
                observed.push((variable, run.get(value)?));
            }
            Ok::<_, HirError>(())
        };
        let next = match &block.term {
            Terminator::Jump(target) => *target,
            Terminator::Branch { cond, then_, else_ } => match run.int(*cond)? {
                Some(1) => *then_,
                Some(_) => *else_,
                None => break Exit::Stop(StopReason::PoisonBranch),
            },
            Terminator::Return {
                values,
                target,
                stack_pop_bytes,
            } => {
                observe(&run, values)?;
                let target = match target {
                    Some(target) => Some(run.int(*target)?),
                    None => None,
                };
                break Exit::Return {
                    target,
                    stack_pop_bytes: *stack_pop_bytes,
                };
            }
            Terminator::IndirectJump {
                target,
                targets,
                values,
            } => {
                let address = run.int(*target)?;
                let known = address.and_then(|address| {
                    targets
                        .iter()
                        .copied()
                        .find(|&block| u128::from(function.blocks[block as usize].start) == address)
                });
                match known {
                    Some(block) => block,
                    None => {
                        observe(&run, values)?;
                        break Exit::IndirectJump { target: address };
                    }
                }
            }
            Terminator::Unrecovered { target, values, .. } => {
                observe(&run, values)?;
                break match target {
                    Some(target) => Exit::Leave { target: *target },
                    None => Exit::Unresolved,
                };
            }
            Terminator::NoReturn => break Exit::Trap,
            // A tail call is the jump it was recovered from: control leaves
            // for the callee, which may read the argument registers and
            // must leave the listed state as this function's caller
            // expects it.
            Terminator::TailCall { site, values } => {
                run.memory(site.mem)?;
                let arguments: Vec<(hir::RetLoc, ValueId)> = site
                    .args
                    .iter()
                    .map(|arg| {
                        let hir::ArgLoc::Register(var) = arg.loc;
                        (hir::RetLoc::Live(var), arg.value)
                    })
                    .collect();
                observe(&run, &arguments)?;
                observe(&run, values)?;
                break match site.target {
                    Target::Direct { address } => Exit::Leave { target: address },
                    Target::Indirect { value } => Exit::IndirectJump {
                        target: run.int(value)?,
                    },
                };
            }
            Terminator::Switch { .. } => {
                return Err(Unmodeled("terminator of a later stage".into()).into());
            }
        };
        previous = Some(current);
        current = next;
    };
    Ok(HirTrace {
        events: run.events,
        exit,
        observed,
    })
}

/// An integer comparison of two `bits`-wide values: RISC-V compares whole
/// 64-bit registers; PowerPC also compares 32-bit values, whose signed
/// order is their own.
fn compare_predicate_bits(
    predicate: crate::ir::MipsPredicate,
    a: u128,
    b: u128,
    bits: u16,
) -> bool {
    use crate::ir::MipsPredicate;
    if bits >= 64 {
        return compare_predicate(predicate, a, b);
    }
    let shift = 64 - u32::from(bits.max(1));
    let signed = |v: u128| u128::from((((v as u64) << shift) as i64 >> shift) as u64);
    let unsigned = |v: u128| u128::from(((v as u64) << shift) >> shift);
    match predicate {
        MipsPredicate::Ltu | MipsPredicate::Geu => {
            compare_predicate(predicate, unsigned(a), unsigned(b))
        }
        MipsPredicate::Eq | MipsPredicate::Ne => {
            compare_predicate(predicate, unsigned(a), unsigned(b))
        }
        _ => compare_predicate(predicate, signed(a), signed(b)),
    }
}

/// A 64-bit integer comparison (RISC-V branches and compare selects; their
/// operands are whole 64-bit registers or immediates sign-extended to them).
fn compare_predicate(predicate: crate::ir::MipsPredicate, a: u128, b: u128) -> bool {
    use crate::ir::MipsPredicate;
    let (a, b) = (a as u64, b as u64);
    match predicate {
        MipsPredicate::Eq => a == b,
        MipsPredicate::Ne => a != b,
        MipsPredicate::Lt => (a as i64) < (b as i64),
        MipsPredicate::Ge => (a as i64) >= (b as i64),
        MipsPredicate::Le => (a as i64) <= (b as i64),
        MipsPredicate::Gt => (a as i64) > (b as i64),
        MipsPredicate::Ltu => a < b,
        MipsPredicate::Geu => a >= b,
    }
}

/// Pairs of identifiers are paired by the analysed binary, so a map keyed
/// by them keeps the randomly keyed default hasher (`id_hash`).
#[cfg(test)]
#[test]
fn landings_keep_the_default_hasher() {
    fn check(compiled: &Compiled<'_>) {
        super::id_hash::randomly_keyed_map(&compiled.landings);
    }
    let _: fn(&Compiled<'_>) = check;
}

#[cfg(test)]
#[path = "eval_tests.rs"]
mod tests;

/// Repeated evaluation of the values of one block from given live-in
/// values. It computes the values the block lists, in order, and nothing
/// else: no phis, no terminator. Tests use it to compare an expression
/// before and after a rewrite on many inputs.
pub struct BlockRun<'a> {
    run: HirRun<'a>,
    order: &'a [ValueId],
    seed: u64,
    memory: bool,
}

impl<'a> BlockRun<'a> {
    pub fn new(function: &'a hir::Function, block: BlockId, seed: u64) -> Self {
        let order = function.blocks[block as usize].body.as_slice();
        let memory = order.iter().any(|&id| {
            matches!(
                function.value(id).op,
                Op::Load { .. } | Op::Store { .. } | Op::Call(_) | Op::Intrinsic { .. }
            )
        });
        Self {
            run: HirRun {
                function,
                seed,
                live_in: None,
                values: vec![None; function.values.len()],
                machine: Machine::scratch(seed),
                clobbered_at: Default::default(),
                events: Vec::new(),
                stop: None,
            },
            order,
            seed,
            memory,
        }
    }

    /// The value of `root` when the live-in variables hold `live_in`, and
    /// the stores the block made.
    pub fn eval(&mut self, live_in: &[V], root: ValueId) -> Result<(V, Vec<Event>), HirError> {
        let buffer = self.run.live_in.get_or_insert_with(Vec::new);
        buffer.clear();
        buffer.extend_from_slice(live_in);
        if self.memory {
            self.run.machine = Machine::scratch(self.seed);
            self.run.clobbered_at.clear();
        }
        self.run.events.clear();
        self.run.stop = None;
        for &id in self.order {
            let value = self.run.compute(id)?;
            self.run.values[id as usize] = Some(value);
        }
        Ok((self.run.get(root)?, std::mem::take(&mut self.run.events)))
    }
}

/// Whether `after` says nothing `before` contradicts: equal wherever
/// `before` is defined. Where `before` is poison the IR does not determine
/// the value, and `after` may hold anything.
pub fn value_refines(before: &V, after: &V) -> bool {
    let bit = |before: Option<bool>, after: Option<bool>| before.is_none() || before == after;
    match (before, after) {
        (V::Int(None), V::Int(_)) => true,
        (V::Int(before), V::Int(after)) => before == after,
        (V::Flags(before), V::Flags(after)) => {
            bit(before.cf, after.cf)
                && bit(before.pf, after.pf)
                && bit(before.af, after.af)
                && bit(before.zf, after.zf)
                && bit(before.sf, after.sf)
                && bit(before.of, after.of)
                && bit(before.n, after.n)
                && bit(before.z, after.z)
                && bit(before.c, after.c)
                && bit(before.v, after.v)
        }
        // Memory contents are compared through the store events.
        (V::Mem(_), V::Mem(_)) => true,
        (V::Tuple(before), V::Tuple(after)) => {
            before.len() == after.len()
                && before
                    .iter()
                    .zip(after)
                    .all(|(before, after)| value_refines(before, after))
        }
        _ => false,
    }
}

fn scalar_refines(before: Scalar, after: Scalar) -> bool {
    before.is_none() || before == after
}

fn event_refines(before: &Event, after: &Event) -> bool {
    match (before, after) {
        (
            Event::Store {
                address,
                bits,
                value,
            },
            Event::Store {
                address: after_address,
                bits: after_bits,
                value: after_value,
            },
        ) => address == after_address && bits == after_bits && scalar_refines(*value, *after_value),
        (
            Event::Call {
                instruction,
                target,
                args,
            },
            Event::Call {
                instruction: after_instruction,
                target: after_target,
                args: after_args,
            },
        ) => {
            instruction == after_instruction
                && scalar_refines(*target, *after_target)
                && args.len() == after_args.len()
                && args
                    .iter()
                    .zip(after_args)
                    .all(|(before, after)| before.0 == after.0 && scalar_refines(before.1, after.1))
        }
        (
            Event::Aarch64DitWrite { instruction, value },
            Event::Aarch64DitWrite {
                instruction: after_instruction,
                value: after_value,
            },
        ) => instruction == after_instruction && scalar_refines(*value, *after_value),
        (before, after) => before == after,
    }
}

/// Check a trace taken after a pass against the trace taken before it.
///
/// The pass may only add knowledge. Every event, the exit and every
/// observed value of the earlier trace must reappear, equal wherever the
/// earlier trace is defined. Where the earlier trace stopped because
/// control or a store address depended on poison, the later trace may run
/// on: its events are compared up to that point and nothing after it.
pub fn check_refines_hir(before: &HirTrace, after: &HirTrace) -> Result<(), String> {
    let stopped_on_poison = matches!(
        before.exit,
        Exit::Stop(StopReason::PoisonBranch | StopReason::PoisonAddress)
    );
    if after.events.len() < before.events.len()
        || (!stopped_on_poison && after.events.len() != before.events.len())
    {
        return Err(format!(
            "event counts differ: before {} and after {}\nbefore: {:?}\nafter: {:?}",
            before.events.len(),
            after.events.len(),
            before.events,
            after.events
        ));
    }
    for (index, (expected, actual)) in before.events.iter().zip(&after.events).enumerate() {
        if !event_refines(expected, actual) {
            return Err(format!(
                "event {index} differs: before {expected:?} and after {actual:?}"
            ));
        }
    }
    if stopped_on_poison {
        return Ok(());
    }
    let exits_agree = match (&before.exit, &after.exit) {
        (
            Exit::Return {
                target,
                stack_pop_bytes,
            },
            Exit::Return {
                target: after_target,
                stack_pop_bytes: after_pop,
            },
        ) => {
            stack_pop_bytes == after_pop
                && match (target, after_target) {
                    (Some(target), Some(after_target)) => scalar_refines(*target, *after_target),
                    (None, None) => true,
                    _ => false,
                }
        }
        (
            Exit::IndirectJump { target },
            Exit::IndirectJump {
                target: after_target,
            },
        ) => scalar_refines(*target, *after_target),
        (before, after) => before == after,
    };
    if !exits_agree {
        return Err(format!(
            "exits differ: before {:?} and after {:?}",
            before.exit, after.exit
        ));
    }
    if before.observed.len() != after.observed.len() {
        return Err(format!(
            "observed state differs in size: before {} and after {}",
            before.observed.len(),
            after.observed.len()
        ));
    }
    for ((variable, expected), (after_variable, actual)) in
        before.observed.iter().zip(&after.observed)
    {
        if variable != after_variable || !value_refines(expected, actual) {
            return Err(format!(
                "{variable:?} at exit: before {expected:?} and after {after_variable:?} = {actual:?}"
            ));
        }
    }
    Ok(())
}

/// Check that an HIR trace says nothing the IR trace contradicts: the same
/// events in the same order, the same exit, and every value the HIR exit
/// observes equal to the IR machine's state.
pub fn check_refines(ir: &IrTrace, hir: &HirTrace) -> Result<(), String> {
    if ir.events.len() != hir.events.len() {
        return Err(format!(
            "event counts differ: IR {} and HIR {}\nIR: {:?}\nHIR: {:?}",
            ir.events.len(),
            hir.events.len(),
            ir.events,
            hir.events
        ));
    }
    for (index, (expected, actual)) in ir.events.iter().zip(&hir.events).enumerate() {
        let matches = match (expected, actual) {
            (
                Event::Call {
                    instruction,
                    target,
                    args,
                },
                Event::Call {
                    instruction: hir_instruction,
                    target: hir_target,
                    args: hir_args,
                },
            ) => {
                instruction == hir_instruction
                    && target == hir_target
                    && hir_args.iter().all(|arg| args.contains(arg))
            }
            (expected, actual) => expected == actual,
        };
        if !matches {
            return Err(format!(
                "event {index} differs: IR {expected:?} and HIR {actual:?}"
            ));
        }
    }
    if ir.exit != hir.exit {
        return Err(format!(
            "exits differ: IR {:?} and HIR {:?}",
            ir.exit, hir.exit
        ));
    }
    for (variable, value) in &hir.observed {
        let expected = ir.machine.variable(variable);
        let equal = match (&expected, value) {
            // Memory contents are compared through the store events.
            (V::Mem(_), V::Mem(_)) => true,
            (V::Flags(expected), V::Flags(actual)) => match variable {
                Variable::Nzcv => {
                    (expected.n, expected.z, expected.c, expected.v)
                        == (actual.n, actual.z, actual.c, actual.v)
                }
                _ => {
                    (
                        expected.cf,
                        expected.pf,
                        expected.af,
                        expected.zf,
                        expected.sf,
                        expected.of,
                    ) == (
                        actual.cf, actual.pf, actual.af, actual.zf, actual.sf, actual.of,
                    )
                }
            },
            (expected, actual) => expected == actual,
        };
        if !equal {
            return Err(format!(
                "{variable:?} at exit: IR {expected:?} and HIR {value:?}"
            ));
        }
    }
    Ok(())
}

/// What running an emitted statement tree observed.
#[derive(Debug, Clone)]
pub struct TreeTrace {
    pub events: Vec<Event>,
    /// Positions in `events` of calls whose target the output names
    /// instead of computing, so that no target value was evaluated.
    pub named_calls: Vec<usize>,
    pub exit: Exit,
    /// The exit is a tail call the output names.
    pub exit_named: bool,
    /// What the exit statement shows: the returned value, or the register
    /// arguments of a tail call.
    pub observed: Vec<(Variable, V)>,
}

enum Step<'a> {
    Stmt(&'a Stmt),
    /// Jump when the condition, after its own negation, equals `when`.
    Branch {
        cond: Cond,
        when: bool,
        target: usize,
    },
    Jump(usize),
    Goto(BlockId),
    Exit(BlockId),
    /// Jump to the step of the case that lists the selector's value, or to
    /// `default`.
    Switch {
        sel: ValueId,
        table: Vec<(u64, usize)>,
        default: usize,
    },
}

struct Compiled<'a> {
    steps: Vec<Step<'a>>,
    labels: IdMap<BlockId, usize>,
    // Pairs the input chooses: the randomly keyed hasher (`id_hash`).
    landings: HashMap<(BlockId, BlockId), usize>,
}

const PATCH: usize = usize::MAX;

/// Loops being compiled: where `continue` goes, when the loop allows it,
/// and the jumps of its `break` statements.
type OpenLoops = Vec<(Option<usize>, Vec<usize>)>;

fn patch(compiled: &mut Compiled<'_>, at: usize) {
    let here = compiled.steps.len();
    match &mut compiled.steps[at] {
        Step::Branch { target, .. } | Step::Jump(target) => *target = here,
        _ => {}
    }
}

fn close_loop(compiled: &mut Compiled<'_>, loops: &mut OpenLoops) {
    for at in loops.pop().map(|(_, breaks)| breaks).unwrap_or_default() {
        patch(compiled, at);
    }
}

/// Flatten a statement tree into steps with explicit jumps. This is the
/// meaning of each construct: a `goto` may enter a loop or an arm, as in C.
fn compile<'a>(
    nodes: &'a [Node],
    compiled: &mut Compiled<'a>,
    loops: &mut OpenLoops,
) -> Result<(), HirError> {
    for node in nodes {
        match node {
            Node::Stmt(statement) => compiled.steps.push(Step::Stmt(statement)),
            Node::Label(block) => {
                compiled.labels.insert(*block, compiled.steps.len());
            }
            Node::Landing { block, target } => {
                compiled
                    .landings
                    .insert((*block, *target), compiled.steps.len());
            }
            Node::If {
                cond, then_, else_, ..
            } => {
                let test = compiled.steps.len();
                compiled.steps.push(Step::Branch {
                    cond: *cond,
                    when: false,
                    target: PATCH,
                });
                compile(then_, compiled, loops)?;
                if else_.is_empty() {
                    patch(compiled, test);
                } else {
                    let skip = compiled.steps.len();
                    compiled.steps.push(Step::Jump(PATCH));
                    patch(compiled, test);
                    compile(else_, compiled, loops)?;
                    patch(compiled, skip);
                }
            }
            Node::While {
                prelude,
                cond,
                body,
                ..
            } => {
                let top = compiled.steps.len();
                compile(prelude, compiled, loops)?;
                let test = compiled.steps.len();
                compiled.steps.push(Step::Branch {
                    cond: *cond,
                    when: false,
                    target: PATCH,
                });
                loops.push((Some(top), Vec::new()));
                compile(body, compiled, loops)?;
                compiled.steps.push(Step::Jump(top));
                patch(compiled, test);
                close_loop(compiled, loops);
            }
            Node::DoWhile { body, cond, .. } => {
                let top = compiled.steps.len();
                loops.push((None, Vec::new()));
                compile(body, compiled, loops)?;
                compiled.steps.push(Step::Branch {
                    cond: *cond,
                    when: true,
                    target: top,
                });
                close_loop(compiled, loops);
            }
            Node::Loop { body, .. } => {
                let top = compiled.steps.len();
                loops.push((Some(top), Vec::new()));
                compile(body, compiled, loops)?;
                compiled.steps.push(Step::Jump(top));
                close_loop(compiled, loops);
            }
            Node::Break { .. } => {
                let at = compiled.steps.len();
                compiled.steps.push(Step::Jump(PATCH));
                match loops.last_mut() {
                    Some((_, breaks)) => breaks.push(at),
                    None => return invalid("break outside a loop"),
                }
            }
            Node::Continue { .. } => match loops.last() {
                Some((Some(top), _)) => compiled.steps.push(Step::Jump(*top)),
                _ => return invalid("continue outside a loop that allows it"),
            },
            Node::Goto { target, .. } => compiled.steps.push(Step::Goto(*target)),
            Node::Exit { block } => compiled.steps.push(Step::Exit(*block)),
            // The cases follow one another as in C: a case that does not
            // leave falls into the next, and `break` leaves the switch.
            // `continue` still belongs to the enclosing loop.
            Node::Switch {
                sel,
                cases,
                default,
                ..
            } => {
                let test = compiled.steps.len();
                compiled.steps.push(Step::Switch {
                    sel: *sel,
                    table: Vec::new(),
                    default: PATCH,
                });
                let inherited = loops.last().and_then(|(top, _)| *top);
                loops.push((inherited, Vec::new()));
                let mut table = Vec::new();
                for case in cases {
                    let start = compiled.steps.len();
                    for &value in &case.values {
                        if table.iter().any(|&(known, _)| known == value) {
                            return invalid("a selector value labels two cases");
                        }
                        table.push((value, start));
                    }
                    compile(&case.body, compiled, loops)?;
                }
                let otherwise = compiled.steps.len();
                if let Some(default) = default {
                    compile(default, compiled, loops)?;
                }
                if let Step::Switch {
                    table: slot,
                    default: other,
                    ..
                } = &mut compiled.steps[test]
                {
                    *slot = table;
                    *other = otherwise;
                }
                close_loop(compiled, loops);
            }
        }
    }
    Ok(())
}

struct TreeRun<'a> {
    run: HirRun<'a>,
    tree: &'a Tree,
    calls: &'a CallTable,
    /// Current content of each variable.
    variables: Vec<Option<V>>,
    named_calls: Vec<usize>,
    scratch: Vec<Vec<ValueId>>,
    r5900_upper_observed: Vec<bool>,
}

impl TreeRun<'_> {
    /// Make `id` hold what reading it as an operand yields at this point:
    /// the content of its variable, its own value for a leaf, or its
    /// expression evaluated here.
    fn operand(&mut self, id: ValueId, depth: usize) -> Result<(), HirError> {
        if let Some(var) = self.tree.var(id) {
            let Some(value) = self.variables[var as usize].clone() else {
                return invalid(format!(
                    "variable of value {id} is read before it is assigned"
                ));
            };
            self.run.values[id as usize] = Some(value);
            return Ok(());
        }
        if self.run.function.value(id).op.is_leaf() {
            return Ok(());
        }
        self.operation(id, depth)
    }

    /// Evaluate the operation of `id` from its printed operands.
    fn operation(&mut self, id: ValueId, depth: usize) -> Result<(), HirError> {
        if depth > 256 {
            return invalid("expression nesting exceeds the emitter's bound");
        }
        if let Some(low) = r5900_low64_insert(self.run.function, &self.r5900_upper_observed, id) {
            self.operand(low, depth + 1)?;
            let value = V::Int(self.run.int(low)?);
            self.run.values[id as usize] = Some(value);
            return Ok(());
        }
        let mut operands = self.scratch.pop().unwrap_or_default();
        printed_operands_with_r5900(
            self.run.function,
            self.calls,
            &self.r5900_upper_observed,
            id,
            &mut operands,
        );
        let mut result = Ok(());
        for &operand in &operands {
            result = self.operand(operand, depth + 1);
            if result.is_err() {
                break;
            }
        }
        self.scratch.push(operands);
        result?;
        let value = self.run.compute(id)?;
        self.run.values[id as usize] = Some(value);
        Ok(())
    }

    fn assign(&mut self, var: VarIx, id: ValueId) -> Result<(), HirError> {
        let value = self.run.get(id)?;
        self.variables[var as usize] = Some(value);
        Ok(())
    }

    /// The arguments a recovered call shows, by register.
    fn arguments(&mut self, call: &RecoveredCall) -> Result<Vec<(String, Scalar)>, HirError> {
        let mut args = Vec::new();
        for arg in &call.args {
            self.operand(arg.value, 0)?;
            if let ArgPlace::Register(var) = arg.place {
                args.push((self.run.function.var_name(var), self.run.int(arg.value)?));
            }
        }
        Ok(args)
    }

    fn call(&mut self, id: ValueId, site: &hir::CallSite) -> Result<(), HirError> {
        let function = self.run.function;
        self.run.memory(site.mem)?;
        let Some(call) = self.calls.of_value(id) else {
            return invalid(format!("call {id} was not recovered"));
        };
        let target = match site.target {
            Target::Direct { address } => Some(u128::from(address)),
            Target::Indirect { .. } if call.name.is_some() => {
                self.named_calls.push(self.run.events.len());
                None
            }
            Target::Indirect { value } => {
                self.operand(value, 0)?;
                self.run.int(value)?
            }
        };
        let mut args = self.arguments(call)?;
        if let Some(carried) = call.carried {
            self.operand(carried.value, 0)?;
            if let ArgPlace::Register(var) = carried.place {
                args.push((function.var_name(var), self.run.int(carried.value)?));
            }
        }
        let instruction = self
            .run
            .instruction_of(id)
            .ok_or_else(|| HirError::Invalid("call without an origin".into()))?;
        self.run.events.push(Event::Call {
            instruction: function.insns[instruction as usize].address,
            target,
            args,
        });
        self.run.machine.clobber_memory();
        self.run
            .clobbered_at
            .insert(instruction, self.run.machine.memory_version);
        self.run.values[id as usize] = Some(V::Tuple(Vec::new()));
        Ok(())
    }

    fn statement(&mut self, statement: &Stmt) -> Result<(), HirError> {
        match statement {
            Stmt::MemJoin { phi } => {
                self.run.values[*phi as usize] = Some(V::Mem(self.run.machine.memory_version));
            }
            // Not printed, but it happens: the store runs where it stands.
            Stmt::HiddenSave { value } => self.operation(*value, 0)?,
            Stmt::Assign { var, value } => {
                self.operation(*value, 0)?;
                self.assign(*var, *value)?;
            }
            Stmt::Copy { var, source } => {
                self.operand(*source, 0)?;
                self.assign(*var, *source)?;
            }
            Stmt::Move { dst, src } => {
                let Some(value) = self.variables[*src as usize].clone() else {
                    return invalid("a temporary is read before it is assigned");
                };
                self.variables[*dst as usize] = Some(value);
            }
            Stmt::Effect { value, binds } => {
                match &self.run.function.value(*value).op {
                    Op::Call(site) => self.call(*value, site)?,
                    _ => self.operation(*value, 0)?,
                }
                for &bind in binds {
                    let result = self.run.compute(bind)?;
                    self.run.values[bind as usize] = Some(result.clone());
                    if let Some(var) = self.tree.var(bind) {
                        self.variables[var as usize] = Some(result);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Run an emitted statement tree from the entry with the same initial
/// state as `run_ir`. `max_steps` bounds executed statements and jumps.
///
/// Expressions are evaluated where the text evaluates them: an operand is
/// read from its variable, or recomputed in place when the text folds it.
/// A load therefore fails here if folding moved it past a memory write,
/// and a variable read fails if nothing assigned the variable first.
pub fn run_tree(
    function: &hir::Function,
    tree: &Tree,
    calls: &CallTable,
    seed: u64,
    max_steps: usize,
) -> Result<TreeTrace, HirError> {
    let mut compiled = Compiled {
        steps: Vec::new(),
        labels: Default::default(),
        landings: Default::default(),
    };
    compile(&tree.nodes, &mut compiled, &mut Vec::new())?;
    let mut state = TreeRun {
        run: HirRun {
            function,
            seed,
            live_in: None,
            values: vec![None; function.values.len()],
            machine: Machine::scratch(seed).with_image(&tree.image),
            clobbered_at: Default::default(),
            events: Vec::new(),
            stop: None,
        },
        tree,
        calls,
        variables: vec![None; tree.vars.len()],
        named_calls: Vec::new(),
        scratch: Vec::new(),
        r5900_upper_observed: r5900_upper_observed_map(function).1,
    };
    let label = |compiled: &Compiled<'_>, block: BlockId| {
        compiled
            .labels
            .get(&block)
            .copied()
            .ok_or_else(|| HirError::Invalid(format!("block {block} has no label in the tree")))
    };
    let mut observed = Vec::new();
    let mut exit_named = false;
    let mut pc = 0;
    let mut steps = 0;
    let exit = loop {
        if steps == max_steps {
            break Exit::Stop(StopReason::StepLimit);
        }
        steps += 1;
        let Some(step) = compiled.steps.get(pc) else {
            return invalid("control runs off the end of the tree");
        };
        pc += 1;
        match step {
            Step::Stmt(statement) => {
                state.statement(statement)?;
                if let Some(reason) = state.run.stop {
                    break Exit::Stop(reason);
                }
            }
            Step::Branch { cond, when, target } => {
                state.operand(cond.value, 0)?;
                match state.run.int(cond.value)? {
                    None => break Exit::Stop(StopReason::PoisonBranch),
                    Some(value) => {
                        if ((value == 1) != cond.negate) == *when {
                            pc = *target;
                        }
                    }
                }
            }
            Step::Jump(target) => pc = *target,
            Step::Switch {
                sel,
                table,
                default,
            } => {
                state.operand(*sel, 0)?;
                match state.run.int(*sel)? {
                    None => break Exit::Stop(StopReason::PoisonBranch),
                    Some(value) => {
                        pc = table
                            .iter()
                            .find(|&&(known, _)| u128::from(known) == value)
                            .map_or(*default, |&(_, at)| at);
                    }
                }
            }
            Step::Goto(block) => pc = label(&compiled, *block)?,
            Step::Exit(block) => {
                match state.exit_step(*block, calls, &mut observed, &mut exit_named)? {
                    ExitStep::Leave(exit) => break exit,
                    ExitStep::Next(next) => {
                        pc = match compiled.landings.get(&(*block, next)) {
                            Some(&landing) => landing,
                            None => label(&compiled, next)?,
                        };
                    }
                }
            }
        }
    };
    Ok(TreeTrace {
        events: state.run.events,
        named_calls: state.named_calls,
        exit,
        exit_named,
        observed,
    })
}

/// What a block's exit statement does when it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExitStep {
    /// Control leaves the function.
    Leave(Exit),
    /// An indirect jump continues in one of its inferred destinations:
    /// at the landing of the edge when there is one, else at its label.
    Next(BlockId),
}

impl TreeRun<'_> {
    /// Run the exit statement of `block`: what it shows is added to
    /// `observed`.
    fn exit_step(
        &mut self,
        block: BlockId,
        calls: &CallTable,
        observed: &mut Vec<(Variable, V)>,
        exit_named: &mut bool,
    ) -> Result<ExitStep, HirError> {
        let function = self.run.function;
        let state = self;
        Ok(ExitStep::Leave(
            match &function.blocks[block as usize].term {
                Terminator::Return {
                    values,
                    stack_pop_bytes,
                    ..
                } => {
                    if let Some((loc, value)) = returned_at(function, values) {
                        state.operand(value, 0)?;
                        let var = loc.var();
                        observed.push((
                            function.vars[usize::from(var)].variable.clone(),
                            state.run.get(value)?,
                        ));
                    }
                    Exit::Return {
                        target: None,
                        stack_pop_bytes: *stack_pop_bytes,
                    }
                }
                Terminator::TailCall { site, .. } => {
                    state.run.memory(site.mem)?;
                    let Some(call) = calls.of_block(block) else {
                        return invalid("tail call was not recovered");
                    };
                    for arg in &call.args {
                        state.operand(arg.value, 0)?;
                        if let ArgPlace::Register(var) = arg.place {
                            observed.push((
                                function.vars[usize::from(var)].variable.clone(),
                                state.run.get(arg.value)?,
                            ));
                        }
                    }
                    match site.target {
                        Target::Direct { address } => Exit::Leave { target: address },
                        Target::Indirect { .. } if call.name.is_some() => {
                            *exit_named = true;
                            Exit::IndirectJump { target: None }
                        }
                        Target::Indirect { value } => {
                            state.operand(value, 0)?;
                            Exit::IndirectJump {
                                target: state.run.int(value)?,
                            }
                        }
                    }
                }
                Terminator::IndirectJump {
                    target, targets, ..
                } => {
                    state.operand(*target, 0)?;
                    let address = state.run.int(*target)?;
                    let known = address.and_then(|address| {
                        targets.iter().copied().find(|&block| {
                            u128::from(function.blocks[block as usize].start) == address
                        })
                    });
                    match known {
                        Some(next) => return Ok(ExitStep::Next(next)),
                        None => Exit::IndirectJump { target: address },
                    }
                }
                Terminator::Unrecovered { target, .. } => match target {
                    Some(target) => Exit::Leave { target: *target },
                    None => Exit::Unresolved,
                },
                Terminator::NoReturn => Exit::Trap,
                Terminator::Switch { .. } => {
                    return Err(Unmodeled("switch terminator".into()).into());
                }
                Terminator::Jump(_) | Terminator::Branch { .. } => {
                    return invalid("a jump or branch is emitted as an exit");
                }
            },
        ))
    }
}

/// A run of an emitted tree's statements driven from outside, one
/// statement, condition or exit at a time, with the meaning `run_tree`
/// gives them. The check of the printed text runs the text's own control
/// structure with it.
pub struct TreeDriver<'a> {
    state: TreeRun<'a>,
    calls: &'a CallTable,
    observed: Vec<(Variable, V)>,
    exit_named: bool,
}

impl<'a> TreeDriver<'a> {
    pub fn new(
        function: &'a hir::Function,
        tree: &'a Tree,
        calls: &'a CallTable,
        seed: u64,
    ) -> Self {
        Self {
            state: TreeRun {
                run: HirRun {
                    function,
                    seed,
                    live_in: None,
                    values: vec![None; function.values.len()],
                    machine: Machine::scratch(seed).with_image(&tree.image),
                    clobbered_at: Default::default(),
                    events: Vec::new(),
                    stop: None,
                },
                tree,
                calls,
                variables: vec![None; tree.vars.len()],
                named_calls: Vec::new(),
                scratch: Vec::new(),
                r5900_upper_observed: r5900_upper_observed_map(function).1,
            },
            calls,
            observed: Vec::new(),
            exit_named: false,
        }
    }

    /// Run a statement. Returns why the run stopped, if it did.
    pub fn statement(&mut self, statement: &Stmt) -> Result<Option<StopReason>, HirError> {
        self.state.statement(statement)?;
        Ok(self.state.run.stop)
    }

    /// The value of a condition, `None` where it is poison.
    pub fn cond(&mut self, cond: Cond) -> Result<Option<bool>, HirError> {
        self.state.operand(cond.value, 0)?;
        Ok(self
            .state
            .run
            .int(cond.value)?
            .map(|value| (value == 1) != cond.negate))
    }

    /// The value of an operand as the text reads it.
    pub fn int(&mut self, value: ValueId) -> Result<Scalar, HirError> {
        self.state.operand(value, 0)?;
        Ok(self.state.run.int(value)?)
    }

    pub fn exit(&mut self, block: BlockId) -> Result<ExitStep, HirError> {
        self.state
            .exit_step(block, self.calls, &mut self.observed, &mut self.exit_named)
    }

    /// The trace of the run, which ended in `exit`.
    pub fn finish(self, exit: Exit) -> TreeTrace {
        TreeTrace {
            events: self.state.run.events,
            named_calls: self.state.named_calls,
            exit,
            exit_named: self.exit_named,
            observed: self.observed,
        }
    }
}

/// Check the trace of an emitted tree against the IR trace of the same
/// function from the same initial state.
///
/// The tree may only add knowledge: every event of the IR trace must
/// reappear in order, equal wherever the IR defines it, and what the
/// tree's exit shows must equal the IR machine's state wherever that is
/// defined. Where the IR trace stopped because control or an address
/// depended on poison, or either trace ran out of steps, the events up to
/// the shorter trace's end are compared and nothing after them. A call
/// the output names has no target value to compare.
pub fn check_refines_tree(ir: &IrTrace, tree: &TreeTrace) -> Result<(), String> {
    let step_limited = matches!(ir.exit, Exit::Stop(StopReason::StepLimit))
        || matches!(tree.exit, Exit::Stop(StopReason::StepLimit));
    let stopped_on_poison = matches!(
        ir.exit,
        Exit::Stop(StopReason::PoisonBranch | StopReason::PoisonAddress)
    );
    if matches!(tree.exit, Exit::Stop(StopReason::StepLimit)) && !matches!(ir.exit, Exit::Stop(_)) {
        return Err(format!(
            "the tree did not finish where the IR did: IR exit {:?} after {} events",
            ir.exit,
            ir.events.len()
        ));
    }
    let compared = if step_limited {
        ir.events.len().min(tree.events.len())
    } else {
        ir.events.len()
    };
    if tree.events.len() < compared
        || (!step_limited && !stopped_on_poison && tree.events.len() != compared)
    {
        return Err(format!(
            "event counts differ: IR {} and tree {}\nIR: {:?}\ntree: {:?}",
            ir.events.len(),
            tree.events.len(),
            ir.events,
            tree.events
        ));
    }
    for (index, (expected, actual)) in ir
        .events
        .iter()
        .zip(&tree.events)
        .take(compared)
        .enumerate()
    {
        let matches = match (expected, actual) {
            (
                Event::Call {
                    instruction,
                    target,
                    args,
                },
                Event::Call {
                    instruction: tree_instruction,
                    target: tree_target,
                    args: tree_args,
                },
            ) => {
                instruction == tree_instruction
                    && (tree.named_calls.contains(&index) || scalar_refines(*target, *tree_target))
                    && tree_args.iter().all(|(name, value)| {
                        args.iter().any(|(known, expected)| {
                            known == name
                                && (scalar_refines(*expected, *value)
                                    || (known.starts_with("r5900_r")
                                        && matches!(
                                            (*expected, *value),
                                            (Some(e), Some(v))
                                                if v <= u128::from(u64::MAX)
                                                    && (e & u128::from(u64::MAX)) == v
                                        )))
                        })
                    })
            }
            (expected, actual) => event_refines(expected, actual),
        };
        if !matches {
            return Err(format!(
                "event {index} differs: IR {expected:?} and tree {actual:?}"
            ));
        }
    }
    if step_limited || stopped_on_poison {
        return Ok(());
    }
    let exits_agree = match (&ir.exit, &tree.exit) {
        // The return address is not part of the text.
        (
            Exit::Return {
                stack_pop_bytes, ..
            },
            Exit::Return {
                stack_pop_bytes: tree_pop,
                ..
            },
        ) => stack_pop_bytes == tree_pop,
        (
            Exit::IndirectJump { target },
            Exit::IndirectJump {
                target: tree_target,
            },
        ) => tree.exit_named || scalar_refines(*target, *tree_target),
        (expected, actual) => expected == actual,
    };
    if !exits_agree {
        return Err(format!(
            "exits differ: IR {:?} and tree {:?}",
            ir.exit, tree.exit
        ));
    }
    for (variable, value) in &tree.observed {
        let expected = ir.machine.variable(variable);
        if !value_refines(&expected, value) {
            return Err(format!(
                "{variable:?} at exit: IR {expected:?} and tree {value:?}"
            ));
        }
    }
    Ok(())
}
