//! PowerPC semantics for zword IR, from the Power ISA Version 3.1, Book I.
//!
//! Exact effects describe successful execution of the modelled fixed-point
//! instructions: arithmetic (with the carry bit XER[CA] where an instruction
//! sets it), logical, rotate-and-mask, shifts, extensions, compares (which
//! write their condition-register field), condition-register logic and
//! moves, special-register moves of LR, CTR and XER, loads and stores of
//! general registers (with update forms, byte-reversed forms and load and
//! store multiple), scalar IEEE-754 floating-point loads, stores, moves,
//! arithmetic, conversions and comparisons, branches, calls and returns.
//! Memory is little-endian in zword's IR: a big-endian access is a byte swap
//! of the little-endian access, which keeps every consumer exact.
//!
//! Calls through `bl`, `bctrl` and `blrl` are summarized under the image's
//! calling convention (an assumption about the callee, so `partial`).
//! Division and the multiply-high word forms are `partial` (the
//! architecture leaves some results undefined). Everything else
//! (floating-point record forms updating CR1, vector and VSX instructions,
//! conditional returns, store-conditional, system calls, traps and other
//! special registers) is an explicit opaque effect whose reason names the
//! instruction.
//!
//! Conditional branches on a condition-register bit that a compare (or a
//! record form) of the same block set are lifted as a compare-and-branch on
//! the compare's own operands when no register those operands read was
//! written in between: the branch outcome is the same value, and the
//! pseudocode reads `if (a < b)` instead of a test of a CR bit.

use crate::analysis::{Block, InstructionRecord};
use crate::ir::{
    BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts,
    InstructionIr, LiftStatus, Location, MipsPredicate, PowerFloatOp, PowerVectorKind,
    PowerVectorOp, RegisterSlice, SelectCondition, Value, opaque,
};
use crate::power::{Insn, Op, Variant, decode::decode_with_gekko as decode_words, record_words};

/// Condition-register bits, one 1-bit root each, by CR bit number (CR0 LT
/// is bit 0): a compare writes four of them and a branch reads one, so a
/// test of a bit set in another block still reads as a comparison.
pub(crate) const CR_BITS: [&str; 32] = [
    "ppc_cr0_lt",
    "ppc_cr0_gt",
    "ppc_cr0_eq",
    "ppc_cr0_so",
    "ppc_cr1_lt",
    "ppc_cr1_gt",
    "ppc_cr1_eq",
    "ppc_cr1_so",
    "ppc_cr2_lt",
    "ppc_cr2_gt",
    "ppc_cr2_eq",
    "ppc_cr2_so",
    "ppc_cr3_lt",
    "ppc_cr3_gt",
    "ppc_cr3_eq",
    "ppc_cr3_so",
    "ppc_cr4_lt",
    "ppc_cr4_gt",
    "ppc_cr4_eq",
    "ppc_cr4_so",
    "ppc_cr5_lt",
    "ppc_cr5_gt",
    "ppc_cr5_eq",
    "ppc_cr5_so",
    "ppc_cr6_lt",
    "ppc_cr6_gt",
    "ppc_cr6_eq",
    "ppc_cr6_so",
    "ppc_cr7_lt",
    "ppc_cr7_gt",
    "ppc_cr7_eq",
    "ppc_cr7_so",
];
/// XER's summary-overflow and carry bits, 1-bit roots.
pub(crate) const SO: &str = "ppc_so";
pub(crate) const CA: &str = "ppc_ca";
/// XER's other bits (32 bits held; the SO and CA positions of this root
/// are not used).
pub(crate) const XER: &str = "ppc_xer";
const XER_SO_BIT: u32 = 31;
const XER_CA_BIT: u32 = 29;

/// Width of the PowerPC 1-bit roots, for `crate::ir::register_root_bits`.
pub(crate) fn is_bit_root(root: &str) -> bool {
    root == SO || root == CA || (root.starts_with("ppc_cr") && root.len() == 10)
}

/// Register root names of one variant.
#[derive(Clone, Copy)]
pub(crate) struct Names {
    pub bits: u8,
    pub gpr: [&'static str; 32],
    pub lr: &'static str,
    pub ctr: &'static str,
}

macro_rules! gprs {
    ($prefix:literal) => {
        [
            concat!($prefix, "0"),
            concat!($prefix, "1"),
            concat!($prefix, "2"),
            concat!($prefix, "3"),
            concat!($prefix, "4"),
            concat!($prefix, "5"),
            concat!($prefix, "6"),
            concat!($prefix, "7"),
            concat!($prefix, "8"),
            concat!($prefix, "9"),
            concat!($prefix, "10"),
            concat!($prefix, "11"),
            concat!($prefix, "12"),
            concat!($prefix, "13"),
            concat!($prefix, "14"),
            concat!($prefix, "15"),
            concat!($prefix, "16"),
            concat!($prefix, "17"),
            concat!($prefix, "18"),
            concat!($prefix, "19"),
            concat!($prefix, "20"),
            concat!($prefix, "21"),
            concat!($prefix, "22"),
            concat!($prefix, "23"),
            concat!($prefix, "24"),
            concat!($prefix, "25"),
            concat!($prefix, "26"),
            concat!($prefix, "27"),
            concat!($prefix, "28"),
            concat!($prefix, "29"),
            concat!($prefix, "30"),
            concat!($prefix, "31"),
        ]
    };
}

pub(crate) const NAMES64: Names = Names {
    bits: 64,
    gpr: gprs!("ppc_r"),
    lr: "ppc_lr",
    ctr: "ppc_ctr",
};

pub(crate) const NAMES32: Names = Names {
    bits: 32,
    gpr: gprs!("ppc32_r"),
    lr: "ppc32_lr",
    ctr: "ppc32_ctr",
};

pub(crate) const FPRS: [&str; 32] = gprs!("ppc_f");
/// Gekko/Broadway paired-single slot 1 of each FPR (IR schema 1061 on): the
/// FPR root holds ps0. Only quantized loads and stores (`psq_l`, `psq_st`)
/// name these roots; the paired-single arithmetic that writes them is a
/// bounded opaque effect that lists them.
pub(crate) const PS1_FPRS: [&str; 32] = gprs!("ppc_ps1_f");

/// Whether `root` is a floating-point register root (an FPR, or its
/// paired-single slot 1).
pub(crate) fn is_float_root(root: &str) -> bool {
    FPRS.contains(&root) || PS1_FPRS.contains(&root)
}

/// The Gekko/Broadway paired-single slot-1 root corresponding to a ps0 FPR
/// root (`ppc_f{n}` -> `ppc_ps1_f{n}`).
pub(crate) fn ps1_root_for(root: &str) -> Option<&'static str> {
    FPRS.iter()
        .position(|&name| name == root)
        .map(|index| PS1_FPRS[index])
}

pub(crate) fn names(variant: Variant) -> &'static Names {
    if variant.wide() { &NAMES64 } else { &NAMES32 }
}

/// Whether a call keeps `root`, a bit of the condition register: the
/// PowerPC ELF ABIs make the fields `cr2` to `cr4` nonvolatile. Calls keep
/// them from IR schema `POWER_FLOAT_IR_SCHEMA_VERSION` on.
pub(crate) fn call_keeps_condition(convention: CallConvention, schema: u32, root: &str) -> bool {
    schema >= crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION
        && matches!(
            convention,
            CallConvention::Ppc32Sysv
                | CallConvention::Ppc64ElfV1
                | CallConvention::Ppc64ElfV2
                | CallConvention::Xbox360
        )
        && ["ppc_cr2_", "ppc_cr3_", "ppc_cr4_"]
            .iter()
            .any(|field| root.starts_with(field))
}

/// The calling convention of an image's code.
pub(crate) fn convention(variant: Variant) -> CallConvention {
    match variant {
        Variant::Ppc32 | Variant::Ppc32Gekko => CallConvention::Ppc32Sysv,
        Variant::Ppc64 => CallConvention::Ppc64ElfV1,
        Variant::Xenon => CallConvention::Xbox360,
        Variant::Ppc64Le => CallConvention::Ppc64ElfV2,
    }
}

/// A compare whose condition-register field result a later branch may use
/// directly: `left` against `right`, both read before the compare.
#[derive(Clone)]
struct Compared {
    signed: bool,
    left: Value,
    right: Value,
    /// Register roots the operands read.
    reads: Vec<&'static str>,
}

struct Lifter<'a> {
    variant: Variant,
    names: &'static Names,
    bits: u16,
    fields: [Option<Compared>; 8],
    /// The function's entry address.
    entry: u64,
    /// IR schema `POWER_FLOAT_IR_SCHEMA_VERSION` or later: scalar
    /// floating-point arithmetic, single-precision memory, `stmw` as one
    /// `StoreWords32`, and paired-single quantized memory. Earlier schemas
    /// keep the v0.2.0 lift (floating-point arithmetic opaque, `stmw` as
    /// separate word stores) so artifacts of frozen profiles reproduce.
    float: bool,
    /// Xbox 360: the addresses of the calls of register save helpers
    /// (`analysis::xenon_saves`).
    saves: &'a std::collections::BTreeSet<u64>,
}

/// Lift every record of a block in order. `entry` is the function's entry
/// address: on 64-bit ELFv2 code, r12 holds it there by the ABI.
///
/// `schema_version` is the IR schema lifted to: below
/// `POWER_FLOAT_IR_SCHEMA_VERSION` the earlier (v0.2.0) lift is kept.
#[cfg(test)]
pub(crate) fn lift_block(
    block: &Block,
    variant: Variant,
    entry: u64,
    schema_version: u32,
) -> Vec<InstructionIr> {
    lift_block_with_saves(block, variant, entry, schema_version, &Default::default())
}

/// [`lift_block`] with the register save helpers an Xbox 360 function calls.
pub(crate) fn lift_block_with_saves(
    block: &Block,
    variant: Variant,
    entry: u64,
    schema_version: u32,
    saves: &std::collections::BTreeSet<u64>,
) -> Vec<InstructionIr> {
    let mut lifter = Lifter {
        saves,
        variant,
        names: names(variant),
        bits: u16::from(names(variant).bits),
        fields: Default::default(),
        entry,
        float: schema_version >= crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION,
    };
    let mut previous_end = None;
    block
        .instructions
        .iter()
        .map(|record| {
            if previous_end != Some(record.address) {
                lifter.fields = Default::default();
            }
            previous_end = record.address.checked_add(u64::from(record.size));
            match decode(record, variant) {
                Some(instruction) => lifter.lift(record, &instruction),
                None => {
                    lifter.fields = Default::default();
                    opaque(record, "invalid or unrecognized PowerPC instruction bytes")
                }
            }
        })
        .collect()
}

fn decode(record: &InstructionRecord, variant: Variant) -> Option<Insn> {
    if !record.address.is_multiple_of(4) || record.flow == "invalid" {
        return None;
    }
    let (word, next) = record_words(variant, &record.bytes.as_str())?;
    let instruction = if variant == Variant::Xenon {
        crate::power::decode::decode_xenon(word, record.address)?
    } else {
        decode_words(
            word,
            next,
            record.address,
            variant.wide(),
            variant.is_gekko(),
        )?
    };
    (u32::from(instruction.len) == record.size).then_some(instruction)
}

fn constant(value: u64, bits: u16) -> Value {
    let value = if bits >= 64 {
        value
    } else {
        value & ((1 << bits) - 1)
    };
    Value::Constant { value, bits }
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

/// A value of `bits` bits as a 64-bit value.
fn to64(value: Value, bits: u16, signed: bool) -> Value {
    if bits >= 64 {
        value
    } else {
        extend(value, 64, signed)
    }
}

fn select(
    predicate: MipsPredicate,
    left: Value,
    right: Value,
    yes: Value,
    no: Value,
    bits: u16,
) -> Value {
    Value::Select {
        condition: SelectCondition::Compare {
            predicate,
            operands: Box::new([left, right]),
        },
        when_true: Box::new(yes),
        when_false: Box::new(no),
        bits,
    }
}

fn slice(root: &str, low_bit: u8, bits: u8) -> RegisterSlice {
    RegisterSlice {
        root: root.into(),
        low_bit,
        bits,
    }
}

fn reg(root: &str, low_bit: u8, bits: u8) -> Location {
    Location::Register {
        slice: slice(root, low_bit, bits),
    }
}

fn read_loc(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

fn write_loc(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

type Lifted = Option<(LiftStatus, Vec<Effect>)>;

fn exact(effects: Vec<Effect>) -> Lifted {
    Some((LiftStatus::Exact, effects))
}

fn partial(effects: Vec<Effect>) -> Lifted {
    Some((LiftStatus::Partial, effects))
}

/// Register operand numbers of a decoded instruction, in order.
fn regs(instruction: &Insn) -> Vec<u8> {
    instruction
        .operands()
        .iter()
        .filter_map(|op| match op {
            Op::R(n) => Some(*n),
            _ => None,
        })
        .collect()
}

fn imm(instruction: &Insn, index: usize) -> Option<i64> {
    instruction
        .operands()
        .iter()
        .filter_map(|op| match op {
            Op::Imm(v) => Some(*v),
            _ => None,
        })
        .nth(index)
}

fn mem(instruction: &Insn) -> Option<(i64, u8)> {
    instruction.operands().iter().find_map(|op| match op {
        Op::Mem(d, b) => Some((*d, *b)),
        _ => None,
    })
}

/// `address` moved by `delta` bytes.
fn offset_address(address: &EffectiveAddress, delta: i64) -> EffectiveAddress {
    EffectiveAddress::from(EffectiveAddressParts {
        segment: address.segment.clone(),
        linear_bits: address.linear_bits,
        base: address.base.clone(),
        index: address.index.clone(),
        index_signed: address.index_signed,
        scale: address.scale,
        displacement: address.displacement.wrapping_add(delta),
        address_bits: address.address_bits,
        absolute: address.absolute.map(|absolute| {
            let end = absolute.wrapping_add_signed(delta);
            if address.address_bits == 32 {
                end & 0xffff_ffff
            } else {
                end
            }
        }),
    })
}

/// Fields of the raw word.
fn rt(word: u32) -> u8 {
    ((word >> 21) & 31) as u8
}
fn ra(word: u32) -> u8 {
    ((word >> 16) & 31) as u8
}
fn rb(word: u32) -> u8 {
    ((word >> 11) & 31) as u8
}

/// Mask with bits `mb..=me` set in IBM numbering of a `width`-bit word.
fn mask(mb: u32, me: u32, width: u32) -> u64 {
    let ones = |from: u32, to: u32| -> u64 {
        // IBM bits from..=to of a width-bit value, as LSB-numbered bits.
        let high = width - 1 - from;
        let low = width - 1 - to;
        let span = high - low + 1;
        let bits = if span >= 64 {
            u64::MAX
        } else {
            (1u64 << span) - 1
        };
        bits << low
    };
    if mb <= me {
        ones(mb, me)
    } else {
        ones(0, me) | ones(mb, width - 1)
    }
}

impl Lifter<'_> {
    fn gpr_root(&self, n: u8) -> &'static str {
        self.names.gpr[usize::from(n & 31)]
    }

    fn gpr(&self, n: u8) -> Location {
        reg(self.gpr_root(n), 0, self.names.bits)
    }

    fn read(&self, n: u8) -> Value {
        read_loc(self.gpr(n))
    }

    /// The low 32 bits of a register.
    fn read32(&self, n: u8) -> Value {
        read_loc(reg(self.gpr_root(n), 0, 32))
    }

    /// RA, or zero for register 0 (the `(RA|0)` operand).
    fn read_or_zero(&self, n: u8) -> Value {
        if n == 0 {
            constant(0, self.bits)
        } else {
            self.read(n)
        }
    }

    fn write(&self, n: u8, value: Value) -> Effect {
        write_loc(self.gpr(n), value)
    }

    fn c(&self, value: u64) -> Value {
        constant(value, self.bits)
    }

    fn bin(&self, op: BinaryOp, left: Value, right: Value) -> Value {
        binary(op, left, right, self.bits)
    }

    /// A 32-bit value widened to the register (unsigned unless asked).
    fn widen(&self, value: Value, signed: bool) -> Value {
        if self.bits == 32 {
            value
        } else {
            extend(value, self.bits, signed)
        }
    }

    /// Effective address `(RA|0) + D` of a D-form access.
    fn address(&self, base: u8, displacement: i64) -> EffectiveAddress {
        let (base, absolute, displacement) = if base == 0 {
            (None, Some(self.variant.wrap(displacement as u64)), 0)
        } else {
            (
                Some(slice(self.gpr_root(base), 0, self.names.bits)),
                None,
                displacement,
            )
        };
        EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            linear_bits: None,
            base,
            index: None,
            index_signed: false,
            scale: 1,
            displacement,
            address_bits: self.names.bits,
            absolute,
        })
    }

    /// Effective address `(RA|0) + RB` of an X-form access.
    fn indexed(&self, base: u8, index: u8) -> EffectiveAddress {
        let index_slice = slice(self.gpr_root(index), 0, self.names.bits);
        if base == 0 {
            return EffectiveAddress::from(EffectiveAddressParts {
                segment: None,
                linear_bits: None,
                base: Some(index_slice),
                index: None,
                index_signed: false,
                scale: 1,
                displacement: 0,
                address_bits: self.names.bits,
                absolute: None,
            });
        }
        EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            linear_bits: None,
            base: Some(slice(self.gpr_root(base), 0, self.names.bits)),
            index: Some(index_slice),
            index_signed: false,
            scale: 1,
            displacement: 0,
            address_bits: self.names.bits,
            absolute: None,
        })
    }

    /// A memory value in the image's byte order.
    fn load(&self, address: EffectiveAddress, bits: u16, reversed: bool) -> Value {
        let raw = read_loc(Location::Memory { address, bits });
        // Little-endian IR memory: swap for big-endian data, or for a
        // byte-reversed access in a little-endian image.
        if bits > 8 && (self.variant.little_endian() == reversed) {
            Value::ByteSwap {
                value: Box::new(raw),
                bits,
                lane_bits: bits,
            }
        } else {
            raw
        }
    }

    fn store(&self, address: EffectiveAddress, bits: u16, value: Value, reversed: bool) -> Effect {
        let value = if bits > 8 && (self.variant.little_endian() == reversed) {
            Value::ByteSwap {
                value: Box::new(value),
                bits,
                lane_bits: bits,
            }
        } else {
            value
        };
        write_loc(Location::Memory { address, bits }, value)
    }

    fn cr_bit(bit: u8) -> Location {
        reg(CR_BITS[usize::from(bit & 31)], 0, 1)
    }

    /// The writes of CR field `field` by comparing `left` with `right`: LT,
    /// GT and EQ from the comparison, SO copied from XER.
    fn compare_bits(&self, field: u8, signed: bool, left: Value, right: Value) -> Vec<Effect> {
        let bit = |predicate, a: Value, b: Value| {
            select(predicate, a, b, constant(1, 1), constant(0, 1), 1)
        };
        let (lt, gt) = if signed {
            (
                bit(MipsPredicate::Lt, left.clone(), right.clone()),
                bit(MipsPredicate::Gt, left.clone(), right.clone()),
            )
        } else {
            // a >u b is b <u a.
            (
                bit(MipsPredicate::Ltu, left.clone(), right.clone()),
                bit(MipsPredicate::Ltu, right.clone(), left.clone()),
            )
        };
        let eq = bit(MipsPredicate::Eq, left, right);
        let base = 4 * (field & 7);
        vec![
            write_loc(Self::cr_bit(base), lt),
            write_loc(Self::cr_bit(base + 1), gt),
            write_loc(Self::cr_bit(base + 2), eq),
            write_loc(Self::cr_bit(base + 3), read_loc(reg(SO, 0, 1))),
        ]
    }

    /// Record form: CR0 from the signed comparison of the result with zero.
    fn record_cr0(&self, result: Value, bits: u16) -> Vec<Effect> {
        let zero = constant(0, bits);
        self.compare_bits(0, true, result, zero)
    }

    fn lift(&mut self, record: &InstructionRecord, instruction: &Insn) -> InstructionIr {
        let mut compared = None;
        let lifted = self.lift_one(record, instruction, &mut compared);
        let (status, effects) = lifted.unwrap_or_else(|| {
            (
                LiftStatus::Opaque,
                vec![Effect::Opaque {
                    reason: format!("PowerPC {} is not modelled", full_mnemonic(instruction)),
                }],
            )
        });
        self.update_fields(&effects, compared);
        InstructionIr {
            address: record.address,
            size: record.size,
            bytes: record.bytes.as_str().into(),
            status,
            effects,
            pe_import: None,
        }
    }

    /// Forget fused compares whose operands this instruction's effects may
    /// change, then remember the compare this instruction made.
    fn update_fields(&mut self, effects: &[Effect], compared: Option<(u8, Compared)>) {
        let mut written: Vec<&str> = Vec::new();
        let mut everything = false;
        for effect in effects {
            match effect {
                Effect::Write {
                    destination: Location::Register { slice },
                    ..
                } => written.push(slice.root.as_str()),
                Effect::Write { .. }
                | Effect::StoreAligned { .. }
                | Effect::StoreWords32 { .. }
                | Effect::Nop
                | Effect::RiscvBranch { .. } => {}
                Effect::Branch { .. } => {}
                Effect::Aarch64Divide { destination, .. } => {
                    written.push(destination.root.as_str())
                }
                Effect::PowerFloat {
                    destination,
                    cr_field,
                    duplicate_ps1,
                    ..
                } => {
                    if let Some(Location::Register { slice }) = destination {
                        written.push(slice.root.as_str());
                        if *duplicate_ps1 && let Some(ps1) = ps1_root_for(slice.root.as_str()) {
                            written.push(ps1);
                        }
                    }
                    if let Some(field) = cr_field {
                        let base = 4 * usize::from(*field & 7);
                        for bit in 0..4 {
                            written.push(CR_BITS[base + bit]);
                        }
                    }
                }
                _ => everything = true,
            }
        }
        let condition_written = written.iter().any(|root| CR_BITS.contains(root));
        if everything || (condition_written && compared.is_none()) {
            self.fields = Default::default();
        } else {
            for field in &mut self.fields {
                if field
                    .as_ref()
                    .is_some_and(|c| c.reads.iter().any(|root| written.contains(root)))
                {
                    *field = None;
                }
            }
        }
        if let Some((field, compared)) = compared {
            self.fields[usize::from(field & 7)] = Some(compared);
        }
    }

    fn lift_one(
        &mut self,
        record: &InstructionRecord,
        instruction: &Insn,
        compared: &mut Option<(u8, Compared)>,
    ) -> Lifted {
        let word = instruction.word;
        let pc = record.address;
        let next = self
            .variant
            .wrap(pc.wrapping_add(u64::from(instruction.len)));
        let bits = self.bits;
        let r = regs(instruction);
        let m = instruction.mnemonic;
        if instruction.len == 8 {
            return self.prefixed(instruction, pc);
        }
        if self.variant.is_gekko() && matches!(word >> 26, 4 | 56 | 57 | 60 | 61) {
            return self.gekko_ps(word, instruction);
        }
        if self.variant == Variant::Xenon
            && let Some(lifted) = self.xenon_vector(word, instruction)
        {
            return lifted;
        }
        if self.variant == Variant::Xenon
            && let Some(lifted) = self.xenon_system(word, instruction)
        {
            return lifted;
        }
        // Xbox 360 addresses have 32 bits, in registers of 64: `lis` of an
        // address with the top bit set is taken as that address, not as its
        // sign extension. The upper half differs from the machine's; code
        // that computes 64-bit values does not build them from `lis`.
        if self.variant == Variant::Xenon && word >> 26 == 15 && ra(word) == 0 {
            return exact(vec![
                self.write(rt(word), self.c(u64::from(word & 0xffff) << 16)),
            ]);
        }
        match word >> 26 {
            7 => {
                // mulli
                let value = self.bin(
                    BinaryOp::Multiply,
                    self.read(ra(word)),
                    self.c(i64::from(word as u16 as i16) as u64),
                );
                return exact(vec![self.write(rt(word), value)]);
            }
            8 => return self.subfic(word),
            10 | 11 => return self.compare_immediate(word, compared),
            12 | 13 => return self.addic(word, word >> 26 == 13, compared),
            // ELFv2 global entry: `addis r2,r12,hi` as the function's first
            // instruction. The ABI has the caller put the global entry
            // address in r12, so the TOC pointer is a constant.
            15 if pc == self.entry && self.bits == 64 && ra(word) == 12 && rt(word) == 2 => {
                let simm = i64::from(word as u16 as i16);
                return exact(vec![
                    self.write(2, self.c(pc.wrapping_add_signed(simm << 16))),
                ]);
            }
            14 | 15 => {
                let simm = i64::from(word as u16 as i16);
                let value = if word >> 26 == 15 { simm << 16 } else { simm };
                let value = if ra(word) == 0 {
                    self.c(value as u64)
                } else {
                    self.bin(BinaryOp::Add, self.read(ra(word)), self.c(value as u64))
                };
                return exact(vec![self.write(rt(word), value)]);
            }
            16 => return self.branch_conditional(word, pc, next, record),
            18 if self.saves.contains(&pc) => {
                return exact(vec![write_loc(
                    reg(self.names.lr, 0, self.names.bits),
                    self.c(next),
                )]);
            }
            18 => {
                let target = instruction.target?;
                return self.transfer(
                    word & 1 != 0,
                    ControlTarget::Direct { address: target },
                    next,
                );
            }
            19 if (word >> 1) & 0x3ff == 16
                && instruction.mnemonic != "blr"
                && instruction.mnemonic != "blrl" =>
            {
                return self.branch_conditional(word, pc, next, record);
            }
            19 => return self.op19(word, instruction, next, compared),
            20 | 21 | 23 => return self.rotate_word(word, compared),
            24..=29 => {
                if word == 0x6000_0000 {
                    return exact(vec![Effect::Nop]);
                }
                let ui = u64::from(word as u16);
                let (op, value) = match word >> 26 {
                    24 => (BinaryOp::Or, ui),
                    25 => (BinaryOp::Or, ui << 16),
                    26 => (BinaryOp::Xor, ui),
                    27 => (BinaryOp::Xor, ui << 16),
                    28 => (BinaryOp::And, ui),
                    _ => (BinaryOp::And, ui << 16),
                };
                let result = self.bin(op, self.read(rt(word)), self.c(value));
                let mut effects = vec![self.write(ra(word), result.clone())];
                if word >> 26 >= 28 {
                    effects.extend(self.record_cr0(result.clone(), bits));
                    *compared = Some((0, self.zero_compare(ra(word))));
                }
                return exact(effects);
            }
            30 => return self.rotate_double(word, compared),
            31 => return self.op31(word, instruction, compared),
            32..=45 | 58 | 62 => return self.memory_d(word, instruction),
            46 | 47 => return self.multiple(word),
            48..=55 if self.float => return self.float_memory(word, instruction),
            50 | 51 | 54 | 55 => return self.float_memory(word, instruction),
            59 | 63 if self.float => return self.float_op(word, instruction),
            _ => {}
        }
        let _ = (r, m);
        None
    }

    fn zero_compare(&self, register: u8) -> Compared {
        Compared {
            signed: true,
            left: self.read(register),
            right: self.c(0),
            reads: vec![self.gpr_root(register)],
        }
    }

    fn subfic(&self, word: u32) -> Lifted {
        // RT = ~RA + SI + 1 = SI - RA; CA = carry of that addition.
        let si = self.c(i64::from(word as u16 as i16) as u64);
        let a = self.read(ra(word));
        let result = self.bin(BinaryOp::Subtract, si.clone(), a.clone());
        // Carry of ~a + si + 1 is set when a <=u si (no borrow).
        let ca = select(MipsPredicate::Ltu, si, a, constant(0, 1), constant(1, 1), 1);
        exact(vec![
            self.write(rt(word), result),
            write_loc(reg(CA, 0, 1), ca),
        ])
    }

    fn addic(&self, word: u32, record: bool, compared: &mut Option<(u8, Compared)>) -> Lifted {
        let si = self.c(i64::from(word as u16 as i16) as u64);
        let a = self.read(ra(word));
        let result = self.bin(BinaryOp::Add, a.clone(), si);
        // Unsigned overflow of the sum: result <u a.
        let ca = select(
            MipsPredicate::Ltu,
            result.clone(),
            a,
            constant(1, 1),
            constant(0, 1),
            1,
        );
        let mut effects = vec![
            self.write(rt(word), result.clone()),
            write_loc(reg(CA, 0, 1), ca),
        ];
        if record {
            effects.extend(self.record_cr0(result, self.bits));
            *compared = Some((0, self.zero_compare(rt(word))));
        }
        exact(effects)
    }

    fn compare_operands(&self, wide: bool, signed: bool, register: u8) -> Value {
        if wide {
            self.read(register)
        } else if self.bits == 32 {
            self.read(register)
        } else {
            extend(self.read32(register), 64, signed)
        }
    }

    fn compare_immediate(&self, word: u32, compared: &mut Option<(u8, Compared)>) -> Lifted {
        let signed = word >> 26 == 11;
        let wide = word & (1 << 21) != 0;
        if wide && self.bits == 32 {
            return None; // 64-bit compares are not 32-bit code.
        }
        let left = self.compare_operands(wide, signed, ra(word));
        let value = if signed {
            i64::from(word as u16 as i16) as u64
        } else {
            u64::from(word as u16)
        };
        let right = self.c(value);
        let field = ((word >> 23) & 7) as u8;
        *compared = Some((
            field,
            Compared {
                signed,
                left: left.clone(),
                right: right.clone(),
                reads: vec![self.gpr_root(ra(word))],
            },
        ));
        exact(self.compare_bits(field, signed, left, right))
    }

    fn compare_register(
        &self,
        word: u32,
        signed: bool,
        compared: &mut Option<(u8, Compared)>,
    ) -> Lifted {
        let wide = word & (1 << 21) != 0;
        if wide && self.bits == 32 {
            return None;
        }
        let left = self.compare_operands(wide, signed, ra(word));
        let right = self.compare_operands(wide, signed, rb(word));
        let field = ((word >> 23) & 7) as u8;
        *compared = Some((
            field,
            Compared {
                signed,
                left: left.clone(),
                right: right.clone(),
                reads: vec![self.gpr_root(ra(word)), self.gpr_root(rb(word))],
            },
        ));
        exact(self.compare_bits(field, signed, left, right))
    }

    /// `bl`, `b`: a call with the link (under the image's convention) or a
    /// branch.
    fn transfer(&self, link: bool, target: ControlTarget, next: u64) -> Lifted {
        if !link {
            return exact(vec![Effect::Branch {
                target,
                condition: None,
            }]);
        }
        // `bl .+4` (or `bcl 20,31,.+4`) reads the PC into LR.
        if matches!(target, ControlTarget::Direct { address } if address == next) {
            return exact(vec![
                write_loc(reg(self.names.lr, 0, self.names.bits), self.c(next)),
                Effect::Branch {
                    target,
                    condition: None,
                },
            ]);
        }
        partial(vec![Effect::AbiCall {
            target,
            convention: convention(self.variant),
            link_address: Some(next),
            go_evidence: None,
        }])
    }

    fn branch_conditional(
        &self,
        word: u32,
        pc: u64,
        next: u64,
        record: &InstructionRecord,
    ) -> Lifted {
        let bo = rt(word);
        let bi = ra(word);
        let link = word & 1 != 0;
        let target = if word >> 26 == 19 {
            // A conditional `bclr`: the analysis gave its taken path the
            // address of a `blr`, whose execution is the same return.
            if link || (word >> 11) & 3 != 0 || crate::power::decode::bo_always(bo) {
                return None;
            }
            record
                .successors
                .iter()
                .copied()
                .find(|&successor| successor != next)?
        } else {
            crate::power::decode::decode(word, None, pc, self.variant.wide())?.target?
        };
        if crate::power::decode::bo_always(bo) {
            return self.transfer(link, ControlTarget::Direct { address: target }, next);
        }
        if link {
            return None; // A conditional call is not modelled.
        }
        let ctr_test = bo & 4 == 0;
        let cr_test = bo & 16 == 0;
        let mut effects = Vec::new();
        let condition = match (ctr_test, cr_test) {
            (true, false) => {
                let ctr = read_loc(reg(self.names.ctr, 0, self.names.bits));
                let decremented = self.bin(BinaryOp::Subtract, ctr, self.c(1));
                effects.push(write_loc(
                    reg(self.names.ctr, 0, self.names.bits),
                    decremented.clone(),
                ));
                // BO bit 1 (value 2): branch when the new CTR is zero.
                let predicate = if bo & 2 != 0 {
                    MipsPredicate::Eq
                } else {
                    MipsPredicate::Ne
                };
                (predicate, decremented, self.c(0))
            }
            (false, true) => self.cr_condition(bi, bo & 8 != 0),
            _ => return None, // Combined CTR and CR conditions are not modelled.
        };
        effects.push(Effect::RiscvBranch {
            target,
            predicate: condition.0,
            left: condition.1,
            right: Box::new(condition.2),
        });
        exact(effects)
    }

    /// The branch condition "CR bit `bi` equals `sense`", on the operands of
    /// the compare that set it when this block shows that compare.
    fn cr_condition(&self, bi: u8, sense: bool) -> (MipsPredicate, Value, Value) {
        let field = bi / 4;
        let bit = bi % 4;
        if bit < 3
            && let Some(compared) = &self.fields[usize::from(field)]
        {
            let (left, right) = (compared.left.clone(), compared.right.clone());
            use MipsPredicate::*;
            return match (bit, sense, compared.signed) {
                (0, true, true) => (Lt, left, right),
                (0, false, true) => (Ge, left, right),
                (1, true, true) => (Gt, left, right),
                (1, false, true) => (Le, left, right),
                (0, true, false) => (Ltu, left, right),
                (0, false, false) => (Geu, left, right),
                // a >u b is b <u a; a <=u b is b >=u a.
                (1, true, false) => (Ltu, right, left),
                (1, false, false) => (Geu, right, left),
                (_, true, _) => (Eq, left, right),
                (_, false, _) => (Ne, left, right),
            };
        }
        let value = read_loc(Self::cr_bit(bi));
        let predicate = if sense {
            MipsPredicate::Ne
        } else {
            MipsPredicate::Eq
        };
        (predicate, extend(value, 32, false), constant(0, 32))
    }

    fn op19(
        &self,
        word: u32,
        instruction: &Insn,
        next: u64,
        compared: &mut Option<(u8, Compared)>,
    ) -> Lifted {
        let _ = compared;
        let lr = || reg(self.names.lr, 0, self.names.bits);
        let ctr = || reg(self.names.ctr, 0, self.names.bits);
        let aligned = |location: Location| self.bin(BinaryOp::And, read_loc(location), self.c(!3));
        match instruction.mnemonic {
            "blr" => exact(vec![Effect::RegisterReturn {
                target: aligned(lr()),
            }]),
            "bctr" => exact(vec![Effect::Branch {
                target: ControlTarget::Indirect {
                    value: aligned(ctr()),
                },
                condition: None,
            }]),
            "bctrl" | "blrl" => {
                let source = if instruction.mnemonic == "bctrl" {
                    ctr()
                } else {
                    lr()
                };
                partial(vec![Effect::AbiCall {
                    target: ControlTarget::Indirect {
                        value: aligned(source),
                    },
                    convention: convention(self.variant),
                    link_address: Some(next),
                    go_evidence: None,
                }])
            }
            "isync" => exact(vec![Effect::Nop]),
            "mcrf" => {
                let to = 4 * ((word >> 23) & 7) as u8;
                let from = 4 * ((word >> 18) & 7) as u8;
                exact(
                    (0..4)
                        .map(|bit| {
                            write_loc(Self::cr_bit(to + bit), read_loc(Self::cr_bit(from + bit)))
                        })
                        .collect(),
                )
            }
            "crnor" | "crandc" | "crxor" | "crnand" | "crand" | "creqv" | "crorc" | "cror"
            | "crset" | "crclr" | "crmove" | "crnot" => {
                let a = read_loc(Self::cr_bit(ra(word)));
                let b = read_loc(Self::cr_bit(rb(word)));
                let not = |v| binary(BinaryOp::Xor, v, constant(1, 1), 1);
                let and = |x, y| binary(BinaryOp::And, x, y, 1);
                let or = |x, y| binary(BinaryOp::Or, x, y, 1);
                let xor = |x, y| binary(BinaryOp::Xor, x, y, 1);
                let value = match (word >> 1) & 0x3ff {
                    33 => not(or(a, b)),
                    129 => and(a, not(b)),
                    193 => xor(a, b),
                    225 => not(and(a, b)),
                    257 => and(a, b),
                    289 => not(xor(a, b)),
                    417 => or(a, not(b)),
                    449 => or(a, b),
                    _ => return None,
                };
                exact(vec![write_loc(Self::cr_bit(rt(word)), value)])
            }
            _ => None,
        }
    }

    /// The rotated low word, duplicated into both halves on 64-bit code
    /// (ROTL32), masked by `mask`.
    fn rotated_word(&self, source: u8, amount: Value, mb: u32, me: u32) -> Value {
        let rotated = binary(BinaryOp::RotateLeft, self.read32(source), amount, 32);
        let low_mask = mask(mb, me, 32);
        if self.bits == 32 || mb <= me {
            let value = binary(BinaryOp::And, rotated, constant(low_mask, 32), 32);
            return self.widen(value, false);
        }
        // A wrapping mask on 64-bit code keeps bits of the copy in the
        // upper word: MASK(mb+32, me+32) of rotl32 || rotl32.
        let full = mask(mb + 32, me + 32, 64);
        let wide = extend(rotated, 64, false);
        let doubled = binary(
            BinaryOp::Or,
            binary(BinaryOp::ShiftLeft, wide.clone(), constant(32, 64), 64),
            wide,
            64,
        );
        binary(BinaryOp::And, doubled, constant(full, 64), 64)
    }

    fn rotate_word(&self, word: u32, compared: &mut Option<(u8, Compared)>) -> Lifted {
        let rs = rt(word);
        let dest = ra(word);
        let sh = u32::from(rb(word));
        let mb = (word >> 6) & 31;
        let me = (word >> 1) & 31;
        let value = match word >> 26 {
            21 => {
                // Readable forms of the common aliases.
                if self.float && sh == 0 && mb == 0 && me == 31 {
                    // `clrrwi rA, rS, 0`, which Microsoft's compiler writes:
                    // a copy of the word.
                    self.widen(self.read32(rs), false)
                } else if mb == 0 && me == 31 - sh {
                    self.widen(
                        binary(
                            BinaryOp::ShiftLeft,
                            self.read32(rs),
                            constant(sh.into(), 32),
                            32,
                        ),
                        false,
                    )
                } else if sh != 0 && mb == 32 - sh && me == 31 {
                    self.widen(
                        binary(
                            BinaryOp::ShiftRight,
                            self.read32(rs),
                            constant(mb.into(), 32),
                            32,
                        ),
                        false,
                    )
                } else if sh == 0 && mb <= me {
                    self.widen(
                        binary(
                            BinaryOp::And,
                            self.read32(rs),
                            constant(mask(mb, me, 32), 32),
                            32,
                        ),
                        false,
                    )
                } else {
                    self.rotated_word(rs, constant(sh.into(), 32), mb, me)
                }
            }
            23 => {
                let amount = binary(BinaryOp::And, self.read32(rb(word)), constant(31, 32), 32);
                self.rotated_word(rs, amount, mb, me)
            }
            _ => {
                // rlwimi: insert under the mask.
                let m = if self.bits == 32 || mb <= me {
                    mask(mb, me, 32)
                } else {
                    mask(mb + 32, me + 32, 64)
                };
                let rotated = self.rotated_word(rs, constant(sh.into(), 32), mb, me);
                let kept = self.bin(BinaryOp::And, self.read(dest), self.c(!m));
                self.bin(BinaryOp::Or, rotated, kept)
            }
        };
        let mut effects = vec![self.write(dest, value.clone())];
        if word & 1 != 0 {
            effects.extend(self.record_cr0(value, self.bits));
            *compared = Some((0, self.zero_compare(dest)));
        }
        exact(effects)
    }

    fn rotate_double(&self, word: u32, compared: &mut Option<(u8, Compared)>) -> Lifted {
        if self.bits == 32 {
            return None;
        }
        let rs = rt(word);
        let dest = ra(word);
        let sh = u32::from(rb(word)) | (((word >> 1) & 1) << 5);
        let mbe = ((word >> 6) & 31) | (((word >> 5) & 1) << 5);
        let source = self.read(rs);
        let rotl = |amount: Value| binary(BinaryOp::RotateLeft, source.clone(), amount, 64);
        let and = |value: Value, m: u64| binary(BinaryOp::And, value, constant(m, 64), 64);
        let value = match (word >> 2) & 7 {
            // rldicl: rotate, keep bits mb..63.
            0 => {
                let m = mask(mbe, 63, 64);
                if sh == 0 {
                    and(source.clone(), m)
                } else if sh + mbe == 64 {
                    // srdi
                    binary(
                        BinaryOp::ShiftRight,
                        source.clone(),
                        constant(mbe.into(), 64),
                        64,
                    )
                } else if mbe == 0 {
                    rotl(constant(sh.into(), 64))
                } else {
                    and(rotl(constant(sh.into(), 64)), m)
                }
            }
            // rldicr: rotate, keep bits 0..me.
            1 => {
                let m = mask(0, mbe, 64);
                if mbe + sh == 63 {
                    binary(
                        BinaryOp::ShiftLeft,
                        source.clone(),
                        constant(sh.into(), 64),
                        64,
                    )
                } else {
                    and(rotl(constant(sh.into(), 64)), m)
                }
            }
            // rldic: rotate, keep bits mb..63-sh.
            2 => {
                let m = mask(mbe, 63 - sh, 64);
                and(rotl(constant(sh.into(), 64)), m)
            }
            // rldimi: insert under MASK(mb, 63-sh).
            3 => {
                let m = mask(mbe, 63 - sh, 64);
                let inserted = and(rotl(constant(sh.into(), 64)), m);
                binary(BinaryOp::Or, inserted, and(self.read(dest), !m), 64)
            }
            4 => {
                let amount = binary(BinaryOp::And, self.read(rb(word)), constant(63, 64), 64);
                let m = if (word >> 1) & 1 == 0 {
                    mask(mbe, 63, 64)
                } else {
                    mask(0, mbe, 64)
                };
                and(rotl(amount), m)
            }
            _ => return None,
        };
        let mut effects = vec![self.write(dest, value.clone())];
        if word & 1 != 0 {
            effects.extend(self.record_cr0(value, 64));
            *compared = Some((0, self.zero_compare(dest)));
        }
        exact(effects)
    }

    fn memory_d(&self, word: u32, instruction: &Insn) -> Lifted {
        let (displacement, base) = mem(instruction)?;
        let target = rt(word);
        let address = self.address(base, displacement);
        let update = matches!(
            instruction.mnemonic,
            "lwzu" | "lbzu" | "stwu" | "stbu" | "lhzu" | "lhau" | "sthu" | "ldu" | "stdu"
        );
        let mut effects = Vec::new();
        let load = |bits: u16, signed: bool| {
            let value = self.load(address.clone(), bits, false);
            if bits == self.bits {
                value
            } else {
                extend(value, self.bits, signed)
            }
        };
        let source = |bits: u8| read_loc(reg(self.gpr_root(target), 0, bits));
        match instruction.mnemonic {
            "lwz" | "lwzu" => effects.push(self.write(target, load(32, false))),
            "lbz" | "lbzu" => effects.push(self.write(target, load(8, false))),
            "lhz" | "lhzu" => effects.push(self.write(target, load(16, false))),
            "lha" | "lhau" => effects.push(self.write(target, load(16, true))),
            "lwa" if self.bits == 64 => effects.push(self.write(target, load(32, true))),
            "ld" | "ldu" if self.bits == 64 => effects.push(self.write(target, load(64, false))),
            "stw" | "stwu" => effects.push(self.store(address.clone(), 32, source(32), false)),
            "stb" | "stbu" => effects.push(self.store(address.clone(), 8, source(8), false)),
            "sth" | "sthu" => effects.push(self.store(address.clone(), 16, source(16), false)),
            "std" | "stdu" if self.bits == 64 => {
                effects.push(self.store(address.clone(), 64, source(64), false))
            }
            _ => return None,
        }
        if update {
            effects.push(self.write(
                base,
                self.bin(BinaryOp::Add, self.read(base), self.c(displacement as u64)),
            ));
        }
        exact(effects)
    }

    /// lmw / stmw: registers RT..31 at consecutive words.
    fn multiple(&self, word: u32) -> Lifted {
        let first = rt(word);
        let base = ra(word);
        let displacement = i64::from(word as u16 as i16);
        if self.float && word >> 26 != 46 && self.bits == 32 && first < 31 {
            // Multiple `Effect::Write` to memory in one instruction triggers
            // the SSA builder's conflicting-writes downgrade; pack consecutive
            // 32-bit word stores into a single `Effect::StoreWords32` effect.
            let address = self.address(base, displacement);
            let values = (first..32)
                .map(|register| {
                    let value = self.read32(register);
                    if !self.variant.little_endian() {
                        Value::ByteSwap {
                            value: Box::new(value),
                            bits: 32,
                            lane_bits: 32,
                        }
                    } else {
                        value
                    }
                })
                .collect();
            return exact(vec![Effect::StoreWords32 { address, values }]);
        }
        let mut effects = Vec::new();
        for (index, register) in (first..32).enumerate() {
            let address = self.address(base, displacement + 4 * index as i64);
            if word >> 26 == 46 {
                effects
                    .push(self.write(register, self.widen(self.load(address, 32, false), false)));
            } else {
                effects.push(self.store(address, 32, self.read32(register), false));
            }
        }
        exact(effects)
    }

    /// D-form scalar floating-point loads and stores (`lfs*`, `lfd*`, `stfs*`, `stfd*`).
    fn float_memory(&self, word: u32, instruction: &Insn) -> Lifted {
        let (displacement, base) = mem(instruction)?;
        let frs = usize::from(rt(word));
        let fpr = reg(FPRS[frs], 0, 64);
        let address = self.address(base, displacement);
        let big_endian = !self.variant.little_endian();
        let mut effects = match instruction.mnemonic {
            "lfs" | "lfsu" => vec![Effect::PowerFloat {
                op: PowerFloatOp::WidenSingle,
                single: true,
                operands: vec![self.load(address, 32, false)],
                destination: Some(fpr),
                cr_field: None,
                duplicate_ps1: self.variant.is_gekko(),
            }],
            "lfd" | "lfdu" => vec![write_loc(fpr, self.load(address, 64, false))],
            "stfs" | "stfsu" => vec![Effect::PowerFloat {
                op: PowerFloatOp::NarrowSingleStore { big_endian },
                single: true,
                operands: vec![read_loc(fpr)],
                destination: Some(Location::Memory { address, bits: 32 }),
                cr_field: None,
                duplicate_ps1: false,
            }],
            "stfd" | "stfdu" => vec![self.store(address, 64, read_loc(fpr), false)],
            _ => return None,
        };
        if instruction.mnemonic.ends_with('u') {
            effects.push(self.write(
                base,
                self.bin(BinaryOp::Add, self.read(base), self.c(displacement as u64)),
            ));
        }
        exact(effects)
    }

    /// Gekko/Broadway quantized loads and stores with GQR0 (`I = 0`), IR
    /// schema 1061 on: the FPR holds paired-single slot 0 and `PS1_FPRS` slot
    /// 1. GQR0 is assumed to hold its conventional value 0 (single-precision
    /// floats, no scaling), which the OS sets before `main` and compilers
    /// rely on for spills and FPR saves; so the lift is `partial`
    /// (`ir::power_paired_memory_partial`). `W = 1` moves slot 0 alone (a
    /// load sets slot 1 to 1.0). Other GQRs stay bounded opaque effects.
    fn paired_memory(&self, word: u32, mnemonic: &str) -> Lifted {
        let primary = word >> 26;
        let (w_bit, i_field, address, update) = match primary {
            56..=61 => {
                let displacement = i64::from(((word & 0xfff) << 20) as i32 >> 20);
                (
                    (word >> 15) & 1,
                    (word >> 12) & 7,
                    self.address(ra(word), displacement),
                    matches!(primary, 57 | 61),
                )
            }
            4 => (
                (word >> 10) & 1,
                (word >> 7) & 7,
                self.indexed(ra(word), rb(word)),
                matches!((word >> 1) & 0x3f, 38 | 39),
            ),
            _ => return None,
        };
        if i_field != 0 {
            return None;
        }
        let store = match mnemonic {
            "psq_l" | "psq_lu" | "psq_lx" | "psq_lux" => false,
            "psq_st" | "psq_stu" | "psq_stx" | "psq_stux" => true,
            _ => return None,
        };
        let frs = usize::from(rt(word));
        let fpr = reg(FPRS[frs], 0, 64);
        let ps1 = reg(PS1_FPRS[frs], 0, 64);
        let big_endian = !self.variant.little_endian();
        let mut effects = Vec::with_capacity(3);
        if store {
            effects.push(if w_bit == 0 {
                Effect::PowerFloat {
                    op: PowerFloatOp::PairedSingleStore { big_endian },
                    single: true,
                    operands: vec![read_loc(fpr), read_loc(ps1)],
                    destination: Some(Location::Memory {
                        address: address.clone(),
                        bits: 64,
                    }),
                    cr_field: None,
                    duplicate_ps1: false,
                }
            } else {
                Effect::PowerFloat {
                    op: PowerFloatOp::NarrowSingleStore { big_endian },
                    single: true,
                    operands: vec![read_loc(fpr)],
                    destination: Some(Location::Memory {
                        address: address.clone(),
                        bits: 32,
                    }),
                    cr_field: None,
                    duplicate_ps1: false,
                }
            });
        } else {
            effects.push(Effect::PowerFloat {
                op: PowerFloatOp::WidenSingle,
                single: true,
                operands: vec![self.load(address.clone(), 32, false)],
                destination: Some(fpr),
                cr_field: None,
                duplicate_ps1: false,
            });
            effects.push(if w_bit == 0 {
                Effect::PowerFloat {
                    op: PowerFloatOp::WidenSingle,
                    single: true,
                    operands: vec![self.load(offset_address(&address, 4), 32, false)],
                    destination: Some(ps1),
                    cr_field: None,
                    duplicate_ps1: false,
                }
            } else {
                write_loc(ps1, self.c(1.0_f64.to_bits()))
            });
        }
        if update {
            let base = ra(word);
            let value = if primary == 4 {
                self.bin(BinaryOp::Add, self.read(base), self.read(rb(word)))
            } else {
                self.bin(
                    BinaryOp::Add,
                    self.read(base),
                    self.c(address.displacement as u64),
                )
            };
            effects.push(self.write(base, value));
        }
        Some((LiftStatus::Partial, effects))
    }

    /// Scalar floating-point register arithmetic, moves, conversions and
    /// comparisons (primary opcodes 59 and 63).
    fn float_op(&self, word: u32, instruction: &Insn) -> Lifted {
        let m = instruction.mnemonic;
        if m == "fcmpu" || m == "fcmpo" {
            let field = ((word >> 23) & 7) as u8;
            let fa = read_loc(reg(FPRS[usize::from(ra(word))], 0, 64));
            let fb = read_loc(reg(FPRS[usize::from(rb(word))], 0, 64));
            let op = if m == "fcmpu" {
                PowerFloatOp::CompareUnordered
            } else {
                PowerFloatOp::CompareOrdered
            };
            return exact(vec![Effect::PowerFloat {
                op,
                single: false,
                operands: vec![fa, fb],
                destination: None,
                cr_field: Some(field),
                duplicate_ps1: false,
            }]);
        }
        // Record forms (Rc = 1) copy FPSCR exception summary into CR1; keep opaque.
        if word & 1 != 0 {
            return None;
        }
        let fd = reg(FPRS[usize::from(rt(word))], 0, 64);
        let fa = read_loc(reg(FPRS[usize::from(ra(word))], 0, 64));
        let fb = read_loc(reg(FPRS[usize::from(rb(word))], 0, 64));
        let fc = read_loc(reg(FPRS[usize::from(((word >> 6) & 31) as u8)], 0, 64));
        if m == "fmr" {
            return exact(vec![write_loc(fd, fb)]);
        }
        let single = (word >> 26) == 59;
        let (op, single, operands) = match m {
            "fadd" | "fadds" => (PowerFloatOp::Add, single, vec![fa, fb]),
            "fsub" | "fsubs" => (PowerFloatOp::Subtract, single, vec![fa, fb]),
            "fmul" | "fmuls" => (PowerFloatOp::Multiply, single, vec![fa, fc]),
            "fdiv" | "fdivs" => (PowerFloatOp::Divide, single, vec![fa, fb]),
            "fmadd" | "fmadds" => (PowerFloatOp::FusedMultiplyAdd, single, vec![fa, fc, fb]),
            "fmsub" | "fmsubs" => (
                PowerFloatOp::FusedMultiplySubtract,
                single,
                vec![fa, fc, fb],
            ),
            "fnmadd" | "fnmadds" => (
                PowerFloatOp::NegatedFusedMultiplyAdd,
                single,
                vec![fa, fc, fb],
            ),
            "fnmsub" | "fnmsubs" => (
                PowerFloatOp::NegatedFusedMultiplySubtract,
                single,
                vec![fa, fc, fb],
            ),
            "fsqrt" | "fsqrts" => (PowerFloatOp::SquareRoot, single, vec![fb]),
            "fre" | "fres" => (PowerFloatOp::ReciprocalEstimate, single, vec![fb]),
            "frsqrte" | "frsqrtes" => (PowerFloatOp::ReciprocalSqrtEstimate, single, vec![fb]),
            "fsel" => (PowerFloatOp::Select, false, vec![fa, fc, fb]),
            "fneg" => (PowerFloatOp::Negate, false, vec![fb]),
            "fabs" => (PowerFloatOp::Abs, false, vec![fb]),
            "fnabs" => (PowerFloatOp::NegateAbs, false, vec![fb]),
            "fcpsgn" => (PowerFloatOp::CopySign, false, vec![fa, fb]),
            "frsp" => (PowerFloatOp::RoundSingle, true, vec![fb]),
            "frin" => (PowerFloatOp::RoundNearest, false, vec![fb]),
            "friz" => (PowerFloatOp::RoundZero, false, vec![fb]),
            "frip" => (PowerFloatOp::RoundPlusInf, false, vec![fb]),
            "frim" => (PowerFloatOp::RoundMinusInf, false, vec![fb]),
            "fctiw" => (
                PowerFloatOp::ToInt32 {
                    signed: true,
                    trunc: false,
                },
                false,
                vec![fb],
            ),
            "fctiwz" => (
                PowerFloatOp::ToInt32 {
                    signed: true,
                    trunc: true,
                },
                false,
                vec![fb],
            ),
            "fctiwu" => (
                PowerFloatOp::ToInt32 {
                    signed: false,
                    trunc: false,
                },
                false,
                vec![fb],
            ),
            "fctiwuz" => (
                PowerFloatOp::ToInt32 {
                    signed: false,
                    trunc: true,
                },
                false,
                vec![fb],
            ),
            "fctid" => (
                PowerFloatOp::ToInt64 {
                    signed: true,
                    trunc: false,
                },
                false,
                vec![fb],
            ),
            "fctidz" => (
                PowerFloatOp::ToInt64 {
                    signed: true,
                    trunc: true,
                },
                false,
                vec![fb],
            ),
            "fctidu" => (
                PowerFloatOp::ToInt64 {
                    signed: false,
                    trunc: false,
                },
                false,
                vec![fb],
            ),
            "fctiduz" => (
                PowerFloatOp::ToInt64 {
                    signed: false,
                    trunc: true,
                },
                false,
                vec![fb],
            ),
            "fcfid" | "fcfids" => (PowerFloatOp::FromInt64 { signed: true }, single, vec![fb]),
            "fcfidu" | "fcfidus" => (PowerFloatOp::FromInt64 { signed: false }, single, vec![fb]),
            _ => return None,
        };
        let partial_domain = matches!(
            op,
            PowerFloatOp::ToInt32 { .. }
                | PowerFloatOp::ReciprocalEstimate
                | PowerFloatOp::ReciprocalSqrtEstimate
        );
        let status = if partial_domain {
            LiftStatus::Partial
        } else {
            LiftStatus::Exact
        };
        Some((
            status,
            vec![Effect::PowerFloat {
                op,
                single,
                operands,
                destination: Some(fd),
                cr_field: None,
                duplicate_ps1: self.variant.is_gekko() && single,
            }],
        ))
    }

    /// Gekko/Broadway paired-single instructions (GameCube/Wii DOL):
    /// lift as `BoundedOpaque` writing only their architectural destinations so
    /// GPRs and stack frames stay intact instead of terminating the block.
    fn gekko_ps(&self, word: u32, instruction: &Insn) -> Lifted {
        let m = instruction.mnemonic;
        if self.float
            && let Some(lifted) = self.paired_memory(word, m)
        {
            return Some(lifted);
        }
        let mut registers = Vec::new();
        let mut memory = false;
        match m {
            "psq_l" | "psq_lx" => {
                registers.push(FPRS[usize::from(rt(word))].to_owned());
                if self.float {
                    registers.push(PS1_FPRS[usize::from(rt(word))].to_owned());
                }
            }
            "psq_lu" | "psq_lux" => {
                registers.push(FPRS[usize::from(rt(word))].to_owned());
                if self.float {
                    registers.push(PS1_FPRS[usize::from(rt(word))].to_owned());
                }
                registers.push(self.gpr_root(ra(word)).to_owned());
            }
            "psq_st" | "psq_stx" | "dcbz_l" => {
                memory = true;
            }
            "psq_stu" | "psq_stux" => {
                registers.push(self.gpr_root(ra(word)).to_owned());
                memory = true;
            }
            "ps_cmpu0" | "ps_cmpu1" | "ps_cmpo0" | "ps_cmpo1" => {
                let base = 4 * usize::from(((word >> 23) & 7) as u8);
                for bit in 0..4 {
                    registers.push(CR_BITS[base + bit].to_owned());
                }
            }
            _ => {
                registers.push(FPRS[usize::from(rt(word))].to_owned());
                if self.float {
                    registers.push(PS1_FPRS[usize::from(rt(word))].to_owned());
                }
                if instruction.rc {
                    for bit in 4..8 {
                        registers.push(CR_BITS[bit].to_owned());
                    }
                }
            }
        }
        Some((
            LiftStatus::Partial,
            vec![Effect::BoundedOpaque {
                reason: format!("Gekko paired-single: {}", full_mnemonic(instruction)),
                registers,
                segment_bases: Vec::new(),
                flags: false,
                direction_flag: false,
                memory,
            }],
        ))
    }

    /// Xbox 360 instructions that are not modeled but whose effect on the
    /// function is known to be small.
    fn xenon_system(&self, word: u32, instruction: &Insn) -> Option<Lifted> {
        let name = full_mnemonic(instruction);
        // A conditional trap (`twllei r11, 0`: the divisor is zero) changes
        // nothing where the code goes on.
        if matches!(word >> 26, 2 | 3) && word >> 21 & 31 != 31
            || word >> 26 == 31 && matches!(word >> 1 & 0x3ff, 4 | 68) && word >> 21 & 31 != 31
        {
            return Some(partial(vec![Effect::Nop]));
        }
        let target = || vec![self.gpr_root(rt(word)).to_owned()];
        let (registers, memory) = match name.as_str() {
            "mfmsr" | "mftb" | "mftbu" => (target(), false),
            "mtmsrd" | "mtmsr" => (Vec::new(), false),
            "dcbzl" => (Vec::new(), true),
            "stwcx." | "stdcx." => (
                CR_BITS[..4].iter().map(|bit| (*bit).to_owned()).collect(),
                true,
            ),
            _ => return None,
        };
        Some(partial(vec![Effect::BoundedOpaque {
            reason: format!("Xbox 360: {name}"),
            registers,
            segment_bases: Vec::new(),
            flags: false,
            direction_flag: false,
            memory,
        }]))
    }

    fn op31(&self, word: u32, instruction: &Insn, compared: &mut Option<(u8, Compared)>) -> Lifted {
        let t = rt(word);
        let a = ra(word);
        let b = rb(word);
        let rc = word & 1 != 0;
        let bits = self.bits;
        let m = instruction.mnemonic;
        let ca_loc = || reg(CA, 0, 1);
        let ca = || extend(read_loc(ca_loc()), bits, false);
        // Destination is RA for logical, shift and extension forms.
        let logical = |value: Value| -> Lifted {
            let mut effects = vec![self.write(a, value.clone())];
            if rc {
                effects.extend(self.record_cr0(value, bits));
            }
            exact(effects)
        };
        let arithmetic = |value: Value| -> Lifted {
            if instruction.oe {
                return None; // XER[OV] and XER[SO] updates are not modelled.
            }
            let mut effects = vec![self.write(t, value.clone())];
            if rc {
                effects.extend(self.record_cr0(value, bits));
            }
            exact(effects)
        };
        let set_rc = |compared: &mut Option<(u8, Compared)>, register: u8| {
            if rc {
                *compared = Some((0, self.zero_compare(register)));
            }
        };
        let lifted = match m {
            "cmpw" | "cmpd" => return self.compare_register(word, true, compared),
            "cmplw" | "cmpld" => return self.compare_register(word, false, compared),
            "mr" => logical(self.read(t)),
            "and" => logical(self.bin(BinaryOp::And, self.read(t), self.read(b))),
            "or" => logical(self.bin(BinaryOp::Or, self.read(t), self.read(b))),
            "xor" => logical(self.bin(BinaryOp::Xor, self.read(t), self.read(b))),
            "andc" => logical(self.bin(
                BinaryOp::And,
                self.read(t),
                self.bin(BinaryOp::Xor, self.read(b), self.c(u64::MAX)),
            )),
            "orc" => logical(self.bin(
                BinaryOp::Or,
                self.read(t),
                self.bin(BinaryOp::Xor, self.read(b), self.c(u64::MAX)),
            )),
            "nand" | "nor" | "eqv" | "not" => {
                let inner = match m {
                    "nand" => BinaryOp::And,
                    "eqv" => BinaryOp::Xor,
                    _ => BinaryOp::Or,
                };
                let right = if m == "not" {
                    self.read(t)
                } else {
                    self.read(b)
                };
                logical(self.bin(
                    BinaryOp::Xor,
                    self.bin(inner, self.read(t), right),
                    self.c(u64::MAX),
                ))
            }
            "extsb" | "extsh" | "extsw" => {
                let from = match m {
                    "extsb" => 8,
                    "extsh" => 16,
                    _ => 32,
                };
                if from == bits {
                    return None;
                }
                logical(extend(
                    read_loc(reg(self.gpr_root(t), 0, from as u8)),
                    bits,
                    true,
                ))
            }
            "cntlzw" => logical(self.widen(
                Value::CountLeadingZeros {
                    value: Box::new(self.read32(t)),
                    bits: 32,
                },
                false,
            )),
            "cntlzd" if bits == 64 => logical(Value::CountLeadingZeros {
                value: Box::new(self.read(t)),
                bits: 64,
            }),
            "slw" | "srw" | "sraw" => {
                let op = match m {
                    "slw" => BinaryOp::ShiftLeft,
                    "srw" => BinaryOp::ShiftRight,
                    _ => BinaryOp::ShiftArithmeticRight,
                };
                let count = binary(BinaryOp::And, self.read32(b), constant(63, 32), 32);
                if m == "sraw" {
                    let result =
                        self.widen_signed(binary(op, self.read32(t), count.clone(), 32), 32);
                    return self.arithmetic_shift_carry(a, result, self.read32(t), count, 32, rc);
                }
                logical(self.widen(binary(op, self.read32(t), count, 32), false))
            }
            "srad" if bits == 64 => {
                let count = binary(BinaryOp::And, self.read(b), constant(127, 64), 64);
                let result = binary(
                    BinaryOp::ShiftArithmeticRight,
                    self.read(t),
                    count.clone(),
                    64,
                );
                return self.arithmetic_shift_carry(a, result, self.read(t), count, 64, rc);
            }
            "sld" | "srd" if bits == 64 => {
                let op = if m == "sld" {
                    BinaryOp::ShiftLeft
                } else {
                    BinaryOp::ShiftRight
                };
                let count = binary(BinaryOp::And, self.read(b), constant(127, 64), 64);
                logical(binary(op, self.read(t), count, 64))
            }
            "srawi" | "sradi" => {
                let (width, shift) = if m == "srawi" {
                    (32_u16, u64::from(b))
                } else {
                    if bits != 64 {
                        return None;
                    }
                    (64, imm(instruction, 0)? as u64)
                };
                let source = if width == 32 {
                    self.read32(t)
                } else {
                    self.read(t)
                };
                let result = self.widen_signed(
                    binary(
                        BinaryOp::ShiftArithmeticRight,
                        source.clone(),
                        constant(shift, width),
                        width,
                    ),
                    width,
                );
                // CA: the source is negative and a one bit was shifted out.
                let lost = binary(
                    BinaryOp::And,
                    source.clone(),
                    constant(
                        if shift >= 64 {
                            u64::MAX
                        } else {
                            (1u64 << shift) - 1
                        },
                        width,
                    ),
                    width,
                );
                let negative = select(
                    MipsPredicate::Lt,
                    to64(source, width, true),
                    constant(0, 64),
                    constant(1, 1),
                    constant(0, 1),
                    1,
                );
                let carry = select(
                    MipsPredicate::Ne,
                    to64(lost, width, false),
                    constant(0, 64),
                    negative,
                    constant(0, 1),
                    1,
                );
                let mut effects = vec![self.write(a, result.clone()), write_loc(ca_loc(), carry)];
                if rc {
                    effects.extend(self.record_cr0(result, bits));
                }
                exact(effects)
            }
            "add" => arithmetic(self.bin(BinaryOp::Add, self.read(a), self.read(b))),
            // subf RT,RA,RB (printed sub RT,RB,RA): RB - RA.
            "sub" => arithmetic(self.bin(BinaryOp::Subtract, self.read(b), self.read(a))),
            "neg" => arithmetic(self.bin(BinaryOp::Subtract, self.c(0), self.read(a))),
            "mullw" => arithmetic(if bits == 32 {
                binary(BinaryOp::Multiply, self.read(a), self.read(b), 32)
            } else {
                binary(
                    BinaryOp::Multiply,
                    extend(self.read32(a), 64, true),
                    extend(self.read32(b), 64, true),
                    64,
                )
            }),
            "mulld" if bits == 64 => {
                arithmetic(self.bin(BinaryOp::Multiply, self.read(a), self.read(b)))
            }
            "mulhd" | "mulhdu" if bits == 64 => arithmetic(Value::MultiplyHigh {
                left: Box::new(self.read(a)),
                right: Box::new(self.read(b)),
                signed: m == "mulhd",
            }),
            "mulhw" | "mulhwu" => {
                // The high word of the 64-bit product; on 64-bit code the
                // upper half of RT is undefined (partial).
                let signed = m == "mulhw";
                let product = binary(
                    BinaryOp::Multiply,
                    extend(self.read32(a), 64, signed),
                    extend(self.read32(b), 64, signed),
                    64,
                );
                let high = binary(BinaryOp::ShiftRight, product, constant(32, 64), 64);
                let value = if bits == 32 {
                    // A Binary keeps the low `bits` of its result: the
                    // high word, truncated to the 32-bit register.
                    binary(BinaryOp::Or, high, constant(0, 32), 32)
                } else {
                    high
                };
                if rc {
                    return None;
                }
                let status = if bits == 32 {
                    LiftStatus::Exact
                } else {
                    LiftStatus::Partial
                };
                Some((status, vec![self.write(t, value)]))
            }
            // The record form compares the quotient with zero.
            "divw" | "divwu" if rc && !instruction.oe && self.variant == Variant::Xenon => {
                let value = Value::MipsDivide {
                    left: Box::new(self.read32(a)),
                    right: Box::new(self.read32(b)),
                    signed: m == "divw",
                    remainder: false,
                };
                let quotient = self.widen(value, false);
                let mut effects = self.record_cr0(quotient.clone(), bits);
                effects.push(self.write(t, quotient));
                partial(effects)
            }
            "divw" | "divwu" | "divd" | "divdu" => {
                if rc || instruction.oe {
                    return None;
                }
                let width: u16 = if m.starts_with("divw") { 32 } else { 64 };
                if width > bits {
                    return None;
                }
                // The quotient on the defined domain; a zero divisor and
                // the signed overflow pair leave RT undefined (partial),
                // exactly the domain of `Value::MipsDivide` for words.
                if width == 32 {
                    return partial(vec![self.write(
                        t,
                        self.widen(
                            Value::MipsDivide {
                                left: Box::new(self.read32(a)),
                                right: Box::new(self.read32(b)),
                                signed: !m.ends_with('u'),
                                remainder: false,
                            },
                            false,
                        ),
                    )]);
                }
                let operand = |n| self.read(n);
                partial(vec![Effect::Aarch64Divide {
                    destination: slice(self.gpr_root(t), 0, width as u8),
                    dividend: operand(a),
                    divisor: Box::new(operand(b)),
                    bits: width,
                    signed: !m.ends_with('u'),
                }])
            }
            "modsw" | "moduw" => {
                // The remainder on the defined domain (partial outside it).
                partial(vec![self.write(
                    t,
                    self.widen(
                        Value::MipsDivide {
                            left: Box::new(self.read32(a)),
                            right: Box::new(self.read32(b)),
                            signed: m == "modsw",
                            remainder: true,
                        },
                        false,
                    ),
                )])
            }
            "subc" | "addc" | "adde" | "subfe" | "addze" | "subfze" | "addme" | "subfme" => {
                if instruction.oe || rc {
                    return None;
                }
                // Sum = x + y + carry_in; CA = carry out of the register width.
                let not = |v: Value| self.bin(BinaryOp::Xor, v, self.c(u64::MAX));
                let (x, y, carry_in): (Value, Value, Option<Value>) = match m {
                    "addc" => (self.read(a), self.read(b), None),
                    // subfc RT,RA,RB (printed subc RT,RB,RA) = ~RA + RB + 1.
                    "subc" => (not(self.read(a)), self.read(b), Some(self.c(1))),
                    "adde" => (self.read(a), self.read(b), Some(ca())),
                    "subfe" => (not(self.read(a)), self.read(b), Some(ca())),
                    "addze" => (self.read(a), self.c(0), Some(ca())),
                    "subfze" => (not(self.read(a)), self.c(0), Some(ca())),
                    "addme" => (self.read(a), self.c(u64::MAX), Some(ca())),
                    _ => (not(self.read(a)), self.c(u64::MAX), Some(ca())),
                };
                let partial_sum = self.bin(BinaryOp::Add, x.clone(), y);
                let first = select(
                    MipsPredicate::Ltu,
                    partial_sum.clone(),
                    x,
                    constant(1, 1),
                    constant(0, 1),
                    1,
                );
                let (sum, carry) = match carry_in {
                    None => (partial_sum, first),
                    Some(carry_in) => {
                        let sum = self.bin(BinaryOp::Add, partial_sum.clone(), carry_in);
                        let second = select(
                            MipsPredicate::Ltu,
                            sum.clone(),
                            partial_sum,
                            constant(1, 1),
                            constant(0, 1),
                            1,
                        );
                        (sum, binary(BinaryOp::Or, first, second, 1))
                    }
                };
                exact(vec![self.write(t, sum), write_loc(ca_loc(), carry)])
            }
            "isel" | "iseleq" | "isellt" | "iselgt" => {
                let bc = ((word >> 6) & 31) as u8;
                let (predicate, left, right) = self.cr_condition(bc, true);
                exact(vec![self.write(
                    t,
                    select(
                        predicate,
                        left,
                        right,
                        self.read_or_zero(a),
                        self.read(b),
                        bits,
                    ),
                )])
            }
            "mflr" => exact(vec![
                self.write(t, read_loc(reg(self.names.lr, 0, self.names.bits))),
            ]),
            "mfctr" => exact(vec![
                self.write(t, read_loc(reg(self.names.ctr, 0, self.names.bits))),
            ]),
            "mtlr" => exact(vec![write_loc(
                reg(self.names.lr, 0, self.names.bits),
                self.read(t),
            )]),
            "mtctr" => exact(vec![write_loc(
                reg(self.names.ctr, 0, self.names.bits),
                self.read(t),
            )]),
            "mfcr" | "mfocrf" => {
                // `mfocrf` moves one field and leaves the other bits
                // undefined; the Xbox 360's compiler reads a vector
                // compare's `cr6` with it. They are taken as zeros.
                let fields = (word >> 12) & 255;
                let one =
                    self.variant == Variant::Xenon && m == "mfocrf" && fields.is_power_of_two();
                let moved = |bit: &u8| !one || fields & (0x80 >> (bit / 4)) != 0;
                // CR bit n is bit 31-n of the 32-bit image.
                let value = (0..32_u8).filter(moved).fold(constant(0, 32), |acc, bit| {
                    let placed = binary(
                        BinaryOp::ShiftLeft,
                        extend(read_loc(Self::cr_bit(bit)), 32, false),
                        constant(u64::from(31 - bit), 32),
                        32,
                    );
                    binary(BinaryOp::Or, acc, placed, 32)
                });
                exact(vec![self.write(t, self.widen(value, false))])
            }
            "mtcr" | "mtcrf" | "mtocrf" => {
                let fields = (word >> 12) & 255;
                let source = self.read32(t);
                let mut effects = Vec::new();
                for bit in 0..32_u8 {
                    // FXM bit 7-k selects CR field k.
                    if fields & (0x80 >> (bit / 4)) == 0 {
                        continue;
                    }
                    let value = binary(
                        BinaryOp::And,
                        binary(
                            BinaryOp::ShiftRight,
                            source.clone(),
                            constant(u64::from(31 - bit), 32),
                            32,
                        ),
                        constant(1, 32),
                        32,
                    );
                    effects.push(write_loc(
                        Self::cr_bit(bit),
                        select(
                            MipsPredicate::Ne,
                            value,
                            constant(0, 32),
                            constant(1, 1),
                            constant(0, 1),
                            1,
                        ),
                    ));
                }
                if effects.is_empty() {
                    effects.push(Effect::Nop);
                }
                exact(effects)
            }
            "lbzx" | "lhzx" | "lhax" | "lwzx" | "lwax" | "ldx" | "lbzux" | "lhzux" | "lhaux"
            | "lwzux" | "lwaux" | "ldux" | "stbx" | "sthx" | "stwx" | "stdx" | "stbux"
            | "sthux" | "stwux" | "stdux" | "lwbrx" | "lhbrx" | "ldbrx" | "stwbrx" | "sthbrx"
            | "stdbrx" | "lwarx" | "ldarx" | "lbarx" | "lharx" => {
                return self.memory_x(word, instruction);
            }
            "lfsx" | "lfsux" | "stfsx" | "stfsux" if !self.float => return None,
            "lfsx" | "lfsux" | "stfsx" | "stfsux" | "lfdx" | "stfdx" | "lfdux" | "stfdux" => {
                let fpr = reg(FPRS[usize::from(t)], 0, 64);
                let address = self.indexed(a, b);
                let big_endian = !self.variant.little_endian();
                let mut effects = match m {
                    "lfsx" | "lfsux" => vec![Effect::PowerFloat {
                        op: PowerFloatOp::WidenSingle,
                        single: true,
                        operands: vec![self.load(address, 32, false)],
                        destination: Some(fpr),
                        cr_field: None,
                        duplicate_ps1: self.variant.is_gekko(),
                    }],
                    "stfsx" | "stfsux" => vec![Effect::PowerFloat {
                        op: PowerFloatOp::NarrowSingleStore { big_endian },
                        single: true,
                        operands: vec![read_loc(fpr)],
                        destination: Some(Location::Memory { address, bits: 32 }),
                        cr_field: None,
                        duplicate_ps1: false,
                    }],
                    "lfdx" | "lfdux" => vec![write_loc(fpr, self.load(address, 64, false))],
                    _ => vec![self.store(address, 64, read_loc(fpr), false)],
                };
                if m.ends_with("ux") {
                    effects
                        .push(self.write(a, self.bin(BinaryOp::Add, self.read(a), self.read(b))));
                }
                exact(effects)
            }
            "stfiwx" | "lfiwax" | "lfiwzx" if !self.float => return None,
            "stfiwx" => {
                let address = self.indexed(a, b);
                exact(vec![self.store(
                    address,
                    32,
                    read_loc(reg(FPRS[usize::from(t)], 0, 32)),
                    false,
                )])
            }
            "lfiwax" | "lfiwzx" => {
                let fpr = reg(FPRS[usize::from(t)], 0, 64);
                let address = self.indexed(a, b);
                let signed = m == "lfiwax";
                exact(vec![write_loc(
                    fpr,
                    extend(self.load(address, 32, false), 64, signed),
                )])
            }
            "sync" | "lwsync" | "eieio" | "dcbt" | "dcbtst" | "dcbf" | "dcbst" | "icbi" => {
                // Ordering and cache hints change no register or memory
                // value of a single thread.
                exact(vec![Effect::Nop])
            }
            "mfxer" => {
                let flag = |root, position: u32| {
                    binary(
                        BinaryOp::ShiftLeft,
                        extend(read_loc(reg(root, 0, 1)), 32, false),
                        constant(u64::from(position), 32),
                        32,
                    )
                };
                let others = binary(
                    BinaryOp::And,
                    read_loc(reg(XER, 0, 32)),
                    constant(!((1 << XER_SO_BIT) | (1 << XER_CA_BIT)) & 0xffff_ffff, 32),
                    32,
                );
                let value = binary(
                    BinaryOp::Or,
                    others,
                    binary(BinaryOp::Or, flag(SO, XER_SO_BIT), flag(CA, XER_CA_BIT), 32),
                    32,
                );
                exact(vec![self.write(t, self.widen(value, false))])
            }
            "mtxer" => {
                let source = self.read32(t);
                let flag = |position: u32| {
                    select(
                        MipsPredicate::Ne,
                        binary(
                            BinaryOp::And,
                            source.clone(),
                            constant(1 << position, 32),
                            32,
                        ),
                        constant(0, 32),
                        constant(1, 1),
                        constant(0, 1),
                        1,
                    )
                };
                exact(vec![
                    write_loc(reg(XER, 0, 32), source.clone()),
                    write_loc(reg(SO, 0, 1), flag(XER_SO_BIT)),
                    write_loc(reg(CA, 0, 1), flag(XER_CA_BIT)),
                ])
            }
            _ => None,
        };
        if lifted.is_some() {
            match m {
                "mr" | "and" | "or" | "xor" | "andc" | "orc" | "nand" | "nor" | "eqv" | "not"
                | "extsb" | "extsh" | "extsw" | "cntlzw" | "cntlzd" | "slw" | "srw" | "sld"
                | "srd" | "srawi" | "sradi" => set_rc(compared, a),
                "add" | "sub" | "neg" | "mullw" | "mulld" | "mulhd" | "mulhdu" => {
                    set_rc(compared, t)
                }
                _ => {}
            }
        }
        lifted
    }

    /// `sraw`/`srad`: RA receives `result`; CA is set when `source` is
    /// negative and a one bit is shifted out (every bit when the count is at
    /// least the width).
    fn arithmetic_shift_carry(
        &self,
        destination: u8,
        result: Value,
        source: Value,
        count: Value,
        width: u16,
        record: bool,
    ) -> Lifted {
        // The bits shifted out: source & ((1 << count) - 1) on 64 bits. A
        // count of 64 or more shifts the one out, and the mask wraps to all
        // ones, as every bit is then shifted out.
        let wide = |value: Value| {
            if width == 64 {
                value
            } else {
                extend(value, 64, false)
            }
        };
        let lost_mask = binary(
            BinaryOp::Subtract,
            binary(BinaryOp::ShiftLeft, constant(1, 64), wide(count), 64),
            constant(1, 64),
            64,
        );
        let lost = binary(BinaryOp::And, wide(source.clone()), lost_mask, 64);
        let negative = select(
            MipsPredicate::Lt,
            to64(source, width, true),
            constant(0, 64),
            constant(1, 1),
            constant(0, 1),
            1,
        );
        let carry = select(
            MipsPredicate::Ne,
            lost,
            constant(0, 64),
            negative,
            constant(0, 1),
            1,
        );
        let mut effects = vec![
            self.write(destination, result.clone()),
            write_loc(reg(CA, 0, 1), carry),
        ];
        if record {
            effects.extend(self.record_cr0(result, self.bits));
        }
        exact(effects)
    }

    fn widen_signed(&self, value: Value, width: u16) -> Value {
        if width == self.bits {
            value
        } else {
            extend(value, self.bits, true)
        }
    }

    fn memory_x(&self, word: u32, instruction: &Insn) -> Lifted {
        let t = rt(word);
        let a = ra(word);
        let b = rb(word);
        let m = instruction.mnemonic;
        let address = self.indexed(a, b);
        let reversed = m.contains("brx");
        let reservation = m.ends_with("arx");
        let width: u16 = match m.as_bytes()[..2] {
            [b'l', b'b'] | [b's', b't'] if m.starts_with("lb") || m.starts_with("stb") => 8,
            _ if m.starts_with("lh") || m.starts_with("sth") => 16,
            _ if m.starts_with("lw") || m.starts_with("stw") => 32,
            _ => 64,
        };
        if width > self.bits {
            return None;
        }
        let load = m.starts_with('l');
        let signed = m.starts_with("lha") || m.starts_with("lwa") && !reservation;
        let mut effects = Vec::new();
        if load {
            let value = self.load(address, width, reversed);
            let value = if width == self.bits {
                value
            } else {
                extend(value, self.bits, signed)
            };
            effects.push(self.write(t, value));
        } else {
            let source = read_loc(reg(self.gpr_root(t), 0, width as u8));
            effects.push(self.store(address, width, source, reversed));
        }
        if m.ends_with("ux") {
            effects.push(self.write(a, self.bin(BinaryOp::Add, self.read(a), self.read(b))));
        }
        // A reserving load (lwarx, ldarx) loads exactly; the reservation
        // it sets is consumed by a store-conditional, which stays opaque.
        exact(effects)
    }

    /// Power10 prefixed loads, stores and immediates.
    fn prefixed(&self, instruction: &Insn, pc: u64) -> Lifted {
        if self.bits != 64 {
            return None;
        }
        let r = regs(instruction);
        let target = *r.first()?;
        match instruction.mnemonic {
            "pli" => exact(vec![
                self.write(target, self.c(imm(instruction, 0)? as u64)),
            ]),
            "paddi" => {
                let value = imm(instruction, 0)?;
                let relative = imm(instruction, 1)? == 1;
                let result = if relative {
                    self.c(pc.wrapping_add_signed(value))
                } else {
                    let base = r.get(1).copied();
                    match base {
                        Some(base) => {
                            self.bin(BinaryOp::Add, self.read(base), self.c(value as u64))
                        }
                        None => self.c(value as u64),
                    }
                };
                exact(vec![self.write(target, result)])
            }
            "pld" | "plwz" | "plwa" | "plhz" | "plha" | "plbz" | "pstd" | "pstw" | "psth"
            | "pstb" => {
                let (displacement, base) = mem(instruction)?;
                let relative = imm(instruction, 0)? == 1;
                let address = if relative {
                    self.address(0, pc.wrapping_add_signed(displacement) as i64)
                } else {
                    self.address(base, displacement)
                };
                let (width, signed): (u16, bool) = match instruction.mnemonic {
                    "pld" | "pstd" => (64, false),
                    "plwz" | "pstw" => (32, false),
                    "plwa" => (32, true),
                    "plhz" | "psth" => (16, false),
                    "plha" => (16, true),
                    _ => (8, false),
                };
                if instruction.mnemonic.starts_with("pl") {
                    let value = self.load(address, width, false);
                    let value = if width == 64 {
                        value
                    } else {
                        extend(value, 64, signed)
                    };
                    exact(vec![self.write(target, value)])
                } else {
                    let source = read_loc(reg(self.gpr_root(target), 0, width as u8));
                    exact(vec![self.store(address, width, source, false)])
                }
            }
            _ => None,
        }
    }
}

impl Lifter<'_> {
    /// A vector (VMX, VMX128) instruction of the Xbox 360. One that is not
    /// modeled changes at most the vector register it names first, memory
    /// for a store, and `cr6` for a recording compare. `None` for other
    /// instructions.
    fn xenon_vector(&self, word: u32, instruction: &Insn) -> Option<Lifted> {
        use PowerVectorKind as K;
        let Some(Op::V(target)) = instruction.operands().first() else {
            return None;
        };
        let destination = vector(*target);
        let name = instruction.mnemonic;
        let base = name.strip_suffix("128").unwrap_or(name);
        // The `l` forms also hint that the line is not needed again.
        let base = match base {
            "lvxl" | "stvxl" | "lvlxl" | "lvrxl" | "stvlxl" | "stvrxl" => &base[..base.len() - 1],
            _ => base,
        };
        let address = || self.indexed(ra(word), rb(word));
        let place = || Value::Address {
            address: address(),
            bits: 64,
        };
        let swapped = |value, bits| Value::ByteSwap {
            value: Box::new(value),
            bits,
            lane_bits: bits,
        };
        let load = |value| Some(exact(vec![write_loc(destination.clone(), value)]));
        let store = |value, bits| {
            let value = if bits > 8 {
                swapped(value, bits)
            } else {
                value
            };
            Some(exact(vec![Effect::StoreAligned {
                address: address(),
                bits,
                value,
            }]))
        };
        let source = || read_loc(destination.clone());
        let modeled = match base {
            "lvx" => load(vector_op(K::Lvx, &[], vec![place()])),
            "lvlx" => load(vector_op(K::Lvlx, &[], vec![place()])),
            "lvrx" => load(vector_op(K::Lvrx, &[], vec![place()])),
            "lvsl" => load(vector_op(K::Lvsl, &[], vec![place()])),
            "lvsr" => load(vector_op(K::Lvsr, &[], vec![place()])),
            "stvx" => store(source(), 128),
            "stvlx" => store(vector_op(K::Stvlx, &[], vec![source(), place()]), 128),
            "stvrx" => store(vector_op(K::Stvrx, &[], vec![source(), place()]), 128),
            "stvebx" => store(vector_op(K::Stvebx, &[], vec![source(), place()]), 8),
            "stvehx" => store(vector_op(K::Stvehx, &[], vec![source(), place()]), 16),
            "stvewx" => store(vector_op(K::Stvewx, &[], vec![source(), place()]), 32),
            _ => vector_value(instruction).map(|value| {
                let mut effects = Vec::new();
                if instruction.rc {
                    // `cr6`: every lane true, 0, no lane true, 0. The bounds
                    // compare's result is never all ones.
                    let lanes = |kind| vector_op(kind, &[], vec![value.clone()]);
                    let every = if base == "vcmpbfp" {
                        constant(0, 1)
                    } else {
                        lanes(K::AllLanes)
                    };
                    let none = lanes(K::NoLanes);
                    for (bit, value) in [every, constant(0, 1), none, constant(0, 1)]
                        .into_iter()
                        .enumerate()
                    {
                        effects.push(write_loc(Self::cr_bit(24 + bit as u8), value));
                    }
                }
                effects.push(write_loc(destination.clone(), value));
                exact(effects)
            }),
        };
        if modeled.is_some() {
            return modeled;
        }
        let store = base.starts_with("stv");
        let mut registers = Vec::new();
        if !store {
            registers.push(format!("ppc_v{target}"));
        }
        if instruction.rc {
            registers.extend(CR_BITS[24..28].iter().map(|bit| (*bit).to_owned()));
        }
        let operands: Vec<String> = instruction
            .operands()
            .iter()
            .map(ToString::to_string)
            .collect();
        Some(partial(vec![Effect::BoundedOpaque {
            reason: format!(
                "VMX: {} {}",
                full_mnemonic(instruction),
                operands.join(", ")
            ),
            registers,
            segment_bases: Vec::new(),
            flags: false,
            direction_flag: false,
            memory: store,
        }]))
    }
}

/// A vector register of the Xbox 360, `v0` to `v127`.
fn vector(register: u8) -> Location {
    reg(&format!("ppc_v{register}"), 0, 128)
}

/// Whether `root` is a vector register root of the Xbox 360.
pub(crate) fn is_vector_root(root: &str) -> bool {
    root.strip_prefix("ppc_v")
        .is_some_and(|number| number.bytes().all(|byte| byte.is_ascii_digit()))
}

/// The general registers an instruction word of the Xbox 360 that is no
/// branch reads and writes, one bit each.
pub(crate) fn general_register_use(word: u32) -> (u32, u32) {
    let Some(instruction) = crate::power::decode::decode_xenon(word, 0) else {
        return (0, 0);
    };
    let name = instruction.mnemonic;
    let mut named: Vec<u8> = Vec::new();
    for operand in instruction.operands() {
        match *operand {
            Op::R(register) => named.push(register),
            Op::Mem(_, base) if base != 0 => named.push(base),
            _ => {}
        }
    }
    let bits = |registers: &[u8]| {
        registers
            .iter()
            .fold(0_u32, |all, &one| all | 1 << (one & 31))
    };
    let load = name.starts_with('l') && !name.starts_with("li");
    let store = name.starts_with("st");
    let first_is_written = matches!(instruction.operands().first(), Some(Op::R(_)))
        && !store
        && !["cmp", "tw", "td", "mt", "dcb", "icb"]
            .iter()
            .any(|prefix| name.starts_with(prefix));
    let (mut reads, mut writes) = match named.split_first() {
        Some((&target, sources)) if first_is_written => (bits(sources), 1 << (target & 31)),
        _ => (bits(&named), 0),
    };
    // These keep some bits of the register they change.
    if matches!(name, "rlwimi" | "rldimi" | "insrwi" | "inslwi" | "insrdi") {
        reads |= writes;
    }
    // An update form writes the address back into its base.
    let update = (load || store) && (name.ends_with('u') || name.ends_with("ux"));
    if update {
        let base = word >> 16 & 31;
        writes |= 1 << base;
    }
    match *named.as_slice() {
        // A register moved to itself is a hint to the processor.
        [target, source] if name == "mr" && target == source => (0, 0),
        // Zero, whatever the register holds.
        [_, a, b] if a == b && matches!(name, "xor" | "subf") => (0, writes),
        _ => (reads, writes),
    }
}

/// Whether an instruction word of the Xbox 360 that is no branch reads and
/// writes the general, floating-point or vector register `root`.
pub(crate) fn register_use(word: u32, root: &str) -> (bool, bool) {
    let number = |prefix: &str| root.strip_prefix(prefix)?.parse::<u8>().ok();
    if let Some(register) = number("ppc_v") {
        return vector_register_use(word, register);
    }
    if let Some(register) = number("ppc_r").filter(|&register| register < 32) {
        let (reads, writes) = general_register_use(word);
        return (reads >> register & 1 != 0, writes >> register & 1 != 0);
    }
    let Some(register) = number("ppc_f") else {
        return (false, false);
    };
    let Some(instruction) = crate::power::decode::decode_xenon(word, 0) else {
        return (false, false);
    };
    let (target, sources) = match instruction.operands().split_first() {
        Some((Op::F(target), sources)) if !instruction.mnemonic.starts_with("st") => {
            (Some(*target), sources)
        }
        _ => (None, instruction.operands()),
    };
    (sources.contains(&Op::F(register)), target == Some(register))
}

/// Whether an instruction word of the Xbox 360 reads and writes vector
/// register `register`.
pub(crate) fn vector_register_use(word: u32, register: u8) -> (bool, bool) {
    let Some(instruction) = crate::power::decode::decode_xenon(word, 0) else {
        return (false, false);
    };
    let Some((Op::V(target), sources)) = instruction.operands().split_first() else {
        return (false, false);
    };
    let name = instruction.mnemonic;
    let store = name.starts_with("stv");
    let changes = matches!(
        name,
        "vmaddfp128" | "vmaddcfp128" | "vnmsubfp128" | "vsel128" | "vrlimi128" | "vpkd3d128"
    );
    let hit = *target == register;
    (
        sources.contains(&Op::V(register)) || (hit && (store || changes)),
        hit && !store,
    )
}

fn vector_op(kind: PowerVectorKind, immediates: &[i64], operands: Vec<Value>) -> Value {
    let mut op = PowerVectorOp::from(kind);
    for (slot, &immediate) in op.immediates.iter_mut().zip(immediates) {
        *slot = immediate as i8;
    }
    Value::PowerVector { op, operands }
}

/// The value of a computing vector instruction, with the operands in the
/// order of the SDK's intrinsic.
fn vector_value(instruction: &Insn) -> Option<Value> {
    use PowerVectorKind as K;
    let name = instruction.mnemonic;
    let mut vectors = Vec::new();
    let mut immediates = Vec::new();
    for operand in instruction.operands() {
        match *operand {
            Op::V(register) => vectors.push(register),
            Op::Imm(value) => immediates.push(value),
            _ => return None,
        }
    }
    let (&target, sources) = vectors.split_first()?;
    let mut sources = sources.to_vec();
    let kind = match name {
        "vmr" | "vor" | "vor128" if sources.iter().all(|&source| source == sources[0]) => {
            return Some(read_loc(vector(sources[0])));
        }
        // All zeros, however made, is the splat of 0.
        "vxor" | "vxor128" if sources[0] == sources[1] => {
            return Some(vector_op(K::Vspltisw, &[0], Vec::new()));
        }
        "vspltisb" | "vspltish" | "vspltisw" | "vspltisw128" if immediates == [0] => {
            return Some(vector_op(K::Vspltisw, &[0], Vec::new()));
        }
        "vnot" => {
            sources.push(sources[0]);
            K::Vnor
        }
        // The destination is the addend, the mask or the vector changed.
        "vmaddfp128" | "vnmsubfp128" | "vsel128" => {
            sources.push(target);
            K::computing(name)?
        }
        "vmaddcfp128" => {
            sources.insert(1, target);
            K::Vmaddfp
        }
        "vrlimi128" | "vpkd3d128" => {
            sources.insert(0, target);
            K::computing(name)?
        }
        // VMX128's form names a source register it does not use.
        "vspltisw128" => {
            sources.clear();
            K::Vspltisw
        }
        "vupkd3d128" => {
            // The format is the upper three bits.
            if immediates[0] & 3 != 0 {
                return None;
            }
            immediates[0] >>= 2;
            K::Vupkd3d
        }
        _ => K::computing(name)?,
    };
    let operands = sources
        .into_iter()
        .map(|source| read_loc(vector(source)))
        .collect();
    let op = vector_op(kind, &immediates, operands);
    matches!(&op, Value::PowerVector { op, operands }
        if operands.len() == op.operand_bits().len()
            && immediates.len() == op.immediates().len())
    .then_some(op)
}

/// The mnemonic as printed, with its `o` and `.` suffixes.
fn full_mnemonic(instruction: &Insn) -> String {
    let mut text = instruction.mnemonic.to_owned();
    if instruction.oe {
        text.push('o');
    }
    if instruction.rc {
        text.push('.');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(address: u64, word: u32, variant: Variant, flow: &str) -> InstructionRecord {
        let bytes = if variant.little_endian() {
            word.to_le_bytes()
        } else {
            word.to_be_bytes()
        };
        InstructionRecord {
            address,
            size: 4,
            bytes: crate::analysis::RecordBytes::new(&bytes),
            text: String::new(),
            flow: flow.to_owned().into(),
            successors: smallvec::SmallVec::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    fn lift_words(variant: Variant, words: &[(u32, &str)]) -> Vec<InstructionIr> {
        let block = Block {
            start: 0x1000,
            instructions: words
                .iter()
                .enumerate()
                .map(|(index, (word, flow))| {
                    record(0x1000 + 4 * index as u64, *word, variant, flow)
                })
                .collect(),
            successors: smallvec::SmallVec::new(),
        };
        lift_block(
            &block,
            variant,
            0x1000,
            crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION,
        )
    }

    /// A one-block function graph of `words` at 0x1000.
    fn graph_of(
        variant: Variant,
        format: &str,
        words: &[(u32, &str)],
    ) -> crate::analysis::FunctionGraph {
        let instructions: Vec<InstructionRecord> = words
            .iter()
            .enumerate()
            .map(|(index, &(word, flow))| {
                let pc = 0x1000 + 4 * index as u64;
                let mut rec = record(pc, word, variant, flow);
                if flow != "return" {
                    rec.successors.push(pc + 4);
                }
                rec
            })
            .collect();
        crate::analysis::FunctionGraph {
            schema_version: 1,
            stage: "reachable_disassembly".into(),
            format: format.into(),
            architecture: crate::power::PPC32_ARCHITECTURE.into(),
            arm_mode: None,
            entry: 0x1000,
            limits: crate::analysis::Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: crate::analysis::AnalysisStatus::Complete,
            boundary_confidence: crate::analysis::BoundaryConfidence::Unknown,
            instruction_count: instructions.len(),
            blocks: vec![Block {
                start: 0x1000,
                instructions,
                successors: Vec::new().into(),
            }],
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        }
    }

    /// The text `words` decompile to with the current profile.
    fn decompiled(variant: Variant, format: &str, words: &[(u32, &str)]) -> String {
        crate::decompile::pipeline::run(
            &graph_of(variant, format, words),
            &crate::decompile::pipeline::Context::current(),
        )
        .decompilation
        .text()
    }

    const BLR: (u32, &str) = (0x4e80_0020, "return");
    // lfs fD, d(rA) and stfs fS, d(rA).
    const fn lfs(d: u32, a: u32, offset: u32) -> u32 {
        (48 << 26) | (d << 21) | (a << 16) | offset
    }
    const fn stfs(s: u32, a: u32, offset: u32) -> u32 {
        (52 << 26) | (s << 21) | (a << 16) | offset
    }

    /// f1 is the return value when the function computed it, even if it
    /// also stores it; a copy (`lfs`+`stfs`) and a callee's leftover f1
    /// are not returns. The value is always printed as the double lane.
    #[test]
    fn ppc_f1_is_returned_only_when_computed() {
        let elf = |words: &[(u32, &str)]| decompiled(Variant::Ppc32, "elf", words);
        // fadds f1, f1, f2; stfs f1, 0(r3); blr
        let text = elf(&[(0xec21_102a, "next"), (stfs(1, 3, 0), "next"), BLR]);
        assert!(
            text.contains("/*double*/ uint64_t sub_1000") && text.contains("return /*double*/"),
            "a computed, stored f1 is returned:\n{text}"
        );
        // lfs f1, 0(r3); stfs f1, 4(r3); blr
        let text = elf(&[(lfs(1, 3, 0), "next"), (stfs(1, 3, 4), "next"), BLR]);
        assert!(text.contains("void sub_1000"), "a copy is void:\n{text}");
        // bl 0x1100; blr: f1 is whatever the callee left.
        let text = elf(&[(0x4800_0101, "call"), BLR]);
        assert!(
            !text.contains("double") && !text.contains("ppc_f1"),
            "a callee's f1 is not returned:\n{text}"
        );
        // fadd f1, f1, f2; blr (double) and fadds (single): both the
        // 64-bit lane.
        for word in [0xfc21_102a_u32, 0xec21_102a] {
            let text = elf(&[(word, "next"), BLR]);
            assert!(
                text.contains("/*double*/ uint64_t sub_1000") && text.contains("return"),
                "{word:08x}:\n{text}"
            );
        }
        // lfs f1, 0(r3); blr: a loaded value nothing else reads.
        let text = elf(&[(lfs(1, 3, 0), "next"), BLR]);
        assert!(
            text.contains("return /*double*/ __ppc_single_to_double"),
            "{text}"
        );
    }

    /// `lfs`/`stfs` are ordinary 32-bit memory accesses with a pure
    /// conversion: in a frame, the `stwu` back-chain store does not leak
    /// and nothing is opaque.
    #[test]
    fn single_loads_and_stores_lower_to_memory_and_a_conversion() {
        let text = decompiled(
            Variant::Ppc32,
            "elf",
            &[
                (0x9421_ffe0, "next"),   // stwu r1, -0x20(r1)
                (stfs(1, 1, 8), "next"), // stfs f1, 8(r1)
                (lfs(2, 1, 8), "next"),  // lfs f2, 8(r1)
                (stfs(2, 3, 0), "next"), // stfs f2, 0(r3)
                (0x3821_0020, "next"),   // addi r1, r1, 0x20
                BLR,
            ],
        );
        assert!(!text.contains("__opaque"), "{text}");
        assert!(
            text.contains("__ppc_double_to_single(ppc_f1)")
                && text.contains("__ppc_single_to_double(*(uint32_t*)"),
            "{text}"
        );
        // The back chain (the old r1 stored at the new r1) is not shown.
        assert!(!text.contains("= ppc32_r1;"), "{text}");
        let lifted = lift_words(Variant::Ppc32, &[(lfs(2, 1, 8), "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(
            lifted[0].effects.as_slice(),
            [Effect::PowerFloat {
                op: PowerFloatOp::WidenSingle,
                ..
            }]
        ));
    }

    /// MWCC saves a callee-saved FPR's two halves with `stfd` and
    /// `psq_st`; both saves and their restores are hidden.
    #[test]
    fn mwcc_paired_single_saves_are_hidden() {
        let text = decompiled(
            Variant::Ppc32Gekko,
            crate::dol::FORMAT,
            &[
                (0x9421_ffe0, "next"), // stwu r1, -0x20(r1)
                (0xdbe1_0018, "next"), // stfd f31, 0x18(r1)
                (0xf3e1_0010, "next"), // psq_st f31, 0x10(r1), 0, 0
                (0xfc21_102a, "next"), // fadd f1, f1, f2
                (0xe3e1_0010, "next"), // psq_l f31, 0x10(r1), 0, 0
                (0xcbe1_0018, "next"), // lfd f31, 0x18(r1)
                (0x3821_0020, "next"), // addi r1, r1, 0x20
                BLR,
            ],
        );
        let body = text.split_once('{').map_or(text.as_str(), |(_, rest)| rest);
        assert!(
            !body.contains("ppc_f31")
                && !body.contains("ppc_ps1_f31")
                && !body.contains("__opaque"),
            "{text}"
        );
        assert!(
            text.contains("ppc_f31") && text.contains("ppc_ps1_f31"),
            "the hidden saves are noted:\n{text}"
        );
        // psq_l with W = 0 loads both halves from consecutive words.
        let lifted = lift_words(Variant::Ppc32Gekko, &[(0xe3e1_0010, "next")]);
        assert_eq!(
            lifted[0]
                .effects
                .iter()
                .filter(|effect| matches!(
                    effect,
                    Effect::PowerFloat {
                        op: PowerFloatOp::WidenSingle,
                        ..
                    }
                ))
                .count(),
            2
        );
    }

    /// On Gekko/Broadway, `lfs*` and single-precision arithmetic fill both
    /// ps0 and ps1, so a following `psq_st` (W = 0) stores the same value to
    /// both words rather than a stale `ppc_ps1_f*` entry value, and leaves no
    /// dead `__byte_swap_lane_bits32_32` temporaries. `lfd` and `fmr` write
    /// ps0 alone.
    #[test]
    fn gekko_single_ops_fill_ps1_and_psq_st_omits_dead_byte_swaps() {
        // lfs f0, 0(r4); psq_st f0, 0(r3), 0, 0; psq_st f0, 8(r3), 0, 0; blr
        let text = decompiled(
            Variant::Ppc32Gekko,
            crate::dol::FORMAT,
            &[
                (lfs(0, 4, 0), "next"),
                (0xf003_0000, "next"), // psq_st f0, 0(r3), 0, 0
                (0xf003_0008, "next"), // psq_st f0, 8(r3), 0, 0
                BLR,
            ],
        );
        assert!(
            !text.contains("ppc_ps1_f0") && !text.contains("ppc_f0"),
            "lfs must fill both ps0 and ps1 on Gekko:\n{text}"
        );
        assert!(
            !text.contains("__byte_swap_lane_bits32_32"),
            "psq_st must not print dead byte-swap temporaries:\n{text}"
        );
        // fadds f0, f1, f2; psq_st f0, 0(r3), 0, 0; blr
        let fadds_text = decompiled(
            Variant::Ppc32Gekko,
            crate::dol::FORMAT,
            &[
                (0xec01_102a, "next"), // fadds f0, f1, f2
                (0xf003_0000, "next"), // psq_st f0, 0(r3), 0, 0
                BLR,
            ],
        );
        assert!(
            fadds_text.contains("__ppc_fadds__ppc_f0__ppc_ps1_f0(ppc_f1, ppc_f2, &v1, &v2);")
                && fadds_text.contains("(ppc32_r3 + 4) = __ppc_double_to_single(v2)")
                && !fadds_text.contains("__ppc_double_to_single(ppc_ps1_f0)")
                && !fadds_text.contains("__ppc_double_to_single(ppc_f0)"),
            "fadds must fill both ps0 and ps1 on Gekko:\n{fadds_text}"
        );
        // fmr f0, f1; psq_st f0, 0(r3), 0, 0; blr leaves ps1 untouched.
        let fmr_text = decompiled(
            Variant::Ppc32Gekko,
            crate::dol::FORMAT,
            &[
                (0xfc00_0890, "next"), // fmr f0, f1
                (0xf003_0000, "next"), // psq_st f0, 0(r3), 0, 0
                BLR,
            ],
        );
        assert!(
            fmr_text.contains("__ppc_double_to_single(ppc_ps1_f0)"),
            "fmr must not fill ps1 on Gekko:\n{fmr_text}"
        );
    }

    /// Schema 60 and the semantic rows before 85 keep their output: no
    /// single-precision lifts, no f1 return, no FPR save hiding.
    #[test]
    fn earlier_schemas_and_profiles_keep_their_power_output() {
        let block = Block {
            start: 0x1000,
            instructions: vec![record(0x1000, lfs(1, 3, 0), Variant::Ppc32, "next")],
            successors: Vec::new().into(),
        };
        let lifted = lift_block(&block, Variant::Ppc32, 0x1000, 60);
        assert!(
            !lifted[0]
                .effects
                .iter()
                .any(|effect| matches!(effect, Effect::PowerFloat { .. }))
        );
        let graph = graph_of(
            Variant::Ppc32,
            "elf",
            &[(0xfc21_102a, "next"), (stfs(1, 3, 0), "next"), BLR],
        );
        let context = crate::decompile::pipeline::Context::for_profile(
            crate::decompile::profile::pe_i386_import_thunks(),
        );
        let text = crate::decompile::pipeline::run(&graph, &context)
            .decompilation
            .text();
        assert!(
            !text.contains("/*double*/") && !text.contains("__ppc_double_to_single"),
            "{text}"
        );
    }

    #[test]
    fn masks_use_ibm_bit_numbering() {
        assert_eq!(mask(0, 31, 32), 0xffff_ffff);
        assert_eq!(mask(24, 31, 32), 0xff);
        assert_eq!(mask(0, 0, 32), 0x8000_0000);
        assert_eq!(mask(30, 1, 32), 0xc000_0003);
        assert_eq!(mask(0, 63, 64), u64::MAX);
        assert_eq!(mask(61, 63, 64), 7);
    }

    #[test]
    fn lifts_immediates_loads_and_byte_order() {
        // li r3, -1 (ppc64le)
        let lifted = lift_words(Variant::Ppc64Le, &[(0x3860_ffff, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert_eq!(
            lifted[0].effects,
            [write_loc(reg("ppc_r3", 0, 64), constant(u64::MAX, 64))]
        );
        // lwz r3, 8(r4) little-endian: no swap, zero extension.
        let lifted = lift_words(Variant::Ppc64Le, &[(0x8064_0008, "next")]);
        let Effect::Write { value, .. } = &lifted[0].effects[0] else {
            panic!("write")
        };
        assert!(matches!(value, Value::Extend { signed: false, .. }));
        // The same word big-endian swaps the loaded bytes.
        let lifted = lift_words(Variant::Ppc64, &[(0x8064_0008, "next")]);
        let Effect::Write {
            value: Value::Extend { value, .. },
            ..
        } = &lifted[0].effects[0]
        else {
            panic!("write")
        };
        assert!(matches!(value.as_ref(), Value::ByteSwap { bits: 32, .. }));
        // ppc32: stwu r1, -16(r1) writes memory and the base.
        let lifted = lift_words(Variant::Ppc32, &[(0x9421_fff0, "next")]);
        assert_eq!(lifted[0].effects.len(), 2);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
    }

    #[test]
    fn fuses_compares_with_their_branches() {
        // cmpwi r3, 1 ; bt 1 (gt), +8 : r3 > 1 on the 32-bit values.
        let lifted = lift_words(
            Variant::Ppc32,
            &[(0x2c03_0001, "next"), (0x4181_0008, "conditional_branch")],
        );
        let Effect::RiscvBranch {
            predicate, left, ..
        } = &lifted[1].effects[0]
        else {
            panic!("fused branch: {:?}", lifted[1].effects)
        };
        assert_eq!(*predicate, MipsPredicate::Gt);
        assert_eq!(*left, read_loc(reg("ppc32_r3", 0, 32)));
        // A write of r3 in between keeps the CR-bit test.
        let lifted = lift_words(
            Variant::Ppc32,
            &[
                (0x2c03_0001, "next"),
                (0x3863_0001, "next"),
                (0x4181_0008, "conditional_branch"),
            ],
        );
        let Effect::RiscvBranch { predicate, .. } = &lifted[2].effects[0] else {
            panic!("branch")
        };
        assert_eq!(*predicate, MipsPredicate::Ne);
        // bdnz decrements CTR and tests the new value.
        let lifted = lift_words(Variant::Ppc64Le, &[(0x4200_fff8, "conditional_branch")]);
        assert_eq!(lifted[0].effects.len(), 2);
    }

    #[test]
    fn calls_returns_and_unmodelled_instructions() {
        let lifted = lift_words(Variant::Ppc64Le, &[(0x4800_0101, "call")]);
        assert_eq!(lifted[0].status, LiftStatus::Partial);
        assert!(matches!(
            lifted[0].effects[0],
            Effect::AbiCall {
                convention: CallConvention::Ppc64ElfV2,
                ..
            }
        ));
        let lifted = lift_words(Variant::Ppc64Le, &[(0x4e80_0020, "return")]);
        assert!(matches!(
            lifted[0].effects[0],
            Effect::RegisterReturn { .. }
        ));
        // System call `sc` is named, not guessed.
        let lifted = lift_words(Variant::Ppc64Le, &[(0x4400_0002, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Opaque);
        assert_eq!(
            lifted[0].effects,
            [Effect::Opaque {
                reason: "PowerPC sc is not modelled".into()
            }]
        );
    }

    #[test]
    fn scalar_floating_point_arithmetic_memory_and_compares() {
        // fadd f1, f1, f2 (0xfc21102a)
        let lifted = lift_words(Variant::Ppc64Le, &[(0xfc21_102a, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(
            &lifted[0].effects[0],
            Effect::PowerFloat {
                op: PowerFloatOp::Add,
                single: false,
                destination: Some(Location::Register { slice }),
                ..
            } if slice.root.as_str() == "ppc_f1"
        ));

        // fmuls f3, f1, f2 uses FRC (bits 21..25): 59<<26 | 3<<21 | 1<<16 | 2<<6 | 25<<1
        let fmuls = (59 << 26) | (3 << 21) | (1 << 16) | (2 << 6) | (25 << 1);
        let lifted = lift_words(Variant::Ppc32, &[(fmuls, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(
            &lifted[0].effects[0],
            Effect::PowerFloat {
                op: PowerFloatOp::Multiply,
                single: true,
                operands,
                ..
            } if operands.len() == 2
                && operands[0] == read_loc(reg("ppc_f1", 0, 64))
                && operands[1] == read_loc(reg("ppc_f2", 0, 64))
        ));

        // fmr f4, f1 is a direct register write (copy-propagatable in SSA).
        let fmr = (63 << 26) | (4 << 21) | (1 << 11) | (72 << 1);
        let lifted = lift_words(Variant::Ppc32, &[(fmr, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert_eq!(
            lifted[0].effects,
            [write_loc(
                reg("ppc_f4", 0, 64),
                read_loc(reg("ppc_f1", 0, 64))
            )]
        );

        // lfs f1, 0x10(r3) widens a big-endian 32-bit float into ppc_f1.
        let lfs = (48 << 26) | (1 << 21) | (3 << 16) | 0x10;
        let lifted = lift_words(Variant::Ppc32, &[(lfs, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(
            &lifted[0].effects[0],
            Effect::PowerFloat {
                op: PowerFloatOp::WidenSingle,
                single: true,
                destination: Some(Location::Register { slice }),
                ..
            } if slice.root.as_str() == "ppc_f1"
        ));

        // stfs f1, 0x14(r3) narrows ppc_f1 to big-endian f32 in memory.
        let stfs = (52 << 26) | (1 << 21) | (3 << 16) | 0x14;
        let lifted = lift_words(Variant::Ppc32, &[(stfs, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(
            &lifted[0].effects[0],
            Effect::PowerFloat {
                op: PowerFloatOp::NarrowSingleStore { big_endian: true },
                single: true,
                destination: Some(Location::Memory { bits: 32, .. }),
                ..
            }
        ));

        // fcmpu cr0, f1, f2 writes CR0 bits without destination.
        let fcmpu = (63 << 26) | (1 << 16) | (2 << 11);
        let lifted = lift_words(Variant::Ppc32, &[(fcmpu, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(
            &lifted[0].effects[0],
            Effect::PowerFloat {
                op: PowerFloatOp::CompareUnordered,
                destination: None,
                cr_field: Some(0),
                ..
            }
        ));

        // Record form fadd. f1, f1, f2 stays honestly opaque (CR1 summary unmodelled).
        let lifted = lift_words(Variant::Ppc32, &[(0xfc21_102b, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Opaque);
    }

    #[test]
    fn stmw_uses_store_words32_and_decompiles_without_conflicting_writes() {
        // stmw r29, 0x14(r1): 3 big-endian words packed into one StoreWords32.
        let lifted = lift_words(Variant::Ppc32, &[(0xbfa1_0014, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        let [Effect::StoreWords32 { address, values }] = lifted[0].effects.as_slice() else {
            panic!("expected single StoreWords32, got {:?}", lifted[0].effects);
        };
        assert_eq!(address.address_bits, 32);
        assert_eq!(address.displacement, 0x14);
        assert_eq!(values.len(), 3);
        assert!(
            values
                .iter()
                .all(|value| matches!(value, Value::ByteSwap { bits: 32, .. }))
        );

        // Full prologue + epilogue with stmw/lmw: must decompile cleanly with
        // zero conflicting-writes opaques and elided callee-saved stores.
        let words: &[(u32, &str)] = &[
            (0x9421_ffe0, "next"),   // stwu r1, -0x20(r1)
            (0x7c08_02a6, "next"),   // mflr r0
            (0x9001_0024, "next"),   // stw r0, 0x24(r1)
            (0xbfa1_0014, "next"),   // stmw r29, 0x14(r1)
            (0x3863_0007, "next"),   // addi r3, r3, 7
            (0x8001_0024, "next"),   // lwz r0, 0x24(r1)
            (0xbba1_0014, "next"),   // lmw r29, 0x14(r1)
            (0x7c08_03a6, "next"),   // mtlr r0
            (0x3821_0020, "next"),   // addi r1, r1, 0x20
            (0x4e80_0020, "return"), // blr
        ];
        let instructions: Vec<InstructionRecord> = words
            .iter()
            .enumerate()
            .map(|(index, &(word, flow))| {
                let pc = 0x1000 + 4 * index as u64;
                let mut rec = record(pc, word, Variant::Ppc32, flow);
                if flow != "return" {
                    rec.successors.push(pc + 4);
                }
                rec
            })
            .collect();
        let graph = crate::analysis::FunctionGraph {
            schema_version: 1,
            stage: "reachable_disassembly".into(),
            format: "elf".into(),
            architecture: crate::power::PPC32_ARCHITECTURE.into(),
            arm_mode: None,
            entry: 0x1000,
            limits: crate::analysis::Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: crate::analysis::AnalysisStatus::Complete,
            boundary_confidence: crate::analysis::BoundaryConfidence::Unknown,
            instruction_count: instructions.len(),
            blocks: vec![Block {
                start: 0x1000,
                instructions,
                successors: Vec::new().into(),
            }],
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let output = crate::decompile::pipeline::run(
            &graph,
            &crate::decompile::pipeline::Context::current(),
        );
        let text = output.decompilation.text();
        assert!(
            !text.contains("__opaque"),
            "unexpected opaque in stmw decompilation:\n{text}"
        );
        let body = text.split_once('{').map_or(text.as_str(), |(_, rest)| rest);
        assert!(
            !body.contains("ppc32_r29")
                && !body.contains("ppc32_r30")
                && !body.contains("ppc32_r31"),
            "stmw callee-saved registers were not hidden:\n{text}"
        );
        assert!(
            text.contains("ppc32_r29") && text.contains("ppc32_r30") && text.contains("ppc32_r31"),
            "expected hidden-save note for stmw registers:\n{text}"
        );
        assert!(
            text.contains("return") && text.contains("7"),
            "expected return expression with + 7:\n{text}"
        );
    }

    #[test]
    fn gekko_paired_single_and_ppc_f1_return_guard_and_partial_float_domain() {
        // Gekko paired-single ops decode and lift as BoundedOpaque instead of
        // misdecoding as lq/VSX/VMX or halting at __unknown_continuation.
        for (word, expected_mnemonic) in [
            (0xe023_0008_u32, "psq_l"),
            (0xe044_0000, "psq_l"),
            (0xf023_0008, "psq_st"),
            (0xf3e1_0028, "psq_st"),
            (0x1022_182a, "ps_add"),
            (0x1022_1c20, "ps_merge00"),
        ] {
            let (insn, len) =
                crate::power::decode(Variant::Ppc32Gekko, 0x8000_3100, &word.to_be_bytes());
            let insn = insn.unwrap_or_else(|| panic!("failed to decode 0x{word:08x}"));
            assert_eq!(len, 4);
            assert_eq!(insn.mnemonic, expected_mnemonic, "0x{word:08x}");
            let lifted = lift_words(Variant::Ppc32Gekko, &[(word, "next")]);
            assert_eq!(lifted[0].status, LiftStatus::Partial);
            if expected_mnemonic.starts_with("psq_") {
                // Quantized loads and stores (GQR0, unscaled floats) are
                // memory accesses under schema 1061.
                assert!(crate::ir::power_paired_memory_partial(&lifted[0]));
            } else {
                assert!(matches!(
                    lifted[0].effects.as_slice(),
                    [Effect::BoundedOpaque { .. }]
                ));
            }
        }

        // fctiwz / fres / frsqrte lift Partial and pass power_defined_domain_partial.
        for word in [
            (63 << 26) | (1 << 21) | (2 << 11) | (15 << 1), // fctiwz f1, f2
            (59 << 26) | (1 << 21) | (2 << 11) | (24 << 1), // fres f1, f2
            (63 << 26) | (1 << 21) | (2 << 11) | (26 << 1), // frsqrte f1, f2
        ] {
            let lifted = lift_words(Variant::Ppc32, &[(word, "next")]);
            assert_eq!(lifted[0].status, LiftStatus::Partial);
            assert!(crate::ir::power_defined_domain_partial(&lifted[0]));
        }

        // Void float copy (`lfs f1, 0(r3); stfs f1, 4(r3); blr`) must NOT invent a return value.
        let copy_words: &[(u32, &str)] = &[
            ((48 << 26) | (1 << 21) | (3 << 16), "next"), // lfs f1, 0(r3)
            ((52 << 26) | (1 << 21) | (3 << 16) | 4, "next"), // stfs f1, 4(r3)
            (0x4e80_0020, "return"),                      // blr
        ];
        let build_graph = |words: &[(u32, &str)]| {
            let instructions: Vec<InstructionRecord> = words
                .iter()
                .enumerate()
                .map(|(index, &(word, flow))| {
                    let pc = 0x1000 + 4 * index as u64;
                    let mut rec = record(pc, word, Variant::Ppc32, flow);
                    if flow != "return" {
                        rec.successors.push(pc + 4);
                    }
                    rec
                })
                .collect();
            crate::analysis::FunctionGraph {
                schema_version: 1,
                stage: "reachable_disassembly".into(),
                format: "elf".into(),
                architecture: crate::power::PPC32_ARCHITECTURE.into(),
                arm_mode: None,
                entry: 0x1000,
                limits: crate::analysis::Limits {
                    max_instructions: 64,
                    max_blocks: 16,
                },
                status: crate::analysis::AnalysisStatus::Complete,
                boundary_confidence: crate::analysis::BoundaryConfidence::Unknown,
                instruction_count: instructions.len(),
                blocks: vec![Block {
                    start: 0x1000,
                    instructions,
                    successors: Vec::new().into(),
                }],
                exception_cleanup: None,
                call_targets: Vec::new(),
                warnings: Vec::new(),
            }
        };
        let copy_text = crate::decompile::pipeline::run(
            &build_graph(copy_words),
            &crate::decompile::pipeline::Context::current(),
        )
        .decompilation
        .text();
        assert!(
            copy_text.contains("void sub_1000"),
            "void lfs+stfs copy should not return ppc_f1:\n{copy_text}"
        );

        // Genuine float return (`fadd f1, f1, f2; blr`) returns double (uint64_t, not truncated uint32_t).
        let ret_words: &[(u32, &str)] = &[
            (0xfc21_102a, "next"),   // fadd f1, f1, f2
            (0x4e80_0020, "return"), // blr
        ];
        let ret_text = crate::decompile::pipeline::run(
            &build_graph(ret_words),
            &crate::decompile::pipeline::Context::current(),
        )
        .decompilation
        .text();
        assert!(
            ret_text.contains("uint64_t sub_1000") && ret_text.contains("return"),
            "genuine ppc_f1 return should keep 64-bit FPR return type:\n{ret_text}"
        );
    }
}
