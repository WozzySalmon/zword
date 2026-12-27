//! Concrete evaluation of zword's lifted effects (`crate::ir`).
//!
//! Every expression of an instruction reads the state before the
//! instruction; the writes of one instruction commit together, in order. A
//! flag the IR leaves undefined is `None`: a condition that reads it stops
//! the run. Effects the evaluator does not implement stop the run as
//! unmodeled; nothing is skipped silently.

use std::collections::HashMap;

use crate::ir::{
    Aarch64Condition, Aarch64FloatFixedOp, Aarch64FloatOp, Aarch64PacOp, Aarch64RoundingMode,
    Aarch64SystemOp, BinaryOp, ControlTarget, Effect, EffectiveAddress, FlagRule, Location,
    PackedBinaryOp, PowerFloatOp, RegisterName, RegisterSlice, SelectCondition, Value,
    X86BitCountOp, X86BitUpdate, X86Flag, X86FloatOp, X86Repeat, X86StringOp, X86SystemOp,
    register_root_bits,
};

use super::memory::{Access, Memory, MemoryError};

/// x86 arithmetic flags and DF. `None` is undefined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct X86Flags {
    pub cf: Option<bool>,
    pub pf: Option<bool>,
    pub af: Option<bool>,
    pub zf: Option<bool>,
    pub sf: Option<bool>,
    pub of: Option<bool>,
    pub df: Option<bool>,
}

impl X86Flags {
    pub(crate) fn clear() -> Self {
        Self {
            cf: Some(false),
            pf: Some(false),
            af: Some(false),
            zf: Some(false),
            sf: Some(false),
            of: Some(false),
            df: Some(false),
        }
    }
}

/// AArch64 NZCV. `None` is undefined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Nzcv {
    pub n: Option<bool>,
    pub z: Option<bool>,
    pub c: Option<bool>,
    pub v: Option<bool>,
}

impl Nzcv {
    fn from_bits(bits: u8) -> Self {
        Self {
            n: Some(bits & 8 != 0),
            z: Some(bits & 4 != 0),
            c: Some(bits & 2 != 0),
            v: Some(bits & 1 != 0),
        }
    }
}

/// Hashes a register name's text address: names of one thread are shared,
/// so the address identifies the name without reading its text.
#[derive(Clone, Copy, Default)]
pub(crate) struct AddressHasher(u64);

/// A map keyed by addresses (of names, or of instructions).
pub(crate) type AddressMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<AddressHasher>>;

impl std::hash::Hasher for AddressHasher {
    fn write_u64(&mut self, value: u64) {
        self.0 = value.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(byte)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    fn write_usize(&mut self, value: usize) {
        self.0 = (value as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

type BySlot = AddressMap<usize, u32>;

/// Name addresses remembered for slots. A name that is not shared still
/// finds its slot by text; past this bound it is not remembered.
const MAX_REMEMBERED_NAMES: usize = 65_536;
const NO_SLOT: u32 = u32::MAX;

/// One register root: its value, masked to the root's width.
#[derive(Debug, Clone)]
struct Slot {
    name: RegisterName,
    mask: u128,
    value: u128,
    /// False while the root was only read (it reads as zero).
    written: bool,
}

/// The register file, indexed by slot number. A root's slot is found by the
/// address of its shared name (one hash of a word), then by its text.
#[derive(Debug, Clone, Default)]
pub(crate) struct RegisterFile {
    slots: Vec<Slot>,
    /// Slot of each name address seen; `names` keeps those names alive so
    /// an address cannot be reused by another name.
    by_address: std::cell::RefCell<BySlot>,
    names: std::cell::RefCell<Vec<RegisterName>>,
}

impl RegisterFile {
    fn address(name: &str) -> usize {
        name.as_ptr() as usize
    }

    fn find_text(&self, root: &str) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| slot.name.as_str() == root)
    }

    /// The slot of a name, if the root has one. A miss is remembered too
    /// (`NO_SLOT`) until a slot is made.
    fn find(&self, name: &RegisterName) -> Option<usize> {
        let address = Self::address(name);
        if let Some(slot) = self.by_address.borrow().get(&address) {
            return (*slot != NO_SLOT).then_some(*slot as usize);
        }
        let slot = self.find_text(name);
        let mut names = self.names.borrow_mut();
        if names.len() < MAX_REMEMBERED_NAMES {
            names.push(name.clone());
            self.by_address
                .borrow_mut()
                .insert(address, slot.map_or(NO_SLOT, |slot| slot as u32));
        }
        slot
    }

    fn get(&self, name: &RegisterName) -> u128 {
        self.find(name).map_or(0, |slot| self.slots[slot].value)
    }

    fn get_text(&self, root: &str) -> Option<&Slot> {
        self.find_text(root).map(|slot| &self.slots[slot])
    }

    fn set(&mut self, name: &RegisterName, value: u128) {
        let slot = match self.find(name) {
            Some(slot) => slot,
            None => {
                self.slots.push(Slot {
                    name: name.clone(),
                    mask: mask(u16::from(register_root_bits(name))),
                    value: 0,
                    written: false,
                });
                // Remembered misses may name this root under another text
                // address: forget them all.
                self.by_address.get_mut().retain(|_, slot| *slot != NO_SLOT);
                self.slots.len() - 1
            }
        };
        let slot = &mut self.slots[slot];
        slot.value = value & slot.mask;
        slot.written = true;
    }
}

/// The register state of the emulated processor.
#[derive(Debug, Clone, Default)]
pub(crate) struct Machine {
    pub(crate) registers: RegisterFile,
    pub flags: X86Flags,
    pub nzcv: Nzcv,
    pub fs_base: u64,
    pub gs_base: u64,
}

impl Machine {
    pub(crate) fn register(&self, root: &str) -> u128 {
        self.registers.get_text(root).map_or(0, |slot| slot.value)
    }

    /// The value of a root that was written, or `None` (reads as zero).
    pub(crate) fn written(&self, root: &str) -> Option<u128> {
        self.registers
            .get_text(root)
            .filter(|slot| slot.written)
            .map(|slot| slot.value)
    }

    pub(crate) fn register_of(&self, root: &RegisterName) -> u128 {
        self.registers.get(root)
    }

    pub(crate) fn set(&mut self, root: &str, value: u128) {
        self.registers.set(&RegisterName::new(root), value);
    }

    pub(crate) fn set_of(&mut self, root: &RegisterName, value: u128) {
        self.registers.set(root, value);
    }

    pub(crate) fn read_slice(&self, slice: &RegisterSlice) -> u128 {
        (self.register_of(&slice.root) >> slice.low_bit) & mask(u16::from(slice.bits))
    }
}

/// Why an instruction could not be evaluated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Stop {
    Memory(MemoryError),
    /// A flag or value the IR leaves undefined was read.
    Undefined(String),
    /// An effect or value without concrete semantics here.
    Unmodeled(String),
    /// A trap with no fallthrough: breakpoint, undefined opcode, divide error.
    Trap(String),
    /// A system call: no operating system exists in the emulator.
    SystemCall(String),
    /// More iterations than the instruction budget left (a string op).
    Budget,
}

impl From<MemoryError> for Stop {
    fn from(error: MemoryError) -> Self {
        Self::Memory(error)
    }
}

/// How control leaves an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Control {
    Next,
    Jump(u64),
    /// A call: the target, and the return address the call left.
    Call {
        target: u64,
        link: u64,
    },
    Return(u64),
}

/// Facts an instruction reports beyond its state change.
#[derive(Debug, Default)]
pub(crate) struct Notes {
    pub pointer_auth: bool,
    pub exclusive_store: bool,
    pub bit_scan_zero: bool,
    pub float: bool,
}

enum Pending {
    Register {
        root: RegisterName,
        low: u8,
        bits: u8,
        value: u128,
        zero_upper: bool,
    },
    Memory {
        address: u64,
        bits: u16,
        value: u128,
    },
    Flags(X86Flags),
    Nzcv(Nzcv),
}

/// Check, once per instruction, the widths the lifter wrote into its
/// effects. The evaluator computes in u128 and takes every width as given:
/// a zero width underflows `bits - 1`, one past 128 overflows a shift, and
/// a register slice past bit 127 of its root overflows the shift that reads
/// it (AE-I1, EXE-N1). Value, lane, element, register, integer and
/// floating-point widths must be 1 to 128 bits (address and linear widths
/// wrap an address and are taken as they are; fractional bits may be
/// zero), and a register slice must lie inside 128 bits.
///
/// The first value estimates the host bytes the effects hold, for the
/// run's code cache.
pub(crate) fn check_widths(effects: &[Effect]) -> (usize, Result<(), String>) {
    let tree = match serde_json::to_value(effects) {
        Ok(tree) => tree,
        Err(error) => {
            return (
                0,
                Err(format!(
                    "the instruction's IR could not be checked: {error}"
                )),
            );
        }
    };
    let mut bytes = 0;
    let checked = widths_in(&tree, &mut bytes);
    (bytes, checked)
}

fn widths_in(node: &serde_json::Value, bytes: &mut usize) -> Result<(), String> {
    use serde_json::Value as Json;
    *bytes += 32;
    match node {
        Json::String(text) => *bytes += text.len(),
        Json::Array(items) => {
            for item in items {
                widths_in(item, bytes)?;
            }
        }
        Json::Object(fields) => {
            for (name, value) in fields {
                let width = (name == "bits" || name.ends_with("_bits"))
                    && !matches!(
                        name.as_str(),
                        "address_bits" | "linear_bits" | "fractional_bits"
                    );
                if width
                    && let Some(bits) = value.as_u64()
                    && !(1..=128).contains(&bits)
                {
                    return Err(format!(
                        "the lifter gave the instruction a {name} of {bits}; the emulator \
                         evaluates widths of 1 to 128 bits"
                    ));
                }
                widths_in(value, bytes)?;
            }
            if let (Some(low), Some(bits)) = (
                fields.get("low_bit").and_then(Json::as_u64),
                fields.get("bits").and_then(Json::as_u64),
            ) && low + bits > 128
            {
                return Err(format!(
                    "the lifter gave the instruction register bits {}:{low}, outside the \
                     emulator's 128-bit registers",
                    low + bits - 1
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

pub(crate) fn mask(bits: u16) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn msb(value: u128, bits: u16) -> bool {
    bits > 0 && (value >> (bits - 1)) & 1 == 1
}

fn even_parity(value: u128) -> bool {
    (value as u8).count_ones().is_multiple_of(2)
}

fn signed(value: u128, bits: u16) -> i128 {
    if bits >= 128 {
        value as i128
    } else if msb(value, bits) {
        (value | !mask(bits)) as i128
    } else {
        value as i128
    }
}

/// The evaluation of one instruction.
pub(crate) struct Exec<'m, 'r, 'a> {
    pub machine: &'m Machine,
    pub memory: &'r mut Memory<'a>,
    pending: Vec<Pending>,
    pub control: Control,
    pub notes: Notes,
    /// Iterations a string instruction may still run.
    pub budget: u64,
    /// Iterations string instructions used beyond the first.
    pub extra: u64,
    pub next: u64,
    pub x86: bool,
}

impl<'m, 'r, 'a> Exec<'m, 'r, 'a> {
    pub(crate) fn new(
        machine: &'m Machine,
        memory: &'r mut Memory<'a>,
        next: u64,
        x86: bool,
        budget: u64,
        writes: Writes,
    ) -> Self {
        let mut pending = writes.0;
        pending.clear();
        Self {
            machine,
            memory,
            pending,
            control: Control::Next,
            notes: Notes::default(),
            budget,
            extra: 0,
            next,
            x86,
        }
    }

    fn address(&self, address: &EffectiveAddress) -> Result<u64, Stop> {
        let offset = match address.absolute {
            Some(absolute) => u128::from(absolute),
            None => {
                let base = address
                    .base
                    .as_ref()
                    .map_or(0, |slice| self.machine.read_slice(slice));
                let index = address.index.as_ref().map_or(0, |slice| {
                    let value = self.machine.read_slice(slice);
                    if address.index_signed {
                        signed(value, u16::from(slice.bits)) as u128
                    } else {
                        value
                    }
                });
                base.wrapping_add(index.wrapping_mul(u128::from(address.scale)))
                    .wrapping_add(address.displacement as i128 as u128)
            }
        };
        let mut linear = (offset & mask(u16::from(address.address_bits))) as u64;
        if let Some(segment) = &address.segment {
            let base = match segment.as_str() {
                "fs" => self.machine.fs_base,
                "gs" => self.machine.gs_base,
                other => {
                    return Err(Stop::Unmodeled(format!(
                        "segment {other} has no base in the emulator"
                    )));
                }
            };
            linear = linear.wrapping_add(base);
            if let Some(bits) = address.linear_bits {
                linear &= mask(u16::from(bits)) as u64;
            }
        }
        Ok(linear)
    }

    fn load(&mut self, address: u64, bits: u16) -> Result<u128, Stop> {
        if bits == 0 || bits > 128 || bits % 8 != 0 {
            return Err(Stop::Unmodeled(format!("a {bits}-bit memory access")));
        }
        Ok(self.memory.read_value(address, bits)?)
    }

    fn read(&mut self, location: &Location) -> Result<u128, Stop> {
        match location {
            Location::Register { slice } => Ok(self.machine.read_slice(slice)),
            Location::Memory { address, bits } => {
                let address = self.address(address)?;
                self.load(address, *bits)
            }
        }
    }

    fn width(value: &Value) -> Result<u16, Stop> {
        Ok(match value {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => u16::from(slice.bits),
                Location::Memory { bits, .. } => *bits,
            },
            Value::ReadMemoryLanes { bits, .. }
            | Value::Constant { bits, .. }
            | Value::Address { bits, .. }
            | Value::Extend { bits, .. }
            | Value::ByteSwap { bits, .. }
            | Value::CountLeadingZeros { bits, .. }
            | Value::RepeatLane { bits, .. }
            | Value::PackedShiftLeft { bits, .. }
            | Value::Binary { bits, .. }
            | Value::PackedBinary { bits, .. }
            | Value::Select { bits, .. } => *bits,
            Value::MultiplyHigh { .. } => 64,
            Value::Aarch64Intrinsic { op, .. } => op.result_bits(),
            other => {
                return Err(Stop::Unmodeled(format!(
                    "value {} is not evaluated",
                    value_name(other)
                )));
            }
        })
    }

    pub(crate) fn value(&mut self, value: &Value) -> Result<u128, Stop> {
        let bits = Self::width(value)?;
        if bits > 128 {
            return Err(Stop::Unmodeled(format!("a {bits}-bit value")));
        }
        let result = match value {
            Value::Read { location } => self.read(location)?,
            Value::ReadMemoryLanes { address, bits, .. } => {
                let address = self.address(address)?;
                self.load(address, *bits)?
            }
            Value::Constant { value, .. } => u128::from(*value),
            Value::Address { address, .. } => u128::from(self.address(address)?),
            Value::Extend {
                value,
                bits,
                signed: is_signed,
            } => {
                let width = Self::width(value)?;
                let inner = self.value(value)?;
                if *is_signed && msb(inner, width) {
                    (inner | !mask(width)) & mask(*bits)
                } else {
                    inner
                }
            }
            Value::ByteSwap {
                value,
                bits,
                lane_bits,
            } => {
                let inner = self.value(value)?;
                let lane = u32::from(*lane_bits);
                if lane == 0 || lane % 8 != 0 || u32::from(*bits) % lane != 0 {
                    return Err(Stop::Unmodeled("byte swap lane width".to_owned()));
                }
                let mut out = 0u128;
                for start in (0..u32::from(*bits)).step_by(lane as usize) {
                    let field = (inner >> start) & mask(lane as u16);
                    let bytes = lane / 8;
                    let mut swapped = 0u128;
                    for byte in 0..bytes {
                        swapped |= ((field >> (8 * byte)) & 0xff) << (8 * (bytes - 1 - byte));
                    }
                    out |= swapped << start;
                }
                out
            }
            Value::CountLeadingZeros { value, bits } => {
                let inner = self.value(value)? & mask(*bits);
                let mut count = 0u128;
                for position in (0..*bits).rev() {
                    if (inner >> position) & 1 == 1 {
                        break;
                    }
                    count += 1;
                }
                count
            }
            Value::MultiplyHigh {
                left,
                right,
                signed: is_signed,
            } => {
                let left = self.value(left)? as u64;
                let right = self.value(right)? as u64;
                if *is_signed {
                    (((left as i64 as i128) * (right as i64 as i128)) >> 64) as u128 & mask(64)
                } else {
                    (u128::from(left) * u128::from(right)) >> 64
                }
            }
            Value::RepeatLane {
                value,
                bits,
                lane_bits,
            } => {
                let lane = self.value(value)? & mask(*lane_bits);
                if *lane_bits == 0 || bits % lane_bits != 0 {
                    return Err(Stop::Unmodeled("repeat lane width".to_owned()));
                }
                let mut out = 0u128;
                for start in (0..*bits).step_by(usize::from(*lane_bits)) {
                    out |= lane << start;
                }
                out
            }
            Value::PackedShiftLeft {
                value,
                bits,
                lane_bits,
                amount,
            } => {
                let inner = self.value(value)?;
                if *lane_bits == 0 || bits % lane_bits != 0 {
                    return Err(Stop::Unmodeled("packed shift lane width".to_owned()));
                }
                let mut out = 0u128;
                for start in (0..*bits).step_by(usize::from(*lane_bits)) {
                    let lane = (inner >> start) & mask(*lane_bits);
                    let shifted = if u16::from(*amount) >= *lane_bits {
                        0
                    } else {
                        (lane << amount) & mask(*lane_bits)
                    };
                    out |= shifted << start;
                }
                out
            }
            Value::Binary {
                op,
                left,
                right,
                bits,
            } => {
                let left = self.value(left)?;
                let right = self.value(right)?;
                binary(*op, left, right, *bits)
            }
            Value::PackedBinary {
                op,
                left,
                right,
                bits,
                lane_bits,
            } => {
                let left = self.value(left)?;
                let right = self.value(right)?;
                packed(*op, left, right, *bits, *lane_bits)?
            }
            Value::Select {
                condition,
                when_true,
                when_false,
                ..
            } => {
                // Both inputs are evaluated (a CMOV loads its memory input
                // whatever the condition).
                let yes = self.value(when_true)?;
                let no = self.value(when_false)?;
                if self.condition(condition)? { yes } else { no }
            }
            Value::Aarch64Intrinsic { op, operands } => {
                let widths = op.operand_bits();
                if operands.len() != widths.len() {
                    return Err(Stop::Unmodeled("malformed AArch64 intrinsic".to_owned()));
                }
                let mut values = Vec::with_capacity(operands.len());
                for (operand, width) in operands.iter().zip(widths) {
                    values.push(self.value(operand)? & mask(width));
                }
                crate::ir::aarch64_intrinsic::evaluate(*op, &values)
                    .ok_or_else(|| Stop::Unmodeled("malformed AArch64 intrinsic".to_owned()))?
            }
            other => {
                return Err(Stop::Unmodeled(format!(
                    "value {} is not evaluated",
                    value_name(other)
                )));
            }
        };
        Ok(result & mask(bits))
    }

    fn condition(&self, condition: &SelectCondition) -> Result<bool, Stop> {
        match condition {
            SelectCondition::X86 { code } => x86_condition(&self.machine.flags, code),
            SelectCondition::Aarch64 { code } => aarch64_condition(&self.machine.nzcv, *code),
            other => Err(Stop::Unmodeled(format!("condition {other:?}"))),
        }
    }

    fn target(&mut self, target: &ControlTarget) -> Result<u64, Stop> {
        Ok(match target {
            ControlTarget::Direct { address } => *address,
            ControlTarget::Indirect { value } => self.value(value)? as u64,
        })
    }

    fn write_location(
        &mut self,
        destination: &Location,
        value: u128,
        zero_upper: bool,
    ) -> Result<(), Stop> {
        match destination {
            Location::Register { slice } => {
                self.pending.push(Pending::Register {
                    root: slice.root.clone(),
                    low: slice.low_bit,
                    bits: slice.bits,
                    value,
                    zero_upper,
                });
            }
            Location::Memory { address, bits } => {
                let address = self.address(address)?;
                self.store(address, *bits, value)?;
            }
        }
        Ok(())
    }

    /// A destination updated in place: a 32-bit register clears its upper half.
    fn update(&mut self, destination: &Location, value: u128) -> Result<(), Stop> {
        let zero_upper = matches!(destination, Location::Register { slice }
            if slice.bits == 32 && slice.low_bit == 0 && register_root_bits(&slice.root) == 64);
        self.write_location(destination, value, zero_upper)
    }

    fn write_slice(&mut self, slice: &RegisterSlice, value: u128) {
        let zero_upper =
            slice.bits == 32 && slice.low_bit == 0 && register_root_bits(&slice.root) == 64;
        self.pending.push(Pending::Register {
            root: slice.root.clone(),
            low: slice.low_bit,
            bits: slice.bits,
            value,
            zero_upper,
        });
    }

    fn write_root(&mut self, root: &str, value: u128) {
        self.pending.push(Pending::Register {
            root: RegisterName::new(root),
            low: 0,
            bits: register_root_bits(root),
            value,
            zero_upper: false,
        });
    }

    fn store(&mut self, address: u64, bits: u16, value: u128) -> Result<(), Stop> {
        if bits == 0 || bits > 128 || bits % 8 != 0 {
            return Err(Stop::Unmodeled(format!("a {bits}-bit store")));
        }
        self.memory
            .check(address, u64::from(bits / 8), Access::Write)?;
        self.pending.push(Pending::Memory {
            address,
            bits,
            value,
        });
        Ok(())
    }

    fn flags(&self) -> X86Flags {
        // The latest pending flags, so that two flag effects of one
        // instruction compose (never the case in the lifters today).
        self.pending
            .iter()
            .rev()
            .find_map(|pending| match pending {
                Pending::Flags(flags) => Some(*flags),
                _ => None,
            })
            .unwrap_or(self.machine.flags)
    }

    /// Evaluate one instruction's effects. Calls and returns set
    /// `control`; nothing is committed.
    pub(crate) fn run(&mut self, effects: &[Effect]) -> Result<(), Stop> {
        let call = effects
            .iter()
            .any(|effect| matches!(effect, Effect::Call { .. } | Effect::AbiCall { .. }));
        for effect in effects {
            self.effect(effect, call)?;
        }
        Ok(())
    }

    fn effect(&mut self, effect: &Effect, call: bool) -> Result<(), Stop> {
        match effect {
            Effect::Nop | Effect::X86Lock | Effect::X86Endbranch | Effect::Aarch64Bti { .. } => {}
            Effect::Write {
                destination,
                value,
                zero_extend_upper,
            } => {
                let value = self.value(value)?;
                self.write_location(destination, value, *zero_extend_upper)?;
            }
            Effect::StorePair {
                address,
                element_bits,
                first,
                second,
            } => {
                let address = self.address(address)?;
                let first = self.value(first)?;
                let second = self.value(second)?;
                self.store(address, *element_bits, first)?;
                self.store(
                    address.wrapping_add(u64::from(element_bits / 8)),
                    *element_bits,
                    second,
                )?;
            }
            Effect::StoreMemoryLanes {
                address,
                register_bits,
                values,
                ..
            } => {
                let address = self.address(address)?;
                let mut at = address;
                for value in values {
                    let value = self.value(value)?;
                    self.store(at, *register_bits, value)?;
                    at = at.wrapping_add(u64::from(register_bits / 8));
                }
            }
            Effect::DiscardLoad { address, bits } => {
                let address = self.address(address)?;
                self.load(address, *bits)?;
            }
            Effect::Flags {
                op,
                rule,
                left,
                right,
                bits,
            } => {
                let left = self.value(left)?;
                let right = self.value(right)?;
                if rule.uses_nzcv() {
                    let nzcv = self.aarch64_flags(*rule, *op, left, right, *bits)?;
                    self.pending.push(Pending::Nzcv(nzcv));
                } else {
                    let flags = self.x86_flags(*rule, *op, left, right, *bits)?;
                    self.pending.push(Pending::Flags(flags));
                }
            }
            Effect::Branch { target, condition } => {
                let taken = match condition {
                    None => true,
                    Some(code) => x86_condition(&self.machine.flags, code)?,
                };
                if taken {
                    let target = self.target(target)?;
                    self.control = Control::Jump(target);
                }
            }
            Effect::Aarch64Branch { target, condition } => {
                let taken = match condition {
                    Aarch64Condition::Nzcv { code } => {
                        aarch64_condition(&self.machine.nzcv, *code)?
                    }
                    Aarch64Condition::Zero { value, negate } => {
                        (self.value(value)? == 0) != *negate
                    }
                    Aarch64Condition::Bit { value, bit, set } => {
                        ((self.value(value)? >> bit) & 1 == 1) == *set
                    }
                };
                if taken {
                    self.control = Control::Jump(*target);
                }
            }
            Effect::Call { target } => {
                let target = self.target(target)?;
                self.call(target);
            }
            Effect::AbiCall {
                target,
                link_address,
                ..
            } => {
                let target = self.target(target)?;
                if !self.x86 {
                    let link = link_address.unwrap_or(self.next);
                    self.write_root("x30", u128::from(link));
                }
                self.call(target);
            }
            Effect::Return { stack_pop_bytes } => {
                let rsp = self.machine.register("rsp") as u64;
                let target = self.memory.read_u64(rsp)?;
                self.write_root(
                    "rsp",
                    u128::from(
                        rsp.wrapping_add(8)
                            .wrapping_add(u64::from(*stack_pop_bytes)),
                    ),
                );
                self.control = Control::Return(target);
            }
            Effect::RegisterReturn { target } => {
                let target = self.value(target)? as u64;
                self.control = Control::Return(target);
            }
            Effect::Opaque { reason } => {
                // The ABI side effects of a call are the callee's own: the
                // emulator runs or stubs the callee instead.
                if !call {
                    return Err(Stop::Unmodeled(reason.clone()));
                }
            }
            Effect::BoundedOpaque { reason, .. } => {
                return Err(Stop::Unmodeled(reason.clone()));
            }
            Effect::X86FlagUpdate { flag, update } => {
                let mut flags = self.flags();
                let target = match flag {
                    X86Flag::Carry => &mut flags.cf,
                    X86Flag::Direction => &mut flags.df,
                };
                *target = match update {
                    X86BitUpdate::Set => Some(true),
                    X86BitUpdate::Reset => Some(false),
                    X86BitUpdate::Complement => Some(!defined(*target, "CF")?),
                };
                self.pending.push(Pending::Flags(flags));
            }
            Effect::X86LoadAh => {
                let flags = self.machine.flags;
                let bit = |flag: Option<bool>, name: &str, position: u32| {
                    defined(flag, name).map(|flag| u128::from(flag) << position)
                };
                let ah = bit(flags.sf, "SF", 7)?
                    | bit(flags.zf, "ZF", 6)?
                    | bit(flags.af, "AF", 4)?
                    | bit(flags.pf, "PF", 2)?
                    | 2
                    | bit(flags.cf, "CF", 0)?;
                self.pending.push(Pending::Register {
                    root: RegisterName::new("rax"),
                    low: 8,
                    bits: 8,
                    value: ah,
                    zero_upper: false,
                });
            }
            Effect::X86Divide {
                divisor,
                bits,
                signed: is_signed,
            } => self.divide(divisor, *bits, *is_signed)?,
            Effect::X86WideMultiply {
                multiplier,
                bits,
                signed: is_signed,
            } => self.wide_multiply(multiplier, *bits, *is_signed)?,
            Effect::X86BitTest {
                target,
                index,
                update,
                bits,
            } => {
                let old = self.read(target)?;
                let index = (self.value(index)? % u128::from(*bits)) as u32;
                let bit = (old >> index) & 1 == 1;
                let mut flags = self.machine.flags;
                flags.cf = Some(bit);
                flags.of = None;
                flags.sf = None;
                flags.af = None;
                flags.pf = None;
                if let Some(update) = update {
                    let new = match update {
                        X86BitUpdate::Set => old | (1 << index),
                        X86BitUpdate::Reset => old & !(1 << index),
                        X86BitUpdate::Complement => old ^ (1 << index),
                    };
                    self.update(target, new)?;
                }
                self.pending.push(Pending::Flags(flags));
            }
            Effect::R5900Float {
                op,
                destination,
                sources,
            } => {
                let mut evaluated = Vec::with_capacity(sources.len());
                for source in sources {
                    evaluated.push(self.value(source)? as u32);
                }
                let Some(bits) = op.eval(&evaluated) else {
                    return Err(Stop::Unmodeled(format!("malformed r5900_{}", op.name())));
                };
                self.write_slice(destination, u128::from(bits));
            }
            Effect::R5900Unaligned {
                op,
                address,
                register,
            } => {
                if *register >= 32 || address.address_bits != 32 {
                    return Err(Stop::Unmodeled("malformed R5900 unaligned transfer".into()));
                }
                let ea = (self.address(address)? as u32) as u64;
                let width: usize = if op.is_64() { 8 } else { 4 };
                let k = (ea & (width as u64 - 1)) as usize;
                let aligned = ea & !(width as u64 - 1);
                if op.is_store() {
                    let source = if *register == 0 {
                        0_u64
                    } else {
                        self.read(&Location::Register {
                            slice: crate::ir::r5900_gpr_slice(*register, 64),
                        })? as u64
                    };
                    let reg_bytes = source.to_le_bytes();
                    if op.is_left() {
                        let count = k + 1;
                        for i in 0..count {
                            self.store(
                                aligned + i as u64,
                                8,
                                u128::from(reg_bytes[width - count + i]),
                            )?;
                        }
                    } else {
                        let count = width - k;
                        for i in 0..count {
                            self.store(ea + i as u64, 8, u128::from(reg_bytes[i]))?;
                        }
                    }
                } else if *register != 0 {
                    let prev = self.read(&Location::Register {
                        slice: crate::ir::r5900_gpr_slice(*register, 64),
                    })? as u64;
                    let mut bytes = prev.to_le_bytes();
                    if op.is_left() {
                        let count = k + 1;
                        for i in 0..count {
                            bytes[width - count + i] = self.load(aligned + i as u64, 8)? as u8;
                        }
                    } else {
                        let count = width - k;
                        for i in 0..count {
                            bytes[i] = self.load(ea + i as u64, 8)? as u8;
                        }
                    }
                    let merged = u64::from_le_bytes(bytes);
                    let final_val = if !op.is_64() && (op.is_left() || k == 0) {
                        (merged as u32 as i32 as i64) as u64
                    } else {
                        merged
                    };
                    self.write_slice(
                        &crate::ir::r5900_gpr_slice(*register, 64),
                        u128::from(final_val),
                    );
                }
            }
            Effect::X86BitCount {
                op,
                destination,
                source,
            } => {
                let bits = Self::width(source)?;
                let value = self.value(source)?;
                let mut flags = self.machine.flags;
                let result = match op {
                    X86BitCountOp::ForwardScan | X86BitCountOp::ReverseScan => {
                        flags = X86Flags {
                            zf: Some(value == 0),
                            df: flags.df,
                            ..X86Flags::default()
                        };
                        if value == 0 {
                            self.notes.bit_scan_zero = true;
                            None
                        } else if *op == X86BitCountOp::ForwardScan {
                            Some(u128::from(value.trailing_zeros()))
                        } else {
                            Some(u128::from(127 - value.leading_zeros()))
                        }
                    }
                    X86BitCountOp::Population => {
                        flags = X86Flags {
                            cf: Some(false),
                            pf: Some(false),
                            af: Some(false),
                            zf: Some(value == 0),
                            sf: Some(false),
                            of: Some(false),
                            df: flags.df,
                        };
                        Some(u128::from(value.count_ones()))
                    }
                    X86BitCountOp::LeadingZeros | X86BitCountOp::TrailingZeros => {
                        let count = if value == 0 {
                            u128::from(bits)
                        } else if *op == X86BitCountOp::LeadingZeros {
                            u128::from(
                                (value & mask(bits))
                                    .leading_zeros()
                                    .saturating_sub(128 - u32::from(bits.min(128))),
                            )
                        } else {
                            u128::from(value.trailing_zeros())
                        };
                        flags = X86Flags {
                            cf: Some(value == 0),
                            zf: Some(count == 0),
                            df: flags.df,
                            ..X86Flags::default()
                        };
                        Some(count)
                    }
                };
                if let Some(result) = result {
                    self.write_slice(destination, result);
                }
                self.pending.push(Pending::Flags(flags));
            }
            Effect::X86RotateCarry {
                destination,
                count,
                left,
                bits,
            } => {
                let old = self.read(destination)?;
                let masked = self.value(count)? & if *bits == 64 { 63 } else { 31 };
                let steps = match bits {
                    8 => masked % 9,
                    16 => masked % 17,
                    _ => masked,
                } as u32;
                let width = u32::from(*bits) + 1;
                let ring = mask(width as u16);
                let old_carry = if masked == 0 {
                    false
                } else {
                    defined(self.machine.flags.cf, "CF")?
                };
                let wide = old | (u128::from(old_carry) << bits);
                let rotated = if steps == 0 {
                    wide
                } else if *left {
                    ((wide << steps) | (wide >> (width - steps))) & ring
                } else {
                    ((wide >> steps) | (wide << (width - steps))) & ring
                };
                let new = rotated & mask(*bits);
                let carry = (rotated >> bits) & 1 == 1;
                self.update(destination, new)?;
                if masked != 0 {
                    let mut flags = self.machine.flags;
                    flags.cf = Some(carry);
                    flags.of = match (masked, left) {
                        (1, true) => Some(msb(new, *bits) != carry),
                        (1, false) => Some(msb(old, *bits) != old_carry),
                        _ => None,
                    };
                    self.pending.push(Pending::Flags(flags));
                }
            }
            Effect::X86DoubleShift {
                destination,
                source,
                count,
                left,
                bits,
            } => {
                let old = self.read(destination)?;
                let source = self.value(source)?;
                let count = (self.value(count)? % if *bits == 64 { 64 } else { 32 }) as u32;
                let width = u32::from(*bits);
                if count == 0 {
                    self.update(destination, old)?;
                } else if count > width {
                    return Err(Stop::Undefined(
                        "a double shift count above the operand width".to_owned(),
                    ));
                } else {
                    let (wide, carry) = if *left {
                        (
                            (old << count) | (source >> (width - count)),
                            (old >> (width - count)) & 1 == 1,
                        )
                    } else {
                        (
                            (old >> count) | (source << (width - count)),
                            (old >> (count - 1)) & 1 == 1,
                        )
                    };
                    let new = wide & mask(*bits);
                    self.update(destination, new)?;
                    self.pending.push(Pending::Flags(X86Flags {
                        cf: Some(carry),
                        pf: Some(even_parity(new)),
                        af: None,
                        zf: Some(new == 0),
                        sf: Some(msb(new, *bits)),
                        of: (count == 1).then_some(msb(old, *bits) != msb(new, *bits)),
                        df: self.machine.flags.df,
                    }));
                }
            }
            Effect::X86CompareExchange {
                destination,
                source,
                bits,
            } => {
                let accumulator = self.machine.register("rax") & mask(*bits);
                let old = self.read(destination)?;
                let flags = self.subtract(accumulator, old, false, *bits);
                self.pending.push(Pending::Flags(flags));
                if accumulator == old {
                    let source = self.value(source)?;
                    self.write_location(destination, source, false)?;
                } else {
                    let rax = if *bits == 32 {
                        old
                    } else {
                        (self.machine.register("rax") & !mask(*bits)) | old
                    };
                    self.write_root("rax", rax);
                    if matches!(destination, Location::Memory { .. }) {
                        self.write_location(destination, old, false)?;
                    }
                }
            }
            Effect::X86CountBranch {
                target,
                counter,
                decrement,
                zero_flag,
            } => {
                let bits = u16::from(counter.bits);
                let value = self.machine.read_slice(counter);
                let branch = if *decrement {
                    let zero = match zero_flag {
                        Some(expected) => defined(self.machine.flags.zf, "ZF")? == *expected,
                        None => true,
                    };
                    value.wrapping_sub(1) & mask(bits) != 0 && zero
                } else {
                    value == 0
                };
                if branch {
                    self.control = Control::Jump(*target);
                }
            }
            Effect::X86String {
                op,
                element_bits,
                repeat,
            } => self.string(*op, *element_bits, *repeat)?,
            Effect::X86System { op } => {
                return Err(match op {
                    X86SystemOp::Syscall
                    | X86SystemOp::LinuxSystemCall
                    | X86SystemOp::WindowsSystemCall => Stop::SystemCall(format!("{op:?}")),
                    X86SystemOp::Breakpoint
                    | X86SystemOp::UndefinedOpcode
                    | X86SystemOp::Halt
                    | X86SystemOp::FastFail => Stop::Trap(format!("{op:?}")),
                    X86SystemOp::Cpuid | X86SystemOp::Rdtsc => Stop::Unmodeled(format!(
                        "{op:?}: the processor's identity and clock do not exist in the emulator"
                    )),
                });
            }
            Effect::X86Float {
                op,
                bits,
                integer_bits,
                register,
                source,
            } => self.x86_float(*op, *bits, *integer_bits, register, source)?,
            Effect::Aarch64PointerAuth {
                op,
                pointer,
                destination,
                ..
            } => {
                self.notes.pointer_auth = true;
                let pointer = self.value(pointer)?;
                if let Some(destination) = destination {
                    // The emulator's pointers carry no code: signing,
                    // authenticating and stripping leave them as they are.
                    let _ = matches!(op, Aarch64PacOp::Sign);
                    self.write_slice(destination, pointer);
                }
            }
            Effect::Aarch64LoadTag { .. } => {
                return Err(Stop::Unmodeled(
                    "allocation tag memory is unavailable".to_owned(),
                ));
            }
            Effect::Aarch64Trap { trap, immediate } => {
                return Err(Stop::Trap(format!("{trap:?} #{immediate:#x}")));
            }
            Effect::Aarch64System {
                op,
                name,
                immediate,
                source,
                destination,
            } => {
                self.aarch64_system(*op, name, *immediate, source.as_ref(), destination.as_ref())?
            }
            Effect::Aarch64Divide {
                destination,
                dividend,
                divisor,
                bits,
                signed: is_signed,
            } => {
                let dividend = self.value(dividend)?;
                let divisor = self.value(divisor)?;
                let result = if divisor == 0 {
                    0
                } else if *is_signed {
                    let left = signed(dividend, *bits);
                    let right = signed(divisor, *bits);
                    // -2^(bits-1); bits is 1 to 128 (check_widths).
                    let minimum = i128::MIN >> (128 - u32::from((*bits).clamp(1, 128)));
                    if left == minimum && right == -1 {
                        dividend
                    } else {
                        (left / right) as u128
                    }
                } else {
                    dividend / divisor
                };
                self.write_slice(destination, result & mask(*bits));
            }
            Effect::Aarch64ConditionalCompare {
                code,
                op,
                left,
                right,
                bits,
                fallback,
            } => {
                let left = self.value(left)?;
                let right = self.value(right)?;
                let nzcv = if aarch64_condition(&self.machine.nzcv, *code)? {
                    let rule = if *op == BinaryOp::Add {
                        FlagRule::Aarch64Add
                    } else {
                        FlagRule::Aarch64Subtract
                    };
                    self.aarch64_flags(rule, *op, left, right, *bits)?
                } else {
                    Nzcv::from_bits(*fallback)
                };
                self.pending.push(Pending::Nzcv(nzcv));
            }
            Effect::Aarch64CompareAndSwap {
                compare,
                value,
                address,
                bits,
            } => {
                let address = self.address(address)?;
                let old = self.load(address, *bits)?;
                let expected = self.machine.read_slice(compare) & mask(*bits);
                let value = self.value(value)?;
                if old == expected {
                    self.store(address, *bits, value)?;
                }
                self.write_root(&compare.root, old);
            }
            Effect::Aarch64StoreExclusive {
                status,
                value,
                address,
                bits,
            } => {
                self.notes.exclusive_store = true;
                let address = self.address(address)?;
                let value = self.value(value)?;
                self.store(address, *bits, value)?;
                self.write_slice(status, 0);
            }
            Effect::Aarch64ReverseBits {
                destination,
                source,
                bits,
            } => {
                let value = self.value(source)?;
                let mut out = 0u128;
                for position in 0..*bits {
                    if (value >> position) & 1 == 1 {
                        out |= 1 << (bits - 1 - position);
                    }
                }
                self.write_slice(destination, out);
            }
            Effect::Aarch64Float {
                op,
                bits,
                operands,
                destination,
                ..
            } => self.aarch64_float(*op, *bits, operands, destination.as_ref())?,
            Effect::Aarch64FloatFixed {
                op,
                source,
                destination,
                floating_bits,
                integer_bits,
                fractional_bits,
                ..
            } => self.aarch64_fixed(
                *op,
                source,
                destination.as_ref(),
                *floating_bits,
                *integer_bits,
                *fractional_bits,
            )?,
            Effect::PowerFloat {
                op,
                single,
                operands,
                destination,
                cr_field,
                duplicate_ps1,
            } => self.power_float(
                *op,
                *single,
                operands,
                destination.as_ref(),
                *cr_field,
                *duplicate_ps1,
            )?,
            Effect::R5900Vector {
                op,
                mask,
                destination,
                sources,
            } => {
                if !crate::ir::r5900_vector_valid(*op, *mask, destination, sources) {
                    return Err(Stop::Unmodeled("malformed R5900 vector effect".to_owned()));
                }
                let mut values = Vec::with_capacity(sources.len());
                for source in sources {
                    let bits = crate::ir::r5900_vector_source_bits(source).unwrap_or(128);
                    values.push((self.value(source)?, bits));
                }
                let old = self.machine.read_slice(destination);
                let Some(result) = crate::ir::r5900_vector_eval(*op, *mask, old, &values) else {
                    return Err(Stop::Unmodeled(format!("malformed r5900_v{}", op.name())));
                };
                self.write_slice(destination, result);
            }
            // The kernel call's trap, or the control register's bounded
            // effects beside it, stop the emulator.
            Effect::R5900System { source, .. } => {
                if let Some(source) = source {
                    self.value(source)?;
                }
            }
            other => {
                return Err(Stop::Unmodeled(format!(
                    "effect {} is not evaluated by the emulator",
                    effect_name(other)
                )));
            }
        }
        Ok(())
    }

    /// IR schema 47. The emulated thread has the EL0 thread registers the
    /// run set up (`tpidr_el0`, `tpidrro_el0`) and nothing else of the
    /// system: any other register access stops, as does a call into the
    /// operating system. Barriers, hints and PSTATE writes change no state
    /// the emulator holds.
    fn aarch64_system(
        &mut self,
        op: Aarch64SystemOp,
        name: &str,
        immediate: Option<u16>,
        source: Option<&Value>,
        destination: Option<&RegisterSlice>,
    ) -> Result<(), Stop> {
        if !op.valid(name, immediate, source, destination) {
            return Err(Stop::Unmodeled(
                "malformed AArch64 system effect".to_owned(),
            ));
        }
        let defined = |name: &str| matches!(name, "tpidr_el0" | "tpidrro_el0");
        match op {
            Aarch64SystemOp::ReadRegister if defined(name) => {
                let value = self.machine.register(name);
                if let Some(destination) = destination {
                    self.write_slice(destination, value);
                }
            }
            Aarch64SystemOp::WriteRegister if name == "tpidr_el0" => {
                let value = self.value(source.ok_or_else(|| {
                    Stop::Unmodeled("malformed AArch64 system effect".to_owned())
                })?)?;
                self.write_root(name, value);
            }
            Aarch64SystemOp::ReadRegister | Aarch64SystemOp::WriteRegister => {
                return Err(Stop::Unmodeled(format!(
                    "system register {name} has no value in the emulator"
                )));
            }
            Aarch64SystemOp::Instruction | Aarch64SystemOp::InstructionResult => {
                return Err(Stop::Unmodeled(format!(
                    "system instruction {name}: caches, translation and other system state do \
                     not exist in the emulator"
                )));
            }
            Aarch64SystemOp::WritePstate | Aarch64SystemOp::Barrier | Aarch64SystemOp::Hint => {}
            Aarch64SystemOp::SupervisorCall
            | Aarch64SystemOp::HypervisorCall
            | Aarch64SystemOp::SecureMonitorCall => {
                return Err(Stop::SystemCall(format!(
                    "{name} #{:#x}",
                    immediate.unwrap_or(0)
                )));
            }
        }
        Ok(())
    }

    fn call(&mut self, target: u64) {
        if self.x86 {
            let rsp = (self.machine.register("rsp") as u64).wrapping_sub(8);
            self.pending.push(Pending::Memory {
                address: rsp,
                bits: 64,
                value: u128::from(self.next),
            });
            self.write_root("rsp", u128::from(rsp));
        }
        self.control = Control::Call {
            target,
            link: self.next,
        };
    }

    fn divide(&mut self, divisor: &Value, bits: u16, is_signed: bool) -> Result<(), Stop> {
        let divisor = self.value(divisor)? & mask(bits);
        if divisor == 0 {
            return Err(Stop::Trap("divide error (#DE): zero divisor".to_owned()));
        }
        let rax = self.machine.register("rax");
        let rdx = self.machine.register("rdx");
        let dividend: u128 = if bits == 8 {
            rax & 0xffff
        } else if bits == 64 {
            // RDX:RAX does not fit u128 arithmetic with sign; handled below.
            0
        } else {
            ((rdx & mask(bits)) << bits) | (rax & mask(bits))
        };
        let (quotient, remainder) = if bits == 64 {
            let high = rdx & mask(64);
            let low = rax & mask(64);
            if is_signed {
                let wide = ((high << 64) | low) as i128;
                let divisor = divisor as u64 as i64 as i128;
                if wide == i128::MIN && divisor == -1 {
                    return Err(Stop::Trap(
                        "divide error (#DE): quotient overflow".to_owned(),
                    ));
                }
                let quotient = wide / divisor;
                if quotient > i128::from(i64::MAX) || quotient < i128::from(i64::MIN) {
                    return Err(Stop::Trap(
                        "divide error (#DE): quotient overflow".to_owned(),
                    ));
                }
                (
                    quotient as u128 & mask(64),
                    (wide % divisor) as u128 & mask(64),
                )
            } else {
                let wide = (high << 64) | low;
                let quotient = wide / divisor;
                if quotient > mask(64) {
                    return Err(Stop::Trap(
                        "divide error (#DE): quotient overflow".to_owned(),
                    ));
                }
                (quotient, wide % divisor)
            }
        } else if is_signed {
            let wide = signed(dividend, bits * 2);
            let divisor = signed(divisor, bits);
            let quotient = wide / divisor;
            let limit = 1i128 << (bits - 1);
            if quotient >= limit || quotient < -limit {
                return Err(Stop::Trap(
                    "divide error (#DE): quotient overflow".to_owned(),
                ));
            }
            (
                quotient as u128 & mask(bits),
                (wide % divisor) as u128 & mask(bits),
            )
        } else {
            let quotient = dividend / divisor;
            if quotient > mask(bits) {
                return Err(Stop::Trap(
                    "divide error (#DE): quotient overflow".to_owned(),
                ));
            }
            (quotient, dividend % divisor)
        };
        match bits {
            8 => {
                self.pending.push(Pending::Register {
                    root: RegisterName::new("rax"),
                    low: 0,
                    bits: 16,
                    value: quotient | (remainder << 8),
                    zero_upper: false,
                });
            }
            _ => {
                let zero_upper = bits == 32;
                for (root, value) in [("rax", quotient), ("rdx", remainder)] {
                    self.pending.push(Pending::Register {
                        root: RegisterName::new(root),
                        low: 0,
                        bits: bits as u8,
                        value,
                        zero_upper,
                    });
                }
            }
        }
        self.pending.push(Pending::Flags(X86Flags {
            df: self.machine.flags.df,
            ..X86Flags::default()
        }));
        Ok(())
    }

    fn wide_multiply(
        &mut self,
        multiplier: &Value,
        bits: u16,
        is_signed: bool,
    ) -> Result<(), Stop> {
        let source = self.value(multiplier)? & mask(bits);
        let accumulator = self.machine.register("rax") & mask(bits);
        let (low, high, overflow) = if is_signed {
            let product = signed(accumulator, bits) * signed(source, bits);
            let low = product as u128 & mask(bits);
            let high = (product >> bits) as u128 & mask(bits);
            (low, high, signed(low, bits) != product)
        } else {
            let product = accumulator * source;
            let high = (product >> bits) & mask(bits);
            (product & mask(bits), high, high != 0)
        };
        match bits {
            8 => self.pending.push(Pending::Register {
                root: RegisterName::new("rax"),
                low: 0,
                bits: 16,
                value: low | (high << 8),
                zero_upper: false,
            }),
            _ => {
                let zero_upper = bits == 32;
                for (root, value) in [("rax", low), ("rdx", high)] {
                    self.pending.push(Pending::Register {
                        root: RegisterName::new(root),
                        low: 0,
                        bits: bits as u8,
                        value,
                        zero_upper,
                    });
                }
            }
        }
        self.pending.push(Pending::Flags(X86Flags {
            cf: Some(overflow),
            of: Some(overflow),
            df: self.machine.flags.df,
            ..X86Flags::default()
        }));
        Ok(())
    }

    fn string(&mut self, op: X86StringOp, bits: u16, repeat: X86Repeat) -> Result<(), Stop> {
        if !self.pending.is_empty() {
            return Err(Stop::Unmodeled(
                "a string instruction with other effects".to_owned(),
            ));
        }
        let bytes = u64::from(bits / 8);
        let step = if defined(self.machine.flags.df, "DF")? {
            bytes.wrapping_neg()
        } else {
            bytes
        };
        let mut rsi = self.machine.register("rsi") as u64;
        let mut rdi = self.machine.register("rdi") as u64;
        let mut rcx = self.machine.register("rcx") as u64;
        let accumulator = self.machine.register("rax") & mask(bits);
        let mut flags = self.machine.flags;
        let mut rax = self.machine.register("rax");
        let mut iterations = 0u64;
        loop {
            if repeat != X86Repeat::None && rcx == 0 {
                break;
            }
            if iterations >= self.budget {
                return Err(Stop::Budget);
            }
            iterations += 1;
            // Later iterations observe the stores of earlier ones, so
            // string instructions write memory as they go.
            match op {
                X86StringOp::Move => {
                    let element = self.memory.read_value(rsi, bits)?;
                    self.memory.write_value(rdi, bits, element)?;
                }
                X86StringOp::Store => self.memory.write_value(rdi, bits, accumulator)?,
                X86StringOp::Load => {
                    let element = self.memory.read_value(rsi, bits)?;
                    rax = if bits == 32 {
                        element
                    } else {
                        (rax & !mask(bits)) | element
                    };
                }
                X86StringOp::Compare => {
                    let left = self.memory.read_value(rsi, bits)?;
                    let right = self.memory.read_value(rdi, bits)?;
                    flags = subtract_flags(flags, left, right, false, bits);
                }
                X86StringOp::Scan => {
                    let right = self.memory.read_value(rdi, bits)?;
                    flags = subtract_flags(flags, accumulator, right, false, bits);
                }
            }
            if op.reads_source_index() {
                rsi = rsi.wrapping_add(step);
            }
            if op.reads_destination_index() {
                rdi = rdi.wrapping_add(step);
            }
            if repeat == X86Repeat::None {
                break;
            }
            rcx = rcx.wrapping_sub(1);
            if (repeat == X86Repeat::WhileEqual && flags.zf == Some(false))
                || (repeat == X86Repeat::WhileNotEqual && flags.zf == Some(true))
            {
                break;
            }
        }
        self.extra = iterations.saturating_sub(1);
        if op.reads_source_index() {
            self.write_root("rsi", u128::from(rsi));
        }
        if op.reads_destination_index() {
            self.write_root("rdi", u128::from(rdi));
        }
        if repeat != X86Repeat::None {
            self.write_root("rcx", u128::from(rcx));
        }
        if op == X86StringOp::Load {
            self.write_root("rax", rax);
        }
        if op.compares() {
            self.pending.push(Pending::Flags(flags));
        }
        Ok(())
    }

    fn subtract(&self, left: u128, right: u128, borrow: bool, bits: u16) -> X86Flags {
        subtract_flags(self.machine.flags, left, right, borrow, bits)
    }

    fn x86_flags(
        &self,
        rule: FlagRule,
        op: BinaryOp,
        left: u128,
        right: u128,
        bits: u16,
    ) -> Result<X86Flags, Stop> {
        let previous = self.flags();
        let carry = || defined(previous.cf, "CF");
        let bmi = |result: u128, carry: bool, zero: Option<bool>, sign: Option<bool>| X86Flags {
            cf: Some(carry),
            pf: None,
            af: None,
            zf: zero.or(Some(result == 0)),
            sf: sign,
            of: Some(false),
            df: previous.df,
        };
        Ok(match rule {
            FlagRule::X86Add => add_flags(previous, left, right, false, bits),
            FlagRule::X86Subtract => subtract_flags(previous, left, right, false, bits),
            FlagRule::X86AddCarry => add_flags(previous, left, right, carry()?, bits),
            FlagRule::X86SubtractBorrow => subtract_flags(previous, left, right, carry()?, bits),
            FlagRule::X86Increment => X86Flags {
                cf: previous.cf,
                ..add_flags(previous, left, right, false, bits)
            },
            FlagRule::X86Decrement => X86Flags {
                cf: previous.cf,
                ..subtract_flags(previous, left, right, false, bits)
            },
            FlagRule::X86Logic => X86Flags {
                cf: Some(false),
                of: Some(false),
                af: None,
                ..result_flags(previous, binary(op, left, right, bits), bits)
            },
            FlagRule::X86Shift => {
                let count = right & if bits == 64 { 63 } else { 31 };
                if count == 0 {
                    return Ok(previous);
                }
                let result = binary(op, left, right, bits);
                let width = u128::from(bits);
                let (carry, overflow) = match op {
                    BinaryOp::X86ShiftLeft | BinaryOp::ShiftLeft => {
                        let carry = (count <= width).then(|| (left >> (width - count)) & 1 == 1);
                        (carry, carry.map(|carry| msb(result, bits) != carry))
                    }
                    BinaryOp::X86ShiftRight | BinaryOp::ShiftRight => (
                        (count <= width).then(|| (left >> (count - 1)) & 1 == 1),
                        Some(msb(left, bits)),
                    ),
                    BinaryOp::X86ShiftArithmeticRight | BinaryOp::ShiftArithmeticRight => {
                        let shifted = signed(left, bits) >> (count - 1).min(127) as u32;
                        (Some(shifted & 1 == 1), Some(false))
                    }
                    other => {
                        return Err(Stop::Unmodeled(format!("shift flags with {other:?}")));
                    }
                };
                X86Flags {
                    cf: carry,
                    of: if count == 1 { overflow } else { None },
                    af: None,
                    ..result_flags(previous, result, bits)
                }
            }
            FlagRule::X86SignedMultiply => {
                let product = signed(left, bits) * signed(right, bits);
                let fits = signed(product as u128 & mask(bits), bits) == product;
                X86Flags {
                    cf: Some(!fits),
                    of: Some(!fits),
                    pf: None,
                    af: None,
                    zf: None,
                    sf: None,
                    df: previous.df,
                }
            }
            FlagRule::X86Rotate => {
                let masked = right & if bits == 64 { 63 } else { 31 };
                if masked == 0 {
                    return Ok(previous);
                }
                let result = binary(op, left, right, bits);
                let (carry, overflow) = match op {
                    BinaryOp::RotateLeft => {
                        (result & 1 == 1, msb(result, bits) != (result & 1 == 1))
                    }
                    BinaryOp::RotateRight => (
                        msb(result, bits),
                        msb(result, bits) != ((result >> (bits - 2)) & 1 == 1),
                    ),
                    other => {
                        return Err(Stop::Unmodeled(format!("rotate flags with {other:?}")));
                    }
                };
                X86Flags {
                    cf: Some(carry),
                    of: (masked == 1).then_some(overflow),
                    ..previous
                }
            }
            FlagRule::X86Andn => {
                let result = !left & right & mask(bits);
                bmi(result, false, None, Some(msb(result, bits)))
            }
            FlagRule::X86Blsi => {
                let result = left.wrapping_neg() & left & mask(bits);
                bmi(result, left != 0, None, Some(msb(result, bits)))
            }
            FlagRule::X86Blsr => {
                let result = left.wrapping_sub(1) & left & mask(bits);
                bmi(result, left == 0, None, Some(msb(result, bits)))
            }
            FlagRule::X86Blsmsk => {
                let result = (left.wrapping_sub(1) ^ left) & mask(bits);
                bmi(result, left == 0, Some(false), Some(msb(result, bits)))
            }
            FlagRule::X86Bextr => {
                let result = binary(BinaryOp::X86BitFieldExtract, left, right, bits);
                bmi(result, false, None, None)
            }
            FlagRule::X86Bzhi => {
                let result = binary(BinaryOp::X86ZeroHighBits, left, right, bits);
                bmi(
                    result,
                    (right & 0xff) > u128::from(bits - 1),
                    None,
                    Some(msb(result, bits)),
                )
            }
            FlagRule::X86StoreAh => X86Flags {
                cf: Some(left & 1 != 0),
                pf: Some(left & 4 != 0),
                af: Some(left & 0x10 != 0),
                zf: Some(left & 0x40 != 0),
                sf: Some(left & 0x80 != 0),
                of: previous.of,
                df: previous.df,
            },
            other => {
                return Err(Stop::Unmodeled(format!("flag rule {other:?}")));
            }
        })
    }

    fn aarch64_flags(
        &self,
        rule: FlagRule,
        op: BinaryOp,
        left: u128,
        right: u128,
        bits: u16,
    ) -> Result<Nzcv, Stop> {
        let carry_in = || defined(self.machine.nzcv.c, "C");
        let arithmetic = |left: u128, right: u128, carry: bool| {
            let sum = left + right + u128::from(carry);
            let result = sum & mask(bits);
            Nzcv {
                n: Some(msb(result, bits)),
                z: Some(result == 0),
                c: Some(sum >> bits != 0),
                v: Some(msb((left ^ result) & (right ^ result), bits)),
            }
        };
        let not = |value: u128| !value & mask(bits);
        Ok(match rule {
            FlagRule::Aarch64Add => arithmetic(left, right, false),
            FlagRule::Aarch64Subtract => arithmetic(left, not(right), true),
            FlagRule::Aarch64AddCarry => arithmetic(left, right, carry_in()?),
            FlagRule::Aarch64SubtractCarry => arithmetic(left, not(right), carry_in()?),
            FlagRule::Aarch64Logic => {
                let result = binary(op, left, right, bits);
                Nzcv {
                    n: Some(msb(result, bits)),
                    z: Some(result == 0),
                    c: Some(false),
                    v: Some(false),
                }
            }
            other => return Err(Stop::Unmodeled(format!("flag rule {other:?}"))),
        })
    }

    fn x86_float(
        &mut self,
        op: X86FloatOp,
        bits: u16,
        integer_bits: Option<u16>,
        register: &RegisterSlice,
        source: &Value,
    ) -> Result<(), Stop> {
        self.notes.float = true;
        let mxcsr = self.machine.written("mxcsr").unwrap_or(0x1f80);
        if mxcsr & 0xe040 != 0 {
            return Err(Stop::Unmodeled(
                "SSE arithmetic under a rounding mode other than nearest, or with DAZ or FTZ"
                    .to_owned(),
            ));
        }
        let source = self.value(source)?;
        if op.is_packed() {
            // The whole register is replaced; its earlier value is not read.
            self.write_root(&register.root, x86_packed_convert(op, bits, source));
            return Ok(());
        }
        let left = self.machine.register_of(&register.root);
        let float = |value: u128, bits: u16| Float::new(value, bits);
        let result: Option<u128> = match op {
            X86FloatOp::Add
            | X86FloatOp::Subtract
            | X86FloatOp::Multiply
            | X86FloatOp::Divide
            | X86FloatOp::Minimum
            | X86FloatOp::Maximum => {
                let (a, b) = (float(left, bits), float(source, bits));
                Some(match op {
                    X86FloatOp::Add => a.op(b, |x, y| x + y),
                    X86FloatOp::Subtract => a.op(b, |x, y| x - y),
                    X86FloatOp::Multiply => a.op(b, |x, y| x * y),
                    X86FloatOp::Divide => a.op(b, |x, y| x / y),
                    // MINSS/MAXSS: the source when either is NaN or both are zero.
                    X86FloatOp::Minimum => {
                        if a.value() < b.value() {
                            a.bits
                        } else {
                            b.bits
                        }
                    }
                    _ => {
                        if a.value() > b.value() {
                            a.bits
                        } else {
                            b.bits
                        }
                    }
                })
            }
            X86FloatOp::SquareRoot => Some(float(source, bits).unary(f64::sqrt)),
            X86FloatOp::CompareOrdered | X86FloatOp::CompareUnordered => {
                let (a, b) = (float(left, bits).value(), float(source, bits).value());
                let (zf, pf, cf) = if a.is_nan() || b.is_nan() {
                    (true, true, true)
                } else if a < b {
                    (false, false, true)
                } else if a == b {
                    (true, false, false)
                } else {
                    (false, false, false)
                };
                self.pending.push(Pending::Flags(X86Flags {
                    cf: Some(cf),
                    pf: Some(pf),
                    af: Some(false),
                    zf: Some(zf),
                    sf: Some(false),
                    of: Some(false),
                    df: self.machine.flags.df,
                }));
                None
            }
            X86FloatOp::FromSigned => {
                let integer = signed(source, integer_bits.unwrap_or(64));
                Some(Float::from_f64(integer as f64, bits, integer))
            }
            X86FloatOp::ToSigned | X86FloatOp::ToSignedTruncate => {
                let width = integer_bits.unwrap_or(32);
                let value = float(source, bits).value();
                let rounded = if op == X86FloatOp::ToSigned {
                    value.round_ties_even()
                } else {
                    value.trunc()
                };
                let limit = 2f64.powi(i32::from(width) - 1);
                let integer = if rounded.is_nan() || rounded >= limit || rounded < -limit {
                    1u128 << (width - 1)
                } else {
                    (rounded as i128) as u128 & mask(width)
                };
                self.write_slice(register, integer);
                None
            }
            X86FloatOp::Widen => {
                Some(f64::to_bits(f64::from(f32::from_bits(source as u32))).into())
            }
            X86FloatOp::Narrow => {
                Some(u128::from((f64::from_bits(source as u64) as f32).to_bits()))
            }
            // Evaluated above: a packed conversion replaces the register.
            X86FloatOp::PackedFromSigned
            | X86FloatOp::PackedWiden
            | X86FloatOp::PackedNarrow
            | X86FloatOp::PackedToSigned
            | X86FloatOp::PackedToSignedTruncate => None,
        };
        if let Some(result) = result {
            let merged = (left & !mask(bits)) | (result & mask(bits));
            self.write_root(&register.root, merged);
        }
        Ok(())
    }

    fn aarch64_float(
        &mut self,
        op: Aarch64FloatOp,
        bits: u16,
        operands: &[Value],
        destination: Option<&RegisterSlice>,
    ) -> Result<(), Stop> {
        self.notes.float = true;
        let fpcr = self.machine.register("fpcr");
        if fpcr & 0x00c0_0000 != 0 || fpcr & (1 << 24) != 0 || fpcr & (1 << 25) != 0 {
            return Err(Stop::Unmodeled(
                "AArch64 floating point under a non-default FPCR".to_owned(),
            ));
        }
        let mut values = Vec::with_capacity(operands.len());
        for operand in operands {
            let width = Self::width(operand)?;
            values.push((self.value(operand)?, width));
        }
        let input_bits = values.first().map_or(bits, |(_, width)| *width);
        if !matches!(bits, 32 | 64) || !matches!(input_bits, 32 | 64) {
            return Err(Stop::Unmodeled(format!(
                "{}-bit floating point",
                bits.min(input_bits)
            )));
        }
        let f = |index: usize| -> Result<f64, Stop> {
            values
                .get(index)
                .map(|(value, width)| Float::new(*value, *width).value())
                .ok_or_else(|| Stop::Unmodeled("missing floating-point operand".to_owned()))
        };
        let result = match op {
            Aarch64FloatOp::Add => f(0)? + f(1)?,
            Aarch64FloatOp::Subtract => f(0)? - f(1)?,
            Aarch64FloatOp::Multiply => f(0)? * f(1)?,
            Aarch64FloatOp::Divide => f(0)? / f(1)?,
            Aarch64FloatOp::FusedMultiplyAdd => fused(bits, f(0)?, f(1)?, f(2)?),
            Aarch64FloatOp::FusedMultiplySubtract => fused(bits, -f(0)?, f(1)?, f(2)?),
            Aarch64FloatOp::NegatedFusedMultiplyAdd => fused(bits, -f(0)?, f(1)?, -f(2)?),
            Aarch64FloatOp::NegatedFusedMultiplySubtract => fused(bits, f(0)?, f(1)?, -f(2)?),
            Aarch64FloatOp::Abs | Aarch64FloatOp::Negate => {
                let (value, width) = values
                    .first()
                    .copied()
                    .ok_or_else(|| Stop::Unmodeled("missing floating-point operand".to_owned()))?;
                let sign = 1u128 << (width.clamp(1, 128) - 1);
                let result = if matches!(op, Aarch64FloatOp::Abs) {
                    value & !sign
                } else {
                    value ^ sign
                };
                return self.finish_float(destination, result & mask(width));
            }
            Aarch64FloatOp::SquareRoot => f(0)?.sqrt(),
            // FPAbs keeps a NaN's sign under FEAT_AFP's FPCR.AH.
            Aarch64FloatOp::AbsoluteDifference if fpcr & 0b10 != 0 => {
                return Err(Stop::Unmodeled("FABD under FPCR.AH".to_owned()));
            }
            Aarch64FloatOp::AbsoluteDifference => {
                let difference = f(0)? - f(1)?;
                let encoded = if bits == 32 {
                    u128::from((difference as f32).to_bits())
                } else {
                    u128::from(difference.to_bits())
                };
                return self.finish_float(destination, encoded & !(1u128 << (bits - 1)));
            }
            Aarch64FloatOp::ConditionalCompare { code, fallback, .. }
                if !aarch64_condition(&self.machine.nzcv, code)? =>
            {
                self.pending.push(Pending::Nzcv(Nzcv::from_bits(fallback)));
                return Ok(());
            }
            Aarch64FloatOp::Compare
            | Aarch64FloatOp::CompareSignaling
            | Aarch64FloatOp::ConditionalCompare { .. } => {
                let (a, b) = (f(0)?, f(1)?);
                let nzcv = if a.is_nan() || b.is_nan() {
                    0b0011
                } else if a == b {
                    0b0110
                } else if a < b {
                    0b1000
                } else {
                    0b0010
                };
                self.pending.push(Pending::Nzcv(Nzcv::from_bits(nzcv)));
                return Ok(());
            }
            Aarch64FloatOp::Convert => f(0)?,
            Aarch64FloatOp::Maximum | Aarch64FloatOp::MaximumNumber => {
                let (a, b) = (f(0)?, f(1)?);
                if op == Aarch64FloatOp::Maximum && (a.is_nan() || b.is_nan()) {
                    f64::NAN
                } else {
                    a.max(b)
                }
            }
            Aarch64FloatOp::Minimum | Aarch64FloatOp::MinimumNumber => {
                let (a, b) = (f(0)?, f(1)?);
                if op == Aarch64FloatOp::Minimum && (a.is_nan() || b.is_nan()) {
                    f64::NAN
                } else {
                    a.min(b)
                }
            }
            Aarch64FloatOp::RoundToIntegral { round, .. } => round_f64(f(0)?, round)?,
        };
        let encoded = if bits == 32 {
            u128::from((result as f32).to_bits())
        } else {
            u128::from(result.to_bits())
        };
        self.finish_float(destination, encoded)
    }

    /// One PowerPC scalar floating-point effect. Results are those of the
    /// Power ISA with FPSCR[RN] = 0 (round to nearest, ties to even), the
    /// mode every ABI starts a program in: `mtfsf`/`mtfsb*` are not modelled
    /// (they stay opaque), and the FPSCR status bits (FPRF, FX, VX*, ...)
    /// are not written. Gekko/Broadway's rounding of FRC to 25 bits in
    /// single-precision multiplies is not modelled either.
    fn power_float(
        &mut self,
        op: PowerFloatOp,
        single: bool,
        operands: &[Value],
        destination: Option<&Location>,
        cr_field: Option<u8>,
        duplicate_ps1: bool,
    ) -> Result<(), Stop> {
        self.notes.float = true;
        if operands.len() != op.operand_count() {
            return Err(Stop::Unmodeled(
                "PowerPC float operand count mismatch".to_owned(),
            ));
        }
        let mut raw = Vec::with_capacity(operands.len());
        for operand in operands {
            raw.push(self.value(operand)?);
        }
        let d = |index: usize| -> Result<f64, Stop> {
            raw.get(index)
                .map(|&v| f64::from_bits(v as u64))
                .ok_or_else(|| Stop::Unmodeled("missing floating-point operand".to_owned()))
        };
        if let PowerFloatOp::CompareUnordered | PowerFloatOp::CompareOrdered = op {
            let field = usize::from(cr_field.ok_or_else(|| {
                Stop::Unmodeled("PowerPC float compare without CR field".to_owned())
            })?);
            if field >= 8 {
                return Err(Stop::Unmodeled("PowerPC CR field out of range".to_owned()));
            }
            let (a, b) = (d(0)?, d(1)?);
            let (lt, gt, eq, so) = if a.is_nan() || b.is_nan() {
                (0u128, 0, 0, 1)
            } else if a < b {
                (1, 0, 0, 0)
            } else if a > b {
                (0, 1, 0, 0)
            } else {
                (0, 0, 1, 0)
            };
            let base = 4 * field;
            self.write_root(crate::power_ir::CR_BITS[base], lt);
            self.write_root(crate::power_ir::CR_BITS[base + 1], gt);
            self.write_root(crate::power_ir::CR_BITS[base + 2], eq);
            self.write_root(crate::power_ir::CR_BITS[base + 3], so);
            return Ok(());
        }
        if let PowerFloatOp::NarrowSingleStore { big_endian }
        | PowerFloatOp::PairedSingleStore { big_endian } = op
        {
            let bits = op.store_bits().unwrap_or(32);
            let Some(Location::Memory {
                address,
                bits: stored_bits,
            }) = destination
            else {
                return Err(Stop::Unmodeled(
                    "PowerPC single store without memory destination".to_owned(),
                ));
            };
            if *stored_bits != bits {
                return Err(Stop::Unmodeled(
                    "PowerPC single store of the wrong width".to_owned(),
                ));
            }
            // Power ISA `stfs` (and each `psq_st` half under GQR0) narrows
            // by bit-truncation without rounding, preserving signalling NaN
            // payloads and denormalizing for exponents 874..=896.
            let order = |word: u32| if big_endian { word.swap_bytes() } else { word };
            let addr = self.address(address)?;
            for (index, &value) in raw.iter().enumerate() {
                let word = order(crate::ir::power_narrow_single(value as u64));
                self.store(addr.wrapping_add(4 * index as u64), 32, u128::from(word))?;
            }
            return Ok(());
        }
        let Some(Location::Register { slice }) = destination else {
            return Err(Stop::Unmodeled(
                "PowerPC float effect without register destination".to_owned(),
            ));
        };
        let encoded: u64 = match op {
            // Power ISA `lfs` widens without quieting signalling NaNs.
            PowerFloatOp::WidenSingle => crate::ir::power_widen_single(raw[0] as u32),
            // A pure move: a NaN operand's bits pass through unchanged.
            PowerFloatOp::Select => {
                if d(0)? >= 0.0 {
                    raw[1] as u64
                } else {
                    raw[2] as u64
                }
            }
            PowerFloatOp::Negate => (raw[0] as u64) ^ (1u64 << 63),
            PowerFloatOp::Abs => (raw[0] as u64) & !(1u64 << 63),
            PowerFloatOp::NegateAbs => (raw[0] as u64) | (1u64 << 63),
            PowerFloatOp::CopySign => {
                ((raw[0] as u64) & (1u64 << 63)) | ((raw[1] as u64) & !(1u64 << 63))
            }
            PowerFloatOp::ToInt32 { signed, trunc } => {
                let x = d(0)?;
                let rounded = if trunc {
                    x.trunc()
                } else {
                    x.round_ties_even()
                };
                if signed {
                    let clamped = if rounded.is_nan() {
                        i32::MIN
                    } else if rounded >= f64::from(i32::MAX) {
                        i32::MAX
                    } else if rounded <= f64::from(i32::MIN) {
                        i32::MIN
                    } else {
                        rounded as i32
                    };
                    u64::from(clamped as u32)
                } else {
                    let clamped = if rounded.is_nan() || rounded <= 0.0 {
                        0u32
                    } else if rounded >= f64::from(u32::MAX) {
                        u32::MAX
                    } else {
                        rounded as u32
                    };
                    u64::from(clamped)
                }
            }
            PowerFloatOp::ToInt64 { signed, trunc } => {
                let x = d(0)?;
                let rounded = if trunc {
                    x.trunc()
                } else {
                    x.round_ties_even()
                };
                if signed {
                    let clamped = if rounded.is_nan() {
                        i64::MIN
                    } else if rounded >= 9_223_372_036_854_775_808.0 {
                        i64::MAX
                    } else if rounded <= -9_223_372_036_854_775_808.0 {
                        i64::MIN
                    } else {
                        rounded as i64
                    };
                    clamped as u64
                } else if rounded.is_nan() || rounded <= 0.0 {
                    0u64
                } else if rounded >= 18_446_744_073_709_551_616.0 {
                    u64::MAX
                } else {
                    rounded as u64
                }
            }
            PowerFloatOp::FromInt64 { signed } => {
                let v = raw[0] as u64;
                let f = if single {
                    f64::from(if signed { (v as i64) as f32 } else { v as f32 })
                } else if signed {
                    (v as i64) as f64
                } else {
                    v as f64
                };
                f.to_bits()
            }
            _ => {
                // A NaN operand propagates: the first in the order FRA, FRB,
                // FRC, quieted (and, for a single-precision result, cut to
                // a single's 23 fraction bits). The operands are stored as
                // the lifter lists them: `[fa, fb]`, `[fa, fc]` (multiply),
                // `[fa, fc, fb]` (fused forms), or `[fb]`.
                let priority: &[usize] = match op {
                    PowerFloatOp::FusedMultiplyAdd
                    | PowerFloatOp::FusedMultiplySubtract
                    | PowerFloatOp::NegatedFusedMultiplyAdd
                    | PowerFloatOp::NegatedFusedMultiplySubtract => &[0, 2, 1],
                    _ => &[0, 1],
                };
                let propagated = priority
                    .iter()
                    .filter_map(|&index| raw.get(index).map(|&value| value as u64))
                    .find(|&bits| f64::from_bits(bits).is_nan());
                if let Some(nan) = propagated {
                    let quiet = nan | (1 << 51);
                    let rounds_single = single || op == PowerFloatOp::RoundSingle;
                    if rounds_single {
                        quiet & !((1_u64 << 29) - 1)
                    } else {
                        quiet
                    }
                } else {
                    // Single-precision fused forms round once, from the exact
                    // `a * c ± b` (`fused_single`); other single forms round the
                    // double result, which is exact for one operation on
                    // operands that are singles already.
                    let fused = |a: f64, c: f64, b: f64| {
                        if single {
                            fused_single(a, c, b)
                        } else {
                            a.mul_add(c, b)
                        }
                    };
                    let mut result = match op {
                        PowerFloatOp::Add => d(0)? + d(1)?,
                        PowerFloatOp::Subtract => d(0)? - d(1)?,
                        PowerFloatOp::Multiply => d(0)? * d(1)?,
                        PowerFloatOp::Divide => d(0)? / d(1)?,
                        PowerFloatOp::FusedMultiplyAdd => fused(d(0)?, d(1)?, d(2)?),
                        PowerFloatOp::FusedMultiplySubtract => fused(d(0)?, d(1)?, -d(2)?),
                        PowerFloatOp::NegatedFusedMultiplyAdd => {
                            let r = fused(d(0)?, d(1)?, d(2)?);
                            if r.is_nan() { r } else { -r }
                        }
                        PowerFloatOp::NegatedFusedMultiplySubtract => {
                            let r = fused(d(0)?, d(1)?, -d(2)?);
                            if r.is_nan() { r } else { -r }
                        }
                        PowerFloatOp::SquareRoot => d(0)?.sqrt(),
                        PowerFloatOp::ReciprocalEstimate => 1.0 / d(0)?,
                        PowerFloatOp::ReciprocalSqrtEstimate => 1.0 / d(0)?.sqrt(),
                        PowerFloatOp::RoundSingle => f64::from(d(0)? as f32),
                        PowerFloatOp::RoundNearest => d(0)?.round(),
                        PowerFloatOp::RoundZero => d(0)?.trunc(),
                        PowerFloatOp::RoundPlusInf => d(0)?.ceil(),
                        PowerFloatOp::RoundMinusInf => d(0)?.floor(),
                        PowerFloatOp::WidenSingle
                        | PowerFloatOp::NarrowSingleStore { .. }
                        | PowerFloatOp::PairedSingleStore { .. }
                        | PowerFloatOp::Select
                        | PowerFloatOp::Negate
                        | PowerFloatOp::Abs
                        | PowerFloatOp::NegateAbs
                        | PowerFloatOp::CopySign
                        | PowerFloatOp::ToInt32 { .. }
                        | PowerFloatOp::ToInt64 { .. }
                        | PowerFloatOp::FromInt64 { .. }
                        | PowerFloatOp::CompareUnordered
                        | PowerFloatOp::CompareOrdered => unreachable!(),
                    };
                    if single && !result.is_nan() {
                        result = f64::from(result as f32);
                    }
                    // No operand was a NaN: a NaN result is one the invalid
                    // operation generates (`inf - inf`, `0 * inf`, `sqrt(-1)`),
                    // the default quiet NaN.
                    if result.is_nan() {
                        PPC_DEFAULT_QNAN
                    } else {
                        result.to_bits()
                    }
                }
            }
        };
        self.write_slice(slice, u128::from(encoded));
        if duplicate_ps1 {
            let Some(ps1) = crate::power_ir::ps1_root_for(&slice.root) else {
                return Err(Stop::Unmodeled(
                    "PowerPC duplicate_ps1 destination is not a ps0 FPR".to_owned(),
                ));
            };
            self.write_slice(
                &crate::ir::RegisterSlice {
                    root: ps1.to_owned().into(),
                    low_bit: 0,
                    bits: 64,
                },
                u128::from(encoded),
            );
        }
        Ok(())
    }

    fn finish_float(
        &mut self,
        destination: Option<&RegisterSlice>,
        value: u128,
    ) -> Result<(), Stop> {
        if let Some(destination) = destination {
            // Not merging (FPCR.NEP clear): the rest of the register is zero.
            self.write_root(&destination.root, value);
        }
        Ok(())
    }

    fn aarch64_fixed(
        &mut self,
        op: Aarch64FloatFixedOp,
        source: &Value,
        destination: Option<&RegisterSlice>,
        floating_bits: u16,
        integer_bits: u16,
        fractional_bits: u8,
    ) -> Result<(), Stop> {
        self.notes.float = true;
        if !matches!(floating_bits, 32 | 64) {
            return Err(Stop::Unmodeled(format!(
                "{floating_bits}-bit floating point"
            )));
        }
        let value = self.value(source)?;
        let scale = 2f64.powi(i32::from(fractional_bits));
        match op {
            Aarch64FloatFixedOp::FromSigned | Aarch64FloatFixedOp::FromUnsigned => {
                let integer = if op == Aarch64FloatFixedOp::FromSigned {
                    signed(value, integer_bits) as f64
                } else {
                    (value & mask(integer_bits)) as f64
                };
                let result = integer / scale;
                let encoded = if floating_bits == 32 {
                    u128::from((result as f32).to_bits())
                } else {
                    u128::from(result.to_bits())
                };
                if let Some(destination) = destination {
                    self.write_root(&destination.root, encoded);
                }
            }
            Aarch64FloatFixedOp::ToSigned { round } | Aarch64FloatFixedOp::ToUnsigned { round } => {
                let float = Float::new(value, floating_bits).value() * scale;
                let rounded = round_f64(float, round)?;
                let is_signed = matches!(op, Aarch64FloatFixedOp::ToSigned { .. });
                let integer = if rounded.is_nan() {
                    0
                } else if is_signed {
                    let max = 2f64.powi(i32::from(integer_bits) - 1);
                    if rounded >= max {
                        mask(integer_bits - 1)
                    } else if rounded < -max {
                        1u128 << (integer_bits - 1)
                    } else {
                        (rounded as i128) as u128 & mask(integer_bits)
                    }
                } else {
                    let max = 2f64.powi(i32::from(integer_bits));
                    if rounded >= max {
                        mask(integer_bits)
                    } else if rounded <= 0.0 {
                        0
                    } else {
                        rounded as u128
                    }
                };
                if let Some(destination) = destination {
                    self.write_slice(destination, integer & mask(integer_bits));
                }
            }
        }
        Ok(())
    }

    /// Release the state: how control leaves, what was noted, the extra
    /// iterations, and the writes to commit.
    pub(crate) fn finish(self) -> (Control, Notes, u64, Writes) {
        (self.control, self.notes, self.extra, Writes(self.pending))
    }
}

/// The writes of one instruction, in order. Its buffer is reused from one
/// instruction to the next.
#[derive(Default)]
pub(crate) struct Writes(Vec<Pending>);

/// Commit an instruction's writes to the machine and memory, emptying
/// `writes`; with `track`, the register roots written, with their new
/// values (empty otherwise).
pub(crate) fn commit(
    writes: &mut Writes,
    machine: &mut Machine,
    memory: &mut Memory<'_>,
    track: bool,
) -> Result<Vec<(RegisterName, u128)>, Stop> {
    let mut written: Vec<(RegisterName, u128)> = Vec::new();
    for pending in writes.0.drain(..) {
        match pending {
            Pending::Register {
                root,
                low,
                bits,
                value,
                zero_upper,
            } => {
                let field = mask(u16::from(bits)) << low;
                let old = if zero_upper {
                    0
                } else {
                    machine.register_of(&root)
                };
                let new = (old & !field) | ((value & mask(u16::from(bits))) << low);
                machine.set_of(&root, new);
                if track && !written.iter().any(|(known, _)| *known == root) {
                    written.push((root, 0));
                }
            }
            Pending::Memory {
                address,
                bits,
                value,
            } => memory.write_value(address, bits, value)?,
            Pending::Flags(flags) => machine.flags = flags,
            Pending::Nzcv(nzcv) => machine.nzcv = nzcv,
        }
    }
    for (root, value) in &mut written {
        *value = machine.register_of(root);
    }
    Ok(written)
}
/// A floating-point value of 32 or 64 bits, read as f64.
#[derive(Clone, Copy)]
struct Float {
    bits: u128,
    width: u16,
}

impl Float {
    fn new(value: u128, width: u16) -> Self {
        Self {
            bits: value & mask(width),
            width,
        }
    }

    fn value(self) -> f64 {
        if self.width == 32 {
            f64::from(f32::from_bits(self.bits as u32))
        } else {
            f64::from_bits(self.bits as u64)
        }
    }

    fn encode(value: f64, width: u16) -> u128 {
        if width == 32 {
            u128::from((value as f32).to_bits())
        } else {
            u128::from(value.to_bits())
        }
    }

    fn from_f64(value: f64, width: u16, exact: i128) -> u128 {
        if width == 32 {
            // Round the integer directly to f32 (f64 first would round twice).
            u128::from((exact as f32).to_bits())
        } else {
            Self::encode(value, width)
        }
    }

    fn op(self, other: Self, f: impl Fn(f64, f64) -> f64) -> u128 {
        if self.width == 32 {
            let (a, b) = (
                f32::from_bits(self.bits as u32),
                f32::from_bits(other.bits as u32),
            );
            // f32 arithmetic through f64 is exact for +,-,*,/ and rounds once.
            u128::from((f(f64::from(a), f64::from(b)) as f32).to_bits())
        } else {
            Self::encode(f(self.value(), other.value()), 64)
        }
    }

    fn unary(self, f: impl Fn(f64) -> f64) -> u128 {
        Self::encode(f(self.value()), self.width)
    }
}

/// The 128-bit result of an SSE2 packed conversion
/// ([`X86FloatOp::is_packed`]) of `source` under the default MXCSR: round
/// to nearest even, exceptions masked. Lanes are numbered from the least
/// significant bit; `bits` is the floating-point lane width. Any other
/// operation gives zero.
pub(crate) fn x86_packed_convert(op: X86FloatOp, bits: u16, source: u128) -> u128 {
    let dword = |lane: u32| (source >> (32 * lane)) as u32;
    let qword = |lane: u32| (source >> (64 * lane)) as u64;
    // A single-precision lane as a double: exact, and a NaN keeps its sign
    // and the high payload bits and becomes quiet.
    let widen = |lane: u32| -> u64 {
        let single = dword(lane);
        if f32::from_bits(single).is_nan() {
            (u64::from(single >> 31) << 63)
                | (0x7ff << 52)
                | (1 << 51)
                | (u64::from(single & 0x007f_ffff) << 29)
        } else {
            f64::from(f32::from_bits(single)).to_bits()
        }
    };
    let narrow = |lane: u32| -> u32 {
        let double = qword(lane);
        if f64::from_bits(double).is_nan() {
            (((double >> 63) as u32) << 31)
                | (0xff << 23)
                | (1 << 22)
                | ((double >> 29) as u32 & 0x007f_ffff)
        } else {
            // Rounds to nearest even; overflows to infinity.
            (f64::from_bits(double) as f32).to_bits()
        }
    };
    // A signed doubleword, or the integer indefinite value when the
    // rounded value does not fit or the lane is a NaN.
    let to_signed = |value: f64| -> u32 {
        let rounded = if op == X86FloatOp::PackedToSigned {
            value.round_ties_even()
        } else {
            value.trunc()
        };
        if rounded.is_nan() || rounded >= 2_147_483_648.0 || rounded < -2_147_483_648.0 {
            0x8000_0000
        } else {
            rounded as i32 as u32
        }
    };
    let lanes32 = |lane: &dyn Fn(u32) -> u32, count: u32| -> u128 {
        (0..count).fold(0, |result, index| {
            result | (u128::from(lane(index)) << (32 * index))
        })
    };
    let lanes64 =
        |lane: &dyn Fn(u32) -> u64| -> u128 { u128::from(lane(0)) | (u128::from(lane(1)) << 64) };
    match (op, bits) {
        (X86FloatOp::PackedFromSigned, 64) => {
            lanes64(&|index| f64::from(dword(index) as i32).to_bits())
        }
        (X86FloatOp::PackedFromSigned, 32) => {
            lanes32(&|index| (dword(index) as i32 as f32).to_bits(), 4)
        }
        (X86FloatOp::PackedWiden, 64) => lanes64(&widen),
        (X86FloatOp::PackedNarrow, 32) => lanes32(&narrow, 2),
        (X86FloatOp::PackedToSigned | X86FloatOp::PackedToSignedTruncate, 32) => lanes32(
            &|index| to_signed(f64::from(f32::from_bits(dword(index)))),
            4,
        ),
        (X86FloatOp::PackedToSigned | X86FloatOp::PackedToSignedTruncate, 64) => {
            lanes32(&|index| to_signed(f64::from_bits(qword(index))), 2)
        }
        _ => 0,
    }
}

fn fused(bits: u16, addend: f64, left: f64, right: f64) -> f64 {
    if bits == 32 {
        f64::from((left as f32).mul_add(right as f32, addend as f32))
    } else {
        left.mul_add(right, addend)
    }
}

/// The PowerPC default quiet NaN, the result of an invalid operation whose
/// operands are not NaNs.
const PPC_DEFAULT_QNAN: u64 = 0x7ff8_0000_0000_0000;

/// `a * c + b` rounded once to single precision (`fmadds` and its forms),
/// returned as the double that holds the single: the exact value is first
/// rounded to double precision with round-to-odd, which a following
/// round-to-nearest to 24 bits cannot round twice (53 >= 24 + 2).
///
/// The exact value is `p + pl + b` with `p + pl = a * c` (`pl` is the
/// fused product's error, exact unless the product underflows); two
/// error-free additions leave it as `u + tail` with `|tail|` below half an
/// ulp of `u`, and an inexact `u` with an even significand moves one ulp
/// toward the tail.
fn fused_single(a: f64, c: f64, b: f64) -> f64 {
    fn two_sum(x: f64, y: f64) -> (f64, f64) {
        let sum = x + y;
        let virtual_y = sum - x;
        let virtual_x = sum - virtual_y;
        (sum, (x - virtual_x) + (y - virtual_y))
    }
    let p = a * c;
    let rounded = a.mul_add(c, b);
    if !p.is_finite() || !rounded.is_finite() || rounded == 0.0 {
        return f64::from(rounded as f32);
    }
    let pl = a.mul_add(c, -p);
    let (s, e) = two_sum(p, b);
    let (t, f) = two_sum(e, pl);
    let (mut u, g) = two_sum(s, t);
    let tail = g + f;
    if tail != 0.0 && u.to_bits() & 1 == 0 && u.is_finite() {
        let toward = if (tail > 0.0) == (u > 0.0) { 1 } else { -1_i64 };
        u = f64::from_bits(u.to_bits().wrapping_add_signed(toward));
    }
    f64::from(u as f32)
}

fn round_f64(value: f64, round: Aarch64RoundingMode) -> Result<f64, Stop> {
    Ok(match round {
        Aarch64RoundingMode::NearestEven | Aarch64RoundingMode::Fpcr => value.round_ties_even(),
        Aarch64RoundingMode::NearestAway => value.round(),
        Aarch64RoundingMode::PositiveInfinity => value.ceil(),
        Aarch64RoundingMode::NegativeInfinity => value.floor(),
        Aarch64RoundingMode::TowardZero => value.trunc(),
    })
}

fn defined(flag: Option<bool>, name: &str) -> Result<bool, Stop> {
    flag.ok_or_else(|| Stop::Undefined(format!("flag {name}")))
}

fn result_flags(previous: X86Flags, result: u128, bits: u16) -> X86Flags {
    X86Flags {
        pf: Some(even_parity(result)),
        zf: Some(result == 0),
        sf: Some(msb(result, bits)),
        ..previous
    }
}

fn add_flags(previous: X86Flags, left: u128, right: u128, carry: bool, bits: u16) -> X86Flags {
    let (left, right) = (left & mask(bits), right & mask(bits));
    let (sum, overflowed) = left.overflowing_add(right);
    let (sum, overflowed2) = sum.overflowing_add(u128::from(carry));
    let result = sum & mask(bits);
    let carry_out = if bits >= 128 {
        overflowed || overflowed2
    } else {
        sum >> bits != 0
    };
    X86Flags {
        cf: Some(carry_out),
        af: Some((left ^ right ^ result) & 0x10 != 0),
        of: Some(msb((left ^ result) & (right ^ result), bits)),
        ..result_flags(previous, result, bits)
    }
}

fn subtract_flags(
    previous: X86Flags,
    left: u128,
    right: u128,
    borrow: bool,
    bits: u16,
) -> X86Flags {
    let (left, right) = (left & mask(bits), right & mask(bits));
    let result = left.wrapping_sub(right).wrapping_sub(u128::from(borrow)) & mask(bits);
    X86Flags {
        cf: Some(left < right || (borrow && left == right)),
        af: Some((left ^ right ^ result) & 0x10 != 0),
        of: Some(msb((left ^ right) & (left ^ result), bits)),
        ..result_flags(previous, result, bits)
    }
}

pub(crate) fn x86_condition(flags: &X86Flags, code: &str) -> Result<bool, Stop> {
    let flag = |flag: Option<bool>, name: &str| defined(flag, name);
    Ok(match code {
        "o" => flag(flags.of, "OF")?,
        "no" => !flag(flags.of, "OF")?,
        "b" => flag(flags.cf, "CF")?,
        "ae" => !flag(flags.cf, "CF")?,
        "e" => flag(flags.zf, "ZF")?,
        "ne" => !flag(flags.zf, "ZF")?,
        "be" => flag(flags.cf, "CF")? || flag(flags.zf, "ZF")?,
        "a" => !flag(flags.cf, "CF")? && !flag(flags.zf, "ZF")?,
        "s" => flag(flags.sf, "SF")?,
        "ns" => !flag(flags.sf, "SF")?,
        "p" => flag(flags.pf, "PF")?,
        "np" => !flag(flags.pf, "PF")?,
        "l" => flag(flags.sf, "SF")? != flag(flags.of, "OF")?,
        "ge" => flag(flags.sf, "SF")? == flag(flags.of, "OF")?,
        "le" => flag(flags.zf, "ZF")? || flag(flags.sf, "SF")? != flag(flags.of, "OF")?,
        "g" => !flag(flags.zf, "ZF")? && flag(flags.sf, "SF")? == flag(flags.of, "OF")?,
        other => return Err(Stop::Unmodeled(format!("x86 condition {other}"))),
    })
}

pub(crate) fn aarch64_condition(nzcv: &Nzcv, code: u8) -> Result<bool, Stop> {
    let n = || defined(nzcv.n, "N");
    let z = || defined(nzcv.z, "Z");
    let c = || defined(nzcv.c, "C");
    let v = || defined(nzcv.v, "V");
    let base = match code >> 1 {
        0 => z()?,
        1 => c()?,
        2 => n()?,
        3 => v()?,
        4 => c()? && !z()?,
        5 => n()? == v()?,
        6 => !z()? && n()? == v()?,
        _ => return Ok(true),
    };
    Ok(if code & 1 == 1 && code != 15 {
        !base
    } else {
        base
    })
}

pub(crate) fn binary(op: BinaryOp, left: u128, right: u128, bits: u16) -> u128 {
    let width = u128::from(bits);
    let (left, right) = (left & mask(bits), right & mask(bits));
    let x86_count = right & if bits == 64 { 63 } else { 31 };
    let result = match op {
        BinaryOp::Add => left.wrapping_add(right),
        BinaryOp::Subtract => left.wrapping_sub(right),
        BinaryOp::Multiply => left.wrapping_mul(right),
        BinaryOp::Xor => left ^ right,
        BinaryOp::And => left & right,
        BinaryOp::Or => left | right,
        BinaryOp::ShiftLeft => {
            if right >= width {
                0
            } else {
                left << right
            }
        }
        BinaryOp::ShiftRight => {
            if right >= width {
                0
            } else {
                left >> right
            }
        }
        BinaryOp::ShiftArithmeticRight => {
            (signed(left, bits) >> right.min(width - 1) as u32) as u128
        }
        BinaryOp::X86ShiftLeft => {
            if x86_count >= width {
                0
            } else {
                left << x86_count
            }
        }
        BinaryOp::X86ShiftRight => {
            if x86_count >= width {
                0
            } else {
                left >> x86_count
            }
        }
        BinaryOp::X86ShiftArithmeticRight => {
            (signed(left, bits) >> x86_count.min(width - 1) as u32) as u128
        }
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
                let field = left >> start;
                if length >= 128 {
                    field
                } else {
                    field & mask(length as u16)
                }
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
            for position in 0..bits {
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
            for position in 0..bits {
                if (right >> position) & 1 == 1 {
                    result |= ((left >> position) & 1) << next;
                    next += 1;
                }
            }
            result
        }
    };
    result & mask(bits)
}

fn packed(op: PackedBinaryOp, left: u128, right: u128, bits: u16, lane: u16) -> Result<u128, Stop> {
    if lane == 0 || bits % lane != 0 || bits > 128 {
        return Err(Stop::Unmodeled("packed lane width".to_owned()));
    }
    let lanes = bits / lane;
    let get = |value: u128, index: u16| (value >> (index * lane)) & mask(lane);
    let mut out = 0u128;
    if op == PackedBinaryOp::AddPairs {
        let half = lanes / 2;
        for index in 0..lanes {
            let source = if index < half { left } else { right };
            let pair = (index % half.max(1)) * 2;
            let sum = (get(source, pair) + get(source, pair + 1)) & mask(lane);
            out |= sum << (index * lane);
        }
        return Ok(out);
    }
    for index in 0..lanes {
        let (a, b) = (get(left, index), get(right, index));
        let value = match op {
            PackedBinaryOp::Add => a.wrapping_add(b),
            PackedBinaryOp::Subtract => a.wrapping_sub(b),
            PackedBinaryOp::Multiply => a.wrapping_mul(b),
            PackedBinaryOp::UnsignedSaturatingAdd => (a + b).min(mask(lane)),
            PackedBinaryOp::UnsignedSaturatingSubtract => a.saturating_sub(b),
            PackedBinaryOp::CompareEqual => {
                if a == b {
                    mask(lane)
                } else {
                    0
                }
            }
            PackedBinaryOp::AddPairs => unreachable!("handled above"),
        } & mask(lane);
        out |= value << (index * lane);
    }
    Ok(out)
}

fn value_name(value: &Value) -> &'static str {
    match value {
        Value::Read { .. } => "read",
        Value::ReadMemoryLanes { .. } => "read_memory_lanes",
        Value::Constant { .. } => "constant",
        Value::Address { .. } => "address",
        Value::Extend { .. } => "extend",
        Value::ByteSwap { .. } => "byte_swap",
        Value::CountLeadingZeros { .. } => "count_leading_zeros",
        Value::MultiplyHigh { .. } => "multiply_high",
        Value::MipsDivide { .. } => "mips_divide",
        Value::RepeatLane { .. } => "repeat_lane",
        Value::PackedShiftLeft { .. } => "packed_shift_left",
        Value::Arm32Add8Ge { .. } => "arm32_add8_ge",
        Value::Arm32Select8 { .. } => "arm32_select8",
        Value::Binary { .. } => "binary",
        Value::PackedBinary { .. } => "packed_binary",
        Value::Aarch64Aes { .. } => "aarch64_aes",
        Value::Aarch64Intrinsic { .. } => "aarch64_intrinsic",
        Value::PowerVector { .. } => "power_vector",
        Value::Select { .. } => "select",
    }
}

fn effect_name(effect: &Effect) -> String {
    let debug = format!("{effect:?}");
    debug
        .split(|c: char| !c.is_ascii_alphanumeric())
        .next()
        .unwrap_or("effect")
        .to_owned()
}

#[cfg(test)]
mod width_tests;

#[cfg(test)]
mod power_float_tests;
