use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::ir::{
    ARM32_CONTROL_IR_SCHEMA_VERSION, Aarch64Condition, Arm32Condition, BinaryOp, ControlTarget,
    Effect, EffectiveAddress, IrBlock, Location, MIPS_O32_IR_SCHEMA_VERSION, RegisterSlice, Value,
};
use crate::ssa::{DefinitionId, DefinitionOrigin, EffectBindings, FunctionSsa, SsaBlock, Variable};

const MAX_DEPTH: usize = 64;
const MAX_FACTS: usize = 131_072;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StackRegister {
    Rsp,
    Sp,
    Esp,
    ArmR13,
    MipsR29,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StackAccessKind {
    Read,
    Write,
}

/// An inferred address for an explicit memory effect, relative to SP at entry.
/// This does not refine or partition the IR memory state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackAccess {
    pub kind: StackAccessKind,
    pub width_bits: u16,
    pub entry_register: StackRegister,
    pub displacement: i64,
    pub base_definition: DefinitionId,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Address {
    register: StackRegister,
    displacement: i64,
}

impl Address {
    fn add(self, displacement: i64) -> Self {
        let displacement = self.displacement.wrapping_add(displacement);
        Self {
            displacement: if matches!(
                self.register,
                StackRegister::Esp | StackRegister::ArmR13 | StackRegister::MipsR29
            ) {
                i64::from(displacement as i32)
            } else {
                displacement
            },
            ..self
        }
    }
}

pub(super) struct Resolver<'a> {
    blocks: &'a BTreeMap<u64, &'a IrBlock>,
    ssa_blocks: &'a BTreeMap<u64, &'a SsaBlock>,
    ssa: &'a FunctionSsa,
    schema_version: u32,
    facts: HashMap<DefinitionId, Option<Address>>,
}

impl<'a> Resolver<'a> {
    pub fn new(
        blocks: &'a BTreeMap<u64, &'a IrBlock>,
        ssa_blocks: &'a BTreeMap<u64, &'a SsaBlock>,
        ssa: &'a FunctionSsa,
        schema_version: u32,
    ) -> Self {
        Self {
            blocks,
            ssa_blocks,
            ssa,
            schema_version,
            facts: HashMap::new(),
        }
    }

    pub fn accesses(&mut self, effect: &Effect, binding: &EffectBindings) -> Vec<StackAccess> {
        use StackAccessKind::{Read, Write};
        let mut accesses = Vec::new();
        match effect {
            Effect::Write {
                destination, value, ..
            } => {
                self.observe_value(value, binding, &mut accesses);
                if let Location::Memory { address, bits } = destination {
                    self.observe(address, binding, *bits, Write, 1, &mut accesses);
                }
            }
            Effect::StorePair {
                address,
                element_bits,
                first,
                second,
            } => {
                self.observe_value(first, binding, &mut accesses);
                self.observe_value(second, binding, &mut accesses);
                self.observe(address, binding, *element_bits, Write, 2, &mut accesses);
            }
            Effect::StoreMemoryLanes {
                address,
                register_bits,
                values,
                ..
            } => {
                for value in values {
                    self.observe_value(value, binding, &mut accesses);
                }
                let registers = u16::try_from(values.len()).unwrap_or(0);
                self.observe(
                    address,
                    binding,
                    *register_bits,
                    Write,
                    registers,
                    &mut accesses,
                );
            }
            Effect::R5900Quadword { address, store, .. } => {
                if let Value::Binary {
                    op: BinaryOp::And,
                    left,
                    right,
                    bits: 32,
                } = address.as_ref()
                    && matches!(
                        right.as_ref(),
                        Value::Constant {
                            value: 0xffff_fff0,
                            bits: 32
                        }
                    )
                    && let Value::Address { address: ea, .. } = left.as_ref()
                {
                    let kind = if *store { Write } else { Read };
                    let before = accesses.len();
                    self.observe(ea, binding, 128, kind, 1, &mut accesses);
                    if accesses
                        .get(before)
                        .is_some_and(|access| access.displacement.rem_euclid(16) != 0)
                    {
                        accesses.truncate(before);
                    }
                }
            }
            Effect::R5900Unaligned { op, address, .. } => {
                let width: i64 = if op.is_64() { 8 } else { 4 };
                let kind = if op.is_store() { Write } else { Read };
                let before = accesses.len();
                self.observe(address, binding, (width * 8) as u16, kind, 1, &mut accesses);
                if let Some(access) = accesses.get_mut(before) {
                    let k = access.displacement.rem_euclid(width);
                    let (start, bytes) = if op.is_left() {
                        (access.displacement - k, k + 1)
                    } else {
                        (access.displacement, width - k)
                    };
                    access.displacement = start;
                    access.width_bits = (bytes * 8) as u16;
                }
            }
            // On an aligned address, as every one of the frame is.
            Effect::StoreAligned {
                address,
                bits,
                value,
            } => {
                self.observe_value(value, binding, &mut accesses);
                self.observe(address, binding, *bits, Write, 1, &mut accesses);
            }
            Effect::StoreWords32 { address, values } => {
                for value in values {
                    self.observe_value(value, binding, &mut accesses);
                }
                let count = u16::try_from(values.len()).unwrap_or(0);
                self.observe(address, binding, 32, Write, count, &mut accesses);
            }
            Effect::PowerFloat {
                operands,
                destination,
                ..
            } => {
                for operand in operands {
                    self.observe_value(operand, binding, &mut accesses);
                }
                if let Some(Location::Memory { address, bits }) = destination {
                    self.observe(address, binding, *bits, Write, 1, &mut accesses);
                }
            }
            Effect::DiscardLoad { address, bits } => {
                self.observe(address, binding, *bits, Read, 1, &mut accesses);
            }
            Effect::Flags { left, right, .. } | Effect::Arm32GuardedFlags { left, right, .. } => {
                self.observe_value(left, binding, &mut accesses);
                self.observe_value(right, binding, &mut accesses);
            }
            Effect::X86Divide {
                divisor: source, ..
            }
            | Effect::X86WideMultiply {
                multiplier: source, ..
            }
            | Effect::X86BitCount { source, .. }
            | Effect::X86Float { source, .. } => {
                self.observe_value(source, binding, &mut accesses);
            }
            Effect::X86BitTest {
                target: Location::Memory { address, bits },
                update,
                ..
            } => {
                self.observe(address, binding, *bits, Read, 1, &mut accesses);
                if update.is_some() {
                    self.observe(address, binding, *bits, Write, 1, &mut accesses);
                }
            }
            Effect::Aarch64Branch {
                condition:
                    Aarch64Condition::Zero { value, .. } | Aarch64Condition::Bit { value, .. },
                ..
            }
            | Effect::Arm32Branch {
                condition: Arm32Condition::Zero { value, .. },
                ..
            }
            | Effect::Arm32Return { target: value }
            | Effect::RegisterReturn { target: value } => {
                self.observe_value(value, binding, &mut accesses)
            }
            Effect::MipsReturn { target } if self.schema_version >= MIPS_O32_IR_SCHEMA_VERSION => {
                self.observe_value(target, binding, &mut accesses);
            }
            Effect::MipsBranch { left, right, .. }
                if self.schema_version >= MIPS_O32_IR_SCHEMA_VERSION =>
            {
                self.observe_value(left, binding, &mut accesses);
                self.observe_value(right, binding, &mut accesses);
            }
            Effect::RiscvBranch { left, right, .. } => {
                self.observe_value(left, binding, &mut accesses);
                self.observe_value(right, binding, &mut accesses);
            }
            Effect::Branch {
                target: ControlTarget::Indirect { value },
                ..
            }
            | Effect::Call {
                target: ControlTarget::Indirect { value },
            }
            | Effect::AbiCall {
                target: ControlTarget::Indirect { value },
                ..
            } => {
                self.observe_value(value, binding, &mut accesses);
            }
            _ => {}
        }
        accesses
    }

    fn observe_value(
        &mut self,
        value: &Value,
        binding: &EffectBindings,
        accesses: &mut Vec<StackAccess>,
    ) {
        match value {
            Value::Read { location } => {
                if let Location::Memory { address, bits } = location.as_ref() {
                    self.observe(address, binding, *bits, StackAccessKind::Read, 1, accesses);
                }
            }
            Value::ReadMemoryLanes { address, bits, .. } => {
                self.observe(address, binding, *bits, StackAccessKind::Read, 1, accesses);
            }
            Value::Extend { value, .. }
            | Value::ByteSwap { value, .. }
            | Value::CountLeadingZeros { value, .. }
            | Value::RepeatLane { value, .. }
            | Value::PackedShiftLeft { value, .. } => self.observe_value(value, binding, accesses),
            Value::Binary { left, right, .. }
            | Value::MultiplyHigh { left, right, .. }
            | Value::MipsDivide { left, right, .. }
            | Value::PackedBinary { left, right, .. }
            | Value::Arm32Add8Ge { left, right }
            | Value::Select {
                when_true: left,
                when_false: right,
                ..
            } => {
                self.observe_value(left, binding, accesses);
                self.observe_value(right, binding, accesses);
            }
            Value::Arm32Select8 { left, right, ge } => {
                self.observe_value(left, binding, accesses);
                self.observe_value(right, binding, accesses);
                self.observe_value(ge, binding, accesses);
            }
            Value::Aarch64Intrinsic { operands, .. } | Value::PowerVector { operands, .. } => {
                for operand in operands {
                    self.observe_value(operand, binding, accesses);
                }
            }
            Value::Constant { .. } | Value::Address { .. } | Value::Aarch64Aes { .. } => {}
        }
    }

    fn observe(
        &mut self,
        source: &EffectiveAddress,
        binding: &EffectBindings,
        width_bits: u16,
        kind: StackAccessKind,
        elements: u16,
        accesses: &mut Vec<StackAccess>,
    ) {
        if width_bits == 0 || !width_bits.is_multiple_of(8) {
            return;
        }
        let Some(base_definition) = self.base(source, binding) else {
            return;
        };
        let Some(base) = self.resolve(base_definition, 0) else {
            return;
        };
        let address = base.add(source.displacement);
        for index in 0..elements {
            accesses.push(StackAccess {
                kind,
                width_bits,
                entry_register: address.register,
                displacement: address
                    .add(i64::from(index) * i64::from(width_bits / 8))
                    .displacement,
                base_definition,
            });
        }
    }

    fn base(&self, source: &EffectiveAddress, binding: &EffectBindings) -> Option<DefinitionId> {
        if !matches!(source.address_bits, 32 | 64)
            || source.absolute.is_some()
            || source.segment.is_some()
            || source.index.is_some()
        {
            return None;
        }
        let base = source.base.as_ref()?;
        if base.bits != source.address_bits {
            return None;
        }
        self.register_definition(base, binding)
    }

    fn register_definition(
        &self,
        slice: &RegisterSlice,
        binding: &EffectBindings,
    ) -> Option<DefinitionId> {
        if slice.low_bit != 0 || slice.bits != slice.root_bits() {
            return None;
        }
        binding.reads.iter().copied().find(|id| {
            self.ssa.definitions.get(*id as usize).is_some_and(|definition| {
                matches!(&definition.variable, Variable::Register { root } if *root == slice.root)
            })
        })
    }

    fn resolve(&mut self, id: DefinitionId, depth: usize) -> Option<Address> {
        if let Some(cached) = self.facts.get(&id) {
            return *cached;
        }
        if depth >= MAX_DEPTH || self.facts.len() >= MAX_FACTS {
            return None;
        }
        // Until proved, a cycle contributes no address fact.
        self.facts.insert(id, None);
        let result = self.derive(id, depth + 1);
        self.facts.insert(id, result);
        result
    }

    fn derive(&mut self, id: DefinitionId, depth: usize) -> Option<Address> {
        let definition = self.ssa.definitions.get(id as usize)?;
        let Variable::Register { root } = &definition.variable else {
            return None;
        };
        match &definition.origin {
            DefinitionOrigin::LiveIn => {
                let register = match root.as_str() {
                    "rsp" => StackRegister::Rsp,
                    "sp" => StackRegister::Sp,
                    "esp" => StackRegister::Esp,
                    "arm_r13" if self.schema_version >= ARM32_CONTROL_IR_SCHEMA_VERSION => {
                        StackRegister::ArmR13
                    }
                    "mips_r29" if self.schema_version >= MIPS_O32_IR_SCHEMA_VERSION => {
                        StackRegister::MipsR29
                    }
                    _ => return None,
                };
                Some(Address {
                    register,
                    displacement: 0,
                })
            }
            DefinitionOrigin::Phi { inputs, .. } => {
                let mut common = None;
                for input in inputs {
                    if input.definition == id {
                        continue;
                    }
                    let address = self.resolve(input.definition, depth)?;
                    if common.is_some_and(|known| known != address) {
                        return None;
                    }
                    common = Some(address);
                }
                common
            }
            DefinitionOrigin::Effect {
                block,
                instruction,
                effect_index,
            } => {
                let instructions = &self.blocks.get(block)?.instructions;
                let position = instructions
                    .binary_search_by_key(instruction, |row| row.address)
                    .ok()?;
                let source = instructions.get(position)?;
                let ssa_instruction = self.ssa_blocks.get(block)?.instructions.get(position)?;
                if ssa_instruction.address != *instruction {
                    return None;
                }
                let binding = ssa_instruction.effects.get(*effect_index)?;
                if binding.effect_index != *effect_index || binding.writes.as_slice() != [id] {
                    return None;
                }
                let Effect::Write {
                    destination: Location::Register { slice },
                    value,
                    zero_extend_upper: false,
                } = source.effects.get(*effect_index)?
                else {
                    return None;
                };
                if !matches!(slice.bits, 32 | 64)
                    || slice.bits != slice.root_bits()
                    || slice.low_bit != 0
                    || slice.root != *root
                {
                    return None;
                }
                self.value_address(value, binding, depth, slice.bits)
            }
            DefinitionOrigin::Unknown { .. } => None,
        }
    }

    fn value_address(
        &mut self,
        value: &Value,
        binding: &EffectBindings,
        depth: usize,
        width: u8,
    ) -> Option<Address> {
        if depth >= MAX_DEPTH {
            return None;
        }
        match value {
            Value::Read { location } => {
                let Location::Register { slice } = location.as_ref() else {
                    return None;
                };
                if slice.bits != width {
                    return None;
                }
                let id = self.register_definition(slice, binding)?;
                self.resolve(id, depth)
            }
            Value::Address { address, bits }
                if *bits == u16::from(width) && address.address_bits == width =>
            {
                let id = self.base(address, binding)?;
                Some(self.resolve(id, depth)?.add(address.displacement))
            }
            Value::Binary {
                op: BinaryOp::Add,
                left,
                right,
                bits,
            } if *bits == u16::from(width) => {
                let (base, displacement) = if let Some(value) = constant(right) {
                    (left, value)
                } else {
                    (right, constant(left)?)
                };
                Some(
                    self.value_address(base, binding, depth + 1, width)?
                        .add(displacement),
                )
            }
            Value::Binary {
                op: BinaryOp::Subtract,
                left,
                right,
                bits,
            } if *bits == u16::from(width) => {
                let displacement = constant(right)?.wrapping_neg();
                Some(
                    self.value_address(left, binding, depth + 1, width)?
                        .add(displacement),
                )
            }
            Value::Binary {
                op: BinaryOp::Or | BinaryOp::Xor,
                left,
                right,
                bits,
            } if *bits == u16::from(width) => {
                if constant(left) == Some(0) {
                    self.value_address(right, binding, depth + 1, width)
                } else if constant(right) == Some(0) {
                    self.value_address(left, binding, depth + 1, width)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn constant(value: &Value) -> Option<i64> {
    match value {
        Value::Constant { value, bits: 64 } => Some(*value as i64),
        Value::Constant { value, bits } if (1..64).contains(bits) => {
            Some((value & ((1u64 << bits) - 1)) as i64)
        }
        _ => None,
    }
}
