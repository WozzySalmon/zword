//! Static single assignment over the recorded semantic effects.
//!
//! Bindings refer to effects in the source IR. Each instruction reads the state
//! on entry, and its definitions become visible together on exit.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::analysis::{AnalysisStatus, BoundaryConfidence};
use crate::ir::{
    AARCH64_ARITHMETIC_IR_SCHEMA_VERSION, AARCH64_PACKED_FP_IR_SCHEMA_VERSION,
    AARCH64_ROUNDING_IR_SCHEMA_VERSION, AARCH64_SCALAR_FP_IR_SCHEMA_VERSION,
    AARCH64_VECTOR_IR_SCHEMA_VERSION, ARM32_TRANSFERS_IR_SCHEMA_VERSION,
    ARM32_WIDE_IR_SCHEMA_VERSION, Aarch64Condition, Aarch64FloatOp, Aarch64RoundingMode,
    Aarch64VectorFloatOp, Arm32Condition, BinaryOp, CallConvention, ControlTarget, Effect,
    EffectiveAddress, FlagRule, FunctionIr, LEGACY_IR_SCHEMA_VERSION, LiftStatus, Location,
    RegisterSlice, SelectCondition, Value, X86_CORE_IR_SCHEMA_VERSION, X86Flag, X86Repeat,
    X86StringOp, X86SystemOp, aarch64_vector_index, r5900_gpr_slice, supports_schema,
};

pub const SSA_SCHEMA_VERSION: u32 = 8;

const MAX_BLOCKS: usize = 4_096;
const MAX_INSTRUCTIONS: usize = 65_536;
const MAX_EFFECTS: usize = 131_072;
const MAX_VARIABLES: usize = 128;
const MAX_STATE_CELLS: usize = 500_000;
const MAX_EXPRESSION_NODES: usize = 256;
const MAX_TOTAL_EXPRESSION_NODES: usize = 1_000_000;

pub type DefinitionId = u32;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SsaStatus {
    Complete,
    Partial,
    Unsupported,
    Failed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SsaIssue {
    SourceSchema,
    SourcePartial,
    MissingEntry,
    DuplicateBlock,
    MissingSuccessor,
    UnreachableBlock,
    ResourceLimit,
    UnmodeledInstruction,
    ConflictingWrites,
    InferredCallAbi,
    UnresolvedCallAbi,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Variable {
    Register {
        root: String,
    },
    SegmentBase {
        segment: String,
    },
    Flags,
    Nzcv,
    /// One state token for all memory. Every load can alias every store.
    Memory,
    /// The x86 direction flag. It is tracked apart from `Flags` so that
    /// arithmetic flag definitions do not hide the instruction that set it.
    DirectionFlag,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PhiInput {
    /// An absent predecessor represents external entry into the function.
    pub predecessor: Option<u64>,
    pub definition: DefinitionId,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DefinitionOrigin {
    LiveIn,
    Phi {
        block: u64,
        inputs: Vec<PhiInput>,
    },
    Effect {
        block: u64,
        instruction: u64,
        effect_index: usize,
    },
    /// The instruction may have changed this variable in an unmodeled way.
    Unknown {
        block: u64,
        instruction: u64,
        /// This definition preserves the low 64 bits of the prior vector value.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preserved_low64_from: Option<DefinitionId>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Definition {
    /// Its index in FunctionSsa::definitions.
    pub id: DefinitionId,
    pub variable: Variable,
    pub origin: DefinitionOrigin,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EffectBindings {
    pub effect_index: usize,
    /// Source definition IDs, interpreted by the original effect and their variables.
    /// A partial write reads its old register root to preserve untouched bits.
    pub reads: Vec<DefinitionId>,
    /// The committed effect definition, if precisely modeled.
    pub writes: Vec<DefinitionId>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SsaInstruction {
    pub address: u64,
    pub effects: Vec<EffectBindings>,
    /// The committed unknown definitions, including ABI-scoped call clobbers.
    pub clobbers: Vec<DefinitionId>,
    /// State of the tracked scalar integer ABI register at this return site.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integer_return_register: Option<DefinitionId>,
    /// State of v0 at an AArch64 return, when the function tracks it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector_return_register: Option<DefinitionId>,
    /// State of tracked memory at this return site.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_at_return: Option<DefinitionId>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SsaBlock {
    pub start: u64,
    pub phis: Vec<DefinitionId>,
    pub instructions: Vec<SsaInstruction>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionSsa {
    pub schema_version: u32,
    pub source_schema_version: u32,
    pub entry: u64,
    pub status: SsaStatus,
    pub boundary_confidence: BoundaryConfidence,
    pub blocks: Vec<SsaBlock>,
    pub definitions: Vec<Definition>,
    pub issues: Vec<SsaIssue>,
}

pub fn build_ssa(ir: &FunctionIr) -> FunctionSsa {
    let mut result = FunctionSsa {
        schema_version: SSA_SCHEMA_VERSION,
        source_schema_version: ir.schema_version,
        entry: ir.entry,
        status: SsaStatus::Complete,
        boundary_confidence: ir.boundary_confidence,
        blocks: Vec::new(),
        definitions: Vec::new(),
        issues: Vec::new(),
    };
    if !supports_schema(ir.schema_version) {
        result.status = SsaStatus::Unsupported;
        result.issues.push(SsaIssue::SourceSchema);
        return result;
    }
    if ir.status != AnalysisStatus::Complete {
        result.partial(SsaIssue::SourcePartial);
    }
    if let Err(issue) = populate(ir, &mut result) {
        result.blocks.clear();
        result.definitions.clear();
        if matches!(issue, SsaIssue::DuplicateBlock | SsaIssue::MissingEntry) {
            result.status = SsaStatus::Failed;
            result.issues.push(issue);
        } else {
            result.partial(issue);
        }
    }
    result
}

impl FunctionSsa {
    fn partial(&mut self, issue: SsaIssue) {
        self.status = SsaStatus::Partial;
        if !self.issues.contains(&issue) {
            self.issues.push(issue);
        }
    }

    fn define(&mut self, variable: &Variable, origin: DefinitionOrigin) -> DefinitionId {
        let id = self.definitions.len() as DefinitionId;
        self.definitions.push(Definition {
            id,
            variable: variable.clone(),
            origin,
        });
        id
    }
}

#[derive(Default)]
struct Access {
    reads: BTreeSet<Variable>,
    writes: Writes,
}

#[derive(Default)]
enum Writes {
    #[default]
    None,
    One(Variable),
    Many(Box<[Variable]>),
}

impl Writes {
    fn as_slice(&self) -> &[Variable] {
        match self {
            Self::None => &[],
            Self::One(variable) => std::slice::from_ref(variable),
            Self::Many(variables) => variables,
        }
    }
}

// Plans are keyed by block and instruction order so the source's instruction
// addresses and effects remain the provenance of every emitted definition.
struct InstructionPlan {
    effects: Vec<Access>,
    clobber: Clobber,
    /// Variables a `Clobber::Bounded` instruction may change.
    bounded: BTreeSet<Variable>,
}

impl InstructionPlan {
    fn changes(&self, variable: &Variable) -> bool {
        match self.clobber {
            Clobber::Bounded => self.bounded.contains(variable),
            clobber => clobber.changes(variable),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Clobber {
    None,
    All,
    Call(CallConvention),
    /// Only the variables listed by the instruction's bounded opaque
    /// effects become unknown. Its modeled effects still define their writes.
    Bounded,
}

impl Clobber {
    fn changes(self, variable: &Variable) -> bool {
        match (self, variable) {
            (Self::None, _) => false,
            (Self::Call(convention), Variable::Register { root }) => {
                !convention.preserves_register(root)
            }
            _ => true,
        }
    }
}

fn populate(ir: &FunctionIr, result: &mut FunctionSsa) -> Result<(), SsaIssue> {
    if ir.blocks.len() > MAX_BLOCKS {
        return Err(SsaIssue::ResourceLimit);
    }
    let mut blocks = BTreeMap::new();
    for block in &ir.blocks {
        if blocks.insert(block.start, block).is_some() {
            return Err(SsaIssue::DuplicateBlock);
        }
    }
    if !blocks.contains_key(&ir.entry) {
        return Err(SsaIssue::MissingEntry);
    }

    let mut order = vec![ir.entry];
    let mut seen = BTreeSet::from([ir.entry]);
    let mut predecessors = BTreeMap::<u64, BTreeSet<u64>>::new();
    let mut edge_count = 0;
    let mut cursor = 0;
    while cursor < order.len() {
        let start = order[cursor];
        cursor += 1;
        let successors = &blocks[&start].successors;
        edge_count += successors.len().min(MAX_STATE_CELLS + 1);
        if edge_count > MAX_STATE_CELLS {
            return Err(SsaIssue::ResourceLimit);
        }
        for &target in successors {
            if !blocks.contains_key(&target) {
                result.partial(SsaIssue::MissingSuccessor);
                continue;
            }
            predecessors.entry(target).or_default().insert(start);
            if seen.insert(target) {
                order.push(target);
            }
        }
    }
    if order.len() != blocks.len() {
        result.partial(SsaIssue::UnreachableBlock);
    }

    let mut variables = BTreeSet::new();
    let mut plans = BTreeMap::new();
    let mut instruction_count = 0;
    let mut effect_count = 0;
    let mut clobber_count = 0;
    let mut remaining_nodes = MAX_TOTAL_EXPRESSION_NODES;
    for &start in &order {
        let block = blocks[&start];
        instruction_count += block.instructions.len().min(MAX_INSTRUCTIONS + 1);
        if instruction_count > MAX_INSTRUCTIONS {
            return Err(SsaIssue::ResourceLimit);
        }
        let mut block_plans = Vec::with_capacity(block.instructions.len());
        for instruction in &block.instructions {
            effect_count += instruction.effects.len().min(MAX_EFFECTS + 1);
            if effect_count > MAX_EFFECTS {
                return Err(SsaIssue::ResourceLimit);
            }
            // From the x86-64 core schema an unmodeled instruction can list
            // the state it may write. Any unbounded effect still clobbers all.
            let is_bounded = ir.schema_version >= X86_CORE_IR_SCHEMA_VERSION
                && instruction
                    .effects
                    .iter()
                    .any(|effect| matches!(effect, Effect::BoundedOpaque { .. }))
                && !instruction.effects.iter().any(|effect| {
                    matches!(
                        effect,
                        Effect::Opaque { .. } | Effect::Call { .. } | Effect::AbiCall { .. }
                    )
                });
            let mut clobber = match instruction.effects.as_slice() {
                _ if ir.schema_version >= crate::ir::MIPS_O32_IR_SCHEMA_VERSION
                    && crate::ir::mips_o32_delay_call(instruction) =>
                {
                    Clobber::Call(CallConvention::MipsO32)
                }
                [Effect::AbiCall { convention, .. }] if *convention != CallConvention::MipsO32 => {
                    Clobber::Call(*convention)
                }
                _ if is_bounded => Clobber::Bounded,
                _ if ir.schema_version >= crate::ir::R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION
                    && crate::ir::r5900_float_memory_partial(instruction) =>
                {
                    Clobber::None
                }
                _ if instruction.status != LiftStatus::Exact => Clobber::All,
                _ => Clobber::None,
            };
            let mut bounded = BTreeSet::new();
            let mut written = BTreeSet::new();
            let mut effects = Vec::with_capacity(instruction.effects.len());
            for effect in &instruction.effects {
                if ir.schema_version == LEGACY_IR_SCHEMA_VERSION
                    && matches!(effect, Effect::X86Divide { .. } | Effect::X86Endbranch)
                {
                    return Err(SsaIssue::SourceSchema);
                }
                let access = effect_access(effect, &mut remaining_nodes, ir.schema_version)?;
                for variable in access.writes.as_slice() {
                    if !written.insert(variable.clone()) {
                        clobber = Clobber::All;
                        result.partial(SsaIssue::ConflictingWrites);
                    }
                    variables.insert(variable.clone());
                }
                variables.extend(access.reads.iter().cloned());
                if variables.len() > MAX_VARIABLES {
                    return Err(SsaIssue::ResourceLimit);
                }
                if matches!(effect, Effect::Opaque { .. } | Effect::Call { .. })
                    || (matches!(effect, Effect::AbiCall { .. }) && clobber == Clobber::None)
                {
                    clobber = Clobber::All;
                }
                if let Effect::BoundedOpaque {
                    registers,
                    segment_bases,
                    flags,
                    direction_flag,
                    memory,
                    ..
                } = effect
                {
                    if *direction_flag {
                        bounded.insert(Variable::DirectionFlag);
                    }
                    bounded.extend(registers.iter().map(|root| register(root)));
                    bounded.extend(segment_bases.iter().map(|segment| Variable::SegmentBase {
                        segment: segment.clone(),
                    }));
                    if *flags {
                        bounded.insert(Variable::Flags);
                    }
                    if *memory {
                        bounded.insert(Variable::Memory);
                    }
                }
                effects.push(access);
            }
            if clobber != Clobber::None {
                result.partial(match clobber {
                    Clobber::Call(CallConvention::GoUnresolved) => SsaIssue::UnresolvedCallAbi,
                    Clobber::Call(_) => SsaIssue::InferredCallAbi,
                    _ => SsaIssue::UnmodeledInstruction,
                });
                clobber_count += 1;
            }
            block_plans.push(InstructionPlan {
                effects,
                clobber,
                bounded,
            });
        }
        plans.insert(start, block_plans);
    }
    if (order.len() + edge_count + clobber_count) * variables.len() > MAX_STATE_CELLS {
        return Err(SsaIssue::ResourceLimit);
    }

    // Each block state uses the same sorted variable order, so copying a
    // predecessor only copies definition IDs.
    let variables: Vec<_> = variables.into_iter().collect();
    let slot = |variable: &Variable| variables.binary_search(variable);
    let x86_return_slot = slot(&register("rax")).ok().or_else(|| {
        (ir.schema_version >= crate::ir::I386_IR_SCHEMA_VERSION)
            .then(|| slot(&register("eax")).ok())
            .flatten()
    });
    let x0_slot = slot(&register("x0")).ok().or_else(|| {
        (ir.schema_version >= crate::ir::ARM32_IR_SCHEMA_VERSION)
            .then(|| slot(&register("arm_r0")).ok())
            .flatten()
    });
    let mips_v0_slot = (ir.schema_version >= crate::ir::MIPS_I_IR_SCHEMA_VERSION)
        .then(|| slot(&register("mips_r2")).ok())
        .flatten();
    let vector_abi = ir.schema_version >= AARCH64_VECTOR_IR_SCHEMA_VERSION;
    let v0_slot = vector_abi.then(|| slot(&register("v0")).ok()).flatten();
    let memory_slot = slot(&Variable::Memory).ok();
    let live_in: Vec<_> = variables
        .iter()
        .map(|variable| result.define(variable, DefinitionOrigin::LiveIn))
        .collect();
    let mut exits = BTreeMap::<u64, Vec<DefinitionId>>::new();
    let mut writes = Vec::new();

    // A reachable block with a sole predecessor is discovered after that
    // predecessor. Allocate phi definitions up front at joins and resolve
    // their inputs afterwards, including loop backedges.
    for start in order {
        let incoming = predecessors.get(&start);
        let incoming_count = incoming.map_or(0, BTreeSet::len) + usize::from(start == ir.entry);
        let mut block = SsaBlock {
            start,
            phis: Vec::new(),
            instructions: Vec::new(),
        };
        let mut state = if incoming_count > 1 {
            variables
                .iter()
                .map(|variable| {
                    let id = result.define(
                        variable,
                        DefinitionOrigin::Phi {
                            block: start,
                            inputs: Vec::new(),
                        },
                    );
                    block.phis.push(id);
                    id
                })
                .collect()
        } else if start == ir.entry {
            live_in.clone()
        } else {
            let pred = incoming
                .and_then(|edges| edges.first())
                .ok_or(SsaIssue::MissingEntry)?;
            exits.get(pred).ok_or(SsaIssue::MissingEntry)?.clone()
        };
        for (instruction, mut plan) in blocks[&start]
            .instructions
            .iter()
            .zip(plans.remove(&start).unwrap())
        {
            let address = instruction.address;
            let return_slots = instruction.effects.iter().find_map(|effect| match effect {
                Effect::Return { .. } => Some((x86_return_slot, None, false)),
                Effect::RegisterReturn { .. } => Some((x0_slot, v0_slot, false)),
                Effect::Arm32Return { .. } => Some((x0_slot, None, true)),
                Effect::MipsReturn { .. } => Some((mips_v0_slot, None, true)),
                _ => None,
            });
            let mut bindings = SsaInstruction {
                address,
                effects: Vec::with_capacity(plan.effects.len()),
                clobbers: Vec::new(),
                integer_return_register: return_slots
                    .and_then(|(base, _, _)| base)
                    .map(|slot| state[slot]),
                vector_return_register: return_slots
                    .and_then(|(_, vector, _)| vector)
                    .map(|slot| state[slot]),
                memory_at_return: return_slots.and(memory_slot).map(|slot| state[slot]),
            };
            // A proven Go arm64 call still has an exact architectural link.
            // Other result state remains unknown across the call.
            let exact_call_link = plan.clobber == Clobber::Call(CallConvention::GoInternalArm64);
            let go_inputs = match plan.clobber {
                Clobber::Call(
                    convention
                    @ (CallConvention::GoInternalAmd64 | CallConvention::GoInternalArm64),
                ) => convention.input_registers(),
                _ => &[],
            };
            // Modeled effects of an exactly linked call or a bounded
            // instruction keep their definitions; only the rest is unknown.
            let delayed_o32 = plan.clobber == Clobber::Call(CallConvention::MipsO32);
            let keeps_writes = exact_call_link || plan.clobber == Clobber::Bounded;
            let last_effect = plan.effects.len().saturating_sub(1);
            for (effect_index, access) in std::mem::take(&mut plan.effects).into_iter().enumerate()
            {
                let reads = if go_inputs.is_empty() {
                    access
                        .reads
                        .iter()
                        .map(|variable| {
                            let slot = slot(variable).expect("tracked read variable");
                            if delayed_o32
                                && effect_index == last_effect
                                && let Some((_, definition)) =
                                    writes.iter().find(|(written, _)| *written == slot)
                            {
                                *definition
                            } else {
                                state[slot]
                            }
                        })
                        .collect()
                } else {
                    // A possible argument does not introduce a synthetic
                    // variable into the tracked state without a signature.
                    variables
                        .iter()
                        .zip(&state)
                        .filter_map(|(variable, &id)| {
                            (access.reads.contains(variable)
                                || matches!(variable, Variable::Register { root }
                                    if go_inputs.contains(&root.as_str())))
                            .then_some(id)
                        })
                        .collect()
                };
                let mut effect_writes = Vec::new();
                if plan.clobber == Clobber::None || keeps_writes || delayed_o32 {
                    let mut define = |variable: &Variable| {
                        let id = result.define(
                            variable,
                            DefinitionOrigin::Effect {
                                block: start,
                                instruction: address,
                                effect_index,
                            },
                        );
                        writes.push((slot(variable).expect("tracked write variable"), id));
                        effect_writes.push(id);
                    };
                    match access.writes {
                        Writes::None => {}
                        Writes::One(variable) => define(&variable),
                        Writes::Many(variables) => variables.iter().for_each(define),
                    }
                }
                bindings.effects.push(EffectBindings {
                    effect_index,
                    reads,
                    writes: effect_writes,
                });
            }
            if plan.clobber != Clobber::None {
                if delayed_o32 {
                    for (slot, definition) in writes.drain(..) {
                        state[slot] = definition;
                    }
                }
                for (slot, (variable, definition)) in variables.iter().zip(&mut state).enumerate() {
                    if !plan.changes(variable)
                        || (keeps_writes && writes.iter().any(|&(written, _)| written == slot))
                    {
                        continue;
                    }
                    let preserved_low64_from = match (plan.clobber, variable) {
                        (Clobber::Call(CallConvention::Aapcs64), Variable::Register { root })
                            if vector_abi && matches!(aarch64_vector_index(root), Some(8..=15)) =>
                        {
                            Some(*definition)
                        }
                        _ => None,
                    };
                    let id = result.define(
                        variable,
                        DefinitionOrigin::Unknown {
                            block: start,
                            instruction: address,
                            preserved_low64_from,
                        },
                    );
                    *definition = id;
                    bindings.clobbers.push(id);
                }
            }
            for (slot, id) in writes.drain(..) {
                state[slot] = id;
            }
            // POP can restore r0 in the same instruction that returns.
            if let Some((integer, _, true)) = return_slots {
                bindings.integer_return_register = integer.map(|slot| state[slot]);
                bindings.memory_at_return = memory_slot.map(|slot| state[slot]);
            }
            block.instructions.push(bindings);
        }
        exits.insert(start, state);
        result.blocks.push(block);
    }
    result.blocks.sort_by_key(|block| block.start);
    for block in &result.blocks {
        for (slot, &phi) in block.phis.iter().enumerate() {
            let definition = &mut result.definitions[phi as usize];
            let mut inputs = Vec::new();
            if block.start == ir.entry {
                inputs.push(PhiInput {
                    predecessor: None,
                    definition: live_in[slot],
                });
            }
            if let Some(incoming) = predecessors.get(&block.start) {
                inputs.extend(incoming.iter().map(|&pred| PhiInput {
                    predecessor: Some(pred),
                    definition: exits[&pred][slot],
                }));
            }
            definition.origin = DefinitionOrigin::Phi {
                block: block.start,
                inputs,
            };
        }
    }
    Ok(())
}

/// The variables one effect reads and writes, by the rules this builder
/// applies; `None` for an effect the schema does not allow. A decoder-bounded
/// opaque effect lists its writes itself and gives none here.
pub(crate) fn effect_variables(
    effect: &Effect,
    schema_version: u32,
) -> Option<(BTreeSet<Variable>, Vec<Variable>)> {
    let mut remaining_nodes = MAX_EXPRESSION_NODES;
    let access = effect_access(effect, &mut remaining_nodes, schema_version).ok()?;
    let writes = access.writes.as_slice().to_vec();
    Some((access.reads, writes))
}

/// What [`effect_variables`] gives for an `Effect::Write`, a flags effect
/// or an `Effect::Branch`, passed one variable at a time without collecting
/// them: `None` for any other effect, `Some(false)` where
/// [`effect_variables`] gives `None`, and `Some(true)` once every read and
/// write was passed. A variable can be passed more than once, and the reads
/// passed before a `Some(false)` belong to no answer.
pub(crate) fn simple_effect_variables<'a>(
    effect: &'a Effect,
    schema_version: u32,
    read: &mut impl FnMut(Read<'a>),
    write: &mut impl FnMut(Read<'a>),
) -> Option<bool> {
    let mut remaining_nodes = MAX_EXPRESSION_NODES;
    match effect {
        // The rules of `effect_access` for these effects.
        Effect::Write {
            destination,
            value,
            zero_extend_upper,
        } => {
            if value_reads_each([value], read, &mut remaining_nodes).is_err() {
                return Some(false);
            }
            match destination {
                Location::Register { slice } => {
                    let root_bits = slice.root_bits();
                    let full_write = slice.low_bit == 0
                        && (slice.bits == root_bits
                            || (*zero_extend_upper && slice.bits < root_bits));
                    if !full_write {
                        read(Read::Root(&slice.root));
                    }
                    write(Read::Root(&slice.root));
                }
                Location::Memory { address, .. } => {
                    address_reads_each(address, read);
                    read(Read::Variable(Variable::Memory));
                    write(Read::Variable(Variable::Memory));
                }
            }
            Some(true)
        }
        Effect::Flags {
            left, right, rule, ..
        }
        | Effect::Arm32GuardedFlags {
            left, right, rule, ..
        } => {
            let Ok(guarded) = flags_guarded(effect, schema_version) else {
                return Some(false);
            };
            if value_reads_each([left, right], read, &mut remaining_nodes).is_err() {
                return Some(false);
            }
            let flags = || {
                if rule.uses_nzcv() {
                    Variable::Nzcv
                } else {
                    Variable::Flags
                }
            };
            if guarded || rule.reads_previous() {
                read(Read::Variable(flags()));
            }
            write(Read::Variable(flags()));
            Some(true)
        }
        Effect::Branch { target, condition } => {
            if condition.is_some() {
                read(Read::Variable(Variable::Flags));
            }
            if let ControlTarget::Indirect { value } = target
                && value_reads_each([value], read, &mut remaining_nodes).is_err()
            {
                return Some(false);
            }
            Some(true)
        }
        _ => None,
    }
}

/// Whether an `Effect::Flags` or `Effect::Arm32GuardedFlags` is guarded,
/// after the schema checks `effect_access` applies to both.
fn flags_guarded(effect: &Effect, schema_version: u32) -> Result<bool, SsaIssue> {
    let (Effect::Flags { rule, op, bits, .. } | Effect::Arm32GuardedFlags { rule, op, bits, .. }) =
        effect
    else {
        return Ok(false);
    };
    if matches!(
        rule,
        FlagRule::Aarch64AddCarry | FlagRule::Aarch64SubtractCarry
    ) && (schema_version < AARCH64_ARITHMETIC_IR_SCHEMA_VERSION
        || !matches!(bits, 32 | 64)
        || !matches!(
            (rule, op),
            (FlagRule::Aarch64AddCarry, BinaryOp::Add)
                | (FlagRule::Aarch64SubtractCarry, BinaryOp::Subtract)
        ))
    {
        return Err(SsaIssue::SourceSchema);
    }
    let guarded = if let Effect::Arm32GuardedFlags {
        condition, bits, ..
    } = effect
    {
        if schema_version < ARM32_WIDE_IR_SCHEMA_VERSION
            || *condition >= 14
            || *bits != 32
            || !rule.is_arm32()
        {
            return Err(SsaIssue::SourceSchema);
        }
        true
    } else {
        false
    };
    if rule.is_x86_core()
        && (schema_version < X86_CORE_IR_SCHEMA_VERSION
            || guarded
            || !matches!(bits, 8 | 16 | 32 | 64)
            || (*rule == FlagRule::X86StoreAh && *bits != 8))
    {
        return Err(SsaIssue::SourceSchema);
    }
    Ok(guarded)
}

fn effect_access(
    effect: &Effect,
    remaining_nodes: &mut usize,
    schema_version: u32,
) -> Result<Access, SsaIssue> {
    let mut access = Access::default();
    match effect {
        Effect::Write {
            destination,
            value,
            zero_extend_upper,
        } => {
            value_reads([value], &mut access.reads, remaining_nodes)?;
            access.writes = Writes::One(match destination {
                Location::Register { slice } => {
                    let variable = register(&slice.root);
                    let root_bits = slice.root_bits();
                    let full_write = slice.low_bit == 0
                        && (slice.bits == root_bits
                            || (*zero_extend_upper && slice.bits < root_bits));
                    if !full_write {
                        access.reads.insert(variable.clone());
                    }
                    variable
                }
                Location::Memory { address, .. } => {
                    address_reads(address, &mut access.reads);
                    access.reads.insert(Variable::Memory);
                    Variable::Memory
                }
            });
        }
        Effect::StorePair {
            address,
            first,
            second,
            ..
        } => {
            address_reads(address, &mut access.reads);
            value_reads([first, second], &mut access.reads, remaining_nodes)?;
            access.reads.insert(Variable::Memory);
            access.writes = Writes::One(Variable::Memory);
        }
        Effect::StoreMemoryLanes {
            address,
            register_bits,
            lane_bits,
            values,
        } => {
            if !(1..=4).contains(&values.len()) || !valid_vector_lanes(*register_bits, *lane_bits) {
                return Err(SsaIssue::SourceSchema);
            }
            address_reads(address, &mut access.reads);
            value_reads(values, &mut access.reads, remaining_nodes)?;
            access.reads.insert(Variable::Memory);
            access.writes = Writes::One(Variable::Memory);
        }
        Effect::SpuLocalStoreQuadword {
            address,
            lanes,
            store,
        } => {
            if schema_version < crate::ir::SPU_LOCAL_STORE_IR_SCHEMA_VERSION {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads([address.as_ref()], &mut access.reads, remaining_nodes)?;
            access.reads.insert(Variable::Memory);
            let registers = lanes.iter().map(|lane| register(&lane.root));
            if *store {
                access.reads.extend(registers);
                access.writes = Writes::One(Variable::Memory);
            } else {
                access.writes = Writes::Many(registers.collect());
            }
        }
        Effect::R5900Quadword {
            address,
            register: gpr,
            store,
        } => {
            if schema_version < crate::ir::R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION
                || *gpr >= 32
                || !crate::ir::r5900_quadword_address_valid(address)
            {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads([address.as_ref()], &mut access.reads, remaining_nodes)?;
            access.reads.insert(Variable::Memory);
            if *store {
                if *gpr != 0 {
                    access
                        .reads
                        .insert(register(&r5900_gpr_slice(*gpr, 128).root));
                }
                access.writes = Writes::One(Variable::Memory);
            } else if *gpr != 0 {
                access.writes = Writes::One(register(&r5900_gpr_slice(*gpr, 128).root));
            }
        }
        Effect::R5900Float {
            op,
            destination,
            sources,
        } => {
            let expected_bits = if op.is_compare() { 1 } else { 32 };
            if sources.len() != op.arity()
                || destination.low_bit != 0
                || destination.bits != expected_bits
            {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads(sources, &mut access.reads, remaining_nodes)?;
            access.writes = Writes::One(register(&destination.root));
        }
        Effect::R5900Vector {
            op,
            mask,
            destination,
            sources,
        } => {
            if schema_version < crate::ir::R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION
                || !crate::ir::r5900_vector_valid(*op, *mask, destination, sources)
            {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads(sources, &mut access.reads, remaining_nodes)?;
            let root = register(&destination.root);
            if *mask != 15 {
                // The lanes outside the mask keep their value.
                access.reads.insert(root.clone());
            }
            access.writes = Writes::One(root);
        }
        Effect::R5900System {
            op,
            immediate,
            source,
        } => {
            if schema_version < crate::ir::R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION
                || !op.valid(*immediate, source.as_ref())
            {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads(source.iter(), &mut access.reads, remaining_nodes)?;
            access.reads.extend(
                op.argument_registers(*immediate)
                    .iter()
                    .map(|root| register(root)),
            );
        }
        Effect::R5900Unaligned {
            op,
            address,
            register: gpr,
        } => {
            if *gpr >= 32 || address.address_bits != 32 || address.segment.is_some() {
                return Err(SsaIssue::SourceSchema);
            }
            address_reads(address, &mut access.reads);
            access.reads.insert(Variable::Memory);
            if *gpr != 0 {
                access
                    .reads
                    .insert(register(&r5900_gpr_slice(*gpr, 128).root));
            }
            if op.is_store() {
                access.writes = Writes::One(Variable::Memory);
            } else if *gpr != 0 {
                access.writes = Writes::One(register(&r5900_gpr_slice(*gpr, 128).root));
            }
        }
        Effect::StoreAligned { address, value, .. } => {
            address_reads(address, &mut access.reads);
            value_reads([value], &mut access.reads, remaining_nodes)?;
            access.reads.insert(Variable::Memory);
            access.writes = Writes::One(Variable::Memory);
        }
        Effect::StoreWords32 { address, values } => {
            // ARM32 VFP register lists can store up to 32 words.
            let max_words = if schema_version >= ARM32_TRANSFERS_IR_SCHEMA_VERSION {
                32
            } else {
                15
            };
            if !(1..=max_words).contains(&values.len()) || address.address_bits != 32 {
                return Err(SsaIssue::SourceSchema);
            }
            address_reads(address, &mut access.reads);
            value_reads(values, &mut access.reads, remaining_nodes)?;
            access.reads.insert(Variable::Memory);
            access.writes = Writes::One(Variable::Memory);
        }
        Effect::DiscardLoad { address, .. } => {
            address_reads(address, &mut access.reads);
            access.reads.insert(Variable::Memory);
        }
        Effect::Flags {
            left, right, rule, ..
        }
        | Effect::Arm32GuardedFlags {
            left, right, rule, ..
        } => {
            let guarded = flags_guarded(effect, schema_version)?;
            value_reads([left, right], &mut access.reads, remaining_nodes)?;
            let flags = if rule.uses_nzcv() {
                Variable::Nzcv
            } else {
                Variable::Flags
            };
            if guarded || rule.reads_previous() {
                access.reads.insert(flags.clone());
            }
            access.writes = Writes::One(flags);
        }
        Effect::X86Divide { divisor, bits, .. } => {
            value_reads([divisor], &mut access.reads, remaining_nodes)?;
            // Both outputs and the flags belong to one instruction. The old
            // accumulator pair also supplies a divisor that aliases either root.
            let rax = register("rax");
            access.reads.insert(rax.clone());
            let mut outputs = Vec::with_capacity(if *bits == 8 { 2 } else { 3 });
            outputs.push(rax);
            if *bits != 8 {
                let rdx = register("rdx");
                access.reads.insert(rdx.clone());
                outputs.push(rdx);
            }
            outputs.push(Variable::Flags);
            access.writes = Writes::Many(outputs.into_boxed_slice());
        }
        Effect::X86BitTest {
            target,
            index,
            update,
            ..
        } => {
            value_reads([index], &mut access.reads, remaining_nodes)?;
            let target = location_variable(target, &mut access.reads);
            access.reads.insert(target.clone());
            access.reads.insert(Variable::Flags);
            access.writes = if update.is_some() {
                Writes::Many(Box::new([target, Variable::Flags]))
            } else {
                Writes::One(Variable::Flags)
            };
        }
        Effect::X86BitCount {
            destination,
            source,
            ..
        } => {
            value_reads([source], &mut access.reads, remaining_nodes)?;
            let destination_root = register(&destination.root);
            if destination.bits == 16 {
                access.reads.insert(destination_root.clone());
            }
            access.writes = Writes::Many(Box::new([destination_root, Variable::Flags]));
        }
        Effect::X86Float {
            op,
            bits,
            integer_bits,
            register: slice,
            source,
        } => {
            if schema_version < crate::ir::NATIVE_COVERAGE_IR_SCHEMA_VERSION
                || !matches!(bits, 32 | 64)
                || !crate::decompile::ssa_build::x86_float_valid(*op, *bits, *integer_bits, slice)
            {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads([source], &mut access.reads, remaining_nodes)?;
            let root = register(&slice.root);
            if !op.to_integer() && !op.is_packed() {
                access.reads.insert(root.clone());
            }
            access.reads.insert(register("mxcsr"));
            access.reads.insert(register("mxcsr_status"));
            let status = register("mxcsr_status");
            access.writes = if op.is_comparison() {
                Writes::Many(Box::new([Variable::Flags, status]))
            } else {
                Writes::Many(Box::new([root, status]))
            };
        }
        Effect::X86WideMultiply {
            multiplier, bits, ..
        } => {
            value_reads([multiplier], &mut access.reads, remaining_nodes)?;
            let rax = register("rax");
            access.reads.insert(rax.clone());
            access.writes = if *bits == 8 {
                Writes::Many(Box::new([rax, Variable::Flags]))
            } else {
                let rdx = register("rdx");
                if *bits == 16 {
                    access.reads.insert(rdx.clone());
                }
                Writes::Many(Box::new([rax, rdx, Variable::Flags]))
            };
        }
        Effect::Aarch64Float {
            op,
            bits,
            operands,
            destination,
            merge_from,
        } => {
            let full_vector = |slice: &RegisterSlice| aarch64_fp_register(slice, 128);
            let valid_width = match op {
                Aarch64FloatOp::RoundToIntegral { round, exact } => {
                    schema_version >= AARCH64_ROUNDING_IR_SCHEMA_VERSION
                        && matches!(bits, 16 | 32 | 64)
                        && (!exact || *round == Aarch64RoundingMode::Fpcr)
                        && destination == merge_from
                }
                Aarch64FloatOp::Maximum
                | Aarch64FloatOp::Minimum
                | Aarch64FloatOp::MaximumNumber
                | Aarch64FloatOp::MinimumNumber => {
                    schema_version >= AARCH64_PACKED_FP_IR_SCHEMA_VERSION && matches!(bits, 32 | 64)
                }
                _ => matches!(bits, 32 | 64),
            };
            if schema_version < AARCH64_SCALAR_FP_IR_SCHEMA_VERSION
                || !valid_width
                || operands.len() != op.operand_count()
                || destination.is_none() != op.is_comparison()
                || destination.is_some() != merge_from.is_some()
                || !destination.as_ref().is_none_or(full_vector)
                || !merge_from.as_ref().is_none_or(full_vector)
            {
                return Err(SsaIssue::SourceSchema);
            }
            let input_bits = match (*op, *bits) {
                (Aarch64FloatOp::Convert, 32) => 64,
                (Aarch64FloatOp::Convert, 64) => 32,
                _ => *bits,
            };
            for (index, operand) in operands.iter().enumerate() {
                let valid = match operand {
                    Value::Read { location } => matches!(
                        location.as_ref(),
                        Location::Register { slice } if aarch64_fp_register(slice, input_bits)
                    ),
                    Value::Constant { value: 0, bits } => {
                        index == 1 && op.is_comparison() && *bits == input_bits
                    }
                    _ => false,
                };
                if !valid {
                    return Err(SsaIssue::SourceSchema);
                }
            }
            value_reads(operands, &mut access.reads, remaining_nodes)?;
            access.reads.insert(register("fpcr"));
            if op.reads_nzcv() {
                access.reads.insert(Variable::Nzcv);
            }
            if let Some(source) = merge_from {
                access.reads.insert(register(&source.root));
            }
            let output = destination
                .as_ref()
                .map_or(Variable::Nzcv, |slice| register(&slice.root));
            access.writes = if op.updates_fpsr() {
                let fpsr = register("fpsr");
                access.reads.insert(fpsr.clone());
                Writes::Many(Box::new([output, fpsr]))
            } else {
                Writes::One(output)
            };
        }
        Effect::Aarch64VectorFloat {
            op,
            bits,
            lane_bits,
            operands,
            destination,
        } => {
            let (input_bits, preserve_low, valid_width) = match op {
                Aarch64VectorFloatOp::NarrowConvert { upper } => {
                    let result_bits = if *upper { 128 } else { 64 };
                    (128, *upper, *bits == result_bits && *lane_bits == 32)
                }
                _ => (
                    *bits,
                    false,
                    matches!((bits, lane_bits), (64, 32) | (128, 32 | 64)),
                ),
            };
            if schema_version < AARCH64_PACKED_FP_IR_SCHEMA_VERSION
                || !valid_width
                || !aarch64_fp_register(destination, 128)
                || operands.len() != op.operand_count()
                || operands
                    .iter()
                    .any(|operand| !aarch64_fp_register(operand, input_bits))
                || (*op == Aarch64VectorFloatOp::FusedMultiplyAdd
                    && operands[0].root != destination.root)
            {
                return Err(SsaIssue::SourceSchema);
            }
            *remaining_nodes = remaining_nodes
                .checked_sub(operands.len())
                .ok_or(SsaIssue::ResourceLimit)?;
            access
                .reads
                .extend(operands.iter().map(|slice| register(&slice.root)));
            access.reads.insert(register("fpcr"));
            let output = register(&destination.root);
            if preserve_low {
                access.reads.insert(output.clone());
            }
            access.writes = if op.updates_fpsr() {
                let fpsr = register("fpsr");
                access.reads.insert(fpsr.clone());
                Writes::Many(Box::new([output, fpsr]))
            } else {
                Writes::One(output)
            };
        }
        Effect::Aarch64FloatFixed {
            op,
            source,
            destination,
            merge_from,
            floating_bits,
            integer_bits,
            fractional_bits,
        } => {
            if schema_version < AARCH64_ROUNDING_IR_SCHEMA_VERSION
                || !matches!(floating_bits, 16 | 32 | 64)
                || !matches!(integer_bits, 32 | 64)
                || u16::from(*fractional_bits) > *integer_bits
            {
                return Err(SsaIssue::SourceSchema);
            }
            let source_register = match source.as_ref() {
                Value::Read { location } => match location.as_ref() {
                    Location::Register { slice } => Some(slice),
                    _ => None,
                },
                _ => None,
            };
            let simd_integer = *fractional_bits == 0 && floating_bits == integer_bits;
            let valid = if let Some(round) = op.to_integer_rounding() {
                round != Aarch64RoundingMode::Fpcr
                    && (*fractional_bits == 0 || round == Aarch64RoundingMode::TowardZero)
                    && source_register
                        .is_some_and(|slice| aarch64_fp_register(slice, *floating_bits))
                    && (destination
                        .as_ref()
                        .is_none_or(|slice| aarch64_fixed_register(slice, *integer_bits))
                        && merge_from.is_none()
                        // FCVTZS and FCVTZU (vector, integer) of semantic
                        // profile bit 74: the integer is the low bits of Vd.
                        || simd_integer
                            && destination
                                .as_ref()
                                .is_some_and(|slice| aarch64_fp_register(slice, 128))
                            && destination == merge_from)
            } else {
                (source_register.is_some_and(|slice| aarch64_fixed_register(slice, *integer_bits))
                    || matches!(source.as_ref(), Value::Constant { value: 0, bits } if bits == integer_bits)
                    // SCVTF and UCVTF (vector, integer) of bit 74: the
                    // integer is the low bits of Vn.
                    || simd_integer
                        && source_register
                            .is_some_and(|slice| aarch64_fp_register(slice, *integer_bits)))
                    && destination
                        .as_ref()
                        .is_some_and(|slice| aarch64_fp_register(slice, 128))
                    && destination == merge_from
            };
            if !valid {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads([source.as_ref()], &mut access.reads, remaining_nodes)?;
            let fpsr = register("fpsr");
            access.reads.insert(register("fpcr"));
            access.reads.insert(fpsr.clone());
            if let Some(slice) = merge_from {
                access.reads.insert(register(&slice.root));
            }
            access.writes = match destination {
                Some(slice) => Writes::Many(Box::new([register(&slice.root), fpsr])),
                None => Writes::One(fpsr),
            };
        }
        Effect::PowerFloat {
            op,
            operands,
            destination,
            cr_field,
            duplicate_ps1,
            ..
        } => {
            let valid = operands.len() == op.operand_count()
                && if op.is_comparison() {
                    !*duplicate_ps1
                        && destination.is_none()
                        && cr_field.is_some_and(|field| field < 8)
                } else if op.is_store() {
                    !*duplicate_ps1
                        && cr_field.is_none()
                        && matches!(destination, Some(Location::Memory { bits, .. })
                            if Some(*bits) == op.store_bits())
                } else {
                    cr_field.is_none()
                        && matches!(
                            destination,
                            Some(Location::Register { slice })
                                if slice.low_bit == 0
                                    && slice.bits == 64
                                    && crate::power_ir::is_float_root(&slice.root)
                                    && (!*duplicate_ps1
                                        || crate::power_ir::ps1_root_for(&slice.root).is_some())
                        )
                };
            if !valid {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads(operands, &mut access.reads, remaining_nodes)?;
            if let Some(dest) = destination {
                match dest {
                    Location::Register { slice } => {
                        if *duplicate_ps1
                            && let Some(ps1) = crate::power_ir::ps1_root_for(&slice.root)
                        {
                            access.writes =
                                Writes::Many(Box::new([register(&slice.root), register(ps1)]));
                        } else {
                            access.writes = Writes::One(register(&slice.root));
                        }
                    }
                    Location::Memory { address, .. } => {
                        address_reads(address, &mut access.reads);
                        access.reads.insert(Variable::Memory);
                        access.writes = Writes::One(Variable::Memory);
                    }
                }
            } else if let Some(field) = cr_field {
                let base = 4 * usize::from(*field);
                access.writes = Writes::Many(Box::new([
                    register(crate::power_ir::CR_BITS[base]),
                    register(crate::power_ir::CR_BITS[base + 1]),
                    register(crate::power_ir::CR_BITS[base + 2]),
                    register(crate::power_ir::CR_BITS[base + 3]),
                ]));
            }
        }
        Effect::Aarch64Bti { .. } => {
            if schema_version < AARCH64_SCALAR_FP_IR_SCHEMA_VERSION {
                return Err(SsaIssue::SourceSchema);
            }
        }
        Effect::Branch { target, condition } => {
            if condition.is_some() {
                access.reads.insert(Variable::Flags);
            }
            if let ControlTarget::Indirect { value } = target {
                value_reads([value], &mut access.reads, remaining_nodes)?;
            }
        }
        Effect::Aarch64Branch { condition, .. } => match condition {
            Aarch64Condition::Nzcv { .. } => {
                access.reads.insert(Variable::Nzcv);
            }
            Aarch64Condition::Zero { value, .. } | Aarch64Condition::Bit { value, .. } => {
                value_reads([value], &mut access.reads, remaining_nodes)?;
            }
        },
        Effect::Arm32Branch { condition, .. } => match condition {
            Arm32Condition::Nzcv { .. } => {
                access.reads.insert(Variable::Nzcv);
            }
            Arm32Condition::Zero { value, .. } => {
                value_reads([value], &mut access.reads, remaining_nodes)?;
            }
        },
        Effect::MipsDelaySlot { .. } => {
            if schema_version < crate::ir::MIPS_I_IR_SCHEMA_VERSION {
                return Err(SsaIssue::SourceSchema);
            }
        }
        Effect::MipsBranch { left, right, .. } => {
            if schema_version < crate::ir::MIPS_I_IR_SCHEMA_VERSION {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads([left, right], &mut access.reads, remaining_nodes)?;
        }
        Effect::RiscvBranch { left, right, .. } => {
            value_reads([left, right], &mut access.reads, remaining_nodes)?;
        }
        Effect::Call { target } => {
            if let ControlTarget::Indirect { value } = target {
                value_reads([value], &mut access.reads, remaining_nodes)?;
            }
        }
        Effect::AbiCall {
            target,
            convention,
            link_address,
            ..
        } => {
            if *convention == CallConvention::MipsO32
                && schema_version < crate::ir::MIPS_O32_IR_SCHEMA_VERSION
            {
                return Err(SsaIssue::SourceSchema);
            }
            if let ControlTarget::Indirect { value } = target {
                value_reads([value], &mut access.reads, remaining_nodes)?;
            }
            access.reads.insert(Variable::Memory);
            if !matches!(
                convention,
                CallConvention::GoInternalAmd64 | CallConvention::GoInternalArm64
            ) {
                access.reads.extend(
                    convention
                        .input_registers()
                        .iter()
                        .map(|root| register(root)),
                );
            }
            if *convention == CallConvention::GoInternalArm64 && link_address.is_some() {
                access.writes = Writes::One(register("x30"));
            }
        }
        Effect::MipsReturn { target } => {
            if schema_version < crate::ir::MIPS_I_IR_SCHEMA_VERSION {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads([target], &mut access.reads, remaining_nodes)?;
        }
        Effect::RegisterReturn { target } | Effect::Arm32Return { target } => {
            value_reads([target], &mut access.reads, remaining_nodes)?;
        }
        // Return represents a control effect in IR v1. The implicit stack
        // behavior and ABI are outside the modeled register/memory effects.
        Effect::Return { .. } | Effect::Nop | Effect::X86Endbranch | Effect::Opaque { .. } => {}
        Effect::X86Lock
        | Effect::X86FlagUpdate { .. }
        | Effect::X86LoadAh
        | Effect::X86RotateCarry { .. }
        | Effect::X86DoubleShift { .. }
        | Effect::X86CompareExchange { .. }
        | Effect::X86CountBranch { .. }
        | Effect::X86String { .. }
        | Effect::X86System { .. }
        | Effect::BoundedOpaque { .. } => {
            if schema_version < X86_CORE_IR_SCHEMA_VERSION {
                return Err(SsaIssue::SourceSchema);
            }
            x86_core_access(effect, &mut access, remaining_nodes)?;
        }
        // IR schema 33 effects, which only the native pipeline lowers.
        Effect::Aarch64PointerAuth { .. }
        | Effect::Aarch64LoadTag { .. }
        | Effect::Aarch64Trap { .. }
        | Effect::Aarch64Divide { .. }
        | Effect::Aarch64ConditionalCompare { .. }
        | Effect::Aarch64CompareAndSwap { .. }
        | Effect::Aarch64StoreExclusive { .. }
        | Effect::Aarch64ReverseBits { .. }
        | Effect::Aarch64System { .. }
        | Effect::Arm32System { .. }
        | Effect::Arm32Float { .. } => return Err(SsaIssue::SourceSchema),
    }
    Ok(access)
}

fn writes_from(mut variables: Vec<Variable>) -> Writes {
    match variables.len() {
        0 => Writes::None,
        1 => Writes::One(variables.remove(0)),
        _ => Writes::Many(variables.into_boxed_slice()),
    }
}

/// Reads and ordered writes of the effects added by the x86-64 core schema.
/// The pseudocode renderer relies on the order of the written variables.
fn x86_core_access(
    effect: &Effect,
    access: &mut Access,
    remaining_nodes: &mut usize,
) -> Result<(), SsaIssue> {
    let width_matches = |location: &Location, bits: u16| match location {
        Location::Register { slice } => u16::from(slice.bits) == bits,
        Location::Memory { bits: width, .. } => *width == bits,
    };
    match effect {
        Effect::X86FlagUpdate { flag, .. } => {
            let variable = match flag {
                X86Flag::Carry => Variable::Flags,
                X86Flag::Direction => Variable::DirectionFlag,
            };
            access.reads.insert(variable.clone());
            access.writes = Writes::One(variable);
        }
        Effect::X86LoadAh => {
            let rax = register("rax");
            access.reads.insert(Variable::Flags);
            access.reads.insert(rax.clone());
            access.writes = Writes::One(rax);
        }
        Effect::X86RotateCarry {
            destination,
            count,
            bits,
            ..
        } => {
            if !matches!(bits, 8 | 16 | 32 | 64) || !width_matches(destination, *bits) {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads([count], &mut access.reads, remaining_nodes)?;
            let target = location_variable(destination, &mut access.reads);
            access.reads.insert(target.clone());
            access.reads.insert(Variable::Flags);
            access.writes = Writes::Many(Box::new([target, Variable::Flags]));
        }
        Effect::X86DoubleShift {
            destination,
            source,
            count,
            bits,
            ..
        } => {
            if !matches!(bits, 16 | 32 | 64) || !width_matches(destination, *bits) {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads([source, count], &mut access.reads, remaining_nodes)?;
            let target = location_variable(destination, &mut access.reads);
            access.reads.insert(target.clone());
            access.reads.insert(Variable::Flags);
            access.writes = Writes::Many(Box::new([target, Variable::Flags]));
        }
        Effect::X86CompareExchange {
            destination,
            source,
            bits,
        } => {
            if !matches!(bits, 8 | 16 | 32 | 64) || !width_matches(destination, *bits) {
                return Err(SsaIssue::SourceSchema);
            }
            value_reads([source], &mut access.reads, remaining_nodes)?;
            let target = location_variable(destination, &mut access.reads);
            let rax = register("rax");
            access.reads.insert(target.clone());
            access.reads.insert(rax.clone());
            access.writes = if target == rax {
                Writes::Many(Box::new([rax, Variable::Flags]))
            } else {
                Writes::Many(Box::new([target, rax, Variable::Flags]))
            };
        }
        Effect::X86CountBranch {
            counter, zero_flag, ..
        } => {
            if counter.root != "rcx" || counter.low_bit != 0 || !matches!(counter.bits, 32 | 64) {
                return Err(SsaIssue::SourceSchema);
            }
            access.reads.insert(register(&counter.root));
            if zero_flag.is_some() {
                access.reads.insert(Variable::Flags);
            }
        }
        Effect::X86String {
            op,
            element_bits,
            repeat,
        } => {
            if !matches!(element_bits, 8 | 16 | 32 | 64) || !repeat.valid_for(*op) {
                return Err(SsaIssue::SourceSchema);
            }
            let mut writes = Vec::with_capacity(5);
            let mut update = |root: &str, access: &mut Access| {
                access.reads.insert(register(root));
                writes.push(register(root));
            };
            // The direction flag selects the address step. A compare
            // that runs zero iterations keeps the incoming flags.
            access.reads.insert(Variable::DirectionFlag);
            if op.compares() {
                access.reads.insert(Variable::Flags);
            }
            access.reads.insert(Variable::Memory);
            if op.reads_source_index() {
                update("rsi", access);
            }
            if op.reads_destination_index() {
                update("rdi", access);
            }
            if *repeat != X86Repeat::None {
                update("rcx", access);
            }
            if *op == X86StringOp::Load {
                update("rax", access);
            } else if op.reads_accumulator() {
                access.reads.insert(register("rax"));
            }
            if op.writes_memory() {
                writes.push(Variable::Memory);
            }
            if op.compares() {
                writes.push(Variable::Flags);
            }
            access.writes = writes_from(writes);
        }
        Effect::X86System { op } => match op {
            X86SystemOp::Cpuid => {
                access.reads.insert(register("rax"));
                access.reads.insert(register("rcx"));
                access.writes = writes_from(["rax", "rbx", "rcx", "rdx"].map(register).to_vec());
            }
            X86SystemOp::Rdtsc => {
                access.writes = writes_from(["rax", "rdx"].map(register).to_vec());
            }
            X86SystemOp::Syscall => {
                // The system call number and every register or stack slot
                // an operating system convention may take as an argument.
                access
                    .reads
                    .extend(["rax", "rdi", "rsi", "rdx", "r10", "r8", "r9", "rsp"].map(register));
                access.reads.insert(Variable::Memory);
            }
            // IR schema 33 only, which the legacy builder never reads; the
            // accesses mirror the native builder's.
            X86SystemOp::WindowsSystemCall => {
                access
                    .reads
                    .extend(["rax", "r10", "rdx", "r8", "r9", "rsp"].map(register));
                access.reads.insert(Variable::Memory);
                let mut writes: Vec<Variable> = [
                    "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3",
                    "xmm4", "xmm5",
                ]
                .map(register)
                .to_vec();
                writes.extend([Variable::Flags, Variable::Memory]);
                access.writes = writes_from(writes);
            }
            X86SystemOp::LinuxSystemCall => {
                access
                    .reads
                    .extend(["rax", "rdi", "rsi", "rdx", "r10", "r8", "r9"].map(register));
                access.reads.insert(Variable::Memory);
                let mut writes: Vec<Variable> = ["rax", "rcx", "r11"].map(register).to_vec();
                writes.extend(["fs", "gs"].map(|segment| Variable::SegmentBase {
                    segment: segment.to_owned(),
                }));
                writes.extend([Variable::Flags, Variable::Memory]);
                access.writes = writes_from(writes);
            }
            X86SystemOp::Breakpoint
            | X86SystemOp::UndefinedOpcode
            | X86SystemOp::Halt
            | X86SystemOp::FastFail => {}
        },
        _ => {}
    }
    Ok(())
}

fn register(root: &str) -> Variable {
    Variable::Register { root: root.into() }
}

fn address_reads(address: &EffectiveAddress, reads: &mut BTreeSet<Variable>) {
    if let Some(segment) = &address.segment {
        reads.insert(Variable::SegmentBase {
            segment: segment.clone(),
        });
    }
    for slice in address.base.iter().chain(address.index.iter()) {
        reads.insert(register(&slice.root));
    }
}

/// The variables `address_reads` collects, passed one at a time.
fn address_reads_each<'a>(address: &'a EffectiveAddress, each: &mut impl FnMut(Read<'a>)) {
    if let Some(segment) = &address.segment {
        each(Read::Variable(Variable::SegmentBase {
            segment: segment.clone(),
        }));
    }
    for slice in address.base.iter().chain(address.index.iter()) {
        each(Read::Root(&slice.root));
    }
}

/// One variable an effect reads or writes: a register by its root, borrowed
/// from the effect, or another variable.
pub(crate) enum Read<'a> {
    Root(&'a str),
    Variable(Variable),
}

impl Read<'_> {
    fn into_variable(self) -> Variable {
        match self {
            Self::Root(root) => register(root),
            Self::Variable(variable) => variable,
        }
    }
}

fn location_variable(location: &Location, reads: &mut BTreeSet<Variable>) -> Variable {
    match location {
        Location::Register { slice } => register(&slice.root),
        Location::Memory { address, .. } => {
            address_reads(address, reads);
            Variable::Memory
        }
    }
}

fn aarch64_fp_register(slice: &RegisterSlice, bits: u16) -> bool {
    slice.low_bit == 0
        && u16::from(slice.bits) == bits
        && aarch64_vector_index(&slice.root).is_some()
}

fn aarch64_fixed_register(slice: &RegisterSlice, bits: u16) -> bool {
    slice.low_bit == 0
        && u16::from(slice.bits) == bits
        && matches!(
            slice.root.as_bytes(),
            [b'x', b'0'..=b'9'] | [b'x', b'1'..=b'2', b'0'..=b'9'] | [b'x', b'3', b'0']
        )
}

fn value_reads<'a>(
    values: impl IntoIterator<Item = &'a Value>,
    reads: &mut BTreeSet<Variable>,
    remaining_nodes: &mut usize,
) -> Result<(), SsaIssue> {
    value_reads_each(
        values,
        &mut |read| {
            reads.insert(read.into_variable());
        },
        remaining_nodes,
    )
}

/// The values a walk has still to visit, last in first out. Most
/// expressions are small: the first `INLINE_PENDING` values stay on the
/// stack, and only a deeper walk allocates.
const INLINE_PENDING: usize = 16;

#[derive(Default)]
struct Pending<'a> {
    inline: [Option<&'a Value>; INLINE_PENDING],
    len: usize,
    /// Values pushed while the inline slots were full; every one is newer
    /// than every inline value, so they are taken first.
    spilled: Vec<&'a Value>,
}

impl<'a> Pending<'a> {
    fn push(&mut self, value: &'a Value) {
        if self.spilled.is_empty() && self.len < INLINE_PENDING {
            self.inline[self.len] = Some(value);
            self.len += 1;
        } else {
            self.spilled.push(value);
        }
    }

    fn pop(&mut self) -> Option<&'a Value> {
        if let Some(value) = self.spilled.pop() {
            return Some(value);
        }
        self.len = self.len.checked_sub(1)?;
        self.inline[self.len].take()
    }

    fn extend(&mut self, values: impl IntoIterator<Item = &'a Value>) {
        for value in values {
            self.push(value);
        }
    }
}

/// The variables `value_reads` collects, passed one at a time in the same
/// walk and with the same limits, without collecting them.
fn value_reads_each<'a>(
    values: impl IntoIterator<Item = &'a Value>,
    each: &mut impl FnMut(Read<'a>),
    remaining_nodes: &mut usize,
) -> Result<(), SsaIssue> {
    let mut pending = Pending::default();
    pending.extend(values);
    let mut nodes = 0;
    while let Some(value) = pending.pop() {
        nodes += 1;
        if nodes > MAX_EXPRESSION_NODES || *remaining_nodes == 0 {
            return Err(SsaIssue::ResourceLimit);
        }
        *remaining_nodes -= 1;
        match value {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => each(Read::Root(&slice.root)),
                Location::Memory { address, .. } => {
                    address_reads_each(address, each);
                    each(Read::Variable(Variable::Memory));
                }
            },
            // IR schema 47, which the legacy SSA never reads.
            Value::Aarch64Intrinsic { .. } => return Err(SsaIssue::SourceSchema),
            Value::PowerVector { op, operands } => {
                if op.reads_memory() {
                    each(Read::Variable(Variable::Memory));
                }
                pending.extend(operands);
            }
            Value::ReadMemoryLanes {
                address,
                bits,
                lane_bits,
            } => {
                if !valid_vector_lanes(*bits, *lane_bits) {
                    return Err(SsaIssue::SourceSchema);
                }
                address_reads_each(address, each);
                each(Read::Variable(Variable::Memory));
            }
            Value::Address { address, .. } => address_reads_each(address, each),
            Value::Extend { value, .. } | Value::ByteSwap { value, .. } => pending.push(value),
            Value::CountLeadingZeros { value, bits } => {
                if !matches!(bits, 8 | 16 | 32 | 64) {
                    return Err(SsaIssue::SourceSchema);
                }
                pending.push(value);
            }
            Value::MultiplyHigh { left, right, .. } => {
                if direct_value_bits(left) != Some(64) || direct_value_bits(right) != Some(64) {
                    return Err(SsaIssue::SourceSchema);
                }
                pending.extend([left.as_ref(), right.as_ref()]);
            }
            Value::MipsDivide { left, right, .. } => {
                if direct_value_bits(left) != Some(32) || direct_value_bits(right) != Some(32) {
                    return Err(SsaIssue::SourceSchema);
                }
                pending.extend([left.as_ref(), right.as_ref()]);
            }
            Value::RepeatLane {
                value,
                bits,
                lane_bits,
            } => {
                if !valid_vector_lanes(*bits, *lane_bits)
                    || direct_value_bits(value).is_none_or(|width| width < *lane_bits)
                {
                    return Err(SsaIssue::SourceSchema);
                }
                pending.push(value);
            }
            Value::PackedShiftLeft {
                value,
                bits,
                lane_bits,
                amount,
            } => {
                if !valid_vector_lanes(*bits, *lane_bits)
                    || u16::from(*amount) >= *lane_bits
                    || direct_value_bits(value) != Some(*bits)
                {
                    return Err(SsaIssue::SourceSchema);
                }
                pending.push(value);
            }
            Value::Binary { left, right, .. } | Value::Arm32Add8Ge { left, right } => {
                pending.extend([left.as_ref(), right.as_ref()]);
            }
            Value::Arm32Select8 { left, right, ge } => {
                pending.extend([left.as_ref(), right.as_ref(), ge.as_ref()]);
            }
            Value::Aarch64Aes {
                op,
                state,
                round_key,
            } => {
                if !op.valid_inputs(state, round_key.as_deref()) {
                    return Err(SsaIssue::SourceSchema);
                }
                each(Read::Root(&state.root));
                if let Some(key) = round_key {
                    each(Read::Root(&key.root));
                }
            }
            Value::PackedBinary {
                op,
                left,
                right,
                bits,
                lane_bits,
            } => {
                if !op.supports_widths(*bits, *lane_bits) {
                    return Err(SsaIssue::SourceSchema);
                }
                pending.extend([left.as_ref(), right.as_ref()]);
            }
            Value::Select {
                condition,
                when_true,
                when_false,
                ..
            } => {
                let tested = match condition {
                    SelectCondition::X86 { .. } => Some(Variable::Flags),
                    SelectCondition::Aarch64 { .. } | SelectCondition::Arm32 { .. } => {
                        Some(Variable::Nzcv)
                    }
                    SelectCondition::R5900 { register: 0, .. } => None,
                    SelectCondition::R5900 { register, .. } if *register < 32 => {
                        Some(Variable::Register {
                            root: r5900_gpr_slice(*register, 64).root.into(),
                        })
                    }
                    SelectCondition::R5900 { .. } => return Err(SsaIssue::SourceSchema),
                    SelectCondition::Compare { operands, .. } => {
                        pending.extend(operands.iter());
                        None
                    }
                };
                if let Some(tested) = tested {
                    each(Read::Variable(tested));
                }
                pending.extend([when_true.as_ref(), when_false.as_ref()]);
            }
            Value::Constant { .. } => {}
        }
    }
    Ok(())
}

fn valid_vector_lanes(bits: u16, lane_bits: u16) -> bool {
    matches!(bits, 64 | 128) && matches!(lane_bits, 8 | 16 | 32 | 64)
}

fn direct_value_bits(value: &Value) -> Option<u16> {
    match value {
        Value::Constant { bits, .. } => Some(*bits),
        Value::Read { location } => match location.as_ref() {
            Location::Register { slice } => Some(u16::from(slice.bits)),
            Location::Memory { bits, .. } => Some(*bits),
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{EffectiveAddressParts, InstructionIr, IrBlock, RegisterSlice};

    fn block(start: u64, successors: &[u64], effects: Vec<Effect>) -> IrBlock {
        IrBlock {
            start,
            successors: successors.to_vec(),
            instructions: effects
                .into_iter()
                .enumerate()
                .map(|(offset, effect)| InstructionIr {
                    address: start + offset as u64,
                    size: 1,
                    bytes: "90".into(),
                    status: LiftStatus::Exact,
                    effects: vec![effect],
                    pe_import: None,
                })
                .collect(),
        }
    }

    fn function(blocks: Vec<IrBlock>) -> FunctionIr {
        FunctionIr {
            schema_version: crate::ir::IR_SCHEMA_VERSION,
            source_schema_version: 1,
            entry: 0,
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            blocks,
            exact_count: 0,
            partial_count: 0,
            opaque_count: 0,
            lift_coverage: Vec::new(),
        }
    }

    fn location(root: &str, low_bit: u8, bits: u8) -> Location {
        Location::Register {
            slice: RegisterSlice {
                root: root.into(),
                low_bit,
                bits,
            },
        }
    }

    fn read(root: &str) -> Value {
        Value::Read {
            location: Box::new(location(root, 0, 64)),
        }
    }

    fn write(root: &str, value: Value) -> Effect {
        Effect::Write {
            destination: location(root, 0, 64),
            value,
            zero_extend_upper: false,
        }
    }

    fn constant(value: u64) -> Value {
        Value::Constant { value, bits: 64 }
    }

    #[test]
    fn straight_line_read_uses_last_definition() {
        let result = build_ssa(&function(vec![block(
            0,
            &[],
            vec![
                write("rax", constant(1)),
                Effect::Write {
                    destination: location("rax", 8, 8),
                    value: Value::Constant { value: 2, bits: 8 },
                    zero_extend_upper: false,
                },
                write("rcx", read("rax")),
            ],
        )]));
        let instructions = &result.blocks[0].instructions;
        let first = &instructions[0].effects[0];
        let partial = &instructions[1].effects[0];
        let last = &instructions[2].effects[0];
        assert_eq!(result.status, SsaStatus::Complete);
        assert!(first.reads.is_empty());
        assert_eq!(partial.reads, first.writes);
        assert_eq!(last.reads, partial.writes);
    }

    #[test]
    fn arm32_return_reports_r0_restored_by_the_same_instruction() {
        let mut ir = function(vec![block(
            0,
            &[],
            vec![Effect::Write {
                destination: location("arm_r0", 0, 32),
                value: Value::Constant { value: 7, bits: 32 },
                zero_extend_upper: false,
            }],
        )]);
        ir.blocks[0].instructions[0]
            .effects
            .push(Effect::Arm32Return {
                target: Value::Read {
                    location: Box::new(location("arm_r14", 0, 32)),
                },
            });
        let result = build_ssa(&ir);
        let instruction = &result.blocks[0].instructions[0];
        assert_eq!(result.status, SsaStatus::Complete);
        assert_eq!(
            instruction.integer_return_register,
            Some(instruction.effects[0].writes[0])
        );
    }

    #[test]
    fn xmm_writes_read_the_prior_root_only_when_preserving_lanes() {
        let xmm_write = |root, bits, value, zero_extend_upper| Effect::Write {
            destination: location(root, 0, bits),
            value,
            zero_extend_upper,
        };
        let xmm_read = |root, bits| Value::Read {
            location: Box::new(location(root, 0, bits)),
        };
        let result = build_ssa(&function(vec![block(
            0,
            &[],
            vec![
                xmm_write(
                    "xmm0",
                    128,
                    Value::Constant {
                        value: 0,
                        bits: 128,
                    },
                    false,
                ),
                xmm_write("xmm0", 32, xmm_read("xmm1", 32), false),
                xmm_write("xmm2", 128, xmm_read("xmm0", 128), false),
                xmm_write("xmm2", 64, xmm_read("xmm1", 64), true),
            ],
        )]));
        assert_eq!(result.status, SsaStatus::Complete);
        let instructions = &result.blocks[0].instructions;
        let full = &instructions[0].effects[0];
        let partial = &instructions[1].effects[0];
        let copy = &instructions[2].effects[0];
        let cleared_upper = &instructions[3].effects[0];
        assert!(full.reads.is_empty());
        assert_eq!(partial.reads.len(), 2);
        assert!(partial.reads.contains(&full.writes[0]));
        assert_eq!(cleared_upper.reads.len(), 1);
        assert!(partial.reads.contains(&cleared_upper.reads[0]));
        assert_eq!(copy.reads, partial.writes);
        assert_eq!(
            result.definitions[cleared_upper.reads[0] as usize].variable,
            register("xmm1")
        );
    }

    #[test]
    fn instruction_effects_read_pre_instruction_state() {
        let mut body = block(0, &[], vec![write("rax", constant(1))]);
        body.instructions[0].effects.push(write("rcx", read("rax")));
        let result = build_ssa(&function(vec![body]));
        let effects = &result.blocks[0].instructions[0].effects;
        assert_ne!(effects[1].reads, effects[0].writes);
        assert_eq!(
            result.definitions[effects[1].reads[0] as usize].origin,
            DefinitionOrigin::LiveIn
        );
    }

    #[test]
    fn x86_bit_and_multiply_effects_read_pre_state_and_define_tuples() {
        use crate::ir::{X86BitCountOp, X86BitUpdate};

        let result = build_ssa(&function(vec![block(
            0,
            &[],
            vec![
                Effect::X86BitTest {
                    target: location("rax", 0, 16),
                    index: Value::Read {
                        location: Box::new(location("rax", 0, 16)),
                    },
                    update: Some(X86BitUpdate::Complement),
                    bits: 16,
                },
                Effect::X86BitCount {
                    op: X86BitCountOp::ForwardScan,
                    destination: RegisterSlice {
                        root: "rax".into(),
                        low_bit: 0,
                        bits: 16,
                    },
                    source: Value::Read {
                        location: Box::new(location("rcx", 0, 16)),
                    },
                },
                Effect::X86WideMultiply {
                    multiplier: Value::Read {
                        location: Box::new(location("rax", 0, 8)),
                    },
                    bits: 8,
                    signed: false,
                },
                Effect::X86WideMultiply {
                    multiplier: constant(9),
                    bits: 16,
                    signed: true,
                },
                Effect::X86WideMultiply {
                    multiplier: constant(9),
                    bits: 32,
                    signed: false,
                },
            ],
        )]));
        assert_eq!(result.status, SsaStatus::Complete);
        let effects: Vec<_> = result.blocks[0]
            .instructions
            .iter()
            .map(|i| &i.effects[0])
            .collect();
        let variables = |ids: &[DefinitionId]| {
            ids.iter()
                .map(|&id| &result.definitions[id as usize].variable)
                .collect::<Vec<_>>()
        };
        let rax = register("rax");
        let rcx = register("rcx");
        let rdx = register("rdx");
        assert_eq!(variables(&effects[0].reads), [&rax, &Variable::Flags]);
        assert_eq!(variables(&effects[0].writes), [&rax, &Variable::Flags]);
        assert_eq!(variables(&effects[1].reads), [&rax, &rcx]);
        assert!(effects[1].reads.contains(&effects[0].writes[0]));
        assert_eq!(effects[2].reads, [effects[1].writes[0]]);
        assert_eq!(variables(&effects[2].writes), [&rax, &Variable::Flags]);
        assert_eq!(variables(&effects[3].reads), [&rax, &rdx]);
        assert_eq!(
            variables(&effects[3].writes),
            [&rax, &rdx, &Variable::Flags]
        );
        assert_eq!(effects[4].reads, [effects[3].writes[0]]);
    }

    #[test]
    fn select_reads_both_inputs_and_the_architecture_flags() {
        for (condition, flag_state) in [
            (SelectCondition::X86 { code: "e".into() }, Variable::Flags),
            (SelectCondition::Aarch64 { code: 0 }, Variable::Nzcv),
        ] {
            let address = EffectiveAddress::from(EffectiveAddressParts {
                segment: None,
                linear_bits: None,
                base: None,
                index: None,
                index_signed: false,
                scale: 1,
                displacement: 0,
                address_bits: 64,
                absolute: Some(0x1000),
            });
            let effect = write(
                "dst",
                Value::Select {
                    condition,
                    when_true: Box::new(Value::Read {
                        location: Box::new(Location::Memory { address, bits: 64 }),
                    }),
                    when_false: Box::new(read("dst")),
                    bits: 64,
                },
            );
            let mut remaining_nodes = MAX_EXPRESSION_NODES;
            let access =
                effect_access(&effect, &mut remaining_nodes, crate::ir::IR_SCHEMA_VERSION).unwrap();
            assert_eq!(
                access.reads,
                [flag_state, Variable::Memory, register("dst")].into()
            );
            assert_eq!(access.writes.as_slice(), [register("dst")]);
        }
    }

    #[test]
    fn r5900_select_records_its_gpr_dependency_without_flags() {
        let effect = |register| {
            write(
                "r5900_r4",
                Value::Select {
                    condition: SelectCondition::R5900 {
                        register,
                        nonzero: true,
                    },
                    when_true: Box::new(read("r5900_r5")),
                    when_false: Box::new(read("r5900_r4")),
                    bits: 64,
                },
            )
        };
        for condition_register in [0, 4, 31] {
            let mut remaining_nodes = MAX_EXPRESSION_NODES;
            let access = effect_access(
                &effect(condition_register),
                &mut remaining_nodes,
                crate::ir::IR_SCHEMA_VERSION,
            )
            .unwrap();
            let mut expected = BTreeSet::from([register("r5900_r4"), register("r5900_r5")]);
            if condition_register == 31 {
                expected.insert(register("r5900_r31"));
            }
            assert_eq!(access.reads, expected);
            assert_eq!(access.writes.as_slice(), [register("r5900_r4")]);
        }
        let mut remaining_nodes = MAX_EXPRESSION_NODES;
        assert!(matches!(
            effect_access(
                &effect(32),
                &mut remaining_nodes,
                crate::ir::IR_SCHEMA_VERSION
            ),
            Err(SsaIssue::SourceSchema)
        ));
    }

    #[test]
    fn diamond_uses_predecessor_specific_phi_inputs() {
        let result = build_ssa(&function(vec![
            block(3, &[], vec![write("rax", read("rax"))]),
            block(2, &[3], vec![write("rax", constant(2))]),
            block(0, &[1, 2], vec![]),
            block(1, &[3], vec![write("rax", constant(1))]),
        ]));
        let join = &result.blocks[3];
        let phi = join.phis[0];
        assert_eq!(join.instructions[0].effects[0].reads, [phi]);
        assert_eq!(
            result.definitions[phi as usize].origin,
            DefinitionOrigin::Phi {
                block: 3,
                inputs: vec![
                    PhiInput {
                        predecessor: Some(1),
                        definition: result.blocks[1].instructions[0].effects[0].writes[0],
                    },
                    PhiInput {
                        predecessor: Some(2),
                        definition: result.blocks[2].instructions[0].effects[0].writes[0],
                    },
                ],
            }
        );
    }

    #[test]
    fn opaque_barrier_clobbers_registers_and_memory() {
        let memory = Location::Memory {
            address: EffectiveAddress::from(EffectiveAddressParts {
                segment: None,
                linear_bits: None,
                base: None,
                index: None,
                index_signed: false,
                scale: 1,
                displacement: 0,
                address_bits: 64,
                absolute: Some(0x1000),
            }),
            bits: 64,
        };
        let result = build_ssa(&function(vec![block(
            0,
            &[],
            vec![
                write("rax", constant(1)),
                Effect::Write {
                    destination: memory.clone(),
                    value: read("rax"),
                    zero_extend_upper: false,
                },
                Effect::Opaque {
                    reason: "side effects unknown".to_owned(),
                },
                write("rcx", read("rax")),
                write(
                    "rdx",
                    Value::Read {
                        location: Box::new(memory),
                    },
                ),
            ],
        )]));
        let instructions = &result.blocks[0].instructions;
        assert_eq!(result.status, SsaStatus::Partial);
        for read in &instructions[3..] {
            let definition = read.effects[0].reads[0];
            assert!(instructions[2].clobbers.contains(&definition));
            assert_eq!(
                result.definitions[definition as usize].origin,
                DefinitionOrigin::Unknown {
                    block: 0,
                    instruction: 2,
                    preserved_low64_from: None,
                }
            );
        }
    }

    #[test]
    fn x86_call_clobbers_follow_the_selected_abi() {
        for (convention, root, bits, preserved) in [
            (CallConvention::MicrosoftX64, "rdi", 64, true),
            (CallConvention::SysvAmd64, "rdi", 64, false),
            (CallConvention::MicrosoftX64, "xmm6", 128, true),
            (CallConvention::SysvAmd64, "xmm6", 128, false),
            (CallConvention::MicrosoftX64, "xmm5", 128, false),
        ] {
            let location = location(root, 0, bits);
            let result = build_ssa(&function(vec![block(
                0,
                &[],
                vec![
                    Effect::Write {
                        destination: location.clone(),
                        value: Value::Constant {
                            value: 1,
                            bits: u16::from(bits),
                        },
                        zero_extend_upper: false,
                    },
                    Effect::AbiCall {
                        target: ControlTarget::Direct { address: 0x1000 },
                        convention,
                        link_address: None,
                        go_evidence: None,
                    },
                    Effect::Write {
                        destination: location.clone(),
                        value: Value::Read {
                            location: Box::new(location),
                        },
                        zero_extend_upper: false,
                    },
                ],
            )]));
            let instructions = &result.blocks[0].instructions;
            let after_call = instructions[2].effects[0].reads[0];
            assert_eq!(result.status, SsaStatus::Partial);
            assert!(result.issues.contains(&SsaIssue::InferredCallAbi));
            assert_eq!(instructions[0].effects[0].writes == [after_call], preserved);
            assert_eq!(instructions[1].clobbers.contains(&after_call), !preserved);
        }
    }

    #[test]
    fn aapcs64_call_keeps_only_the_preserved_half_of_nonvolatile_vectors() {
        for (root, callee_saved_low_half) in
            [("v7", false), ("v8", true), ("v15", true), ("v16", false)]
        {
            let vector = location(root, 0, 128);
            let mut ir = function(vec![block(
                0,
                &[],
                vec![
                    Effect::Write {
                        destination: vector.clone(),
                        value: Value::Constant {
                            value: 1,
                            bits: 128,
                        },
                        zero_extend_upper: false,
                    },
                    Effect::AbiCall {
                        target: ControlTarget::Direct { address: 0x1000 },
                        convention: CallConvention::Aapcs64,
                        link_address: Some(2),
                        go_evidence: None,
                    },
                    Effect::Write {
                        destination: vector.clone(),
                        value: Value::Read {
                            location: Box::new(vector),
                        },
                        zero_extend_upper: false,
                    },
                ],
            )]);
            for schema in [
                crate::ir::PE_IMPORT_IR_SCHEMA_VERSION,
                AARCH64_VECTOR_IR_SCHEMA_VERSION,
            ] {
                ir.schema_version = schema;
                let ssa = build_ssa(&ir);
                let instructions = &ssa.blocks[0].instructions;
                let before = instructions[0].effects[0].writes[0];
                let after = instructions[2].effects[0].reads[0];
                assert_ne!(before, after);
                assert!(instructions[1].clobbers.contains(&after));
                assert_eq!(
                    ssa.definitions[after as usize].origin,
                    DefinitionOrigin::Unknown {
                        block: 0,
                        instruction: 1,
                        preserved_low64_from: (schema >= AARCH64_VECTOR_IR_SCHEMA_VERSION
                            && callee_saved_low_half)
                            .then_some(before),
                    },
                    "{root} in schema {schema}"
                );
            }
        }
    }

    #[test]
    fn go_calls_clobber_ordinary_registers_and_preserve_only_fixed_state() {
        use crate::ir::{BinaryOp, FlagRule};

        let amd64 = &["rsp", "rbp", "r14", "rbx", "r12", "r13", "r15"];
        let arm64 = &[
            "sp", "x18", "x28", "x29", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26",
            "x27", "x30",
        ];
        for (convention, roots, preserved, flag, rule, link) in [
            (
                CallConvention::GoInternalAmd64,
                amd64.as_slice(),
                3,
                Variable::Flags,
                FlagRule::X86Logic,
                None,
            ),
            (
                CallConvention::GoInternalArm64,
                arm64.as_slice(),
                4,
                Variable::Nzcv,
                FlagRule::Aarch64Logic,
                Some(0x104),
            ),
            (
                CallConvention::GoUnresolved,
                amd64.as_slice(),
                0,
                Variable::Flags,
                FlagRule::X86Logic,
                None,
            ),
            (
                CallConvention::GoUnresolved,
                arm64.as_slice(),
                0,
                Variable::Nzcv,
                FlagRule::Aarch64Logic,
                Some(0x104),
            ),
        ] {
            let mut effects: Vec<_> = roots.iter().map(|root| write(root, constant(1))).collect();
            effects.push(Effect::Flags {
                op: BinaryOp::And,
                rule,
                left: constant(1),
                right: constant(2),
                bits: 64,
            });
            effects.push(Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x1000 },
                convention,
                link_address: link,
                go_evidence: None,
            });
            effects.extend(roots.iter().map(|root| write(root, read(root))));
            let result = build_ssa(&function(vec![block(0, &[], effects)]));
            let instructions = &result.blocks[0].instructions;
            let call = &instructions[roots.len() + 1];
            assert_eq!(result.status, SsaStatus::Partial);
            let issue = if convention == CallConvention::GoUnresolved {
                SsaIssue::UnresolvedCallAbi
            } else {
                SsaIssue::InferredCallAbi
            };
            assert!(result.issues.contains(&issue));
            let clobbered: Vec<_> = call
                .clobbers
                .iter()
                .map(|&id| &result.definitions[id as usize].variable)
                .collect();
            assert!(clobbered.contains(&&Variable::Memory) && clobbered.contains(&&flag));
            assert!(!result.definitions.iter().any(|definition| {
                matches!(&definition.variable, Variable::Register { root } if root.starts_with("xmm"))
            }));
            if convention == CallConvention::GoInternalAmd64 {
                let rbx_before = instructions[3].effects[0].writes[0];
                assert!(call.effects[0].reads.contains(&rbx_before));
            }
            for (index, root) in roots.iter().enumerate() {
                let after = instructions[roots.len() + 2 + index].effects[0].reads[0];
                let prior = instructions[index].effects[0].writes[0];
                if index < preserved {
                    assert_eq!(after, prior, "{convention:?}, {root}");
                } else if convention == CallConvention::GoInternalArm64 && *root == "x30" {
                    assert_eq!(call.effects[0].writes, [after]);
                    assert!(!call.clobbers.contains(&after));
                    assert_ne!(after, prior);
                } else {
                    assert!(call.clobbers.contains(&after), "{convention:?}, {root}");
                    assert_ne!(after, prior);
                }
            }
        }
    }

    #[test]
    fn entry_loop_phi_includes_external_state_and_backedge() {
        let result = build_ssa(&function(vec![block(
            0,
            &[0],
            vec![write("rax", read("rax"))],
        )]));
        let phi = result.blocks[0].phis[0];
        assert_eq!(result.blocks[0].instructions[0].effects[0].reads, [phi]);
        let DefinitionOrigin::Phi { inputs, .. } = &result.definitions[phi as usize].origin else {
            panic!("expected phi definition");
        };
        assert_eq!(inputs[0].predecessor, None);
        assert_eq!(inputs[1].predecessor, Some(0));
        assert_eq!(
            inputs[1].definition,
            result.blocks[0].instructions[0].effects[0].writes[0]
        );
    }

    fn instruction(address: u64, status: LiftStatus, effects: Vec<Effect>) -> InstructionIr {
        InstructionIr {
            address,
            size: 1,
            bytes: "90".into(),
            status,
            effects,
            pe_import: None,
        }
    }

    fn bounded_opaque(registers: &[&str], flags: bool, memory: bool) -> Effect {
        Effect::BoundedOpaque {
            reason: "not modeled".to_owned(),
            registers: registers.iter().map(|root| (*root).to_owned()).collect(),
            segment_bases: Vec::new(),
            flags,
            direction_flag: false,
            memory,
        }
    }

    fn absolute_memory(address: u64) -> Location {
        Location::Memory {
            address: EffectiveAddress::from(EffectiveAddressParts {
                segment: None,
                linear_bits: None,
                base: None,
                index: None,
                index_signed: false,
                scale: 1,
                displacement: 0,
                address_bits: 64,
                absolute: Some(address),
            }),
            bits: 64,
        }
    }

    fn straight_line(instructions: Vec<InstructionIr>) -> FunctionIr {
        let mut ir = function(vec![IrBlock {
            start: 0,
            successors: Vec::new(),
            instructions,
        }]);
        ir.status = AnalysisStatus::Partial;
        ir
    }

    #[test]
    fn bounded_opaque_clobbers_only_its_listed_state() {
        let memory = absolute_memory(0x1000);
        let ir = straight_line(vec![
            instruction(0, LiftStatus::Exact, vec![write("rax", constant(1))]),
            instruction(1, LiftStatus::Exact, vec![write("rbx", constant(2))]),
            instruction(
                2,
                LiftStatus::Exact,
                vec![Effect::Write {
                    destination: memory.clone(),
                    value: read("rax"),
                    zero_extend_upper: false,
                }],
            ),
            // XMM9 is listed but tracked nowhere in this function.
            instruction(
                3,
                LiftStatus::Opaque,
                vec![bounded_opaque(&["rbx", "xmm9"], false, false)],
            ),
            instruction(4, LiftStatus::Exact, vec![write("rcx", read("rax"))]),
            instruction(5, LiftStatus::Exact, vec![write("rdx", read("rbx"))]),
            instruction(
                6,
                LiftStatus::Exact,
                vec![write(
                    "rsi",
                    Value::Read {
                        location: Box::new(memory),
                    },
                )],
            ),
        ]);
        let result = build_ssa(&ir);
        assert_eq!(result.status, SsaStatus::Partial);
        assert!(result.issues.contains(&SsaIssue::UnmodeledInstruction));
        let instructions = &result.blocks[0].instructions;
        // RAX and memory keep the definitions made before the instruction.
        assert_eq!(
            instructions[4].effects[0].reads,
            instructions[0].effects[0].writes
        );
        assert_eq!(
            instructions[6].effects[0].reads,
            instructions[2].effects[0].writes
        );
        // RBX alone becomes unknown.
        let unknown = instructions[5].effects[0].reads[0];
        assert_eq!(instructions[3].clobbers, [unknown]);
        assert_eq!(
            result.definitions[unknown as usize].origin,
            DefinitionOrigin::Unknown {
                block: 0,
                instruction: 3,
                preserved_low64_from: None,
            }
        );
        assert_eq!(
            result.definitions[unknown as usize].variable,
            register("rbx")
        );

        // The same instruction marked with an unbounded opaque effect
        // still clobbers every tracked variable.
        let mut unbounded = ir.clone();
        unbounded.blocks[0].instructions[3]
            .effects
            .push(Effect::Opaque {
                reason: "unbounded".to_owned(),
            });
        let result = build_ssa(&unbounded);
        let instructions = &result.blocks[0].instructions;
        assert!(instructions[3].clobbers.len() > 3);
        for index in [4, 5, 6] {
            let read = instructions[index].effects[0].reads[0];
            assert!(instructions[3].clobbers.contains(&read));
        }

        // Schemas before the x86-64 core do not define the effect.
        let mut older = ir;
        older.schema_version = crate::ir::AARCH64_PACKED_FP_IR_SCHEMA_VERSION;
        let result = build_ssa(&older);
        assert_eq!(result.status, SsaStatus::Partial);
        assert!(result.issues.contains(&SsaIssue::SourceSchema));
        assert!(result.blocks.is_empty());
    }

    #[test]
    fn bounded_instruction_keeps_its_modeled_writes() {
        let ir = straight_line(vec![
            instruction(0, LiftStatus::Exact, vec![write("rbx", constant(1))]),
            instruction(1, LiftStatus::Exact, vec![write("rax", constant(60))]),
            instruction(
                2,
                LiftStatus::Partial,
                vec![
                    Effect::X86System {
                        op: X86SystemOp::Syscall,
                    },
                    bounded_opaque(&["rax", "rcx", "r11"], true, true),
                ],
            ),
            instruction(3, LiftStatus::Exact, vec![write("rdx", read("rbx"))]),
            instruction(4, LiftStatus::Exact, vec![write("rsi", read("rax"))]),
            // A modeled write wins over a bound that lists the same root.
            instruction(
                5,
                LiftStatus::Partial,
                vec![
                    write("rdi", constant(5)),
                    bounded_opaque(&["rax", "rdi"], false, false),
                ],
            ),
            instruction(6, LiftStatus::Exact, vec![write("r8", read("rdi"))]),
            instruction(7, LiftStatus::Exact, vec![write("r9", read("rax"))]),
        ]);
        let result = build_ssa(&ir);
        let instructions = &result.blocks[0].instructions;
        let origin = |id: DefinitionId| &result.definitions[id as usize].origin;
        // The system call reads its number from the prior RAX write.
        assert!(
            instructions[2].effects[0]
                .reads
                .contains(&instructions[1].effects[0].writes[0])
        );
        assert_eq!(
            instructions[3].effects[0].reads,
            instructions[0].effects[0].writes
        );
        let result_register = instructions[4].effects[0].reads[0];
        assert!(instructions[2].clobbers.contains(&result_register));
        assert!(matches!(
            origin(result_register),
            DefinitionOrigin::Unknown { instruction: 2, .. }
        ));
        // Memory, flags, RAX: RCX and R11 are tracked nowhere else.
        let clobbered: Vec<_> = instructions[2]
            .clobbers
            .iter()
            .map(|id| result.definitions[*id as usize].variable.clone())
            .collect();
        assert_eq!(clobbered, [register("rax"), Variable::Memory]);
        assert_eq!(
            instructions[6].effects[0].reads,
            instructions[5].effects[0].writes
        );
        assert_eq!(instructions[5].effects[0].writes.len(), 1);
        assert_eq!(instructions[5].clobbers.len(), 1);
        assert_eq!(instructions[7].effects[0].reads, instructions[5].clobbers);
    }

    #[test]
    fn x86_core_effects_bind_reads_and_ordered_outputs() {
        let memory = absolute_memory(0x2000);
        let slice = |root: &str, bits: u8| RegisterSlice {
            root: root.into(),
            low_bit: 0,
            bits,
        };
        let effects = vec![
            Effect::X86CompareExchange {
                destination: memory.clone(),
                source: read("rcx"),
                bits: 64,
            },
            Effect::X86CompareExchange {
                destination: location("rax", 0, 64),
                source: read("rcx"),
                bits: 64,
            },
            Effect::X86String {
                op: X86StringOp::Move,
                element_bits: 8,
                repeat: X86Repeat::Count,
            },
            Effect::X86String {
                op: X86StringOp::Scan,
                element_bits: 8,
                repeat: X86Repeat::WhileNotEqual,
            },
            Effect::X86String {
                op: X86StringOp::Load,
                element_bits: 32,
                repeat: X86Repeat::None,
            },
            Effect::X86System {
                op: X86SystemOp::Cpuid,
            },
            Effect::X86System {
                op: X86SystemOp::Rdtsc,
            },
            Effect::X86RotateCarry {
                destination: location("rbx", 0, 32),
                count: Value::Constant { value: 1, bits: 8 },
                left: true,
                bits: 32,
            },
            Effect::X86DoubleShift {
                destination: memory,
                source: read("rdx"),
                count: Box::new(Value::Constant { value: 3, bits: 8 }),
                left: false,
                bits: 64,
            },
            Effect::X86LoadAh,
            Effect::X86CountBranch {
                target: 0,
                counter: slice("rcx", 64),
                decrement: true,
                zero_flag: Some(true),
            },
            Effect::X86FlagUpdate {
                flag: crate::ir::X86Flag::Direction,
                update: crate::ir::X86BitUpdate::Set,
            },
            Effect::Flags {
                op: BinaryOp::Add,
                rule: FlagRule::X86Add,
                left: read("rax"),
                right: read("rbx"),
                bits: 64,
            },
            Effect::X86String {
                op: X86StringOp::Store,
                element_bits: 8,
                repeat: X86Repeat::None,
            },
        ];
        let result = build_ssa(&function(vec![block(0, &[], effects)]));
        assert_eq!(result.status, SsaStatus::Complete);
        let written = |index: usize| -> Vec<Variable> {
            result.blocks[0].instructions[index].effects[0]
                .writes
                .iter()
                .map(|id| result.definitions[*id as usize].variable.clone())
                .collect()
        };
        let reads = |index: usize| -> Vec<Variable> {
            result.blocks[0].instructions[index].effects[0]
                .reads
                .iter()
                .map(|id| result.definitions[*id as usize].variable.clone())
                .collect()
        };
        let flags = Variable::Flags;
        let memory = Variable::Memory;
        assert_eq!(written(0), [memory.clone(), register("rax"), flags.clone()]);
        assert_eq!(written(1), [register("rax"), flags.clone()]);
        assert_eq!(
            written(2),
            [
                register("rsi"),
                register("rdi"),
                register("rcx"),
                memory.clone()
            ]
        );
        assert_eq!(
            written(3),
            [register("rdi"), register("rcx"), flags.clone()]
        );
        assert!(reads(3).contains(&register("rax")) && reads(3).contains(&flags));
        assert_eq!(written(4), [register("rsi"), register("rax")]);
        assert_eq!(written(5), ["rax", "rbx", "rcx", "rdx"].map(register));
        assert_eq!(written(6), ["rax", "rdx"].map(register));
        assert_eq!(written(7), [register("rbx"), flags.clone()]);
        assert_eq!(written(8), [memory, flags.clone()]);
        assert_eq!(written(9), [register("rax")]);
        assert!(written(10).is_empty());
        assert_eq!(reads(10), [register("rcx"), flags.clone()]);
        // STD defines the direction flag on its own variable, so the ADD
        // flags in between do not hide it from the string store.
        assert_eq!(written(11), [Variable::DirectionFlag]);
        assert_eq!(written(12), [flags.clone()]);
        let instructions = &result.blocks[0].instructions;
        let direction = instructions[11].effects[0].writes[0];
        assert!(instructions[13].effects[0].reads.contains(&direction));
        assert!(!reads(13).contains(&flags));
        assert!(reads(2).contains(&Variable::DirectionFlag) && !reads(2).contains(&flags));

        // A repeat form that does not exist for the operation is rejected.
        let invalid = build_ssa(&function(vec![block(
            0,
            &[],
            vec![Effect::X86String {
                op: X86StringOp::Move,
                element_bits: 8,
                repeat: X86Repeat::WhileEqual,
            }],
        )]));
        assert!(invalid.issues.contains(&SsaIssue::SourceSchema));
    }
}
