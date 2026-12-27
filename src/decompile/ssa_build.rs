//! Pruned SSA construction and lowering of function IR to HIR.
//!
//! The legacy builder allocates a phi for every tracked variable at every
//! join and an unknown definition for every variable an unmodeled
//! instruction may change. This builder places a phi only where the
//! variable is live (iterated dominance frontier restricted to live-in
//! blocks) and creates an unknown value only when something reads it.
//!
//! The semantic model is the IR's: each instruction reads the state on
//! entry and its definitions become visible together on exit. An
//! instruction that cannot be represented exactly degrades by itself: it
//! becomes an opaque effect and the state it may change becomes unknown
//! from there on, while the rest of the function keeps its definitions.
//!
//! One lowering routine runs twice: first against a recorder that only
//! collects which variables each instruction reads and writes, then against
//! the renamer that emits values. The liveness the phi placement relies on
//! therefore describes exactly the reads the renamer performs.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::analysis::AnalysisStatus;
use crate::ir::{
    Aarch64Condition, Aarch64FloatOp, Aarch64PacOp, Aarch64RoundingMode, Aarch64VectorFloatOp,
    Arm32Condition, BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress, FlagRule,
    FunctionIr, InstructionIr, IrBlock, LiftStatus, Location, PowerFloatOp, RegisterSlice,
    SelectCondition, Value, X86BitUpdate, X86Flag, X86Repeat, X86StringOp, X86SystemOp,
    aarch64_vector_index, r5900_gpr_slice, supports_schema,
};
use crate::ssa::Variable;

use super::calls::ObjcArcRegister;
use super::dom::{self, DomTree};
use super::eval::{mask, right_is_count, root_bits};
use super::hir::{
    Arg, ArgLoc, Assumption, AssumptionKind, Block, BlockId, BlockKind, CallSite, Class, CondCode,
    Fate, Flag, Function, Insn, IntrinsicDef, IntrinsicId, Issue, IssueKind, MAX_ISSUES, Op, Pred,
    RetLoc, Status, Symbol, Target, Terminator, ValueId, ValueOp, Var, VarId, X86Cc,
};
use super::id_hash::{IdMap, InputMap};
use super::limits::{
    Budget, LimitHit, MAX_BLOCKS, MAX_EFFECTS, MAX_EXPRESSION_DEPTH, MAX_EXPRESSION_NODES,
    MAX_INSTRUCTIONS, MAX_VALUES, MAX_VARIABLES, Stage, WORK_BUDGET,
};
use super::liveness::{self, BitMatrix, iter_bits};
use super::origin::{AssumptionId, Basis, EMPTY_ORIGIN, InsnIx, OriginId, OriginTable};
use super::xmm_results::Sites as FloatSites;

#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub work_budget: u64,
    /// Record which definition every read resolved to. For tests.
    pub record_bindings: bool,
    /// Observe every tracked variable at every exit. For tests: it makes a
    /// wrong reaching definition of any variable visible to the evaluator.
    pub observe_all_exits: bool,
    /// Name what a call under a C convention leaves in its integer return
    /// register and in memory as results of that call, instead of leaving
    /// them unknown. Every other register the convention does not preserve
    /// stays unknown.
    pub call_results: bool,
    /// Lower an A64 conditional compare (CCMP, CCMN) to the flags it
    /// selects: the compare's flags when the condition holds on the
    /// incoming flags, else the flags of a constant compare that sets
    /// exactly the immediate NZCV (readable-structure layer). Without it
    /// the instruction is an intrinsic.
    pub aarch64_ccmp_flags: bool,
    /// An ARM32 supervisor call reads R4 to R7 and R12 besides R0 to R3
    /// (`Arm32SystemOp::more_reads`, semantic profile bit 86): the write
    /// of the call number to R7 before `svc 0` is an input of the call.
    pub arm32_svc_registers: bool,
    /// Known `$gp` constant for MIPS/R5900 images (`_gp` or `.reginfo`
    /// `ri_gp_value`), substituted for `LiveIn(r5900_r28)` so `$gp`-relative
    /// small-data loads and stores fold into direct global addresses.
    pub mips_gp: Option<u64>,
    /// GameCube/Wii DOL small-data bases `(r13, r2)` (the PowerPC profile layer),
    /// substituted for the entry values of `ppc32_r13` and `ppc32_r2` so
    /// small-data loads and stores fold into direct global addresses.
    pub power_small_data: (Option<u64>, Option<u64>),
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            work_budget: WORK_BUDGET,
            record_bindings: false,
            observe_all_exits: false,
            call_results: false,
            aarch64_ccmp_flags: false,
            arm32_svc_registers: false,
            mips_gp: None,
            power_small_data: (None, None),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildError {
    UnsupportedSchema,
    DuplicateBlock,
    MissingEntry,
    Limit(LimitHit),
    /// The two lowering passes disagreed. A bug, reported instead of
    /// emitting a wrong function.
    Internal(&'static str),
}

/// The definition a read resolved to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    Value(ValueId),
    /// The unknown that `cause` left in `var`, not created because nothing
    /// has needed it as a value: the read only lists candidate state, or
    /// copies it to another register.
    Lazy {
        cause: InsnIx,
        var: VarId,
    },
    /// An unknown merged from several paths that nothing read as a value:
    /// an index into `Bindings::dropped`. Only bindings hold this.
    Dropped(u32),
}

#[derive(Debug, Clone, Default)]
pub struct Bindings {
    /// Reads by an instruction's effects, of the state before it.
    pub reads: Vec<(InsnIx, VarId, Reach)>,
    /// Definitions an instruction's effects committed.
    pub writes: Vec<(InsnIx, VarId, Reach)>,
    /// Observations of an exit, of the state after the block's last
    /// instruction.
    pub exit_reads: Vec<(InsnIx, VarId, Reach)>,
    /// The variable and causes of each merged unknown that was removed
    /// because only candidate lists named it.
    pub dropped: Vec<(VarId, Vec<InsnIx>)>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildStats {
    pub blocks: usize,
    pub instructions: usize,
    pub variables: usize,
    pub values: usize,
    pub phis: usize,
    pub unknowns: usize,
    pub live_ins: usize,
    /// Values committed as the new definition of a variable by an effect.
    pub effect_definitions: usize,
    /// Instructions represented by an exact intrinsic over tracked state.
    pub intrinsic_effects: usize,
    pub work: u64,
}

impl BuildStats {
    /// Definitions comparable with the legacy SSA's definition list.
    pub fn definitions(&self) -> usize {
        self.phis + self.unknowns + self.live_ins + self.effect_definitions
    }
}

#[derive(Debug)]
pub struct Build {
    pub function: Function,
    pub stats: BuildStats,
    pub bindings: Option<Bindings>,
}

pub fn build(ir: &FunctionIr, options: &BuildOptions) -> Result<Build, BuildError> {
    build_with_call_contracts(ir, options, &BTreeMap::new(), &BTreeMap::new(), false, &[])
}

pub(super) fn build_with_call_contracts(
    ir: &FunctionIr,
    options: &BuildOptions,
    objc_arc_calls: &BTreeMap<u64, ObjcArcRegister>,
    darwin_stack_checks: &BTreeMap<u64, u64>,
    keeps_darwin_stack_check_x12: bool,
    callee_overwrites_preserved: &[(u64, Vec<String>)],
) -> Result<Build, BuildError> {
    build_with_float_sites(
        ir,
        options,
        objc_arc_calls,
        darwin_stack_checks,
        keeps_darwin_stack_check_x12,
        callee_overwrites_preserved,
        &NO_FLOAT_SITES,
    )
}

static NO_FLOAT_SITES: FloatSites = FloatSites::NONE;

/// XMM0 to XMM3, the floating-point argument registers of the Microsoft
/// x64 convention, by argument position.
pub(crate) const MICROSOFT_X64_FLOAT_ARGUMENTS: [&str; 4] = ["xmm0", "xmm1", "xmm2", "xmm3"];

/// The XMM argument registers a call under `convention` may list
/// (`FloatSites`): Microsoft x64's by position (semantic row 74), and
/// System V AMD64's by class, which only the floats-and-saves layer's sites
/// name at a call (`calls::sysv_float_arguments`).
pub(crate) fn float_argument_registers(
    convention: CallConvention,
) -> Option<&'static [&'static str]> {
    match convention {
        CallConvention::MicrosoftX64 => Some(&MICROSOFT_X64_FLOAT_ARGUMENTS),
        CallConvention::SysvAmd64 => Some(&super::calls::SYSV_VECTOR_ARGUMENTS),
        _ => None,
    }
}

/// D0 to D3 (S0 to S7), where the hard-float AAPCS32 returns a
/// floating-point or homogeneous floating-point aggregate result (AAPCS32
/// 6.1.2.2).
const ARM32_VFP_RESULTS: [&str; 4] = ["arm_d0", "arm_d1", "arm_d2", "arm_d3"];

/// Single-precision floating-point argument registers of PS2 R5900 EABI64 (`$f12-$f19`).
pub(crate) const R5900_FLOAT_ARGUMENTS: [&str; 8] = [
    "r5900_f12",
    "r5900_f13",
    "r5900_f14",
    "r5900_f15",
    "r5900_f16",
    "r5900_f17",
    "r5900_f18",
    "r5900_f19",
];

/// Floating-point argument registers of PowerPC SysV / GameCube-Wii EABI (`f1-f8`).
pub(crate) const POWER_FLOAT_ARGUMENTS: [&str; 8] = [
    "ppc_f1", "ppc_f2", "ppc_f3", "ppc_f4", "ppc_f5", "ppc_f6", "ppc_f7", "ppc_f8",
];

/// The vector argument registers of the Xbox 360 that are looked at. They
/// use up no integer register.
const XBOX_VECTOR_ARGUMENTS: [&str; 7] = [
    "ppc_v1", "ppc_v2", "ppc_v3", "ppc_v4", "ppc_v5", "ppc_v6", "ppc_v7",
];

pub(crate) fn console_vector_arguments(convention: CallConvention) -> &'static [&'static str] {
    match convention {
        CallConvention::Xbox360 => &XBOX_VECTOR_ARGUMENTS,
        _ => &[],
    }
}

pub(crate) fn console_float_arguments(
    convention: CallConvention,
    schema_version: u32,
) -> &'static [&'static str] {
    match convention {
        CallConvention::R5900Eabi64 => &R5900_FLOAT_ARGUMENTS,
        CallConvention::Ppc32Sysv
        | CallConvention::Ppc64ElfV1
        | CallConvention::Ppc64ElfV2
        | CallConvention::Xbox360
            if schema_version >= crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION =>
        {
            &POWER_FLOAT_ARGUMENTS
        }
        _ => &[],
    }
}

/// [`build_with_call_contracts`] that also observes the floating-point
/// values of `float_sites` (semantic row 74, `xmm_results`): the listed
/// XMM registers are candidate arguments of a Microsoft x64 call there,
/// and XMM0 is observed at the listed returns.
pub(super) fn build_with_float_sites(
    ir: &FunctionIr,
    options: &BuildOptions,
    objc_arc_calls: &BTreeMap<u64, ObjcArcRegister>,
    darwin_stack_checks: &BTreeMap<u64, u64>,
    keeps_darwin_stack_check_x12: bool,
    callee_overwrites_preserved: &[(u64, Vec<String>)],
    float_sites: &FloatSites,
) -> Result<Build, BuildError> {
    if !supports_schema(ir.schema_version) {
        return Err(BuildError::UnsupportedSchema);
    }
    let mut budget = Budget::new(options.work_budget);
    let cfg = Cfg::build(ir, &mut budget).map_err(stop_error)?;
    let mut builder = Builder::new(
        ir,
        options,
        cfg,
        budget,
        objc_arc_calls,
        darwin_stack_checks,
        keeps_darwin_stack_check_x12,
        callee_overwrites_preserved,
    );
    builder.float_sites = float_sites;
    builder.collect().map_err(stop_error)?;
    builder.solve().map_err(BuildError::Limit)?;
    builder.place_phis().map_err(BuildError::Limit)?;
    builder.rename().map_err(stop_error)?;
    builder.finish().map_err(BuildError::Limit)
}

fn stop_error(stop: Stop) -> BuildError {
    match stop {
        Stop::Malformed => BuildError::Internal("malformed effect escaped its instruction"),
        Stop::Limit(limit) => BuildError::Limit(limit),
        Stop::Failed(error) => error,
        Stop::Internal(what) => BuildError::Internal(what),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// The effect violates the IR's invariants. Its instruction is opaque.
    Malformed,
    Limit(LimitHit),
    Failed(BuildError),
    Internal(&'static str),
}

impl From<LimitHit> for Stop {
    fn from(limit: LimitHit) -> Self {
        Self::Limit(limit)
    }
}

/// How an instruction leaves state the IR does not model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unknowns {
    None,
    /// Unknowns are confined to the listed opaque clobbers or to a
    /// validated partial intrinsic's own result.
    Bounded,
    /// What the convention does not preserve.
    Call(CallConvention),
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Control {
    None,
    Jump(u64),
    Conditional(u64),
    Indirect,
    Return,
    Trap,
    Multiple,
}

fn control_of(instruction: &InstructionIr) -> Control {
    let mut control = Control::None;
    for effect in &instruction.effects {
        let next = match effect {
            Effect::Branch {
                target: ControlTarget::Direct { address },
                condition: None,
            } => Control::Jump(*address),
            Effect::Branch {
                target: ControlTarget::Direct { address },
                condition: Some(_),
            } => Control::Conditional(*address),
            Effect::Branch {
                target: ControlTarget::Indirect { .. },
                condition: None,
            } => Control::Indirect,
            // A conditional indirect branch has no modeled continuation.
            Effect::Branch { .. } => Control::Multiple,
            Effect::Aarch64Branch { target, .. }
            | Effect::Arm32Branch { target, .. }
            | Effect::MipsBranch { target, .. }
            | Effect::RiscvBranch { target, .. }
            | Effect::X86CountBranch { target, .. } => Control::Conditional(*target),
            Effect::Return { .. }
            | Effect::RegisterReturn { .. }
            | Effect::Arm32Return { .. }
            | Effect::MipsReturn { .. } => Control::Return,
            Effect::X86System {
                op: X86SystemOp::UndefinedOpcode | X86SystemOp::FastFail,
            }
            | Effect::Aarch64Trap { .. } => Control::Trap,
            _ => continue,
        };
        control = if control == Control::None {
            next
        } else {
            Control::Multiple
        };
    }
    control
}

/// The bounded effect of a profiling call of ARM32 code compiled with
/// `-pg` (`ir::ARM32_PROFILING_CLOBBER`, semantic profile bit 97): the
/// registers it lists are unknown after the call as a rule of the call,
/// which is modeled, so it is no opaque statement and no issue.
fn profiling_clobber(effect: &Effect) -> bool {
    matches!(
        effect,
        Effect::BoundedOpaque {
            reason,
            segment_bases,
            flags: false,
            direction_flag: false,
            memory: false,
            ..
        } if reason == crate::ir::ARM32_PROFILING_CLOBBER && segment_bases.is_empty()
    )
}

fn unknowns_of(instruction: &InstructionIr, schema_version: u32) -> Unknowns {
    if crate::ir::mips_o32_delay_call(instruction) {
        return Unknowns::Call(CallConvention::MipsO32);
    }
    let effects = instruction.effects.as_slice();
    let any = |test: fn(&Effect) -> bool| effects.iter().any(test);
    if any(|effect| {
        matches!(
            effect,
            Effect::Opaque { .. } | Effect::Call { .. } | Effect::Aarch64LoadTag { .. }
        )
    }) {
        // Only a matching, singleton, partial LDG has an explicit result
        // and no extra clobbers. Reject mixed lists here, before the call
        // and bounded clobber rules, regardless of the order of effects.
        return if schema_version >= crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION
            && crate::ir::aarch64_ldg_partial(instruction)
        {
            Unknowns::Bounded
        } else {
            Unknowns::All
        };
    }
    if let [Effect::AbiCall { convention, .. }] = effects {
        return if *convention == CallConvention::MipsO32 {
            Unknowns::All
        } else {
            Unknowns::Call(*convention)
        };
    }
    // A call followed by the registers its callee hands back (see
    // `crate::callee_effects`).
    if let Some(convention) = crate::callee_effects::kept_call(effects) {
        return Unknowns::Call(convention);
    }
    // An authenticated call (IR schema 33): the target check writes nothing.
    if let [checks @ .., Effect::AbiCall { convention, .. }] = effects
        && *convention != CallConvention::MipsO32
        && checks.iter().all(|effect| {
            matches!(
                effect,
                Effect::Aarch64PointerAuth {
                    destination: None,
                    ..
                }
            )
        })
    {
        return Unknowns::Call(*convention);
    }
    if any(|effect| matches!(effect, Effect::AbiCall { .. })) {
        return Unknowns::All;
    }
    if any(|effect| matches!(effect, Effect::BoundedOpaque { .. })) {
        return Unknowns::Bounded;
    }
    if instruction.status != LiftStatus::Exact
        && !crate::ir::mips_divide_partial(instruction)
        && !crate::ir::r5900_float_memory_partial(instruction)
        && !crate::ir::r5900_scalar_memory_partial(instruction)
        && !crate::ir::power_defined_domain_partial(instruction)
        && !crate::ir::power_paired_memory_partial(instruction)
        && !crate::mips64_ir::defined_domain_partial(instruction)
        && !crate::m68k_ir::defined_domain_partial(instruction)
        && !crate::ir::r5900_defined_domain_partial(instruction)
    {
        return Unknowns::All;
    }
    Unknowns::None
}

#[test]
fn only_a_matching_partial_ldg_bounds_the_unknown_tag() {
    let x = |n| RegisterSlice {
        root: crate::ir::aarch64_x(n),
        low_bit: 0,
        bits: 64,
    };
    let tag = Effect::Aarch64LoadTag {
        base: x(1),
        offset: 16,
        destination: Some(x(0)),
    };
    let valid = InstructionIr {
        address: 0x1000,
        size: 4,
        bytes: "201060d9".into(), // ldg x0, [x1, #16]
        status: LiftStatus::Partial,
        effects: vec![tag.clone()],
        pe_import: None,
    };
    assert_eq!(
        unknowns_of(&valid, crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION),
        Unknowns::Bounded
    );
    let bounded = Effect::BoundedOpaque {
        reason: "unrelated clobber".into(),
        registers: vec!["x2".into()],
        segment_bases: vec![],
        flags: false,
        direction_flag: false,
        memory: false,
    };
    let mut other = valid.clone();
    other.effects = vec![bounded.clone()];
    assert_eq!(
        unknowns_of(&other, crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION),
        Unknowns::Bounded
    );
    for neighbor in [bounded, Effect::Nop, tag.clone()] {
        for status in [LiftStatus::Partial, LiftStatus::Exact] {
            other.status = status;
            other.effects = vec![neighbor.clone(), tag.clone()];
            assert_eq!(
                unknowns_of(&other, crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION),
                Unknowns::All
            );
            other.effects.reverse();
            assert_eq!(
                unknowns_of(&other, crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION),
                Unknowns::All
            );
        }
    }
    for mutate in [
        (|i: &mut InstructionIr| i.status = LiftStatus::Exact) as fn(&mut InstructionIr),
        |i| i.status = LiftStatus::Opaque,
        |i| i.address += 1,
        |i| i.size = 8,
        |i| i.bytes = "201060".into(),
        |i| i.bytes = "201460d9".into(), // neighboring opcode
        |i| i.bytes = "200060d9".into(), // different displacement
        |i| i.bytes = "401060d9".into(), // different base
        |i| i.bytes = "3f1060d9".into(), // discarded result
    ] {
        let mut malformed = valid.clone();
        mutate(&mut malformed);
        assert_eq!(
            unknowns_of(&malformed, crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION),
            Unknowns::All
        );
    }
}

/// A run of instructions of one IR block that ends at its first
/// instruction with a control effect, or at the end of the block.
#[derive(Debug, Clone)]
struct Segment {
    ir_block: u32,
    first: u32,
    end: u32,
    start: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NodeExit {
    /// To a node, or out of the recovered blocks to an address.
    Jump {
        node: Option<u32>,
        address: u64,
    },
    Conditional {
        taken: u32,
        fall: u32,
    },
    Indirect {
        targets: Vec<u32>,
    },
    Unresolved {
        targets: Vec<u32>,
    },
    Return,
    Trap,
    /// A stub for an address outside the recovered blocks.
    Leave {
        address: u64,
    },
}

#[derive(Debug, Clone)]
struct Node {
    kind: BlockKind,
    segment: Option<u32>,
    start: u64,
    exit: NodeExit,
    successors: dom::Edges,
}

struct Cfg {
    segments: Vec<Segment>,
    /// Reachable nodes in reverse postorder: these are the HIR blocks.
    nodes: Vec<Node>,
    successors: Vec<dom::Edges>,
    predecessors: Vec<dom::Edges>,
    tree: DomTree,
    missing_successor: bool,
    /// Start addresses of segments no path from the entry reaches.
    unreachable: Vec<u64>,
}

impl Cfg {
    fn build(ir: &FunctionIr, budget: &mut Budget) -> Result<Self, Stop> {
        budget.enter(Stage::Cfg);
        if ir.blocks.len() > MAX_BLOCKS {
            return Err(budget.limit().into());
        }
        // Block addresses come from the input: a randomly seeded hasher.
        let mut starts = InputMap::with_capacity_and_hasher(ir.blocks.len(), Default::default());
        let mut segments = Vec::new();
        let mut instructions = 0usize;
        let mut effects = 0usize;
        for (index, block) in ir.blocks.iter().enumerate() {
            if starts.insert(block.start, segments.len() as u32).is_some() {
                return Err(Stop::Failed(BuildError::DuplicateBlock));
            }
            instructions += block.instructions.len();
            if instructions > MAX_INSTRUCTIONS {
                return Err(budget.limit().into());
            }
            let mut first = 0;
            for (position, instruction) in block.instructions.iter().enumerate() {
                budget.spend(1)?;
                effects += instruction.effects.len();
                if effects > MAX_EFFECTS {
                    return Err(budget.limit().into());
                }
                if position + 1 < block.instructions.len()
                    && control_of(instruction) != Control::None
                {
                    segments.push(Segment {
                        ir_block: index as u32,
                        first: first as u32,
                        end: position as u32 + 1,
                        start: block.instructions[first].address,
                    });
                    first = position + 1;
                }
            }
            segments.push(Segment {
                ir_block: index as u32,
                first: first as u32,
                end: block.instructions.len() as u32,
                start: block
                    .instructions
                    .get(first)
                    .map_or(block.start, |instruction| instruction.address),
            });
            // The first segment of a block answers to the block's address.
            let head = starts[&block.start] as usize;
            segments[head].start = block.start;
            if segments.len() > MAX_BLOCKS {
                return Err(budget.limit().into());
            }
        }
        let Some(&entry) = starts.get(&ir.entry) else {
            return Err(Stop::Failed(BuildError::MissingEntry));
        };

        // Nodes: one per segment, then a stub per edge that leaves the
        // recovered blocks, then an entry stub when the entry is a target.
        let mut nodes: Vec<Node> = Vec::with_capacity(segments.len() + 1);
        let mut stubs: Vec<Node> = Vec::new();
        let segment_count = segments.len() as u32;
        let mut missing_successor = false;
        for (index, segment) in segments.iter().enumerate() {
            let block = &ir.blocks[segment.ir_block as usize];
            let last_of_block = segment.end as usize == block.instructions.len();
            let last = (segment.end > segment.first)
                .then(|| &block.instructions[segment.end as usize - 1]);
            let control = last.map_or(Control::None, control_of);
            let mut recorded: smallvec::SmallVec<[u64; 4]> =
                smallvec::SmallVec::from_slice(&block.successors);
            recorded.sort_unstable();
            recorded.dedup();
            budget.spend(recorded.len() as u64 + 1)?;
            let stub = |address: u64, stubs: &mut Vec<Node>| {
                let node = segment_count + stubs.len() as u32;
                stubs.push(Node {
                    kind: BlockKind::Leave,
                    segment: None,
                    start: address,
                    exit: NodeExit::Leave { address },
                    successors: dom::Edges::new(),
                });
                node
            };
            let known = |targets: &[u64]| -> Vec<u32> {
                targets
                    .iter()
                    .filter_map(|target| starts.get(target).copied())
                    .collect()
            };
            // A destination decoded from an effect is an edge of the
            // function only when the graph recorded it as a successor of
            // the block. The end of a block must in turn account for every
            // recorded successor.
            let resolve = |address: u64| -> Option<u32> {
                recorded
                    .contains(&address)
                    .then(|| starts.get(&address).copied())
                    .flatten()
            };
            let explained =
                |derived: &[u64]| recorded.iter().all(|target| derived.contains(target));
            let exit = match control {
                Control::None if last_of_block => {
                    // A call the graph records without a successor is one
                    // its evidence says does not return.
                    // So is a Linux `exit`, `exit_group` or `rt_sigreturn`
                    // call (profile bit 59), and a Darwin `exit` call
                    // (profile bit 64).
                    let trap = last.is_some_and(|instruction| {
                        instruction.effects.iter().any(|effect| {
                            matches!(
                                effect,
                                Effect::X86System {
                                    op: X86SystemOp::Breakpoint | X86SystemOp::Halt
                                } | Effect::Call { .. }
                                    | Effect::AbiCall { .. }
                            ) || matches!(
                                effect,
                                Effect::Aarch64System {
                                    op: crate::ir::Aarch64SystemOp::SupervisorCall,
                                    name,
                                    ..
                                } if crate::ir::is_linux_exit_call(name) || name == "darwin_exit"
                            )
                        })
                    });
                    match recorded.as_slice() {
                        [] if trap => NodeExit::Trap,
                        [next] => NodeExit::Jump {
                            node: starts.get(next).copied(),
                            address: *next,
                        },
                        _ => NodeExit::Unresolved {
                            targets: known(&recorded),
                        },
                    }
                }
                // A cut segment always ends in a control effect.
                Control::None => NodeExit::Unresolved {
                    targets: Vec::new(),
                },
                Control::Jump(address) if !last_of_block || explained(&[address]) => {
                    NodeExit::Jump {
                        node: resolve(address),
                        address,
                    }
                }
                Control::Conditional(address) => {
                    let next = last.map_or(0, |instruction| {
                        // A MIPS/R5900 branch-likely targets its own delay slot
                        // at `pc + 4` when taken and skips to `pc + 8` when not
                        // taken.
                        let step = if instruction.size == 4
                            && instruction.address.wrapping_add(4) == address
                            && instruction
                                .effects
                                .iter()
                                .any(|effect| matches!(effect, Effect::MipsBranch { .. }))
                            && !instruction
                                .effects
                                .iter()
                                .any(|effect| matches!(effect, Effect::MipsDelaySlot { .. }))
                        {
                            8
                        } else {
                            u64::from(instruction.size)
                        };
                        instruction.address.wrapping_add(step)
                    });
                    if last_of_block && !explained(&[address, next]) {
                        NodeExit::Unresolved {
                            targets: known(&recorded),
                        }
                    } else {
                        let taken = match resolve(address) {
                            Some(node) => node,
                            None => stub(address, &mut stubs),
                        };
                        let fall = if !last_of_block {
                            index as u32 + 1
                        } else {
                            match resolve(next) {
                                Some(node) => node,
                                None => stub(next, &mut stubs),
                            }
                        };
                        NodeExit::Conditional { taken, fall }
                    }
                }
                Control::Indirect => NodeExit::Indirect {
                    targets: if last_of_block {
                        known(&recorded)
                    } else {
                        Vec::new()
                    },
                },
                Control::Return if !last_of_block || recorded.is_empty() => NodeExit::Return,
                Control::Trap if !last_of_block || recorded.is_empty() => NodeExit::Trap,
                // The last instruction does not explain every recorded
                // successor, or has more than one control effect.
                _ if last_of_block => NodeExit::Unresolved {
                    targets: known(&recorded),
                },
                _ => NodeExit::Unresolved {
                    targets: Vec::new(),
                },
            };
            if last_of_block && recorded.iter().any(|target| !starts.contains_key(target)) {
                missing_successor = true;
            }
            let successors = exit_edges(&exit);
            nodes.push(Node {
                kind: BlockKind::Code,
                segment: Some(index as u32),
                start: segment.start,
                exit,
                successors,
            });
            if nodes.len() + stubs.len() + 1 > MAX_BLOCKS {
                return Err(budget.limit().into());
            }
        }
        missing_successor |= !stubs.is_empty()
            || nodes
                .iter()
                .any(|node| matches!(node.exit, NodeExit::Jump { node: None, .. }));
        nodes.append(&mut stubs);
        let mut root = entry;
        if nodes.iter().any(|node| node.successors.contains(&entry)) {
            root = nodes.len() as u32;
            nodes.push(Node {
                kind: BlockKind::EntryStub,
                segment: None,
                start: ir.entry,
                exit: NodeExit::Jump {
                    node: Some(entry),
                    address: ir.entry,
                },
                successors: smallvec::smallvec![entry],
            });
        }

        // Number the reachable nodes in reverse postorder.
        budget.enter(Stage::Dominators);
        let order =
            dom::reverse_postorder_by(nodes.len(), |node| &nodes[node].successors, root, budget)?;
        let mut renumber = vec![dom::NONE; nodes.len()];
        for (position, &node) in order.iter().enumerate() {
            renumber[node as usize] = position as u32;
        }
        let unreachable = segments
            .iter()
            .enumerate()
            .filter(|(index, _)| renumber[*index] == dom::NONE)
            .map(|(_, segment)| segment.start)
            .collect();
        let map = |node: u32| renumber[node as usize];
        let mut reachable = Vec::with_capacity(order.len());
        for &old in &order {
            let mut node = nodes[old as usize].clone();
            node.exit = match node.exit {
                NodeExit::Jump { node, address } => NodeExit::Jump {
                    node: node.map(map),
                    address,
                },
                NodeExit::Conditional { taken, fall } => NodeExit::Conditional {
                    taken: map(taken),
                    fall: map(fall),
                },
                NodeExit::Indirect { targets } => NodeExit::Indirect {
                    targets: targets.into_iter().map(map).collect(),
                },
                NodeExit::Unresolved { targets } => NodeExit::Unresolved {
                    targets: targets.into_iter().map(map).collect(),
                },
                other => other,
            };
            node.successors = exit_edges(&node.exit);
            reachable.push(node);
        }
        let successors: Vec<dom::Edges> = reachable
            .iter()
            .map(|node| node.successors.clone())
            .collect();
        let mut predecessors = vec![dom::Edges::new(); reachable.len()];
        for (node, edges) in successors.iter().enumerate() {
            for &target in edges {
                predecessors[target as usize].push(node as u32);
            }
        }
        let tree = dom::dominators_from(&successors, &predecessors, 0, budget)?;
        if tree.rpo.len() != reachable.len() {
            return Err(Stop::Internal("renumbered graph has unreachable nodes"));
        }
        Ok(Self {
            segments,
            nodes: reachable,
            successors,
            predecessors,
            tree,
            missing_successor,
            unreachable,
        })
    }
}

/// Distinct successors in terminator order.
fn exit_successors(exit: &NodeExit) -> Vec<u32> {
    exit_edges(exit).to_vec()
}

/// [`exit_successors`], inline.
fn exit_edges(exit: &NodeExit) -> dom::Edges {
    let mut result = dom::Edges::new();
    let mut add = |node: u32| {
        if !result.contains(&node) {
            result.push(node);
        }
    };
    match exit {
        NodeExit::Jump { node, .. } => node.iter().copied().for_each(&mut add),
        NodeExit::Conditional { taken, fall } => {
            add(*taken);
            add(*fall);
        }
        NodeExit::Indirect { targets } | NodeExit::Unresolved { targets } => {
            targets.iter().copied().for_each(&mut add);
        }
        NodeExit::Return | NodeExit::Trap | NodeExit::Leave { .. } => {}
    }
    result
}

/// A value handle the lowering passes around: its identity and type.
#[derive(Debug, Clone, Copy)]
struct Val {
    id: ValueId,
    bits: u16,
    class: Class,
}

#[derive(Debug, Default)]
struct ControlValues {
    condition: Option<Val>,
    indirect: Option<Val>,
    return_target: Option<Val>,
    stack_pop_bytes: u16,
}

/// Where the lowering sends its reads, writes and values.
trait Sink {
    /// Only the builder keeps the intrinsic's operand values and definition.
    /// The recorder still accounts for each read, write and emitted value.
    const KEEPS_INTRINSICS: bool;

    fn var(&mut self, variable: &Variable) -> Result<VarId, Stop>;
    fn register(&mut self, root: &str) -> Result<VarId, Stop>;
    fn read(&mut self, var: VarId) -> Result<Val, Stop>;
    /// Read after the MIPS-I slot, before transferring to the callee.
    fn read_after_slot(&mut self, var: VarId) -> Result<Val, Stop>;
    /// Read a candidate: `None` when the variable holds an unknown that
    /// nothing else has needed.
    fn peek(&mut self, var: VarId) -> Result<Option<Val>, Stop>;
    fn emit(&mut self, op: Op, bits: u16, class: Class, basis: Basis) -> Result<Val, Stop>;
    fn constant(&mut self, value: u128, bits: u16) -> Result<Val, Stop>;
    fn write(&mut self, var: VarId, value: Val) -> Result<(), Stop>;
    /// Stage `target = source` for two variables of one type. An unknown
    /// that nothing has needed stays uncreated.
    fn copy(&mut self, target: VarId, source: VarId) -> Result<(), Stop>;
    /// Stage a store of effect number `effect` of the current instruction.
    fn defer_store(&mut self, effect: usize, address: Val, value: Val) -> Result<(), Stop>;
    /// Emit the staged stores, in order, as one new memory state.
    fn flush_stores(&mut self) -> Result<(), Stop>;
    /// Candidate argument registers of a call under a convention.
    fn call_args(&mut self, convention: CallConvention) -> Result<Vec<Arg>, Stop>;
    fn intrinsic(&mut self, def: impl FnOnce() -> IntrinsicDef) -> IntrinsicId;
    fn symbol(&mut self, text: &str) -> Symbol;
    fn assumption(&mut self, kind: AssumptionKind) -> AssumptionId;
    fn issue(&mut self, kind: IssueKind);
    fn note_intrinsic_effect(&mut self) {}
}

fn var_type(variable: &Variable) -> (u16, Class) {
    match variable {
        Variable::Register { root } => (root_bits(root), Class::Int),
        Variable::SegmentBase { .. } => (64, Class::Int),
        Variable::Flags | Variable::Nzcv => (0, Class::Flags),
        Variable::Memory => (0, Class::Mem),
        Variable::DirectionFlag => (1, Class::Int),
    }
}

fn register(root: &str) -> Variable {
    Variable::Register { root: root.into() }
}

fn is_go_internal(convention: CallConvention) -> bool {
    matches!(
        convention,
        CallConvention::GoInternalAmd64 | CallConvention::GoInternalArm64
    )
}

/// The roots of a write that copies one whole register to another of the
/// same width.
fn whole_register_copy<'a>(
    destination: &'a Location,
    value: &'a Value,
) -> Option<(&'a str, &'a str)> {
    let whole = |slice: &RegisterSlice| {
        slice.low_bit == 0 && u16::from(slice.bits) == u16::from(slice.root_bits())
    };
    let Location::Register { slice: target } = destination else {
        return None;
    };
    let Value::Read { location } = value else {
        return None;
    };
    let Location::Register { slice: source } = location.as_ref() else {
        return None;
    };
    (whole(target) && whole(source) && target.bits == source.bits)
        .then_some((target.root.as_str(), source.root.as_str()))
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

struct Lower<'s, S: Sink> {
    sink: &'s mut S,
    nodes: usize,
    effect_index: usize,
    /// The register an authenticated branch, call or return of this
    /// instruction checked (IR schema 33), with the authenticated value
    /// the transfer continues to.
    authenticated: Option<(String, Val)>,
    objc_arc_call: Option<ObjcArcRegister>,
    darwin_stack_check: Option<u64>,
    /// `BuildOptions::aarch64_ccmp_flags`.
    ccmp_flags: bool,
    /// `BuildOptions::arm32_svc_registers`.
    svc_registers: bool,
}

/// An add or subtract of two constants at `bits` whose A64 flags are
/// exactly `nzcv` (N 8, Z 4, C 2, V 1), when one exists: every value but
/// those with both N and Z set.
fn constant_nzcv(nzcv: u8, bits: u16) -> Option<(BinaryOp, u128, u128)> {
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let sign = 1u128 << (bits - 1);
    let candidates = [0, 1, mask, sign, sign - 1];
    for op in [BinaryOp::Subtract, BinaryOp::Add] {
        for &a in &candidates {
            for &b in &candidates {
                let (result, carry, overflow) = match op {
                    BinaryOp::Add => {
                        let sum = a + b;
                        let result = sum & mask;
                        let overflow = (a & sign) == (b & sign) && (result & sign) != (a & sign);
                        (result, sum > mask, overflow)
                    }
                    _ => {
                        let result = a.wrapping_sub(b) & mask;
                        let overflow = (a & sign) != (b & sign) && (result & sign) != (a & sign);
                        (result, a >= b, overflow)
                    }
                };
                let flags = u8::from(result & sign != 0) << 3
                    | u8::from(result == 0) << 2
                    | u8::from(carry) << 1
                    | u8::from(overflow);
                if flags == nzcv {
                    return Some((op, a, b));
                }
            }
        }
    }
    None
}

impl<S: Sink> Lower<'_, S> {
    /// CCMP or CCMN as the flags it selects (`BuildOptions::
    /// aarch64_ccmp_flags`): reads the two operands and NZCV, writes NZCV,
    /// as the intrinsic does. A fallback no compare sets (N and Z both)
    /// keeps the intrinsic.
    #[allow(clippy::too_many_arguments)]
    fn conditional_compare(
        &mut self,
        effect: &Effect,
        code: u8,
        op: BinaryOp,
        left: &Value,
        right: &Value,
        bits: u16,
        fallback: u8,
    ) -> Result<(), Stop> {
        if !matches!(bits, 32 | 64)
            || code >= 16
            || fallback >= 16
            || !matches!(op, BinaryOp::Add | BinaryOp::Subtract)
        {
            return Err(Stop::Malformed);
        }
        // AL and NV (14, 15) always compare: the intrinsic says so as well.
        let Some((fixed_op, fixed_a, fixed_b)) =
            constant_nzcv(fallback, bits).filter(|_| code < 14)
        else {
            return self.intrinsic_effect(effect);
        };
        let rule = |op| match op {
            BinaryOp::Add => FlagRule::Aarch64Add,
            _ => FlagRule::Aarch64Subtract,
        };
        let left = self.value(left, 0)?;
        let left = self.fit(left, bits)?;
        let right = self.value(right, 0)?;
        let right = self.int(right)?;
        let right = self.fit(right, bits)?;
        let var = self.sink.var(&Variable::Nzcv)?;
        let previous = self.sink.read(var)?;
        let computed = self.sink.emit(
            Op::Flags {
                rule: rule(op),
                op,
                a: left.id,
                b: right.id,
                prev: None,
            },
            bits,
            Class::Flags,
            Basis::Derived,
        )?;
        let fixed_a = self.sink.constant(fixed_a, bits)?;
        let fixed_b = self.sink.constant(fixed_b, bits)?;
        let fixed = self.sink.emit(
            Op::Flags {
                rule: rule(fixed_op),
                op: fixed_op,
                a: fixed_a.id,
                b: fixed_b.id,
                prev: None,
            },
            bits,
            Class::Flags,
            Basis::Derived,
        )?;
        let condition = self.sink.emit(
            Op::Cond {
                cc: CondCode::Aarch64(code),
                flags: previous.id,
            },
            1,
            Class::Int,
            Basis::Derived,
        )?;
        let result = self.sink.emit(
            Op::Select {
                c: condition.id,
                t: computed.id,
                f: fixed.id,
            },
            bits,
            Class::Flags,
            Basis::Derived,
        )?;
        self.sink.write(var, result)
    }

    fn int(&self, value: Val) -> Result<Val, Stop> {
        if value.class == Class::Int && (1..=128).contains(&value.bits) {
            Ok(value)
        } else {
            Err(Stop::Malformed)
        }
    }

    /// Zero-extend or truncate to `bits`.
    fn fit(&mut self, value: Val, bits: u16) -> Result<Val, Stop> {
        let value = self.int(value)?;
        if !(1..=128).contains(&bits) {
            return Err(Stop::Malformed);
        }
        match value.bits.cmp(&bits) {
            std::cmp::Ordering::Equal => Ok(value),
            std::cmp::Ordering::Less => self.sink.emit(
                Op::Ext {
                    signed: false,
                    v: value.id,
                },
                bits,
                Class::Int,
                Basis::Derived,
            ),
            std::cmp::Ordering::Greater => self.sink.emit(
                Op::Extract { lo: 0, v: value.id },
                bits,
                Class::Int,
                Basis::Derived,
            ),
        }
    }

    fn check_slice(slice: &RegisterSlice) -> Result<u16, Stop> {
        let root = u16::from(slice.root_bits());
        if slice.bits == 0 || u16::from(slice.low_bit) + u16::from(slice.bits) > root {
            return Err(Stop::Malformed);
        }
        Ok(root)
    }

    fn read_slice(&mut self, slice: &RegisterSlice) -> Result<Val, Stop> {
        let root_bits = Self::check_slice(slice)?;
        let var = self.sink.register(&slice.root)?;
        let root = self.sink.read(var)?;
        if slice.low_bit == 0 && u16::from(slice.bits) == root_bits {
            return Ok(root);
        }
        self.sink.emit(
            Op::Extract {
                lo: slice.low_bit,
                v: root.id,
            },
            u16::from(slice.bits),
            Class::Int,
            Basis::Derived,
        )
    }

    fn write_slice(
        &mut self,
        slice: &RegisterSlice,
        value: Val,
        zero_upper: bool,
    ) -> Result<(), Stop> {
        let root_bits = Self::check_slice(slice)?;
        let bits = u16::from(slice.bits);
        let value = self.fit(value, bits)?;
        let var = self.sink.register(&slice.root)?;
        let new = if slice.low_bit == 0 && bits == root_bits {
            value
        } else if zero_upper {
            if slice.low_bit != 0 {
                return Err(Stop::Malformed);
            }
            self.fit(value, root_bits)?
        } else {
            let old = self.sink.read(var)?;
            self.sink.emit(
                Op::Insert {
                    lo: slice.low_bit,
                    into: old.id,
                    v: value.id,
                },
                root_bits,
                Class::Int,
                Basis::Derived,
            )?
        };
        self.sink.write(var, new)
    }

    /// CAS and its ordered forms (IR schema 33) in one thread: load the
    /// element; store `value` when it equals the low bits of `compare`,
    /// otherwise store the element back unchanged, which the architecture
    /// permits and which leaves the same bytes; `compare` receives the old
    /// element, zero-extended. Ordering is not represented.
    fn compare_and_swap(
        &mut self,
        compare: &RegisterSlice,
        value: &Value,
        address: &EffectiveAddress,
        bits: u16,
    ) -> Result<(), Stop> {
        if !matches!(bits, 8 | 16 | 32 | 64) || u16::from(compare.bits) < bits {
            return Err(Stop::Malformed);
        }
        let expected = self.read_slice(compare)?;
        let expected = self.fit(expected, bits)?;
        let new = self.value(value, 0)?;
        let new = self.fit(new, bits)?;
        let address = self.address(address)?;
        let (_, memory) = self.memory()?;
        let old = self.sink.emit(
            Op::Load {
                mem: memory.id,
                addr: address.id,
            },
            bits,
            Class::Int,
            Basis::Derived,
        )?;
        let equal = self.sink.emit(
            Op::Cmp {
                pred: Pred::Eq,
                a: old.id,
                b: expected.id,
            },
            1,
            Class::Int,
            Basis::Derived,
        )?;
        let stored = self.sink.emit(
            Op::Select {
                c: equal.id,
                t: new.id,
                f: old.id,
            },
            bits,
            Class::Int,
            Basis::Derived,
        )?;
        self.store(address, stored)?;
        self.write_slice(compare, old, true)
    }

    /// CMPXCHG with a memory destination (`X86CompareExchange`) in one
    /// thread, as `compare_and_swap` gives CAS: load the element and compare
    /// the low bits of RAX with it as CMP does (the flags); store the source
    /// when they are equal, otherwise the element back, as the instruction
    /// writes it either way; RAX keeps its value when they are equal and
    /// otherwise receives the element, a 32-bit one clearing its upper half
    /// and an 8- or 16-bit one only its low bits. All inputs are read before
    /// the instruction. LOCK's atomicity is not represented. Returns false
    /// for a register destination, which stays an effect.
    fn compare_exchange(
        &mut self,
        destination: &Location,
        source: &Value,
        bits: u16,
    ) -> Result<bool, Stop> {
        let Location::Memory {
            address,
            bits: width,
        } = destination
        else {
            return Ok(false);
        };
        if !matches!(bits, 8 | 16 | 32 | 64) || *width != bits {
            return Err(Stop::Malformed);
        }
        let whole = RegisterSlice {
            root: "rax".into(),
            low_bit: 0,
            bits: 64,
        };
        let rax = self.read_slice(&whole)?;
        let accumulator = self.fit(rax, bits)?;
        let new = self.value(source, 0)?;
        let new = self.fit(new, bits)?;
        let address = self.address(address)?;
        let (_, memory) = self.memory()?;
        let old = self.sink.emit(
            Op::Load {
                mem: memory.id,
                addr: address.id,
            },
            bits,
            Class::Int,
            Basis::Derived,
        )?;
        let flags = self.sink.emit(
            Op::Flags {
                rule: FlagRule::X86Subtract,
                op: BinaryOp::Subtract,
                a: accumulator.id,
                b: old.id,
                prev: None,
            },
            bits,
            Class::Flags,
            Basis::Derived,
        )?;
        let equal = self.sink.emit(
            Op::Cmp {
                pred: Pred::Eq,
                a: old.id,
                b: accumulator.id,
            },
            1,
            Class::Int,
            Basis::Derived,
        )?;
        let stored = self.sink.emit(
            Op::Select {
                c: equal.id,
                t: new.id,
                f: old.id,
            },
            bits,
            Class::Int,
            Basis::Derived,
        )?;
        let loaded = if bits >= 32 {
            self.fit(old, 64)?
        } else {
            self.sink.emit(
                Op::Insert {
                    lo: 0,
                    into: rax.id,
                    v: old.id,
                },
                64,
                Class::Int,
                Basis::Derived,
            )?
        };
        let accumulator_after = self.sink.emit(
            Op::Select {
                c: equal.id,
                t: rax.id,
                f: loaded.id,
            },
            64,
            Class::Int,
            Basis::Derived,
        )?;
        self.store(address, stored)?;
        self.write_slice(&whole, accumulator_after, false)?;
        let flags_var = self.sink.var(&Variable::Flags)?;
        self.sink.write(flags_var, flags)?;
        Ok(true)
    }

    fn binary(&mut self, op: BinaryOp, left: Val, right: Val) -> Result<Val, Stop> {
        self.sink.emit(
            Op::Bin(op, left.id, right.id),
            left.bits,
            Class::Int,
            Basis::Derived,
        )
    }

    fn address(&mut self, address: &EffectiveAddress) -> Result<Val, Stop> {
        let bits = u16::from(address.address_bits);
        if !matches!(bits, 16 | 32 | 64) {
            return Err(Stop::Malformed);
        }
        let offset = match address.absolute {
            Some(absolute) => self
                .sink
                .constant(u128::from(absolute) & mask(bits), bits)?,
            None => {
                let mut sum = None;
                if let Some(base) = &address.base {
                    let base = self.read_slice(base)?;
                    sum = Some(self.fit(base, bits)?);
                }
                if let Some(index) = &address.index {
                    let mut index = self.read_slice(index)?;
                    index = if address.index_signed && index.bits < bits {
                        self.sink.emit(
                            Op::Ext {
                                signed: true,
                                v: index.id,
                            },
                            bits,
                            Class::Int,
                            Basis::Derived,
                        )?
                    } else {
                        self.fit(index, bits)?
                    };
                    if address.scale != 1 {
                        let scale = self
                            .sink
                            .constant(u128::from(address.scale) & mask(bits), bits)?;
                        index = self.binary(BinaryOp::Multiply, index, scale)?;
                    }
                    sum = Some(match sum {
                        Some(base) => self.binary(BinaryOp::Add, base, index)?,
                        None => index,
                    });
                }
                if address.displacement != 0 || sum.is_none() {
                    let displacement = self
                        .sink
                        .constant(address.displacement as i128 as u128 & mask(bits), bits)?;
                    sum = Some(match sum {
                        Some(sum) => self.binary(BinaryOp::Add, sum, displacement)?,
                        None => displacement,
                    });
                }
                sum.ok_or(Stop::Internal("empty address"))?
            }
        };
        let Some(segment) = &address.segment else {
            return Ok(offset);
        };
        let linear = u16::from(address.linear_bits.unwrap_or(64));
        if !matches!(linear, 16 | 32 | 64) {
            return Err(Stop::Malformed);
        }
        let var = self.sink.var(&Variable::SegmentBase {
            segment: segment.clone(),
        })?;
        let base = self.sink.read(var)?;
        let offset = self.fit(offset, 64)?;
        let sum = self.binary(BinaryOp::Add, base, offset)?;
        self.fit(sum, linear)
    }

    fn memory(&mut self) -> Result<(VarId, Val), Stop> {
        let var = self.sink.var(&Variable::Memory)?;
        Ok((var, self.sink.read(var)?))
    }

    fn load(&mut self, address: &EffectiveAddress, bits: u16) -> Result<Val, Stop> {
        if bits == 0 || bits % 8 != 0 || bits > 128 {
            return Err(Stop::Malformed);
        }
        let address = self.address(address)?;
        self.load_at(address, bits)
    }

    fn load_at(&mut self, address: Val, bits: u16) -> Result<Val, Stop> {
        let (_, memory) = self.memory()?;
        self.sink.emit(
            Op::Load {
                mem: memory.id,
                addr: address.id,
            },
            bits,
            Class::Int,
            Basis::Derived,
        )
    }

    /// Stage a store. Every effect of an instruction reads the memory
    /// before it, so stores are emitted after all of its loads.
    fn store(&mut self, address: Val, value: Val) -> Result<(), Stop> {
        if value.class != Class::Int || value.bits == 0 || value.bits % 8 != 0 {
            return Err(Stop::Malformed);
        }
        self.sink.defer_store(self.effect_index, address, value)
    }

    fn condition(&mut self, condition: &SelectCondition) -> Result<Val, Stop> {
        let (cc, variable) = match condition {
            SelectCondition::X86 { code } => (
                CondCode::X86(X86Cc::parse(code).ok_or(Stop::Malformed)?),
                Variable::Flags,
            ),
            SelectCondition::Aarch64 { code } if *code < 14 => {
                (CondCode::Aarch64(*code), Variable::Nzcv)
            }
            SelectCondition::Arm32 { code } if *code < 14 => {
                (CondCode::Arm32(*code), Variable::Nzcv)
            }
            SelectCondition::R5900 {
                register: 0,
                nonzero,
            } => {
                return self.sink.constant(u128::from(!*nonzero), 1);
            }
            SelectCondition::R5900 { register, nonzero } if *register < 32 => {
                let value = self.read_slice(&r5900_gpr_slice(*register, 64))?;
                return self.compare_zero(value, !*nonzero);
            }
            SelectCondition::Compare {
                predicate,
                operands,
            } => {
                use crate::ir::MipsPredicate;
                let [left, right] = operands.as_ref();
                let a = self.value(left, 0)?;
                let b = self.value(right, 0)?;
                let a = self.int(a)?;
                let b = self.int(b)?;
                if a.bits != b.bits || !matches!(a.bits, 32 | 64) {
                    return Err(Stop::Malformed);
                }
                let pred = match predicate {
                    MipsPredicate::Eq => Pred::Eq,
                    MipsPredicate::Ne => Pred::Ne,
                    MipsPredicate::Lt => Pred::Slt,
                    MipsPredicate::Ge => Pred::Sge,
                    MipsPredicate::Le => Pred::Sle,
                    MipsPredicate::Gt => Pred::Sgt,
                    MipsPredicate::Ltu => Pred::Ult,
                    MipsPredicate::Geu => Pred::Uge,
                };
                return self.sink.emit(
                    Op::Cmp {
                        pred,
                        a: a.id,
                        b: b.id,
                    },
                    1,
                    Class::Int,
                    Basis::Derived,
                );
            }
            _ => return Err(Stop::Malformed),
        };
        self.flag_condition(cc, &variable)
    }

    fn flag_condition(&mut self, cc: CondCode, variable: &Variable) -> Result<Val, Stop> {
        let var = self.sink.var(variable)?;
        let flags = self.sink.read(var)?;
        self.sink.emit(
            Op::Cond {
                cc,
                flags: flags.id,
            },
            1,
            Class::Int,
            Basis::Derived,
        )
    }

    fn value_op(&mut self, op: ValueOp, args: &[Val], bits: u16) -> Result<Val, Stop> {
        let name = self.sink.intrinsic(|| IntrinsicDef::Value { op });
        self.sink.emit(
            Op::Intrinsic {
                name,
                args: if S::KEEPS_INTRINSICS {
                    args.iter().map(|arg| arg.id).collect()
                } else {
                    Box::default()
                },
            },
            bits,
            Class::Int,
            Basis::Derived,
        )
    }

    fn value(&mut self, value: &Value, depth: usize) -> Result<Val, Stop> {
        self.nodes += 1;
        if depth > MAX_EXPRESSION_DEPTH || self.nodes > MAX_EXPRESSION_NODES {
            return Err(Stop::Malformed);
        }
        let depth = depth + 1;
        match value {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => self.read_slice(slice),
                Location::Memory { address, bits } => self.load(address, *bits),
            },
            Value::Constant { value, bits } => {
                if !(1..=128).contains(bits) {
                    return Err(Stop::Malformed);
                }
                self.sink.constant(u128::from(*value) & mask(*bits), *bits)
            }
            Value::Address { address, bits } => {
                let address = self.address(address)?;
                self.fit(address, *bits)
            }
            Value::Extend {
                value,
                bits,
                signed,
            } => {
                let inner = self.value(value, depth)?;
                let inner = self.int(inner)?;
                if *signed && *bits > inner.bits && *bits <= 128 {
                    self.sink.emit(
                        Op::Ext {
                            signed: true,
                            v: inner.id,
                        },
                        *bits,
                        Class::Int,
                        Basis::Derived,
                    )
                } else {
                    self.fit(inner, *bits)
                }
            }
            Value::Binary {
                op,
                left,
                right,
                bits,
            } => {
                let left = self.value(left, depth)?;
                let left = self.fit(left, *bits)?;
                let right = self.value(right, depth)?;
                let right = self.int(right)?;
                let right = if right_is_count(*op) && right.bits > *bits {
                    right
                } else {
                    self.fit(right, *bits)?
                };
                self.binary(*op, left, right)
            }
            Value::Select {
                condition,
                when_true,
                when_false,
                bits,
            } => {
                let condition = self.condition(condition)?;
                let when_true = self.value(when_true, depth)?;
                let when_true = self.fit(when_true, *bits)?;
                let when_false = self.value(when_false, depth)?;
                let when_false = self.fit(when_false, *bits)?;
                self.sink.emit(
                    Op::Select {
                        c: condition.id,
                        t: when_true.id,
                        f: when_false.id,
                    },
                    *bits,
                    Class::Int,
                    Basis::Derived,
                )
            }
            Value::ReadMemoryLanes {
                address,
                bits,
                lane_bits,
            } => {
                if !valid_vector_lanes(*bits, *lane_bits) {
                    return Err(Stop::Malformed);
                }
                let address = self.address(address)?;
                let (_, memory) = self.memory()?;
                self.value_op(
                    ValueOp::LoadLanes {
                        lane_bits: *lane_bits,
                    },
                    &[memory, address],
                    *bits,
                )
            }
            Value::ByteSwap {
                value,
                bits,
                lane_bits,
            } => {
                if *lane_bits == 0 || *lane_bits % 8 != 0 || *bits % *lane_bits != 0 {
                    return Err(Stop::Malformed);
                }
                let inner = self.value(value, depth)?;
                let inner = self.fit(inner, *bits)?;
                self.value_op(
                    ValueOp::ByteSwap {
                        lane_bits: *lane_bits,
                    },
                    &[inner],
                    *bits,
                )
            }
            Value::CountLeadingZeros { value, bits } => {
                if !matches!(bits, 8 | 16 | 32 | 64) {
                    return Err(Stop::Malformed);
                }
                let inner = self.value(value, depth)?;
                let inner = self.fit(inner, *bits)?;
                self.value_op(ValueOp::CountLeadingZeros, &[inner], *bits)
            }
            Value::MultiplyHigh {
                left,
                right,
                signed,
            } => {
                if direct_value_bits(left) != Some(64) || direct_value_bits(right) != Some(64) {
                    return Err(Stop::Malformed);
                }
                let left = self.value(left, depth)?;
                let right = self.value(right, depth)?;
                self.value_op(
                    ValueOp::MultiplyHigh { signed: *signed },
                    &[left, right],
                    64,
                )
            }
            Value::MipsDivide {
                left,
                right,
                signed,
                remainder,
            } => {
                if direct_value_bits(left) != Some(32) || direct_value_bits(right) != Some(32) {
                    return Err(Stop::Malformed);
                }
                let left = self.value(left, depth)?;
                let right = self.value(right, depth)?;
                self.value_op(
                    ValueOp::MipsDivide {
                        signed: *signed,
                        remainder: *remainder,
                    },
                    &[left, right],
                    32,
                )
            }
            Value::RepeatLane {
                value,
                bits,
                lane_bits,
            } => {
                if !valid_vector_lanes(*bits, *lane_bits)
                    || direct_value_bits(value).is_none_or(|width| width < *lane_bits)
                {
                    return Err(Stop::Malformed);
                }
                let inner = self.value(value, depth)?;
                self.value_op(
                    ValueOp::RepeatLane {
                        lane_bits: *lane_bits,
                    },
                    &[inner],
                    *bits,
                )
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
                    return Err(Stop::Malformed);
                }
                let inner = self.value(value, depth)?;
                self.value_op(
                    ValueOp::PackedShiftLeft {
                        lane_bits: *lane_bits,
                        amount: *amount,
                    },
                    &[inner],
                    *bits,
                )
            }
            Value::Arm32Add8Ge { left, right } => {
                let left = self.value(left, depth)?;
                let left = self.fit(left, 32)?;
                let right = self.value(right, depth)?;
                let right = self.fit(right, 32)?;
                self.value_op(ValueOp::Arm32Add8Ge, &[left, right], 32)
            }
            Value::Arm32Select8 { left, right, ge } => {
                let left = self.value(left, depth)?;
                let left = self.fit(left, 32)?;
                let right = self.value(right, depth)?;
                let right = self.fit(right, 32)?;
                let ge = self.value(ge, depth)?;
                let ge = self.fit(ge, 32)?;
                self.value_op(ValueOp::Arm32Select8, &[left, right, ge], 32)
            }
            Value::Aarch64Intrinsic { op, operands } => {
                let widths = op.operand_bits();
                if !op.valid() || operands.len() != widths.len() {
                    return Err(Stop::Malformed);
                }
                let mut args = Vec::with_capacity(operands.len());
                for (operand, bits) in operands.iter().zip(widths) {
                    let operand = self.value(operand, depth)?;
                    args.push(self.fit(operand, bits)?);
                }
                self.value_op(
                    ValueOp::Aarch64Intrinsic { op: *op },
                    &args,
                    op.result_bits(),
                )
            }
            Value::PowerVector { op, operands } => {
                let widths = op.operand_bits();
                if operands.len() != widths.len() {
                    return Err(Stop::Malformed);
                }
                let mut args = Vec::with_capacity(operands.len() + 1);
                if op.reads_memory() {
                    args.push(self.memory()?.1);
                }
                for (operand, bits) in operands.iter().zip(widths) {
                    let operand = self.value(operand, depth)?;
                    args.push(self.fit(operand, bits)?);
                }
                self.value_op(ValueOp::PowerVector { op: *op }, &args, op.result_bits())
            }
            Value::Aarch64Aes {
                op,
                state,
                round_key,
            } => {
                if !op.valid_inputs(state, round_key.as_deref()) {
                    return Err(Stop::Malformed);
                }
                let state = self.read_slice(state)?;
                let intrinsic = ValueOp::Aarch64Aes { op: *op };
                if let Some(key) = round_key {
                    let key = self.read_slice(key)?;
                    self.value_op(intrinsic, &[state, key], 128)
                } else {
                    self.value_op(intrinsic, &[state], 128)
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
                    return Err(Stop::Malformed);
                }
                let left = self.value(left, depth)?;
                let left = self.fit(left, *bits)?;
                let right = self.value(right, depth)?;
                let right = self.fit(right, *bits)?;
                self.value_op(
                    ValueOp::PackedBinary {
                        op: *op,
                        lane_bits: *lane_bits,
                    },
                    &[left, right],
                    *bits,
                )
            }
        }
    }

    fn flag_rule(
        &mut self,
        op: BinaryOp,
        rule: FlagRule,
        left: &Value,
        right: &Value,
        bits: u16,
        guard: Option<u8>,
    ) -> Result<(), Stop> {
        if !matches!(bits, 8 | 16 | 32 | 64) {
            return Err(Stop::Malformed);
        }
        if matches!(
            rule,
            FlagRule::Aarch64AddCarry | FlagRule::Aarch64SubtractCarry
        ) && (!matches!(bits, 32 | 64)
            || !matches!(
                (rule, op),
                (FlagRule::Aarch64AddCarry, BinaryOp::Add)
                    | (FlagRule::Aarch64SubtractCarry, BinaryOp::Subtract)
            ))
        {
            return Err(Stop::Malformed);
        }
        if let Some(code) = guard
            && (code >= 14 || bits != 32 || !rule.is_arm32())
        {
            return Err(Stop::Malformed);
        }
        if rule.is_x86_core() && (guard.is_some() || (rule == FlagRule::X86StoreAh && bits != 8)) {
            return Err(Stop::Malformed);
        }
        let left = self.value(left, 0)?;
        let left = self.fit(left, bits)?;
        let right = self.value(right, 0)?;
        let right = self.int(right)?;
        let right = if right.bits > bits
            && matches!(
                rule,
                FlagRule::X86Shift | FlagRule::X86Rotate | FlagRule::X86Bextr | FlagRule::X86Bzhi
            ) {
            right
        } else {
            self.fit(right, bits)?
        };
        let variable = if rule.uses_nzcv() {
            Variable::Nzcv
        } else {
            Variable::Flags
        };
        let var = self.sink.var(&variable)?;
        let previous = if guard.is_some() || rule.reads_previous() {
            Some(self.sink.read(var)?)
        } else {
            None
        };
        let computed = self.sink.emit(
            Op::Flags {
                rule,
                op,
                a: left.id,
                b: right.id,
                prev: previous
                    .filter(|_| rule.reads_previous())
                    .map(|previous| previous.id),
            },
            bits,
            Class::Flags,
            Basis::Derived,
        )?;
        let result = match (guard, previous) {
            (Some(code), Some(previous)) => {
                let condition = self.sink.emit(
                    Op::Cond {
                        cc: CondCode::Arm32(code),
                        flags: previous.id,
                    },
                    1,
                    Class::Int,
                    Basis::Derived,
                )?;
                self.sink.emit(
                    Op::Select {
                        c: condition.id,
                        t: computed.id,
                        f: previous.id,
                    },
                    bits,
                    Class::Flags,
                    Basis::Derived,
                )?
            }
            _ => computed,
        };
        self.sink.write(var, result)
    }

    fn compare_zero(&mut self, value: Val, equal: bool) -> Result<Val, Stop> {
        let value = self.int(value)?;
        let zero = self.sink.constant(0, value.bits)?;
        self.sink.emit(
            Op::Cmp {
                pred: if equal { Pred::Eq } else { Pred::Ne },
                a: value.id,
                b: zero.id,
            },
            1,
            Class::Int,
            Basis::Derived,
        )
    }

    fn call(
        &mut self,
        target: &ControlTarget,
        convention: Option<CallConvention>,
        link_address: Option<u64>,
        exact_link: bool,
    ) -> Result<(), Stop> {
        let target = match target {
            ControlTarget::Direct { address } => Target::Direct { address: *address },
            ControlTarget::Indirect { value } => {
                let value = self.target_value(value)?;
                Target::Indirect {
                    value: self.int(value)?.id,
                }
            }
        };
        let args = match (
            convention,
            self.darwin_stack_check
                .map(|_| "x9")
                .or_else(|| self.objc_arc_call.and_then(ObjcArcRegister::register)),
        ) {
            (Some(CallConvention::Aapcs64), Some(root)) => {
                let var = self.sink.register(root)?;
                vec![Arg {
                    loc: ArgLoc::Register(var),
                    value: self.sink.read(var)?.id,
                    written: false,
                    spare: false,
                }]
            }
            (Some(convention), _) => self.sink.call_args(convention)?,
            (None, _) => Vec::new(),
        };
        let memory = if convention == Some(CallConvention::MipsO32) {
            self.sink.flush_stores()?;
            let var = self.sink.var(&Variable::Memory)?;
            self.sink.read_after_slot(var)?
        } else {
            self.memory()?.1
        };
        let assumption = convention.map(|convention| {
            self.sink.issue(match convention {
                CallConvention::GoUnresolved => IssueKind::UnresolvedCallAbi,
                CallConvention::I386(call) if call.basis == crate::ir::I386Basis::CalleeReturns => {
                    IssueKind::UnprovenI386Stack
                }
                _ => IssueKind::InferredCallAbi,
            });
            let kind = self
                .darwin_stack_check
                .map_or(AssumptionKind::CallAbi { convention }, |slot| {
                    AssumptionKind::DarwinStackCheck { slot }
                });
            self.sink.assumption(kind)
        });
        self.sink.emit(
            Op::Call(Box::new(CallSite {
                target,
                convention,
                args,
                mem: memory.id,
                link_address,
                assumption,
            })),
            0,
            Class::Tuple,
            if convention.is_some() {
                Basis::Assumed
            } else {
                Basis::Derived
            },
        )?;
        if exact_link && let Some(link) = link_address {
            // A proven Go arm64 call still has an exact architectural link.
            let var = self.sink.register("x30")?;
            let link = self.sink.constant(u128::from(link), 64)?;
            self.sink.write(var, link)?;
        }
        Ok(())
    }

    /// The destination of a transfer: the value a pointer authentication
    /// of the same instruction authenticated, when it checked this
    /// register (BRAA, BLRAA, RETAA and their forms continue to the
    /// authenticated pointer), otherwise the value itself.
    fn target_value(&mut self, value: &Value) -> Result<Val, Stop> {
        if let Value::Read { location } = value
            && let Location::Register { slice } = location.as_ref()
            && slice.low_bit == 0
            && slice.bits == 64
            && let Some((root, authenticated)) = &self.authenticated
            && *root == slice.root
        {
            return Ok(*authenticated);
        }
        self.value(value, 0)
    }

    /// The check of an authenticated branch, call or return: the
    /// authentication the instruction performs, as an intrinsic whose
    /// result is the authenticated pointer. The register itself keeps its
    /// value; the transfer of the same instruction continues to the result.
    fn authenticated_target(&mut self, effect: &Effect) -> Result<bool, Stop> {
        let Effect::Aarch64PointerAuth {
            op: Aarch64PacOp::Authenticate,
            key,
            pointer,
            modifier,
            modifier2,
            destination: None,
        } = effect
        else {
            return Ok(false);
        };
        let Value::Read { location } = pointer else {
            return Ok(false);
        };
        let Location::Register { slice } = location.as_ref() else {
            return Ok(false);
        };
        if slice.low_bit != 0 || slice.bits != 64 {
            return Ok(false);
        }
        let checked = Effect::Aarch64PointerAuth {
            op: Aarch64PacOp::Authenticate,
            key: *key,
            pointer: pointer.clone(),
            modifier: modifier.clone(),
            modifier2: modifier2.clone(),
            destination: Some(slice.clone()),
        };
        let (reads, writes) = effect_access(&checked)?;
        let retained_reads = if S::KEEPS_INTRINSICS { reads.len() } else { 0 };
        let mut read_vars = Vec::with_capacity(retained_reads);
        let mut args = Vec::with_capacity(retained_reads);
        for variable in &reads {
            let var = self.sink.var(variable)?;
            let arg = self.sink.read(var)?.id;
            if S::KEEPS_INTRINSICS {
                read_vars.push(var);
                args.push(arg);
            }
        }
        let mut write_vars = Vec::with_capacity(if S::KEEPS_INTRINSICS { writes.len() } else { 0 });
        for variable in &writes {
            let var = self.sink.var(variable)?;
            if S::KEEPS_INTRINSICS {
                write_vars.push(var);
            }
        }
        let name = self.sink.intrinsic(|| IntrinsicDef::Effect {
            effect: Box::new(checked),
            reads: read_vars,
            writes: write_vars,
            side_effect: false,
        });
        self.sink.note_intrinsic_effect();
        let tuple = self.sink.emit(
            Op::Intrinsic {
                name,
                args: args.into_boxed_slice(),
            },
            0,
            Class::Tuple,
            Basis::Derived,
        )?;
        let result = self.sink.emit(
            Op::Result {
                of: tuple.id,
                index: 0,
            },
            64,
            Class::Int,
            Basis::Derived,
        )?;
        self.authenticated = Some((slice.root.as_str().to_owned(), result));
        Ok(true)
    }

    /// The control effects of an instruction: conditions and targets.
    fn control(&mut self, effect: &Effect, values: &mut ControlValues) -> Result<bool, Stop> {
        match effect {
            Effect::Branch { target, condition } => {
                match (target, condition) {
                    (ControlTarget::Direct { .. }, None) => {}
                    (ControlTarget::Direct { .. }, Some(code)) => {
                        let cc = X86Cc::parse(code).ok_or(Stop::Malformed)?;
                        values.condition =
                            Some(self.flag_condition(CondCode::X86(cc), &Variable::Flags)?);
                    }
                    (ControlTarget::Indirect { value }, None) => {
                        let value = self.target_value(value)?;
                        values.indirect = Some(self.int(value)?);
                    }
                    (ControlTarget::Indirect { .. }, Some(_)) => return Err(Stop::Malformed),
                }
                Ok(true)
            }
            Effect::Aarch64Branch { condition, .. } => {
                values.condition = Some(match condition {
                    Aarch64Condition::Nzcv { code } => {
                        if *code >= 14 {
                            return Err(Stop::Malformed);
                        }
                        self.flag_condition(CondCode::Aarch64(*code), &Variable::Nzcv)?
                    }
                    Aarch64Condition::Zero { value, negate } => {
                        let value = self.value(value, 0)?;
                        self.compare_zero(value, !*negate)?
                    }
                    Aarch64Condition::Bit { value, bit, set } => {
                        let value = self.value(value, 0)?;
                        let value = self.int(value)?;
                        if u16::from(*bit) >= value.bits {
                            return Err(Stop::Malformed);
                        }
                        let bit = if value.bits == 1 {
                            value
                        } else {
                            self.sink.emit(
                                Op::Extract {
                                    lo: *bit,
                                    v: value.id,
                                },
                                1,
                                Class::Int,
                                Basis::Derived,
                            )?
                        };
                        if *set {
                            bit
                        } else {
                            self.compare_zero(bit, true)?
                        }
                    }
                });
                Ok(true)
            }
            Effect::Arm32Branch { condition, .. } => {
                values.condition = Some(match condition {
                    Arm32Condition::Nzcv { code } => {
                        if *code >= 14 {
                            return Err(Stop::Malformed);
                        }
                        self.flag_condition(CondCode::Arm32(*code), &Variable::Nzcv)?
                    }
                    Arm32Condition::Zero { value, negate } => {
                        let value = self.value(value, 0)?;
                        self.compare_zero(value, !*negate)?
                    }
                });
                Ok(true)
            }
            Effect::MipsBranch {
                predicate,
                left,
                right,
                ..
            }
            | Effect::RiscvBranch {
                predicate,
                left,
                right,
                ..
            } => {
                use crate::ir::MipsPredicate;
                let a = self.value(left, 0)?;
                let b = self.value(right, 0)?;
                let a = self.int(a)?;
                let b = self.int(b)?;
                if a.bits != b.bits || !matches!(a.bits, 32 | 64) {
                    return Err(Stop::Malformed);
                }
                let pred = match predicate {
                    MipsPredicate::Eq => Pred::Eq,
                    MipsPredicate::Ne => Pred::Ne,
                    MipsPredicate::Lt => Pred::Slt,
                    MipsPredicate::Ge => Pred::Sge,
                    MipsPredicate::Le => Pred::Sle,
                    MipsPredicate::Gt => Pred::Sgt,
                    MipsPredicate::Ltu => Pred::Ult,
                    MipsPredicate::Geu => Pred::Uge,
                };
                values.condition = Some(self.sink.emit(
                    Op::Cmp {
                        pred,
                        a: a.id,
                        b: b.id,
                    },
                    1,
                    Class::Int,
                    Basis::Derived,
                )?);
                Ok(true)
            }
            Effect::X86CountBranch {
                counter,
                decrement,
                zero_flag,
                ..
            } => {
                if counter.root != "rcx" || counter.low_bit != 0 || !matches!(counter.bits, 32 | 64)
                {
                    return Err(Stop::Malformed);
                }
                let count = self.read_slice(counter)?;
                values.condition = Some(if *decrement {
                    let one = self.sink.constant(1, count.bits)?;
                    let next = self.binary(BinaryOp::Subtract, count, one)?;
                    let nonzero = self.compare_zero(next, false)?;
                    match zero_flag {
                        None => nonzero,
                        Some(expected) => {
                            let var = self.sink.var(&Variable::Flags)?;
                            let flags = self.sink.read(var)?;
                            let zero = self.sink.emit(
                                Op::FlagBit {
                                    which: Flag::Zero,
                                    flags: flags.id,
                                },
                                1,
                                Class::Int,
                                Basis::Derived,
                            )?;
                            let matches = if *expected {
                                zero
                            } else {
                                self.compare_zero(zero, true)?
                            };
                            self.binary(BinaryOp::And, nonzero, matches)?
                        }
                    }
                } else {
                    self.compare_zero(count, true)?
                });
                Ok(true)
            }
            Effect::Return { stack_pop_bytes } => {
                values.stack_pop_bytes = *stack_pop_bytes;
                Ok(true)
            }
            Effect::RegisterReturn { target }
            | Effect::Arm32Return { target }
            | Effect::MipsReturn { target } => {
                let target = self.target_value(target)?;
                values.return_target = Some(self.int(target)?);
                Ok(true)
            }
            Effect::X86System {
                op: X86SystemOp::UndefinedOpcode | X86SystemOp::FastFail,
            }
            | Effect::Aarch64Trap { .. } => Ok(true),
            _ => Ok(false),
        }
    }

    /// Apply one IR effect to tracked state as an exact intrinsic.
    fn intrinsic_effect(&mut self, effect: &Effect) -> Result<(), Stop> {
        let (mut reads, writes) = effect_access(effect)?;
        if self.svc_registers
            && let Effect::Arm32System { op, .. } = effect
        {
            reads.extend(op.more_reads().iter().map(|root| Variable::Register {
                root: (*root).to_owned(),
            }));
        }
        let retained_reads = if S::KEEPS_INTRINSICS { reads.len() } else { 0 };
        let mut read_vars = Vec::with_capacity(retained_reads);
        let mut args = Vec::with_capacity(retained_reads);
        for variable in &reads {
            let var = self.sink.var(variable)?;
            let arg = self.sink.read(var)?.id;
            if S::KEEPS_INTRINSICS {
                read_vars.push(var);
                args.push(arg);
            }
        }
        let mut write_vars = Vec::with_capacity(writes.len());
        for variable in &writes {
            write_vars.push(self.sink.var(variable)?);
        }
        if write_vars.len() > usize::from(u8::MAX) {
            return Err(Stop::Malformed);
        }
        let side_effect = matches!(
            effect,
            Effect::X86System {
                op: X86SystemOp::Syscall
                    | X86SystemOp::WindowsSystemCall
                    | X86SystemOp::LinuxSystemCall
                    | X86SystemOp::Breakpoint
                    | X86SystemOp::Halt
            } | Effect::Aarch64System { .. }
                | Effect::Aarch64LoadTag { .. }
                | Effect::Arm32System { .. }
                | Effect::R5900System { .. }
        );
        let name = self.sink.intrinsic(|| IntrinsicDef::Effect {
            effect: Box::new(effect.clone()),
            reads: read_vars,
            writes: write_vars.clone(),
            side_effect,
        });
        self.sink.note_intrinsic_effect();
        let basis = if matches!(effect, Effect::Aarch64LoadTag { .. }) {
            Basis::Unknown
        } else {
            Basis::Derived
        };
        let tuple = self.sink.emit(
            Op::Intrinsic {
                name,
                args: args.into_boxed_slice(),
            },
            0,
            Class::Tuple,
            basis,
        )?;
        for (index, (var, variable)) in write_vars.into_iter().zip(&writes).enumerate() {
            let (bits, class) = var_type(variable);
            let result = self.sink.emit(
                Op::Result {
                    of: tuple.id,
                    index: index as u8,
                },
                bits,
                class,
                basis,
            )?;
            self.sink.write(var, result)?;
        }
        Ok(())
    }

    /// BTS, BTR or BTC: the flags as a plain bit test (BT) of the operand
    /// before the update, and the update itself as integer operations. The
    /// Intel SDM (BTS/BTR/BTC) defines CF as the selected bit before the
    /// update, leaves ZF unaffected and OF, SF, AF and PF undefined, and
    /// takes the bit offset modulo the operand size. Only the flags read
    /// the incoming flags, so when nothing reads the flags the update does
    /// not depend on them. A 32-bit register operand clears the upper half
    /// of its root, as every 32-bit register write does.
    fn bit_test_update(
        &mut self,
        target: &Location,
        index: &Value,
        update: X86BitUpdate,
        bits: u16,
    ) -> Result<(), Stop> {
        if !matches!(bits, 16 | 32 | 64) {
            return Err(Stop::Malformed);
        }
        self.intrinsic_effect(&Effect::X86BitTest {
            target: target.clone(),
            index: index.clone(),
            update: None,
            bits,
        })?;
        let old = match target {
            Location::Register { slice } => {
                if u16::from(slice.bits) != bits {
                    return Err(Stop::Malformed);
                }
                self.read_slice(slice)?
            }
            Location::Memory {
                address,
                bits: width,
            } => {
                if *width != bits {
                    return Err(Stop::Malformed);
                }
                self.load(address, bits)?
            }
        };
        let position = self.value(index, 0)?;
        let position = self.fit(position, bits)?;
        let modulus = self.sink.constant(u128::from(bits - 1), bits)?;
        let position = self.binary(BinaryOp::And, position, modulus)?;
        let one = self.sink.constant(1, bits)?;
        let mask = self.binary(BinaryOp::ShiftLeft, one, position)?;
        let new = match update {
            X86BitUpdate::Set => self.binary(BinaryOp::Or, old, mask)?,
            X86BitUpdate::Reset => {
                let cleared = self
                    .sink
                    .emit(Op::Not(mask.id), bits, Class::Int, Basis::Derived)?;
                self.binary(BinaryOp::And, old, cleared)?
            }
            X86BitUpdate::Complement => self.binary(BinaryOp::Xor, old, mask)?,
        };
        match target {
            Location::Register { slice } => self.write_slice(slice, new, bits == 32),
            Location::Memory { address, .. } => {
                let address = self.address(address)?;
                self.store(address, new)
            }
        }
    }

    fn effect(
        &mut self,
        effect: &Effect,
        values: &mut ControlValues,
        schema_version: u32,
    ) -> Result<(), Stop> {
        self.nodes = 0;
        if self.control(effect, values)? || self.authenticated_target(effect)? {
            return Ok(());
        }
        match effect {
            Effect::Nop
            | Effect::X86Endbranch
            | Effect::Aarch64Bti { .. }
            | Effect::X86Lock
            | Effect::MipsDelaySlot { .. } => Ok(()),
            Effect::Write {
                destination,
                value,
                zero_extend_upper,
            } => {
                if let Some((target, source)) = whole_register_copy(destination, value)
                    && target != "dit"
                {
                    let source = self.sink.register(source)?;
                    let target = self.sink.register(target)?;
                    return self.sink.copy(target, source);
                }
                let value = self.value(value, 0)?;
                match destination {
                    Location::Register { slice } if slice.root == "dit" => {
                        if slice.low_bit != 0 || slice.bits != 64 {
                            return Err(Stop::Malformed);
                        }
                        let value = self.fit(value, 64)?;
                        // The register definition makes later DIT reads precise.
                        // The separate effect keeps the write visible without a read.
                        self.sink.emit(
                            Op::Aarch64DitWrite { value: value.id },
                            0,
                            Class::Tuple,
                            Basis::Derived,
                        )?;
                        self.write_slice(slice, value, *zero_extend_upper)
                    }
                    Location::Register { slice } => {
                        self.write_slice(slice, value, *zero_extend_upper)
                    }
                    Location::Memory { address, bits } => {
                        if *bits == 0 || *bits % 8 != 0 || *bits > 128 {
                            return Err(Stop::Malformed);
                        }
                        let value = self.fit(value, *bits)?;
                        let address = self.address(address)?;
                        self.store(address, value)
                    }
                }
            }
            Effect::StorePair {
                address,
                element_bits,
                first,
                second,
            } => {
                if address.segment.is_some() || !matches!(element_bits, 8 | 16 | 32 | 64 | 128) {
                    return Err(Stop::Malformed);
                }
                let first = self.value(first, 0)?;
                let first = self.fit(first, *element_bits)?;
                let second = self.value(second, 0)?;
                let second = self.fit(second, *element_bits)?;
                let base = self.address(address)?;
                self.store(base, first)?;
                let step = self
                    .sink
                    .constant(u128::from(*element_bits / 8), base.bits)?;
                let next = self.binary(BinaryOp::Add, base, step)?;
                self.store(next, second)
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
                    return Err(Stop::Malformed);
                }
                let at = self.value(address, 0)?;
                if *store {
                    let value = if *register == 0 {
                        self.sink.constant(0, 128)?
                    } else {
                        self.read_slice(&r5900_gpr_slice(*register, 128))?
                    };
                    self.store(at, value)
                } else {
                    let value = self.load_at(at, 128)?;
                    if *register != 0 {
                        self.write_slice(&r5900_gpr_slice(*register, 128), value, false)?;
                    }
                    Ok(())
                }
            }
            Effect::StoreAligned {
                address,
                bits,
                value,
            } => {
                if !matches!(bits, 8 | 16 | 32 | 128) {
                    return Err(Stop::Malformed);
                }
                let value = self.value(value, 0)?;
                let value = self.fit(value, *bits)?;
                let at = self.address(address)?;
                let at = if *bits == 8 {
                    at
                } else {
                    let group = !u128::from(bits / 8 - 1) & mask(at.bits);
                    let group = self.sink.constant(group, at.bits)?;
                    self.binary(BinaryOp::And, at, group)?
                };
                self.store(at, value)
            }
            Effect::StoreWords32 { address, values } => {
                if !(1..=32).contains(&values.len())
                    || address.address_bits != 32
                    || address.segment.is_some()
                {
                    return Err(Stop::Malformed);
                }
                let mut words = Vec::with_capacity(values.len());
                for value in values {
                    let value = self.value(value, 0)?;
                    words.push(self.fit(value, 32)?);
                }
                let base = self.address(address)?;
                for (index, word) in words.into_iter().enumerate() {
                    let at = if index == 0 {
                        base
                    } else {
                        let offset = self.sink.constant(4 * index as u128, 32)?;
                        self.binary(BinaryOp::Add, base, offset)?
                    };
                    self.store(at, word)?;
                }
                Ok(())
            }
            Effect::DiscardLoad { address, bits } => self.load(address, *bits).map(|_| ()),
            // PowerPC single-precision loads and stores (IR schema 1061): an
            // ordinary memory access and a pure conversion of its bits, so
            // the address is the access's own and no intrinsic reads the
            // stack pointer that forms it.
            Effect::PowerFloat {
                op: PowerFloatOp::WidenSingle,
                operands,
                destination: Some(Location::Register { slice }),
                cr_field: None,
                duplicate_ps1,
                ..
            } if schema_version >= crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION => {
                let [operand] = operands.as_slice() else {
                    return Err(Stop::Malformed);
                };
                if slice.low_bit != 0
                    || slice.bits != 64
                    || !crate::power_ir::is_float_root(&slice.root)
                {
                    return Err(Stop::Malformed);
                }
                let raw = self.value(operand, 0)?;
                let raw = self.fit(raw, 32)?;
                let widened = self.value_op(ValueOp::PowerSingle { widen: true }, &[raw], 64)?;
                self.write_slice(slice, widened, false)?;
                if *duplicate_ps1 {
                    let Some(ps1) = crate::power_ir::ps1_root_for(&slice.root) else {
                        return Err(Stop::Malformed);
                    };
                    self.write_slice(
                        &RegisterSlice {
                            root: ps1.to_owned().into(),
                            low_bit: 0,
                            bits: 64,
                        },
                        widened,
                        false,
                    )?;
                }
                Ok(())
            }
            Effect::PowerFloat {
                op:
                    op @ (PowerFloatOp::NarrowSingleStore { big_endian }
                    | PowerFloatOp::PairedSingleStore { big_endian }),
                operands,
                destination: Some(Location::Memory { address, bits }),
                cr_field: None,
                ..
            } if schema_version >= crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION => {
                if operands.len() != op.operand_count() || Some(*bits) != op.store_bits() {
                    return Err(Stop::Malformed);
                }
                let mut words = Vec::with_capacity(operands.len());
                for operand in operands {
                    let value = self.value(operand, 0)?;
                    let value = self.fit(value, 64)?;
                    let narrowed =
                        self.value_op(ValueOp::PowerSingle { widen: false }, &[value], 32)?;
                    words.push(if *big_endian {
                        self.value_op(ValueOp::ByteSwap { lane_bits: 32 }, &[narrowed], 32)?
                    } else {
                        narrowed
                    });
                }
                let base = self.address(address)?;
                for (index, word) in words.into_iter().enumerate() {
                    let at = if index == 0 {
                        base
                    } else {
                        let offset = self.sink.constant(4 * index as u128, base.bits)?;
                        self.binary(BinaryOp::Add, base, offset)?
                    };
                    self.store(at, word)?;
                }
                Ok(())
            }
            Effect::Flags {
                op,
                rule,
                left,
                right,
                bits,
            } => self.flag_rule(*op, *rule, left, right, *bits, None),
            Effect::Arm32GuardedFlags {
                condition,
                op,
                rule,
                left,
                right,
                bits,
            } => self.flag_rule(*op, *rule, left, right, *bits, Some(*condition)),
            Effect::AbiCall {
                target,
                convention,
                link_address,
                ..
            } => self.call(
                target,
                Some(*convention),
                *link_address,
                *convention == CallConvention::GoInternalArm64,
            ),
            Effect::Call { target } => self.call(target, None, None, false),
            Effect::X86BitTest {
                target,
                index,
                update: Some(update),
                bits,
            } => self.bit_test_update(target, index, *update, *bits),
            Effect::Aarch64CompareAndSwap {
                compare,
                value,
                address,
                bits,
            } => self.compare_and_swap(compare, value, address, *bits),
            Effect::X86CompareExchange {
                destination,
                source,
                bits,
            } => {
                if self.compare_exchange(destination, source, *bits)? {
                    Ok(())
                } else {
                    self.intrinsic_effect(effect)
                }
            }
            // A profiling call's clobbers are a rule of the call, in the
            // plan's bounded unknowns: nothing is run for them.
            effect if profiling_clobber(effect) => Ok(()),
            Effect::Opaque { reason } | Effect::BoundedOpaque { reason, .. } => {
                let memory = match effect {
                    Effect::BoundedOpaque { memory, .. } => *memory,
                    _ => true,
                };
                let reason = self.sink.symbol(reason);
                self.sink
                    .emit(
                        Op::OpaqueEffect { reason, memory },
                        0,
                        Class::Tuple,
                        Basis::Unknown,
                    )
                    .map(|_| ())
            }
            Effect::Aarch64ConditionalCompare {
                code,
                op,
                left,
                right,
                bits,
                fallback,
            } if self.ccmp_flags => {
                self.conditional_compare(effect, *code, *op, left, right, *bits, *fallback)
            }
            Effect::Arm32Float {
                op,
                bits,
                fixed_bits,
                fraction_bits,
                operands,
                destination,
            } if *op != crate::ir::Arm32FloatOp::TransferFlags => self.arm32_float(
                *op,
                *bits,
                (*fixed_bits, *fraction_bits),
                operands,
                destination.as_ref(),
            ),
            _ => self.intrinsic_effect(effect),
        }
    }

    /// A VFP operation (`Effect::Arm32Float`) as two pure values of its
    /// operands and FPSCR's controls: the result, written to the
    /// destination's slice (the other word of an S register's root kept)
    /// or, for a comparison, to FPSCR.NZCV; and the exception bits it
    /// raises, ORed into FPSCR's cumulative flags. Both read the state
    /// before the instruction.
    fn arm32_float(
        &mut self,
        op: crate::ir::Arm32FloatOp,
        bits: u16,
        (fixed_bits, fraction_bits): (Option<u8>, Option<u8>),
        operands: &[Value],
        destination: Option<&RegisterSlice>,
    ) -> Result<(), Stop> {
        use crate::ir::{ARM32_FPSCR, ARM32_FPSCR_NZCV, ARM32_FPSCR_STATUS};
        if !crate::ir::arm32_float_valid(op, bits, fixed_bits, fraction_bits, operands, destination)
        {
            return Err(Stop::Malformed);
        }
        let mut args = Vec::with_capacity(operands.len() + 1);
        for operand in operands {
            let value = self.value(operand, 0)?;
            args.push(self.fit(value, op.operand_bits(bits))?);
        }
        let control = self.sink.register(ARM32_FPSCR)?;
        args.push(self.sink.read(control)?);
        let value_op = |exceptions| ValueOp::Arm32Float {
            op,
            bits,
            fixed_bits,
            fraction_bits,
            exceptions,
        };
        let result_bits = destination.map_or(32, |slice| u16::from(slice.bits));
        let result = self.value_op(value_op(false), &args, result_bits)?;
        let raised = self.value_op(value_op(true), &args, 32)?;
        let status = self.sink.register(ARM32_FPSCR_STATUS)?;
        let old = self.sink.read(status)?;
        let new = self.binary(BinaryOp::Or, old, raised)?;
        self.sink.write(status, new)?;
        match destination {
            Some(slice) => self.write_slice(slice, result, false),
            None => {
                let nzcv = self.sink.register(ARM32_FPSCR_NZCV)?;
                self.sink.write(nzcv, result)
            }
        }
    }

    /// Lower every effect of an instruction whose results are modeled.
    fn full(
        &mut self,
        instruction: &InstructionIr,
        schema_version: u32,
    ) -> Result<ControlValues, Stop> {
        let mut values = ControlValues::default();
        for (index, effect) in instruction.effects.iter().enumerate() {
            self.effect_index = index;
            self.effect(effect, &mut values, schema_version)?;
        }
        self.sink.flush_stores()?;
        Ok(values)
    }

    /// Lower an instruction whose results are unknown: its calls and its
    /// control effects, which read only the state before it, then one
    /// opaque effect that stands for everything else.
    fn unknown(
        &mut self,
        instruction: &InstructionIr,
        reason: &str,
    ) -> Result<ControlValues, Stop> {
        let mut values = ControlValues::default();
        for effect in &instruction.effects {
            self.nodes = 0;
            match effect {
                Effect::Call { target } => self.call(target, None, None, false)?,
                Effect::AbiCall {
                    target,
                    convention: CallConvention::MipsO32,
                    ..
                } => {
                    self.call(target, None, None, false)?;
                }
                Effect::AbiCall {
                    target,
                    convention,
                    link_address,
                    ..
                } => {
                    self.call(target, Some(*convention), *link_address, false)?;
                }
                _ => {
                    self.control(effect, &mut values)?;
                }
            }
        }
        self.opaque(instruction, reason)?;
        Ok(values)
    }

    fn opaque(&mut self, instruction: &InstructionIr, reason: &str) -> Result<(), Stop> {
        let reason = instruction
            .effects
            .iter()
            .find_map(|effect| match effect {
                Effect::Opaque { reason } => Some(reason.as_str()),
                _ => None,
            })
            .unwrap_or(reason);
        let reason = self.sink.symbol(reason);
        self.sink
            .emit(
                Op::OpaqueEffect {
                    reason,
                    memory: true,
                },
                0,
                Class::Tuple,
                Basis::Unknown,
            )
            .map(|_| ())
    }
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

fn location_variable(location: &Location, reads: &mut BTreeSet<Variable>) -> Variable {
    match location {
        Location::Register { slice } => register(&slice.root),
        Location::Memory { address, .. } => {
            address_reads(address, reads);
            Variable::Memory
        }
    }
}

/// Variables an IR value reads, with the IR's own validity rules.
fn value_reads<'a>(
    values: impl IntoIterator<Item = &'a Value>,
    reads: &mut BTreeSet<Variable>,
) -> Result<(), Stop> {
    let mut pending: Vec<_> = values.into_iter().collect();
    let mut nodes = 0;
    while let Some(value) = pending.pop() {
        nodes += 1;
        if nodes > MAX_EXPRESSION_NODES {
            return Err(Stop::Malformed);
        }
        match value {
            Value::Read { location } => {
                let variable = location_variable(location, reads);
                reads.insert(variable);
            }
            Value::ReadMemoryLanes {
                address,
                bits,
                lane_bits,
            } => {
                if !valid_vector_lanes(*bits, *lane_bits) {
                    return Err(Stop::Malformed);
                }
                address_reads(address, reads);
                reads.insert(Variable::Memory);
            }
            Value::Address { address, .. } => address_reads(address, reads),
            Value::Extend { value, .. } | Value::ByteSwap { value, .. } => pending.push(value),
            Value::CountLeadingZeros { value, bits } => {
                if !matches!(bits, 8 | 16 | 32 | 64) {
                    return Err(Stop::Malformed);
                }
                pending.push(value);
            }
            Value::MultiplyHigh { left, right, .. } => {
                if direct_value_bits(left) != Some(64) || direct_value_bits(right) != Some(64) {
                    return Err(Stop::Malformed);
                }
                pending.extend([left.as_ref(), right.as_ref()]);
            }
            Value::MipsDivide { left, right, .. } => {
                if direct_value_bits(left) != Some(32) || direct_value_bits(right) != Some(32) {
                    return Err(Stop::Malformed);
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
                    return Err(Stop::Malformed);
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
                    return Err(Stop::Malformed);
                }
                pending.push(value);
            }
            Value::Binary { left, right, .. } | Value::Arm32Add8Ge { left, right } => {
                pending.extend([left.as_ref(), right.as_ref()]);
            }
            Value::Arm32Select8 { left, right, ge } => {
                pending.extend([left.as_ref(), right.as_ref(), ge.as_ref()]);
            }
            Value::Aarch64Intrinsic { op, operands } => {
                if !op.valid() || operands.len() != op.operand_bits().len() {
                    return Err(Stop::Malformed);
                }
                pending.extend(operands.iter());
            }
            Value::PowerVector { op, operands } => {
                if operands.len() != op.operand_bits().len() {
                    return Err(Stop::Malformed);
                }
                if op.reads_memory() {
                    reads.insert(Variable::Memory);
                }
                pending.extend(operands.iter());
            }
            Value::Aarch64Aes {
                op,
                state,
                round_key,
            } => {
                if !op.valid_inputs(state, round_key.as_deref()) {
                    return Err(Stop::Malformed);
                }
                reads.insert(register(&state.root));
                if let Some(key) = round_key {
                    reads.insert(register(&key.root));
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
                    return Err(Stop::Malformed);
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
                    SelectCondition::R5900 { .. } => return Err(Stop::Malformed),
                    SelectCondition::Compare { operands, .. } => {
                        pending.extend(operands.iter());
                        None
                    }
                };
                reads.extend(tested);
                pending.extend([when_true.as_ref(), when_false.as_ref()]);
            }
            Value::Constant { .. } => {}
        }
    }
    Ok(())
}

fn aarch64_fp_register(slice: &RegisterSlice, bits: u16) -> bool {
    slice.low_bit == 0
        && u16::from(slice.bits) == bits
        && aarch64_vector_index(&slice.root).is_some()
}

fn aarch64_integer_index(root: &str) -> Option<u8> {
    match *root.as_bytes() {
        [b'x', ones @ b'0'..=b'9'] => Some(ones - b'0'),
        [b'x', tens @ b'1'..=b'2', ones @ b'0'..=b'9'] => Some((tens - b'0') * 10 + ones - b'0'),
        [b'x', b'3', b'0'] => Some(30),
        _ => None,
    }
}

fn aarch64_fixed_register(slice: &RegisterSlice, bits: u16) -> bool {
    slice.low_bit == 0
        && u16::from(slice.bits) == bits
        && aarch64_integer_index(&slice.root).is_some()
}

/// Variables an effect kept as an intrinsic reads, and the variables it
/// writes in result order. The rules are those of the IR schema: the same
/// reads, writes and validity checks the legacy SSA builder applies.
/// Whether an [`Effect::X86Float`] has a shape its documentation allows:
/// an XMM root, or for a conversion to an integer a whole 32- or 64-bit
/// general register of `integer_bits`, and an integer width exactly for
/// the conversions.
pub(crate) fn x86_float_valid(
    op: crate::ir::X86FloatOp,
    bits: u16,
    integer_bits: Option<u16>,
    slice: &RegisterSlice,
) -> bool {
    use crate::ir::X86FloatOp::{FromSigned, Narrow, PackedNarrow, PackedWiden, Widen};
    let conversion = op == FromSigned || op.to_integer() || op.is_packed_integer();
    let widths = match op {
        Widen | PackedWiden => bits == 64,
        Narrow | PackedNarrow => bits == 32,
        _ => matches!(bits, 32 | 64),
    };
    let integer = match integer_bits {
        // A packed conversion converts doublewords only.
        Some(width) if op.is_packed() => conversion && width == 32,
        Some(width) => conversion && matches!(width, 32 | 64),
        None => !conversion,
    };
    let register = if op.to_integer() {
        slice.low_bit == 0
            && Some(u16::from(slice.bits)) == integer_bits
            && !slice.root.starts_with("xmm")
    } else {
        slice.low_bit == 0 && slice.bits == 128 && slice.root.starts_with("xmm")
    };
    widths && integer && register
}

fn effect_access(effect: &Effect) -> Result<(BTreeSet<Variable>, Vec<Variable>), Stop> {
    let mut reads = BTreeSet::new();
    let mut writes = Vec::new();
    let width_matches = |location: &Location, bits: u16| match location {
        Location::Register { slice } => u16::from(slice.bits) == bits,
        Location::Memory { bits: width, .. } => *width == bits,
    };
    match effect {
        Effect::SpuLocalStoreQuadword {
            address,
            lanes,
            store,
        } => {
            value_reads([address.as_ref()], &mut reads)?;
            reads.insert(Variable::Memory);
            if *store {
                reads.extend(lanes.iter().map(|lane| register(&lane.root)));
                writes.push(Variable::Memory);
            } else {
                writes.extend(lanes.iter().map(|lane| register(&lane.root)));
            }
        }
        Effect::StoreMemoryLanes {
            address,
            register_bits,
            lane_bits,
            values,
        } => {
            if !(1..=4).contains(&values.len()) || !valid_vector_lanes(*register_bits, *lane_bits) {
                return Err(Stop::Malformed);
            }
            address_reads(address, &mut reads);
            value_reads(values, &mut reads)?;
            reads.insert(Variable::Memory);
            writes.push(Variable::Memory);
        }
        Effect::X86Divide { divisor, bits, .. } => {
            if !matches!(bits, 8 | 16 | 32 | 64) {
                return Err(Stop::Malformed);
            }
            value_reads([divisor], &mut reads)?;
            reads.insert(register("rax"));
            writes.push(register("rax"));
            if *bits != 8 {
                reads.insert(register("rdx"));
                writes.push(register("rdx"));
            }
            writes.push(Variable::Flags);
        }
        Effect::X86BitTest {
            target,
            index,
            update,
            ..
        } => {
            value_reads([index], &mut reads)?;
            let target = location_variable(target, &mut reads);
            reads.insert(target.clone());
            reads.insert(Variable::Flags);
            if update.is_some() {
                writes.push(target);
            }
            writes.push(Variable::Flags);
        }
        Effect::X86BitCount {
            destination,
            source,
            ..
        } => {
            value_reads([source], &mut reads)?;
            let root = register(&destination.root);
            if destination.bits == 16 {
                reads.insert(root.clone());
            }
            writes.extend([root, Variable::Flags]);
        }
        Effect::X86Float {
            op,
            bits,
            integer_bits,
            register: slice,
            source,
        } => {
            if !x86_float_valid(*op, *bits, *integer_bits, slice) {
                return Err(Stop::Malformed);
            }
            value_reads([source], &mut reads)?;
            let root = register(&slice.root);
            if !op.to_integer() && !op.is_packed() {
                reads.insert(root.clone());
            }
            reads.insert(register("mxcsr"));
            reads.insert(register("mxcsr_status"));
            writes.push(if op.is_comparison() {
                Variable::Flags
            } else {
                root
            });
            writes.push(register("mxcsr_status"));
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
                return Err(Stop::Malformed);
            }
            value_reads(sources, &mut reads)?;
            writes.push(register(&destination.root));
        }
        Effect::R5900Vector {
            op,
            mask,
            destination,
            sources,
        } => {
            if !crate::ir::r5900_vector_valid(*op, *mask, destination, sources) {
                return Err(Stop::Malformed);
            }
            value_reads(sources, &mut reads)?;
            let root = register(&destination.root);
            if *mask != 15 {
                // The lanes outside the mask keep their value.
                reads.insert(root.clone());
            }
            writes.push(root);
        }
        Effect::R5900System {
            op,
            immediate,
            source,
        } => {
            if !op.valid(*immediate, source.as_ref()) {
                return Err(Stop::Malformed);
            }
            value_reads(source.iter(), &mut reads)?;
            reads.extend(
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
                return Err(Stop::Malformed);
            }
            address_reads(address, &mut reads);
            reads.insert(Variable::Memory);
            if *gpr != 0 {
                reads.insert(register(&r5900_gpr_slice(*gpr, 128).root));
            }
            if op.is_store() {
                writes.push(Variable::Memory);
            } else if *gpr != 0 {
                writes.push(register(&r5900_gpr_slice(*gpr, 128).root));
            }
        }
        Effect::X86WideMultiply {
            multiplier, bits, ..
        } => {
            if !matches!(bits, 8 | 16 | 32 | 64) {
                return Err(Stop::Malformed);
            }
            value_reads([multiplier], &mut reads)?;
            reads.insert(register("rax"));
            writes.push(register("rax"));
            if *bits != 8 {
                if *bits == 16 {
                    reads.insert(register("rdx"));
                }
                writes.push(register("rdx"));
            }
            writes.push(Variable::Flags);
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
                    matches!(bits, 16 | 32 | 64)
                        && (!exact || *round == Aarch64RoundingMode::Fpcr)
                        && destination == merge_from
                }
                _ => matches!(bits, 32 | 64),
            };
            if !valid_width
                || operands.len() != op.operand_count()
                || destination.is_none() != op.is_comparison()
                || destination.is_some() != merge_from.is_some()
                || !destination.as_ref().is_none_or(full_vector)
                || !merge_from.as_ref().is_none_or(full_vector)
            {
                return Err(Stop::Malformed);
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
                    return Err(Stop::Malformed);
                }
            }
            value_reads(operands, &mut reads)?;
            reads.insert(register("fpcr"));
            if op.reads_nzcv() {
                reads.insert(Variable::Nzcv);
            }
            if let Some(source) = merge_from {
                reads.insert(register(&source.root));
            }
            writes.push(
                destination
                    .as_ref()
                    .map_or(Variable::Nzcv, |slice| register(&slice.root)),
            );
            if op.updates_fpsr() {
                reads.insert(register("fpsr"));
                writes.push(register("fpsr"));
            }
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
            if !valid_width
                || !aarch64_fp_register(destination, 128)
                || operands.len() != op.operand_count()
                || operands
                    .iter()
                    .any(|operand| !aarch64_fp_register(operand, input_bits))
                || (*op == Aarch64VectorFloatOp::FusedMultiplyAdd
                    && operands[0].root != destination.root)
            {
                return Err(Stop::Malformed);
            }
            reads.extend(operands.iter().map(|slice| register(&slice.root)));
            reads.insert(register("fpcr"));
            let output = register(&destination.root);
            if preserve_low {
                reads.insert(output.clone());
            }
            writes.push(output);
            if op.updates_fpsr() {
                reads.insert(register("fpsr"));
                writes.push(register("fpsr"));
            }
        }
        // A VFP operation reads its operands and FPSCR's controls, and
        // writes the root of its destination (keeping the other word of an
        // S register, so reading it too) or FPSCR.NZCV, then adds to the
        // cumulative flags. `TransferFlags` copies FPSCR.NZCV to APSR.
        Effect::Arm32Float {
            op,
            bits,
            fixed_bits,
            fraction_bits,
            operands,
            destination,
        } => {
            if !crate::ir::arm32_float_valid(
                *op,
                *bits,
                *fixed_bits,
                *fraction_bits,
                operands,
                destination.as_ref(),
            ) {
                return Err(Stop::Malformed);
            }
            value_reads(operands, &mut reads)?;
            if *op == crate::ir::Arm32FloatOp::TransferFlags {
                reads.insert(register(crate::ir::ARM32_FPSCR_NZCV));
                writes.push(Variable::Nzcv);
            } else {
                let status = register(crate::ir::ARM32_FPSCR_STATUS);
                reads.insert(register(crate::ir::ARM32_FPSCR));
                reads.insert(status.clone());
                match destination {
                    Some(slice) => {
                        let root = register(&slice.root);
                        if slice.bits != 64 {
                            reads.insert(root.clone());
                        }
                        writes.push(root);
                    }
                    None => writes.push(register(crate::ir::ARM32_FPSCR_NZCV)),
                }
                writes.push(status);
            }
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
            if !matches!(floating_bits, 16 | 32 | 64)
                || !matches!(integer_bits, 32 | 64)
                || u16::from(*fractional_bits) > *integer_bits
            {
                return Err(Stop::Malformed);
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
                return Err(Stop::Malformed);
            }
            value_reads([source.as_ref()], &mut reads)?;
            reads.insert(register("fpcr"));
            reads.insert(register("fpsr"));
            if let Some(slice) = merge_from {
                reads.insert(register(&slice.root));
            }
            if let Some(slice) = destination {
                writes.push(register(&slice.root));
            }
            writes.push(register("fpsr"));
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
                return Err(Stop::Malformed);
            }
            value_reads(operands, &mut reads)?;
            if let Some(dest) = destination {
                let output = location_variable(dest, &mut reads);
                if matches!(dest, Location::Memory { .. }) {
                    reads.insert(Variable::Memory);
                }
                writes.push(output);
                if *duplicate_ps1
                    && let Location::Register { slice } = dest
                    && let Some(ps1) = crate::power_ir::ps1_root_for(&slice.root)
                {
                    writes.push(register(ps1));
                }
            } else if let Some(field) = cr_field {
                let base = 4 * usize::from(*field);
                for bit in 0..4 {
                    writes.push(register(crate::power_ir::CR_BITS[base + bit]));
                }
            }
        }
        Effect::X86FlagUpdate { flag, .. } => {
            let variable = match flag {
                X86Flag::Carry => Variable::Flags,
                X86Flag::Direction => Variable::DirectionFlag,
            };
            reads.insert(variable.clone());
            writes.push(variable);
        }
        Effect::X86LoadAh => {
            reads.insert(Variable::Flags);
            reads.insert(register("rax"));
            writes.push(register("rax"));
        }
        Effect::X86RotateCarry {
            destination,
            count,
            bits,
            ..
        } => {
            if !matches!(bits, 8 | 16 | 32 | 64) || !width_matches(destination, *bits) {
                return Err(Stop::Malformed);
            }
            value_reads([count], &mut reads)?;
            let target = location_variable(destination, &mut reads);
            reads.insert(target.clone());
            reads.insert(Variable::Flags);
            writes.extend([target, Variable::Flags]);
        }
        Effect::X86DoubleShift {
            destination,
            source,
            count,
            bits,
            ..
        } => {
            if !matches!(bits, 16 | 32 | 64) || !width_matches(destination, *bits) {
                return Err(Stop::Malformed);
            }
            value_reads([source, count], &mut reads)?;
            let target = location_variable(destination, &mut reads);
            reads.insert(target.clone());
            reads.insert(Variable::Flags);
            writes.extend([target, Variable::Flags]);
        }
        Effect::X86CompareExchange {
            destination,
            source,
            bits,
        } => {
            if !matches!(bits, 8 | 16 | 32 | 64) || !width_matches(destination, *bits) {
                return Err(Stop::Malformed);
            }
            value_reads([source], &mut reads)?;
            let target = location_variable(destination, &mut reads);
            let rax = register("rax");
            reads.insert(target.clone());
            reads.insert(rax.clone());
            if target != rax {
                writes.push(target);
            }
            writes.extend([rax, Variable::Flags]);
        }
        Effect::X86String {
            op,
            element_bits,
            repeat,
        } => {
            if !matches!(element_bits, 8 | 16 | 32 | 64) || !repeat.valid_for(*op) {
                return Err(Stop::Malformed);
            }
            let mut update = |root: &str, reads: &mut BTreeSet<Variable>| {
                reads.insert(register(root));
                writes.push(register(root));
            };
            reads.insert(Variable::DirectionFlag);
            if op.compares() {
                reads.insert(Variable::Flags);
            }
            reads.insert(Variable::Memory);
            if op.reads_source_index() {
                update("rsi", &mut reads);
            }
            if op.reads_destination_index() {
                update("rdi", &mut reads);
            }
            if *repeat != X86Repeat::None {
                update("rcx", &mut reads);
            }
            if *op == X86StringOp::Load {
                update("rax", &mut reads);
            } else if op.reads_accumulator() {
                reads.insert(register("rax"));
            }
            if op.writes_memory() {
                writes.push(Variable::Memory);
            }
            if op.compares() {
                writes.push(Variable::Flags);
            }
        }
        Effect::X86System { op } => match op {
            X86SystemOp::Cpuid => {
                reads.insert(register("rax"));
                reads.insert(register("rcx"));
                writes.extend(["rax", "rbx", "rcx", "rdx"].map(register));
            }
            X86SystemOp::Rdtsc => writes.extend(["rax", "rdx"].map(register)),
            X86SystemOp::Syscall => {
                reads.extend(["rax", "rdi", "rsi", "rdx", "r10", "r8", "r9", "rsp"].map(register));
                reads.insert(Variable::Memory);
            }
            // A call into the kernel: its outputs are the registers the
            // convention lets the kernel define (see `X86SystemOp`).
            X86SystemOp::WindowsSystemCall => {
                reads.extend(["rax", "r10", "rdx", "r8", "r9", "rsp"].map(register));
                reads.insert(Variable::Memory);
                writes.extend(["rax", "rcx", "rdx", "r8", "r9", "r10", "r11"].map(register));
                writes.extend(["xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5"].map(register));
                writes.extend([Variable::Flags, Variable::Memory]);
            }
            X86SystemOp::LinuxSystemCall => {
                reads.extend(["rax", "rdi", "rsi", "rdx", "r10", "r8", "r9"].map(register));
                reads.insert(Variable::Memory);
                writes.extend(["rax", "rcx", "r11"].map(register));
                writes.extend(["fs", "gs"].map(|segment| Variable::SegmentBase {
                    segment: segment.to_owned(),
                }));
                writes.extend([Variable::Flags, Variable::Memory]);
            }
            X86SystemOp::Breakpoint
            | X86SystemOp::UndefinedOpcode
            | X86SystemOp::Halt
            | X86SystemOp::FastFail => {}
        },
        Effect::Aarch64LoadTag {
            base, destination, ..
        } => {
            // Both operands are sampled before the write. The set keeps one
            // input for LDG Xt, [Xt]. Sequence this external tag read with
            // memory without modeling the tag as a load of ordinary bytes.
            reads.insert(register(&base.root));
            reads.insert(Variable::Memory);
            if let Some(old) = destination {
                reads.insert(register(&old.root));
                writes.push(register(&old.root));
            }
        }
        Effect::Aarch64PointerAuth {
            pointer,
            modifier,
            modifier2,
            destination,
            ..
        } => {
            value_reads([pointer], &mut reads)?;
            value_reads(
                modifier.as_deref().into_iter().chain(modifier2.as_deref()),
                &mut reads,
            )?;
            if let Some(slice) = destination {
                if slice.bits != 64 || slice.low_bit != 0 {
                    return Err(Stop::Malformed);
                }
                writes.push(register(&slice.root));
            }
        }
        Effect::Aarch64Divide {
            destination,
            dividend,
            divisor,
            bits,
            ..
        } => {
            if !matches!(bits, 32 | 64) || u16::from(destination.bits) != *bits {
                return Err(Stop::Malformed);
            }
            value_reads([dividend, divisor], &mut reads)?;
            writes.push(register(&destination.root));
        }
        Effect::Aarch64ConditionalCompare {
            op,
            code,
            left,
            right,
            bits,
            ..
        } => {
            if !matches!(bits, 32 | 64)
                || *code >= 16
                || !matches!(op, BinaryOp::Add | BinaryOp::Subtract)
            {
                return Err(Stop::Malformed);
            }
            value_reads([left, right], &mut reads)?;
            reads.insert(Variable::Nzcv);
            writes.push(Variable::Nzcv);
        }
        Effect::Aarch64CompareAndSwap {
            compare,
            value,
            address,
            bits,
        } => {
            if !matches!(bits, 8 | 16 | 32 | 64) {
                return Err(Stop::Malformed);
            }
            value_reads([value], &mut reads)?;
            address_reads(address, &mut reads);
            reads.insert(register(&compare.root));
            reads.insert(Variable::Memory);
            writes.extend([register(&compare.root), Variable::Memory]);
        }
        Effect::Aarch64StoreExclusive {
            status,
            value,
            address,
            bits,
        } => {
            if !matches!(bits, 8 | 16 | 32 | 64) {
                return Err(Stop::Malformed);
            }
            value_reads([value], &mut reads)?;
            address_reads(address, &mut reads);
            reads.insert(Variable::Memory);
            writes.extend([register(&status.root), Variable::Memory]);
        }
        Effect::Aarch64ReverseBits {
            destination,
            source,
            bits,
        } => {
            if !matches!(bits, 32 | 64) || u16::from(destination.bits) != *bits {
                return Err(Stop::Malformed);
            }
            value_reads([source], &mut reads)?;
            writes.push(register(&destination.root));
        }
        // A system instruction (IR schema 47): a side effect that reads its
        // source and writes its destination; the calls read the argument
        // registers and leave the result registers, NZCV (SVC) and memory
        // to the operating system.
        Effect::Aarch64System {
            op,
            name,
            immediate,
            source,
            destination,
        } => {
            if !op.valid(name, *immediate, source.as_ref(), destination.as_ref()) {
                return Err(Stop::Malformed);
            }
            if let Some(source) = source {
                value_reads([source], &mut reads)?;
            }
            for root in op.call_arguments(name) {
                reads.insert(register(root));
            }
            if op.writes_memory() {
                reads.insert(Variable::Memory);
            }
            if let Some(slice) = destination {
                writes.push(register(&slice.root));
            }
            writes.extend(op.call_results().iter().map(|root| register(root)));
            if *op == crate::ir::Aarch64SystemOp::SupervisorCall {
                writes.push(Variable::Nzcv);
            }
            if op.writes_memory() {
                writes.push(Variable::Memory);
            }
        }
        // An ARM32 system instruction (IR schema 61): a side effect that
        // reads its source and the registers it passes, and writes its
        // destination and the state its handler defines.
        Effect::Arm32System {
            op,
            name,
            immediate,
            source,
            destination,
        } => {
            if !op.valid(name, *immediate, source.as_ref(), destination.as_ref()) {
                return Err(Stop::Malformed);
            }
            if let Some(source) = source {
                value_reads([source], &mut reads)?;
            }
            for root in op.reads() {
                reads.insert(register(root));
            }
            if op.writes_memory() {
                reads.insert(Variable::Memory);
            }
            if let Some(slice) = destination {
                writes.push(register(&slice.root));
            }
            writes.extend(op.results(name).iter().map(|root| register(root)));
            if op.writes_nzcv(name) {
                writes.push(Variable::Nzcv);
            }
            if op.writes_memory() {
                writes.push(Variable::Memory);
            }
        }
        // Every other effect has a first-class lowering.
        _ => return Err(Stop::Internal("effect has no intrinsic form")),
    }
    Ok((reads, writes))
}

/// Registers a caller may rely on at a return, over every supported ISA.
/// Observing more than a convention preserves only keeps more definitions.
const PRESERVED_CANDIDATES: &[&str] = &[
    "rsp",
    "rbx",
    "rbp",
    "rsi",
    "rdi",
    "r12",
    "r13",
    "r14",
    "r15",
    "esp",
    "ebx",
    "ebp",
    "esi",
    "edi",
    "sp",
    "x19",
    "x20",
    "x21",
    "x22",
    "x23",
    "x24",
    "x25",
    "x26",
    "x27",
    "x28",
    "x29",
    "x30",
    "arm_r4",
    "arm_r5",
    "arm_r6",
    "arm_r7",
    "arm_r8",
    "arm_r9",
    "arm_r10",
    "arm_r11",
    "arm_r13",
    "ra",
    "gp",
    "tp",
    "s0",
    "s1",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
    "s7",
    "s8",
    "s9",
    "s10",
    "s11",
    "ppc_r1",
    "ppc_r2",
    "ppc_r13",
    "ppc_r14",
    "ppc_r15",
    "ppc_r16",
    "ppc_r17",
    "ppc_r18",
    "ppc_r19",
    "ppc_r20",
    "ppc_r21",
    "ppc_r22",
    "ppc_r23",
    "ppc_r24",
    "ppc_r25",
    "ppc_r26",
    "ppc_r27",
    "ppc_r28",
    "ppc_r29",
    "ppc_r30",
    "ppc_r31",
    "ppc32_r1",
    "ppc32_r2",
    "ppc32_r13",
    "ppc32_r14",
    "ppc32_r15",
    "ppc32_r16",
    "ppc32_r17",
    "ppc32_r18",
    "ppc32_r19",
    "ppc32_r20",
    "ppc32_r21",
    "ppc32_r22",
    "ppc32_r23",
    "ppc32_r24",
    "ppc32_r25",
    "ppc32_r26",
    "ppc32_r27",
    "ppc32_r28",
    "ppc32_r29",
    "ppc32_r30",
    "ppc32_r31",
    "sparc_sp",
    "sparc_l0",
    "sparc_l1",
    "sparc_l2",
    "sparc_l3",
    "sparc_l4",
    "sparc_l5",
    "sparc_l6",
    "sparc_l7",
    "sparc_i0",
    "sparc_i1",
    "sparc_i2",
    "sparc_i3",
    "sparc_i4",
    "sparc_i5",
    "sparc_fp",
    "sparc_i7",
    "sparc_g2",
    "sparc_g3",
    "sparc_g6",
    "sparc_g7",
    "sparc32_sp",
    "sparc32_l0",
    "sparc32_l1",
    "sparc32_l2",
    "sparc32_l3",
    "sparc32_l4",
    "sparc32_l5",
    "sparc32_l6",
    "sparc32_l7",
    "sparc32_i0",
    "sparc32_i1",
    "sparc32_i2",
    "sparc32_i3",
    "sparc32_i4",
    "sparc32_i5",
    "sparc32_fp",
    "sparc32_i7",
    "sparc32_g2",
    "sparc32_g3",
    "sparc32_g6",
    "sparc32_g7",
    "avr_sp",
    "avr_w2",
    "avr_w4",
    "avr_w6",
    "avr_w8",
    "avr_w10",
    "avr_w12",
    "avr_w14",
    "avr_w16",
    "avr_w28",
    "xt_a1",
    "xt_a12",
    "xt_a13",
    "xt_a14",
    "xt_a15",
    "mips32_r16",
    "mips32_r17",
    "mips32_r18",
    "mips32_r19",
    "mips32_r20",
    "mips32_r21",
    "mips32_r22",
    "mips32_r23",
    "mips32_r28",
    "mips32_r29",
    "mips32_r30",
    "mips64_r16",
    "mips64_r17",
    "mips64_r18",
    "mips64_r19",
    "mips64_r20",
    "mips64_r21",
    "mips64_r22",
    "mips64_r23",
    "mips64_r28",
    "mips64_r29",
    "mips64_r30",
    "r5900_r16",
    "r5900_r17",
    "r5900_r18",
    "r5900_r19",
    "r5900_r20",
    "r5900_r21",
    "r5900_r22",
    "r5900_r23",
    "r5900_r28",
    "r5900_r29",
    "r5900_r30",
    "r5900_f20",
    "r5900_f21",
    "r5900_f22",
    "r5900_f23",
    "r5900_f24",
    "r5900_f25",
    "r5900_f26",
    "r5900_f27",
    "r5900_f28",
    "r5900_f29",
    "r5900_f30",
    "r5900_f31",
];

/// The PowerPC floating-point registers every PowerPC ABI preserves, from IR
/// schema 1061 (`POWER_FLOAT_IR_SCHEMA_VERSION`, the PowerPC profile layer): earlier
/// schemas keep the v0.2.0 exits, which do not observe them.
const POWER_FPR_PRESERVED: &[&str] = &[
    "ppc_f14", "ppc_f15", "ppc_f16", "ppc_f17", "ppc_f18", "ppc_f19", "ppc_f20", "ppc_f21",
    "ppc_f22", "ppc_f23", "ppc_f24", "ppc_f25", "ppc_f26", "ppc_f27", "ppc_f28", "ppc_f29",
    "ppc_f30", "ppc_f31",
];

/// The vector registers an Xbox 360 function keeps for its caller.
static XBOX_VECTOR_PRESERVED: [&str; 82] = [
    "ppc_v14", "ppc_v15", "ppc_v16", "ppc_v17", "ppc_v18", "ppc_v19", "ppc_v20", "ppc_v21",
    "ppc_v22", "ppc_v23", "ppc_v24", "ppc_v25", "ppc_v26", "ppc_v27", "ppc_v28", "ppc_v29",
    "ppc_v30", "ppc_v31", "ppc_v64", "ppc_v65", "ppc_v66", "ppc_v67", "ppc_v68", "ppc_v69",
    "ppc_v70", "ppc_v71", "ppc_v72", "ppc_v73", "ppc_v74", "ppc_v75", "ppc_v76", "ppc_v77",
    "ppc_v78", "ppc_v79", "ppc_v80", "ppc_v81", "ppc_v82", "ppc_v83", "ppc_v84", "ppc_v85",
    "ppc_v86", "ppc_v87", "ppc_v88", "ppc_v89", "ppc_v90", "ppc_v91", "ppc_v92", "ppc_v93",
    "ppc_v94", "ppc_v95", "ppc_v96", "ppc_v97", "ppc_v98", "ppc_v99", "ppc_v100", "ppc_v101",
    "ppc_v102", "ppc_v103", "ppc_v104", "ppc_v105", "ppc_v106", "ppc_v107", "ppc_v108", "ppc_v109",
    "ppc_v110", "ppc_v111", "ppc_v112", "ppc_v113", "ppc_v114", "ppc_v115", "ppc_v116", "ppc_v117",
    "ppc_v118", "ppc_v119", "ppc_v120", "ppc_v121", "ppc_v122", "ppc_v123", "ppc_v124", "ppc_v125",
    "ppc_v126", "ppc_v127",
];

const MIPS_PRESERVED: &[&str] = &[
    "mips_r16", "mips_r17", "mips_r18", "mips_r19", "mips_r20", "mips_r21", "mips_r22", "mips_r23",
    "mips_r29", "mips_r30",
];

const STACK_POINTERS: &[&str] = &["rsp", "esp", "sp", "arm_r13"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReturnKind {
    X86,
    Register,
    Arm32,
    Mips,
}

fn return_kind(instruction: &InstructionIr) -> Option<ReturnKind> {
    instruction.effects.iter().find_map(|effect| match effect {
        Effect::Return { .. } => Some(ReturnKind::X86),
        Effect::RegisterReturn { .. } => Some(ReturnKind::Register),
        Effect::Arm32Return { .. } => Some(ReturnKind::Arm32),
        Effect::MipsReturn { .. } => Some(ReturnKind::Mips),
        _ => None,
    })
}

#[derive(Debug, Clone, Default)]
struct Plan {
    darwin_stack_check: Option<u64>,
    unknowns: Option<Unknowns>,
    /// Reason the instruction's results are unknown although its shape is not.
    downgraded: Option<&'static str>,
    /// Even its control effects could not be lowered.
    control_failed: bool,
    uses: VarList,
    defs: VarList,
    /// Bounded opaque writes or observed additional call clobbers.
    bounded: Vec<VarId>,
    /// Go's stack-growth call, whose continuation restarts the function:
    /// what follows it keeps nothing the call could have changed.
    restarts: bool,
}

/// The variables one instruction reads or writes: almost always a few,
/// held inline.
type VarList = smallvec::SmallVec<[VarId; 8]>;

const VECTOR_REGISTER_START: usize = 31;
const STACK_POINTER_REGISTER: usize = VECTOR_REGISTER_START + 32;
const X64_INTEGER_START: usize = STACK_POINTER_REGISTER + 1;
const REGISTER_SLOTS: usize = X64_INTEGER_START + 16;
const NO_VAR: VarId = VarId::MAX;
const _: () = assert!(MAX_VARIABLES <= NO_VAR as usize);

fn register_slot(root: &str) -> Option<usize> {
    match root.as_bytes().first() {
        Some(b'x') => aarch64_integer_index(root).map(usize::from),
        Some(b'v') => {
            aarch64_vector_index(root).map(|index| VECTOR_REGISTER_START + usize::from(index))
        }
        Some(b's') if root == "sp" => Some(STACK_POINTER_REGISTER),
        // Only exact roots share these slots. The register's encoding
        // indexes the lookup table, never the first-seen variable list.
        Some(b'r') => {
            let index = match root {
                "rax" => 0,
                "rcx" => 1,
                "rdx" => 2,
                "rbx" => 3,
                "rsp" => 4,
                "rbp" => 5,
                "rsi" => 6,
                "rdi" => 7,
                "r8" => 8,
                "r9" => 9,
                "r10" => 10,
                "r11" => 11,
                "r12" => 12,
                "r13" => 13,
                "r14" => 14,
                "r15" => 15,
                _ => return None,
            };
            Some(X64_INTEGER_START + index)
        }
        _ => None,
    }
}

struct Vars {
    register_slots: [VarId; REGISTER_SLOTS],
    /// Keyed by the shared register name: no string is made per variable.
    registers: BTreeMap<crate::ir::RegisterName, VarId>,
    other: BTreeMap<Variable, VarId>,
    // Every lookup path shares this first-seen ordering.
    list: Vec<Var>,
}

impl Default for Vars {
    fn default() -> Self {
        Self {
            register_slots: [NO_VAR; REGISTER_SLOTS],
            registers: BTreeMap::new(),
            other: BTreeMap::new(),
            list: Vec::new(),
        }
    }
}

impl Vars {
    fn lookup_register_slot(&self, root: &str, slot: Option<usize>) -> Option<VarId> {
        match slot {
            Some(slot) => {
                let id = self.register_slots[slot];
                (id != NO_VAR).then_some(id)
            }
            None => self.registers.get(root).copied(),
        }
    }

    fn lookup_register(&self, root: &str) -> Option<VarId> {
        self.lookup_register_slot(root, register_slot(root))
    }

    fn lookup(&self, variable: &Variable) -> Option<VarId> {
        match variable {
            Variable::Register { root } => self.lookup_register(root),
            _ => self.other.get(variable).copied(),
        }
    }

    fn next_id(&self, budget: &Budget) -> Result<VarId, Stop> {
        if self.list.len() >= MAX_VARIABLES {
            return Err(budget.limit().into());
        }
        Ok(self.list.len() as VarId)
    }

    fn intern_register(&mut self, root: &str, budget: &Budget) -> Result<VarId, Stop> {
        let slot = register_slot(root);
        if let Some(id) = self.lookup_register_slot(root, slot) {
            return Ok(id);
        }
        let id = self.next_id(budget)?;
        let bits = if let Some(slot) = slot {
            self.register_slots[slot] = id;
            if (VECTOR_REGISTER_START..STACK_POINTER_REGISTER).contains(&slot) {
                128
            } else {
                64
            }
        } else {
            self.registers
                .insert(crate::ir::RegisterName::new(root), id);
            root_bits(root)
        };
        self.list.push(Var {
            variable: register(root),
            bits,
            class: Class::Int,
        });
        Ok(id)
    }

    fn intern(&mut self, variable: &Variable, budget: &Budget) -> Result<VarId, Stop> {
        if let Variable::Register { root } = variable {
            return self.intern_register(root, budget);
        }
        if let Some(&id) = self.other.get(variable) {
            return Ok(id);
        }
        let id = self.next_id(budget)?;
        let (bits, class) = var_type(variable);
        self.other.insert(variable.clone(), id);
        self.list.push(Var {
            variable: variable.clone(),
            bits,
            class,
        });
        Ok(id)
    }
}

/// First pass: record what each instruction reads and writes.
struct Recorder<'a> {
    vars: &'a mut Vars,
    budget: &'a mut Budget,
    uses: VarList,
    defs: VarList,
    conflict: bool,
    go_call: bool,
    /// The effect whose stores are staged.
    store_effect: Option<usize>,
    /// Track the register a C convention returns in, so that a call's
    /// result reaches a return even when no instruction names the register.
    call_results: bool,
    /// The XMM registers (bit N for XMM N) a Microsoft x64 call at this
    /// instruction lists as candidate arguments (`FloatSites`).
    float_arguments: u8,
}

impl Recorder<'_> {
    fn dummy(&self, var: VarId) -> Val {
        let var = &self.vars.list[usize::from(var)];
        Val {
            id: 0,
            bits: var.bits,
            class: var.class,
        }
    }
}

impl Sink for Recorder<'_> {
    const KEEPS_INTRINSICS: bool = false;

    fn var(&mut self, variable: &Variable) -> Result<VarId, Stop> {
        self.vars.intern(variable, self.budget)
    }

    fn register(&mut self, root: &str) -> Result<VarId, Stop> {
        self.vars.intern_register(root, self.budget)
    }

    fn read(&mut self, var: VarId) -> Result<Val, Stop> {
        self.budget.spend(1)?;
        if !self.uses.contains(&var) {
            self.uses.push(var);
        }
        Ok(self.dummy(var))
    }

    fn read_after_slot(&mut self, var: VarId) -> Result<Val, Stop> {
        if self.defs.contains(&var) {
            Ok(self.dummy(var))
        } else {
            self.read(var)
        }
    }

    fn peek(&mut self, var: VarId) -> Result<Option<Val>, Stop> {
        self.read(var).map(Some)
    }

    fn emit(&mut self, _op: Op, bits: u16, class: Class, _basis: Basis) -> Result<Val, Stop> {
        self.budget.spend(1)?;
        Ok(Val { id: 0, bits, class })
    }

    fn constant(&mut self, _value: u128, bits: u16) -> Result<Val, Stop> {
        Ok(Val {
            id: 0,
            bits,
            class: Class::Int,
        })
    }

    fn write(&mut self, var: VarId, _value: Val) -> Result<(), Stop> {
        if self.defs.contains(&var) {
            self.conflict = true;
        } else {
            self.defs.push(var);
        }
        Ok(())
    }

    fn copy(&mut self, target: VarId, source: VarId) -> Result<(), Stop> {
        let value = self.read(source)?;
        self.write(target, value)
    }

    fn defer_store(&mut self, effect: usize, _address: Val, _value: Val) -> Result<(), Stop> {
        let var = self.var(&Variable::Memory)?;
        self.read(var)?;
        match self.store_effect {
            Some(previous) if previous == effect => {}
            // Two effects of one instruction write memory.
            Some(_) => self.conflict = true,
            None => {
                self.write(var, self.dummy(var))?;
                self.store_effect = Some(effect);
            }
        }
        Ok(())
    }

    fn flush_stores(&mut self) -> Result<(), Stop> {
        Ok(())
    }

    fn call_args(&mut self, convention: CallConvention) -> Result<Vec<Arg>, Stop> {
        if is_go_internal(convention) {
            // A possible argument does not become a tracked variable
            // without a signature. The tracked ones are added once every
            // variable is known.
            self.go_call = true;
        } else {
            for root in convention.input_registers() {
                let var = self.register(root)?;
                if convention == CallConvention::MipsO32 {
                    self.read_after_slot(var)?;
                } else {
                    self.read(var)?;
                }
            }
            if self.call_results
                && let Some(root) = integer_return_register(convention)
            {
                let var = self.register(root)?;
                // The value the return register holds at the call is
                // recorded with the call, so it is live there.
                if convention != CallConvention::MipsO32
                    && convention != CallConvention::R5900Eabi64
                    && !convention.input_registers().contains(&root)
                {
                    self.read(var)?;
                }
            }
            if self.float_arguments != 0
                && let Some(registers) = float_argument_registers(convention)
            {
                for (index, root) in registers.iter().enumerate() {
                    if self.float_arguments & (1 << index) != 0 {
                        let var = self.register(root)?;
                        self.read(var)?;
                    }
                }
            }
        }
        Ok(Vec::new())
    }

    fn intrinsic(&mut self, _def: impl FnOnce() -> IntrinsicDef) -> IntrinsicId {
        0
    }

    fn symbol(&mut self, _text: &str) -> Symbol {
        0
    }

    fn assumption(&mut self, _kind: AssumptionKind) -> AssumptionId {
        0
    }

    fn issue(&mut self, _kind: IssueKind) {}
}

struct Builder<'a> {
    ir: &'a FunctionIr,
    options: &'a BuildOptions,
    objc_arc_calls: &'a BTreeMap<u64, ObjcArcRegister>,
    darwin_stack_checks: &'a BTreeMap<u64, u64>,
    keeps_darwin_stack_check_x12: bool,
    callee_overwrites_preserved: &'a [(u64, Vec<String>)],
    /// Where floating-point values are observed (`build_with_float_sites`).
    float_sites: &'a FloatSites,
    cfg: Cfg,
    budget: Budget,
    vars: Vars,
    /// Per HIR instruction index.
    plans: Vec<Plan>,
    /// First instruction index of each block.
    block_first: Vec<InsnIx>,
    insns: Vec<Insn>,
    go_calls: Vec<(InsnIx, CallConvention)>,
    float_calls: Vec<(InsnIx, CallConvention)>,
    uses: BitMatrix,
    defs: BitMatrix,
    any_reads: BitMatrix,
    exit_uses: BitMatrix,
    live: Option<liveness::Liveness>,
    call_masks: Vec<((CallConvention, bool), Vec<u64>)>,
    // Renaming state.
    function: Function,
    block_phis: Vec<Vec<(VarId, ValueId)>>,
    /// A phi's inputs, one per predecessor: most phis join two paths.
    phi_inputs: IdMap<ValueId, smallvec::SmallVec<[(BlockId, Reach); 2]>>,
    /// The definitions in scope per variable, innermost last. Most
    /// variables hold one or two at a time.
    stacks: Vec<smallvec::SmallVec<[Reach; 2]>>,
    live_in_values: Vec<Option<ValueId>>,
    mips_gp: Option<u64>,
    power_small_data: (Option<u64>, Option<u64>),
    symbols: HashMap<String, Symbol>,
    assumptions: Vec<(CallConvention, AssumptionId)>,
    return_assumption: Option<AssumptionId>,
    value_ops: Vec<(ValueOp, IntrinsicId)>,
    bindings: Option<Bindings>,
    stats: BuildStats,
    // Per-instruction renaming state.
    current: InsnIx,
    origin: OriginId,
    body: Vec<ValueId>,
    pending: Vec<(VarId, Reach)>,
    /// Scratch of `commit`: the state words needed after an instruction,
    /// and the variables it changes.
    needed_scratch: Vec<u64>,
    changed_scratch: Vec<usize>,
    /// Unknown values created so far, by cause and variable.
    // Pairs the input chooses: a randomly seeded keyed hasher (`id_hash`).
    unknown_values: InputMap<(InsnIx, VarId), ValueId>,
    /// Staged stores of the current instruction: address and value.
    deferred: Vec<(ValueId, ValueId)>,
    pushed: Vec<VarId>,
    /// The call value the current instruction emitted.
    last_call: Option<ValueId>,
}

impl<'a> Builder<'a> {
    fn new(
        ir: &'a FunctionIr,
        options: &'a BuildOptions,
        cfg: Cfg,
        budget: Budget,
        objc_arc_calls: &'a BTreeMap<u64, ObjcArcRegister>,
        darwin_stack_checks: &'a BTreeMap<u64, u64>,
        keeps_darwin_stack_check_x12: bool,
        callee_overwrites_preserved: &'a [(u64, Vec<String>)],
    ) -> Self {
        let blocks = cfg.nodes.len();
        Self {
            ir,
            options,
            objc_arc_calls,
            darwin_stack_checks,
            keeps_darwin_stack_check_x12,
            callee_overwrites_preserved,
            float_sites: &NO_FLOAT_SITES,
            budget,
            vars: Vars::default(),
            plans: Vec::new(),
            block_first: Vec::with_capacity(blocks),
            insns: Vec::new(),
            go_calls: Vec::new(),
            float_calls: Vec::new(),
            uses: BitMatrix::new(0, 0),
            defs: BitMatrix::new(0, 0),
            any_reads: BitMatrix::new(0, 0),
            exit_uses: BitMatrix::new(0, 0),
            live: None,
            call_masks: Vec::new(),
            function: Function {
                entry: ir.entry,
                source_schema_version: ir.schema_version,
                status: Status::Complete,
                boundary_confidence: ir.boundary_confidence,
                insns: Vec::new(),
                blocks: Vec::new(),
                values: Vec::new(),
                vars: Vec::new(),
                intrinsics: Vec::new(),
                symbols: Vec::new(),
                imports: Vec::new(),
                origins: OriginTable::new(),
                assumptions: Vec::new(),
                issues: Vec::new(),
                omitted_issues: 0,
                fragment_exits: Vec::new(),
                function_ends: Vec::new(),
                explicit_returns: false,
                explicit_entry_returns: false,
                returns_first_argument: false,
                void_leftovers: Vec::new(),
            },
            block_phis: vec![Vec::new(); blocks],
            phi_inputs: Default::default(),
            stacks: Vec::new(),
            live_in_values: Vec::new(),
            mips_gp: options.mips_gp,
            power_small_data: options.power_small_data,
            symbols: HashMap::new(),
            assumptions: Vec::new(),
            return_assumption: None,
            value_ops: Vec::new(),
            bindings: options.record_bindings.then(Bindings::default),
            stats: BuildStats::default(),
            current: 0,
            origin: EMPTY_ORIGIN,
            body: Vec::new(),
            pending: Vec::new(),
            needed_scratch: Vec::new(),
            changed_scratch: Vec::new(),
            unknown_values: Default::default(),
            deferred: Vec::new(),
            pushed: Vec::new(),
            last_call: None,
            cfg,
        }
    }

    /// The variables collection found: in `vars` until renaming moves them
    /// to the function.
    fn var_list(&self) -> &[Var] {
        if self.vars.list.is_empty() {
            &self.function.vars
        } else {
            &self.vars.list
        }
    }

    fn instructions(&self, block: usize) -> &'a [InstructionIr] {
        let ir: &'a FunctionIr = self.ir;
        match self.cfg.nodes[block].segment {
            Some(segment) => {
                let segment = &self.cfg.segments[segment as usize];
                let block: &'a IrBlock = &ir.blocks[segment.ir_block as usize];
                &block.instructions[segment.first as usize..segment.end as usize]
            }
            None => &[],
        }
    }

    fn add_issue(&mut self, kind: IssueKind, address: Option<u64>) {
        let issue = Issue { kind, address };
        if self.function.issues.contains(&issue) {
            return;
        }
        if self.function.issues.len() < MAX_ISSUES {
            self.function.issues.push(issue);
        } else {
            self.function.omitted_issues += 1;
        }
    }

    /// First pass over every reachable instruction.
    fn collect(&mut self) -> Result<(), Stop> {
        self.budget.enter(Stage::Liveness);
        // One plan, one row and one single-instruction origin per reachable
        // instruction: made at their size instead of grown.
        let reachable: usize = self
            .cfg
            .nodes
            .iter()
            .filter_map(|node| node.segment)
            .map(|segment| {
                let segment = &self.cfg.segments[segment as usize];
                (segment.end - segment.first) as usize
            })
            .sum();
        self.plans.reserve_exact(reachable);
        self.insns.reserve_exact(reachable);
        self.function.origins.reserve_singles(reachable);
        for block in 0..self.cfg.nodes.len() {
            self.block_first.push(self.insns.len() as InsnIx);
            let node = &self.cfg.nodes[block];
            let (ir_block, first) = match node.segment {
                Some(segment) => {
                    let segment = &self.cfg.segments[segment as usize];
                    (segment.ir_block, segment.first)
                }
                None => (0, 0),
            };
            for (offset, instruction) in self.instructions(block).iter().enumerate() {
                let index = self.insns.len() as InsnIx;
                let mut plan = Plan::default();
                let shape = unknowns_of(instruction, self.ir.schema_version);
                if shape == Unknowns::Call(CallConvention::Aapcs64) {
                    plan.darwin_stack_check =
                        self.darwin_stack_checks.get(&instruction.address).copied();
                }
                let mut recorder = Recorder {
                    vars: &mut self.vars,
                    budget: &mut self.budget,
                    uses: VarList::new(),
                    defs: VarList::new(),
                    conflict: false,
                    go_call: false,
                    store_effect: None,
                    call_results: self.options.call_results,
                    float_arguments: self.float_sites.shown(instruction.address),
                };
                let mut unknowns = shape;
                // Go's stack-growth call (`bl runtime.morestack*; b entry`)
                // resumes at its continuation through the scheduler
                // (newstack ends in gogo to the saved link address) on a
                // moved stack, with no register of the caller kept, and the
                // continuation starts the function again. Such a call,
                // unresolved and followed by a jump to the function's own
                // entry, keeps nothing and names no result: what x0 holds
                // there is not a result.
                if shape == Unknowns::Call(CallConvention::GoUnresolved)
                    && matches!(self.cfg.nodes[block].exit,
                        NodeExit::Jump { address, .. } if address == self.ir.entry)
                {
                    plan.restarts = true;
                }
                if unknowns != Unknowns::All {
                    let result = Lower {
                        sink: &mut recorder,
                        nodes: 0,
                        effect_index: 0,
                        authenticated: None,
                        objc_arc_call: self.objc_arc_calls.get(&instruction.address).copied(),
                        darwin_stack_check: plan.darwin_stack_check,
                        ccmp_flags: self.options.aarch64_ccmp_flags,
                        svc_registers: self.options.arm32_svc_registers,
                    }
                    .full(instruction, self.ir.schema_version);
                    match result {
                        Ok(_) if recorder.conflict => {
                            plan.downgraded = Some("conflicting writes");
                            unknowns = Unknowns::All;
                        }
                        Ok(_) => {}
                        Err(Stop::Malformed) => {
                            plan.downgraded = Some("malformed effect");
                            unknowns = Unknowns::All;
                        }
                        Err(stop) => return Err(stop),
                    }
                }
                if unknowns == Unknowns::All {
                    recorder.uses.clear();
                    recorder.defs.clear();
                    recorder.go_call = false;
                    let reason = plan.downgraded.unwrap_or("unmodeled instruction");
                    let result = Lower {
                        sink: &mut recorder,
                        nodes: 0,
                        effect_index: 0,
                        authenticated: None,
                        objc_arc_call: None,
                        darwin_stack_check: None,
                        ccmp_flags: false,
                        svc_registers: false,
                    }
                    .unknown(instruction, reason);
                    match result {
                        Ok(_) => {}
                        Err(Stop::Malformed) => {
                            plan.control_failed = true;
                            plan.downgraded.get_or_insert("malformed effect");
                            recorder.uses.clear();
                            recorder.go_call = false;
                        }
                        Err(stop) => return Err(stop),
                    }
                    recorder.defs.clear();
                }
                if recorder.go_call
                    && let Some(convention) =
                        instruction.effects.iter().find_map(|effect| match effect {
                            Effect::AbiCall { convention, .. } if is_go_internal(*convention) => {
                                Some(*convention)
                            }
                            _ => None,
                        })
                {
                    self.go_calls.push((index, convention));
                }
                if let Some(convention) = instruction.effects.iter().find_map(|effect| match effect
                {
                    Effect::AbiCall { convention, .. }
                        if !console_float_arguments(*convention, self.ir.schema_version)
                            .is_empty() =>
                    {
                        Some(*convention)
                    }
                    _ => None,
                }) {
                    self.float_calls.push((index, convention));
                }
                plan.uses = std::mem::take(&mut recorder.uses);
                plan.defs = std::mem::take(&mut recorder.defs);
                plan.unknowns = Some(unknowns);
                self.plans.push(plan);
                self.insns.push(Insn {
                    address: instruction.address,
                    size: instruction.size,
                    status: instruction.status,
                    fate: Fate::Lowered,
                    ir_block,
                    ir_index: first + offset as u32,
                    import: None,
                });
            }
        }
        self.block_first.push(self.insns.len() as InsnIx);
        self.resolve_late_reads()?;
        self.block_sets()
    }

    /// Reads and bounds that depend on the complete variable set.
    fn resolve_late_reads(&mut self) -> Result<(), Stop> {
        // Go internal calls read every tracked register the ABI may pass.
        for (index, convention) in std::mem::take(&mut self.go_calls) {
            let plan = &mut self.plans[index as usize];
            for root in convention.input_registers() {
                if let Some(var) = self.vars.lookup_register(root)
                    && !plan.uses.contains(&var)
                {
                    plan.uses.push(var);
                }
            }
        }
        // R5900 and schema-61+ PowerPC calls observe any float argument
        // register the function itself touches.
        for (index, convention) in std::mem::take(&mut self.float_calls) {
            let plan = &mut self.plans[index as usize];
            for root in console_float_arguments(convention, self.ir.schema_version)
                .iter()
                .chain(console_vector_arguments(convention))
            {
                if let Some(var) = self.vars.lookup_register(root)
                    && !plan.uses.contains(&var)
                {
                    plan.uses.push(var);
                }
            }
        }
        // A bounded instruction may list state first seen later in the
        // function, and an AAPCS64 call preserves the low half of v8-v15.
        let mut index = 0;
        for block in 0..self.cfg.nodes.len() {
            for instruction in self.instructions(block) {
                self.budget.spend(1)?;
                let plan = &mut self.plans[index];
                index += 1;
                match plan.unknowns {
                    Some(Unknowns::Bounded) => {
                        plan.bounded.clear();
                        for effect in &instruction.effects {
                            let Effect::BoundedOpaque {
                                registers,
                                segment_bases,
                                flags,
                                direction_flag,
                                memory,
                                ..
                            } = effect
                            else {
                                continue;
                            };
                            let mut add = |lookup: Option<VarId>| {
                                if let Some(var) = lookup
                                    && !plan.bounded.contains(&var)
                                {
                                    plan.bounded.push(var);
                                }
                            };
                            registers
                                .iter()
                                .for_each(|root| add(self.vars.lookup_register(root)));
                            segment_bases.iter().for_each(|segment| {
                                add(self.vars.lookup(&Variable::SegmentBase {
                                    segment: segment.clone(),
                                }));
                            });
                            if *flags {
                                add(self.vars.lookup(&Variable::Flags));
                            }
                            if *direction_flag {
                                add(self.vars.lookup(&Variable::DirectionFlag));
                            }
                            if *memory {
                                add(self.vars.lookup(&Variable::Memory));
                            }
                        }
                    }
                    Some(Unknowns::Call(convention)) if convention == CallConvention::Aapcs64 => {
                        if !self.callee_overwrites_preserved.is_empty()
                            && let Some(address) =
                                instruction.effects.iter().find_map(|effect| match effect {
                                    Effect::AbiCall {
                                        target: ControlTarget::Direct { address },
                                        ..
                                    } => Some(*address),
                                    _ => None,
                                })
                            && let Some((_, overwritten)) = self
                                .callee_overwrites_preserved
                                .iter()
                                .find(|(callee, _)| *callee == address)
                        {
                            plan.bounded.extend(overwritten.iter().filter_map(|root| {
                                self.vars
                                    .lookup_register(root)
                                    .filter(|_| convention.preserves_register(root))
                            }));
                        }
                        for root in ["v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15"] {
                            if let Some(var) = self.vars.lookup_register(root)
                                && !plan.uses.contains(&var)
                            {
                                plan.uses.push(var);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Variables a call under this convention leaves unknown.
    fn call_mask(&mut self, convention: CallConvention, darwin_stack_check: bool) -> usize {
        let key = (convention, darwin_stack_check);
        if let Some(position) = self.call_masks.iter().position(|(known, _)| *known == key) {
            return position;
        }
        let mut mask = vec![0u64; self.var_list().len().div_ceil(64)];
        for (index, var) in self.var_list().iter().enumerate() {
            let preserved = match &var.variable {
                Variable::Register { root } => {
                    // The verified Darwin helper's returning paths leave x12 intact.
                    convention.preserves_register(root)
                        || crate::power_ir::call_keeps_condition(
                            convention,
                            self.ir.schema_version,
                            root,
                        )
                        || (darwin_stack_check
                            && (matches!(root.as_str(), "x0" | "x8")
                                || (self.keeps_darwin_stack_check_x12 && root == "x12")))
                }
                Variable::SegmentBase { segment } => convention.preserves_segment_base(segment),
                _ => false,
            };
            if !preserved {
                mask[index / 64] |= 1 << (index % 64);
            }
        }
        self.call_masks.push((key, mask));
        self.call_masks.len() - 1
    }

    /// Per-block use, definition and exit-observation sets.
    fn block_sets(&mut self) -> Result<(), Stop> {
        let blocks = self.cfg.nodes.len();
        let variables = self.var_list().len();
        let words = variables.div_ceil(64) as u64;
        // Every convention a call uses is known before any exit is observed.
        let conventions: Vec<(CallConvention, bool)> = self
            .plans
            .iter()
            .filter_map(|plan| match plan.unknowns {
                Some(Unknowns::Call(convention)) => {
                    Some((convention, plan.darwin_stack_check.is_some()))
                }
                _ => None,
            })
            .collect();
        for (convention, darwin_stack_check) in conventions {
            self.call_mask(convention, darwin_stack_check);
        }
        self.uses = BitMatrix::new(blocks, variables);
        self.defs = BitMatrix::new(blocks, variables);
        self.any_reads = BitMatrix::new(blocks, variables);
        self.exit_uses = BitMatrix::new(blocks, variables);
        for block in 0..blocks {
            for index in self.block_first[block]..self.block_first[block + 1] {
                self.budget.spend(words + 1)?;
                // The fields are borrowed apart, so the plan's lists are
                // read in place. Every call mask was made above.
                let plan = &self.plans[index as usize];
                for &var in &plan.uses {
                    let var = usize::from(var);
                    self.any_reads.set(block, var);
                    if !self.defs.get(block, var) {
                        self.uses.set(block, var);
                    }
                }
                let unknowns = plan.unknowns.unwrap_or(Unknowns::None);
                match unknowns {
                    Unknowns::None => {}
                    Unknowns::Bounded => {
                        for &var in &plan.bounded {
                            self.defs.set(block, usize::from(var));
                        }
                    }
                    Unknowns::Call(_) if plan.restarts => self.defs.fill_row(block),
                    Unknowns::Call(convention) => {
                        let key = (convention, plan.darwin_stack_check.is_some());
                        let mask = &self
                            .call_masks
                            .iter()
                            .find(|(known, _)| *known == key)
                            .expect("every call mask is made first")
                            .1;
                        for (slot, &word) in self.defs.row_mut(block).iter_mut().zip(mask) {
                            *slot |= word;
                        }
                        for &var in &plan.bounded {
                            self.defs.set(block, usize::from(var));
                        }
                    }
                    Unknowns::All => self.defs.fill_row(block),
                }
                for &var in &plan.defs {
                    self.defs.set(block, usize::from(var));
                }
            }
            for (_, var) in self.exit_observations(block) {
                self.exit_uses.set(block, usize::from(var));
                self.any_reads.set(block, usize::from(var));
            }
        }
        Ok(())
    }

    /// The state an exit at the end of this block observes, by role.
    fn exit_observations(&self, block: usize) -> Vec<(RetLoc, VarId)> {
        let node = &self.cfg.nodes[block];
        let lookup = |root: &str| self.vars.lookup_register(root);
        let memory = self.vars.lookup(&Variable::Memory);
        let all = |result: &mut Vec<(RetLoc, VarId)>| {
            for (index, var) in self.var_list().iter().enumerate() {
                let id = index as VarId;
                if result.iter().any(|(_, seen)| *seen == id) {
                    continue;
                }
                match var.variable {
                    Variable::Register { .. } => result.push((RetLoc::Live(id), id)),
                    Variable::Memory => result.push((RetLoc::Memory(id), id)),
                    _ if self.options.observe_all_exits => result.push((RetLoc::Live(id), id)),
                    _ => {}
                }
            }
        };
        let mut result = Vec::new();
        match &node.exit {
            NodeExit::Return => {
                let kind = self
                    .instructions(block)
                    .last()
                    .and_then(return_kind)
                    .unwrap_or(ReturnKind::X86);
                let integer = match kind {
                    ReturnKind::X86 => lookup("rax").or_else(|| lookup("eax")),
                    ReturnKind::Mips => lookup("mips_r2").or_else(|| lookup("r5900_r2")),
                    ReturnKind::Register | ReturnKind::Arm32 => lookup("x0")
                        .or_else(|| lookup("arm_r0"))
                        .or_else(|| lookup("a0"))
                        .or_else(|| lookup("ppc_r3"))
                        .or_else(|| lookup("ppc32_r3"))
                        .or_else(|| lookup("sparc_o0"))
                        .or_else(|| lookup("sparc32_o0"))
                        .or_else(|| lookup("avr_w24"))
                        .or_else(|| lookup("xt_a2"))
                        .or_else(|| lookup("mips32_r2"))
                        .or_else(|| lookup("mips64_r2"))
                        .or_else(|| lookup("m68k_d0")),
                };
                if let Some(var) = integer {
                    result.push((RetLoc::Integer(var), var));
                }
                // The second integer return register at a return of a
                // function that leaves a value it wrote there (the
                // pair-results layer, `pair_results`).
                let second = match kind {
                    ReturnKind::X86 => Some("rdx"),
                    ReturnKind::Register => Some("x1"),
                    _ => None,
                };
                if let Some(root) = second
                    && self
                        .instructions(block)
                        .last()
                        .is_some_and(|last| self.float_sites.second_returns.contains(&last.address))
                    && let Some(var) = lookup(root)
                    && !result.iter().any(|(_, seen)| *seen == var)
                {
                    result.push((RetLoc::Second(var), var));
                }
                // 68000 family: the registers and condition codes a return
                // is reached with holding a value the function wrote
                // (`m68k_results`).
                if let Some(roots) = self
                    .instructions(block)
                    .last()
                    .and_then(|last| self.float_sites.left_returns.get(&last.address))
                {
                    for root in roots {
                        if let Some(var) = lookup(root)
                            && !result.iter().any(|(_, seen)| *seen == var)
                        {
                            result.push((RetLoc::Left(var), var));
                        }
                    }
                }
                // V0 at an AArch64 return that a floating-point value
                // reaches unshown (`FloatSites`), under the AAPCS64
                // convention. Every other return keeps the register live
                // as the state an exit observes, without showing it.
                if kind == ReturnKind::Register
                    && let Some(var) = lookup("v0")
                {
                    let hidden = self
                        .instructions(block)
                        .last()
                        .is_some_and(|last| self.float_sites.returns.contains(&last.address));
                    let loc = if hidden {
                        RetLoc::Vector(var)
                    } else {
                        RetLoc::Live(var)
                    };
                    if !result.iter().any(|(_, seen)| *seen == var) {
                        result.push((loc, var));
                    }
                }
                // S0-S3 (D0-D3) at an ARM32 return of IR schema 61, which
                // lifts VFP arithmetic: where the hard-float AAPCS32
                // returns a floating-point result. Observed so that a value
                // the function leaves there is reported
                // (`arm32_vfp_result`), not lost.
                if kind == ReturnKind::Arm32
                    && self.ir.schema_version >= crate::ir::ARM32_INDIRECT_IR_SCHEMA_VERSION
                {
                    // Under the hard-float AAPCS32 (`FloatSites::returns`,
                    // `calls::arm32_vfp_returns`) D0 is the floating-point
                    // return register, shown where the function wrote it.
                    if self
                        .instructions(block)
                        .last()
                        .is_some_and(|last| self.float_sites.returns.contains(&last.address))
                        && let Some(var) = lookup("arm_d0")
                        && !result.iter().any(|(_, seen)| *seen == var)
                    {
                        result.push((RetLoc::Vector(var), var));
                    }
                    for root in ARM32_VFP_RESULTS {
                        if let Some(var) = lookup(root)
                            && !result.iter().any(|(_, seen)| *seen == var)
                        {
                            result.push((RetLoc::Live(var), var));
                        }
                    }
                }
                // F1 at a PowerPC return (IR schema 1061 on): whether it is a
                // value the function returns is decided by the emitter
                // (`emit::returned_at`).
                let power_float =
                    self.ir.schema_version >= crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION;
                // V1, the vector result register of the Xbox 360, before F1: a
                // function that makes a vector returns that.
                if power_float
                    && kind == ReturnKind::Register
                    && let Some(var) = lookup("ppc_v1")
                {
                    result.push((RetLoc::Vector(var), var));
                }
                if power_float
                    && kind == ReturnKind::Register
                    && let Some(var) = lookup("ppc_f1")
                    && !result.iter().any(|(_, seen)| *seen == var)
                {
                    result.push((RetLoc::Vector(var), var));
                }
                // XMM0 at a return it reaches with a value nothing else
                // shows (`FloatSites`).
                if kind == ReturnKind::X86
                    && self
                        .instructions(block)
                        .last()
                        .is_some_and(|last| self.float_sites.returns.contains(&last.address))
                    && let Some(var) = lookup("xmm0")
                {
                    result.push((RetLoc::Vector(var), var));
                }
                if kind == ReturnKind::Mips
                    && let Some(var) = lookup("r5900_f0")
                {
                    result.push((RetLoc::Vector(var), var));
                }
                if let Some(var) = memory {
                    result.push((RetLoc::Memory(var), var));
                }
                let mips = if kind == ReturnKind::Mips
                    && self.ir.schema_version >= crate::ir::MIPS_O32_IR_SCHEMA_VERSION
                {
                    MIPS_PRESERVED
                } else {
                    &[]
                };
                let power_fprs = if power_float {
                    POWER_FPR_PRESERVED
                } else {
                    &[]
                };
                let vectors: &[&str] = if power_float {
                    &XBOX_VECTOR_PRESERVED
                } else {
                    &[]
                };
                for root in PRESERVED_CANDIDATES
                    .iter()
                    .chain(mips)
                    .chain(power_fprs)
                    .chain(vectors)
                {
                    // A register some call in this function clobbers under
                    // its convention is not one this function preserves.
                    let preserved = STACK_POINTERS.contains(root)
                        || *root == "mips_r29"
                        || self
                            .call_masks
                            .iter()
                            .all(|((convention, _), _)| convention.preserves_register(root));
                    if preserved
                        && let Some(var) = lookup(root)
                        && !result.iter().any(|(_, seen)| *seen == var)
                    {
                        result.push((RetLoc::Preserved(var), var));
                    }
                }
                if self.options.observe_all_exits {
                    all(&mut result);
                }
            }
            NodeExit::Jump { node: None, .. } | NodeExit::Leave { .. } => all(&mut result),
            NodeExit::Indirect { targets } | NodeExit::Unresolved { targets }
                if targets.is_empty() =>
            {
                all(&mut result)
            }
            // An indirect jump with inferred destinations may still leave
            // through a destination that was not inferred.
            NodeExit::Indirect { .. } => all(&mut result),
            _ => {}
        }
        result
    }

    fn solve(&mut self) -> Result<(), LimitHit> {
        self.budget.enter(Stage::Liveness);
        self.live = Some(liveness::solve_from(
            &self.cfg.successors,
            &self.cfg.predecessors,
            &self.uses,
            &self.defs,
            &self.exit_uses,
            &mut self.budget,
        )?);
        Ok(())
    }

    fn new_value(
        &mut self,
        op: Op,
        bits: u16,
        class: Class,
        origin: OriginId,
        basis: Basis,
    ) -> Result<ValueId, Stop> {
        self.budget.spend(1)?;
        if self.function.values.len() >= MAX_VALUES {
            return Err(self.budget.limit().into());
        }
        let id = self.function.values.len() as ValueId;
        self.function.values.push(super::hir::Value {
            op,
            bits,
            class,
            origin,
            basis,
            uses: 0,
            tainted: false,
            rule: None,
        });
        Ok(id)
    }

    /// Phis at the iterated dominance frontier of each variable's
    /// definitions, kept only where the variable is live in.
    fn place_phis(&mut self) -> Result<(), LimitHit> {
        self.budget.enter(Stage::PhiPlacement);
        let frontiers: Vec<dom::Edges> =
            dom::frontiers_from(&self.cfg.tree, &self.cfg.predecessors, &mut self.budget)?;
        let blocks = self.cfg.nodes.len();
        let live = self.live.as_ref().expect("liveness is solved first");
        // Only a variable live into some join can need a phi.
        let mut candidates = vec![0u64; live.live_in.words()];
        for block in 0..blocks {
            if self.cfg.predecessors[block].len() >= 2 {
                for (slot, &word) in candidates.iter_mut().zip(live.live_in.row(block)) {
                    *slot |= word;
                }
            }
        }
        let candidates: Vec<usize> = iter_bits(&candidates).collect();
        let mut placed = vec![u32::MAX; blocks];
        let mut queued = vec![u32::MAX; blocks];
        let mut work = Vec::new();
        let mut phis: Vec<(usize, VarId)> = Vec::new();
        for var in candidates {
            let stamp = var as u32;
            for block in 0..blocks {
                self.budget.spend(1)?;
                if self.defs.get(block, var) {
                    queued[block] = stamp;
                    work.push(block as u32);
                }
            }
            while let Some(block) = work.pop() {
                for &join in &frontiers[block as usize] {
                    self.budget.spend(1)?;
                    let join = join as usize;
                    if placed[join] == stamp || !live.live_in.get(join, var) {
                        continue;
                    }
                    placed[join] = stamp;
                    phis.push((join, var as VarId));
                    if queued[join] != stamp {
                        queued[join] = stamp;
                        work.push(join as u32);
                    }
                }
            }
        }
        // Phis of a block are ordered by variable.
        phis.sort_unstable();
        for (block, var) in phis {
            let info = &self.var_list()[usize::from(var)];
            let (bits, class) = (info.bits, info.class);
            let id = self
                .new_value(
                    Op::Phi {
                        var,
                        inputs: Box::default(),
                    },
                    bits,
                    class,
                    EMPTY_ORIGIN,
                    Basis::Derived,
                )
                .map_err(|stop| match stop {
                    Stop::Limit(limit) => limit,
                    _ => self.budget.limit(),
                })?;
            self.block_phis[block].push((var, id));
        }
        Ok(())
    }

    fn record_read(&mut self, var: VarId, reach: Reach) {
        if let Some(bindings) = &mut self.bindings {
            bindings.reads.push((self.current, var, reach));
        }
    }

    fn materialize(&mut self, var: VarId) -> Result<ValueId, Stop> {
        let index = usize::from(var);
        match self.stacks[index].last().copied() {
            Some(Reach::Value(id)) => Ok(id),
            Some(Reach::Dropped(_)) => Err(Stop::Internal("a removed unknown is being renamed")),
            Some(Reach::Lazy { cause, var: source }) => {
                let id = self.unknown_value(cause, source)?;
                *self.stacks[index].last_mut().expect("checked above") = Reach::Value(id);
                Ok(id)
            }
            None => {
                if let Some(id) = self.live_in_values[index] {
                    return Ok(id);
                }
                let info = &self.var_list()[index];
                // The word a store of the PC writes is no entry value:
                // an unknown of the instruction that stores it.
                if matches!(&info.variable, Variable::Register { root }
                    if root.as_str() == crate::ir::ARM32_PC_STORE)
                {
                    return self.unknown_value(self.current, var);
                }
                let (bits, class) = (info.bits, info.class);
                if let Some(gp) = self.mips_gp
                    && matches!(&info.variable, Variable::Register { root } if root == "r5900_r28")
                {
                    let id = self.constant(u128::from(gp), bits)?.id;
                    self.live_in_values[index] = Some(id);
                    return Ok(id);
                }
                let small_data = match &info.variable {
                    Variable::Register { root } if root == "ppc32_r13" => self.power_small_data.0,
                    Variable::Register { root } if root == "ppc32_r2" => self.power_small_data.1,
                    _ => None,
                };
                if let Some(base) = small_data {
                    let id = self.constant(u128::from(base), bits)?.id;
                    self.live_in_values[index] = Some(id);
                    return Ok(id);
                }
                let id =
                    self.new_value(Op::LiveIn(var), bits, class, EMPTY_ORIGIN, Basis::Derived)?;
                self.stats.live_ins += 1;
                self.live_in_values[index] = Some(id);
                Ok(id)
            }
        }
    }

    fn val(&self, id: ValueId) -> Val {
        let value = &self.function.values[id as usize];
        Val {
            id,
            bits: value.bits,
            class: value.class,
        }
    }

    fn push_definition(&mut self, var: VarId, reach: Reach) {
        self.stacks[usize::from(var)].push(reach);
        self.pushed.push(var);
    }

    /// Commit the staged writes of the current instruction and leave the
    /// state it does not model unknown.
    fn commit(
        &mut self,
        block: usize,
        unknowns: Unknowns,
        keeps_writes: bool,
        objc_arc_call: Option<ObjcArcRegister>,
        keeps_unwritten: bool,
    ) -> Result<(), Stop> {
        let pending = std::mem::take(&mut self.pending);
        let plan_bounded = self.plans[self.current as usize].bounded.clone();
        let restarts = self.plans[self.current as usize].restarts;
        let darwin_stack_check = self.plans[self.current as usize]
            .darwin_stack_check
            .is_some();
        let mut needed = std::mem::take(&mut self.needed_scratch);
        let mut changed = std::mem::take(&mut self.changed_scratch);
        let live = self.live.as_ref().expect("liveness is solved first");
        let words = live.live_out.words();
        // Only state something may read later needs a definition.
        needed.clear();
        needed.extend_from_slice(live.live_out.row(block));
        for (slot, &word) in needed.iter_mut().zip(self.any_reads.row(block)) {
            *slot |= word;
        }
        self.budget.spend(words as u64 + 1)?;
        changed.clear();
        fn bounded_needed<'a>(
            bounded: &'a [VarId],
            needed: &'a [u64],
        ) -> impl Iterator<Item = usize> + 'a {
            bounded
                .iter()
                .map(|&var| usize::from(var))
                .filter(|&var| needed[var / 64] >> (var % 64) & 1 == 1)
        }
        match unknowns {
            Unknowns::None => {}
            Unknowns::Bounded => changed.extend(bounded_needed(&plan_bounded, &needed)),
            Unknowns::Call(_) if restarts => changed.extend(iter_bits(&needed)),
            Unknowns::Call(convention) => {
                // The bounded writes, chosen before the mask, follow the
                // masked state.
                changed.extend(bounded_needed(&plan_bounded, &needed));
                let extra = changed.len();
                let mask = self.call_mask(convention, darwin_stack_check);
                for (slot, &word) in needed.iter_mut().zip(&self.call_masks[mask].1) {
                    *slot &= word;
                }
                changed.extend(iter_bits(&needed));
                changed.rotate_left(extra);
            }
            Unknowns::All => changed.extend(iter_bits(&needed)),
        }
        self.budget.spend(changed.len() as u64)?;
        let vector_low_halves = unknowns == Unknowns::Call(CallConvention::Aapcs64);
        // What the callee returns is a result of the call, not an unknown.
        let results = match (unknowns, self.last_call) {
            (Unknowns::Call(convention), Some(call)) if self.options.call_results && !restarts => {
                call_result_register(convention)
                    // A release leaves the normal caller-saved state
                    // unknown. Its x0 is not a returned object.
                    // An unresolved Go call names a result only on arm64.
                    .filter(|root| {
                        convention != CallConvention::GoUnresolved
                            || self.vars.lookup_register(root).is_some()
                    })
                    .map(|root| {
                        (
                            call,
                            self.vars.lookup_register(root).filter(|_| {
                                !darwin_stack_check
                                    && !objc_arc_call.is_some_and(|contract| !contract.retain)
                            }),
                            self.vars.lookup(&Variable::Memory),
                        )
                    })
            }
            _ => None,
        };
        // Go's register ABI returns further integer results in the
        // registers after the first: a read of one after the call reads a
        // result of the call, not an unknown.
        let further_results: &[&str] = match (unknowns, results) {
            (Unknowns::Call(convention), Some(_)) => go_further_result_registers(convention),
            _ => &[],
        };
        for &var in &changed {
            let id = var as VarId;
            if keeps_writes && pending.iter().any(|(written, _)| *written == id) {
                continue;
            }
            if let Some((call, _, _)) = results
                && matches!(&self.var_list()[var].variable,
                    Variable::Register { root } if further_results.contains(&root.as_str()))
            {
                let info = &self.var_list()[var];
                let (bits, class) = (info.bits, info.class);
                let loc = RetLoc::Live(id);
                let result =
                    self.emit(Op::CallResult { call, loc }, bits, class, Basis::Assumed)?;
                self.push_definition(id, Reach::Value(result.id));
                continue;
            }
            if let Some((call, integer, memory)) = results
                && (Some(id) == integer || Some(id) == memory)
            {
                let info = &self.var_list()[var];
                let (bits, class) = (info.bits, info.class);
                let loc = if Some(id) == integer {
                    RetLoc::Integer(id)
                } else {
                    RetLoc::Memory(id)
                };
                let result =
                    self.emit(Op::CallResult { call, loc }, bits, class, Basis::Assumed)?;
                self.push_definition(id, Reach::Value(result.id));
                continue;
            }
            // Both x86-64 conventions return with the direction flag clear
            // (System V ABI 3.2.1 and Microsoft x64 "Caller/callee saved
            // registers": DF must be clear on function entry and return),
            // so under the assumed convention the call leaves DF zero.
            if matches!(
                unknowns,
                Unknowns::Call(CallConvention::SysvAmd64 | CallConvention::MicrosoftX64)
            ) && !restarts
                && self.var_list()[var].variable == Variable::DirectionFlag
            {
                let info = &self.var_list()[var];
                let (bits, class) = (info.bits, info.class);
                let origin = self.origin;
                let clear = self.new_value(Op::constant(0), bits, class, origin, Basis::Assumed)?;
                self.push_definition(id, Reach::Value(clear));
                continue;
            }
            let low_half = vector_low_halves
                && matches!(&self.var_list()[var].variable, Variable::Register { root }
                    if matches!(aarch64_vector_index(root), Some(8..=15)));
            if low_half {
                // The callee preserves the low 64 bits of v8-v15.
                let previous = self.materialize(id)?;
                self.record_read(id, Reach::Value(previous));
                let origin = self.origin;
                let unknown = self.new_value(
                    Op::Unknown {
                        var: id,
                        cause: self.current,
                    },
                    128,
                    Class::Int,
                    origin,
                    Basis::Unknown,
                )?;
                self.stats.unknowns += 1;
                let low = self.emit(
                    Op::Extract { lo: 0, v: previous },
                    64,
                    Class::Int,
                    Basis::Assumed,
                )?;
                let merged = self.emit(
                    Op::Insert {
                        lo: 0,
                        into: unknown,
                        v: low.id,
                    },
                    128,
                    Class::Int,
                    Basis::Assumed,
                )?;
                self.push_definition(id, Reach::Value(merged.id));
            } else {
                self.push_definition(
                    id,
                    Reach::Lazy {
                        cause: self.current,
                        var: id,
                    },
                );
            }
        }
        if keeps_writes && !keeps_unwritten {
            self.publish_writes(&pending);
        }
        // The list goes back for the next instruction's writes, unless
        // something was written meanwhile.
        if self.pending.is_empty() {
            let mut pending = pending;
            pending.clear();
            self.pending = pending;
        }
        self.needed_scratch = needed;
        self.changed_scratch = changed;
        Ok(())
    }

    fn publish_writes(&mut self, writes: &[(VarId, Reach)]) {
        for &(var, reach) in writes {
            if let Some(bindings) = &mut self.bindings {
                bindings.writes.push((self.current, var, reach));
            }
            self.stats.effect_definitions += 1;
            self.push_definition(var, reach);
        }
    }

    /// IR schema 61 lifts VFP arithmetic, while ARM32 calls and returns
    /// follow the integer AAPCS32: a value the function leaves in D0-D3,
    /// where the hard-float variant returns a floating-point result, is not
    /// shown as the result. A return it reaches with a value an instruction
    /// of the function wrote (not the entry value or what a call left) is
    /// reported, as `xmm_results` reports one for the conventions it knows,
    /// so the function is not presented as complete.
    fn arm32_vfp_result(&mut self, block: usize, values: &[(RetLoc, ValueId)]) {
        let Some(last) = self.instructions(block).last() else {
            return;
        };
        if return_kind(last) != Some(ReturnKind::Arm32)
            || self.ir.schema_version < crate::ir::ARM32_INDIRECT_IR_SCHEMA_VERSION
        {
            return;
        }
        let address = last.address;
        let written = values.iter().any(|&(loc, value)| {
            matches!(loc, RetLoc::Live(var)
                if ARM32_VFP_RESULTS.iter().any(|root| self.function.var_is(var, root)))
                && !matches!(
                    self.function.values[value as usize].op,
                    Op::LiveIn(_) | Op::Unknown { .. }
                )
        });
        if written {
            self.add_issue(IssueKind::FloatReturnNotRendered, Some(address));
        }
    }

    fn observed(&mut self, block: usize) -> Result<Vec<(RetLoc, ValueId)>, Stop> {
        let mut values = Vec::new();
        for (loc, var) in self.exit_observations(block) {
            let lazy = matches!(
                self.stacks[usize::from(var)].last(),
                Some(Reach::Lazy { .. })
            );
            // Candidate state left unknown by a call or an unmodeled
            // instruction is not created just to be listed.
            if lazy && matches!(loc, RetLoc::Live(_)) && !self.options.observe_all_exits {
                if let Some(reach @ Reach::Lazy { .. }) =
                    self.stacks[usize::from(var)].last().copied()
                    && let Some(bindings) = &mut self.bindings
                {
                    bindings.exit_reads.push((self.current, var, reach));
                }
                continue;
            }
            let value = self.materialize(var)?;
            if let Some(bindings) = &mut self.bindings {
                bindings
                    .exit_reads
                    .push((self.current, var, Reach::Value(value)));
            }
            values.push((loc, value));
        }
        Ok(values)
    }

    fn rename_block(&mut self, block: usize) -> Result<(), Stop> {
        for index in 0..self.block_phis[block].len() {
            let (var, id) = self.block_phis[block][index];
            self.push_definition(var, Reach::Value(id));
        }
        let first = self.block_first[block];
        let instructions = self.instructions(block);
        let schema_version = self.ir.schema_version;
        let mut control = ControlValues::default();
        let mut control_failed = false;
        self.body.clear();
        for (offset, instruction) in instructions.iter().enumerate() {
            self.current = first + offset as InsnIx;
            self.origin = self.function.origins.single(self.current);
            if let Some(Effect::MipsDelaySlot { transfer_address }) = instruction.effects.first()
                && let Some(previous) = offset.checked_sub(1)
                && instructions[previous].address == *transfer_address
                && transfer_address.checked_add(4) == Some(instruction.address)
            {
                let transfer = self.function.origins.single(self.current - 1);
                self.origin = self.function.origins.union(transfer, self.origin);
            }
            self.pending.clear();
            self.deferred.clear();
            self.last_call = None;
            let plan = &self.plans[self.current as usize];
            let unknowns = plan.unknowns.unwrap_or(Unknowns::All);
            let downgraded = plan.downgraded;
            let failed = plan.control_failed;
            let before = self.body.len();
            let darwin_stack_check = plan.darwin_stack_check;
            let objc_arc_call = self.objc_arc_calls.get(&instruction.address).copied();
            let exact_link = matches!(
                instruction.effects.as_slice(),
                [Effect::AbiCall {
                    convention: CallConvention::GoInternalArm64,
                    link_address: Some(_),
                    ..
                }]
            );
            let ccmp_flags = self.options.aarch64_ccmp_flags;
            let svc_registers = self.options.arm32_svc_registers;
            let values = if unknowns != Unknowns::All {
                Lower {
                    sink: self,
                    nodes: 0,
                    effect_index: 0,
                    authenticated: None,
                    objc_arc_call,
                    darwin_stack_check,
                    ccmp_flags,
                    svc_registers,
                }
                .full(instruction, schema_version)
            } else if failed {
                Lower {
                    sink: self,
                    nodes: 0,
                    effect_index: 0,
                    authenticated: None,
                    objc_arc_call: None,
                    darwin_stack_check: None,
                    ccmp_flags: false,
                    svc_registers: false,
                }
                .opaque(instruction, downgraded.unwrap_or("malformed effect"))
                .map(|()| ControlValues::default())
            } else {
                Lower {
                    sink: self,
                    nodes: 0,
                    effect_index: 0,
                    authenticated: None,
                    objc_arc_call: None,
                    darwin_stack_check: None,
                    ccmp_flags: false,
                    svc_registers: false,
                }
                .unknown(instruction, downgraded.unwrap_or("unmodeled instruction"))
            };
            let values = match values {
                Ok(values) => values,
                Err(Stop::Malformed) => {
                    return Err(Stop::Internal("lowering passes disagree on an instruction"));
                }
                Err(stop) => return Err(stop),
            };
            if offset + 1 == instructions.len() {
                control = values;
                control_failed = failed;
            }
            let fate = match unknowns {
                Unknowns::All => Fate::Opaque,
                _ if self.body.len() == before
                    && self.pending.is_empty()
                    && control_of(instruction) == Control::None =>
                {
                    Fate::NoEffect
                }
                _ => Fate::Lowered,
            };
            self.insns[self.current as usize].fate = fate;
            match unknowns {
                Unknowns::All => {
                    let kind = match downgraded {
                        Some("conflicting writes") => IssueKind::ConflictingWrites,
                        Some(_) => IssueKind::MalformedEffect,
                        None => IssueKind::UnmodeledInstruction,
                    };
                    self.add_issue(kind, Some(instruction.address));
                }
                // Bounded unknowns that are the rule of a modeled
                // instruction are no gap of its model.
                Unknowns::Bounded
                    if instruction.status == LiftStatus::Exact
                        && instruction
                            .effects
                            .iter()
                            .filter(|effect| matches!(effect, Effect::BoundedOpaque { .. }))
                            .all(profiling_clobber) => {}
                Unknowns::Bounded => {
                    self.add_issue(IssueKind::UnmodeledInstruction, Some(instruction.address));
                }
                _ => {}
            }
            // A tag read cannot be an import transfer, even in externally supplied IR.
            if let Some(import) = &instruction.pe_import
                && !instruction
                    .effects
                    .iter()
                    .any(|e| matches!(e, Effect::Aarch64LoadTag { .. }))
            {
                let index = self.function.imports.len() as u32;
                self.function.imports.push(import.as_ref().clone());
                self.insns[self.current as usize].import = Some(index);
            }
            let keeps_writes = matches!(unknowns, Unknowns::None | Unknowns::Bounded)
                || exact_link
                || crate::callee_effects::kept_call(&instruction.effects).is_some();
            if unknowns == Unknowns::Call(CallConvention::MipsO32) {
                let writes = std::mem::take(&mut self.pending);
                self.publish_writes(&writes);
            }
            // A call whose contract hands back the convention's own result
            // register is not a call of the convention (the Microsoft x64
            // stack probe, `super::pe_stack_probe`): every register it
            // keeps is left as it was, not written with its own value, so
            // a later call does not find it set.
            let keeps_unwritten = unknowns == Unknowns::Call(CallConvention::MicrosoftX64)
                && crate::callee_effects::kept_call(&instruction.effects).is_some()
                && crate::callee_effects::kept_registers(&instruction.effects).contains(&"rax");
            self.commit(
                block,
                unknowns,
                keeps_writes,
                objc_arc_call,
                keeps_unwritten,
            )?;
        }
        // The terminator belongs to the last instruction, or to the block
        // start when the block is empty.
        if let Some(last) = instructions.len().checked_sub(1) {
            self.current = first + last as InsnIx;
            self.origin = self.function.origins.single(self.current);
        } else {
            self.origin = EMPTY_ORIGIN;
        }
        let node_exit = self.cfg.nodes[block].exit.clone();
        let address = instructions.last().map(|instruction| instruction.address);
        let term = match node_exit {
            NodeExit::Jump {
                node: Some(target), ..
            } => Terminator::Jump(target),
            NodeExit::Jump {
                node: None,
                address: target,
            } => {
                self.add_issue(IssueKind::MissingSuccessor, address);
                Terminator::Unrecovered {
                    target: Some(target),
                    targets: Vec::new(),
                    values: self.observed(block)?,
                }
            }
            NodeExit::Leave { address: target } => Terminator::Unrecovered {
                target: Some(target),
                targets: Vec::new(),
                values: self.observed(block)?,
            },
            NodeExit::Conditional { taken, fall } => match control.condition {
                Some(condition) if !control_failed => Terminator::Branch {
                    cond: condition.id,
                    then_: taken,
                    else_: fall,
                },
                _ => {
                    self.add_issue(IssueKind::UnresolvedContinuation, address);
                    Terminator::Unrecovered {
                        target: None,
                        targets: exit_successors(&NodeExit::Conditional { taken, fall }),
                        values: Vec::new(),
                    }
                }
            },
            NodeExit::Indirect { targets } => match control.indirect {
                Some(target) if !control_failed => {
                    if targets.is_empty() {
                        self.add_issue(IssueKind::UnresolvedContinuation, address);
                    }
                    Terminator::IndirectJump {
                        target: target.id,
                        targets: exit_successors(&NodeExit::Indirect { targets }),
                        values: self.observed(block)?,
                    }
                }
                _ => {
                    self.add_issue(IssueKind::UnresolvedContinuation, address);
                    Terminator::Unrecovered {
                        target: None,
                        targets: exit_successors(&NodeExit::Indirect { targets }),
                        values: self.observed(block)?,
                    }
                }
            },
            NodeExit::Unresolved { targets } => {
                self.add_issue(IssueKind::UnresolvedContinuation, address);
                Terminator::Unrecovered {
                    target: None,
                    targets: exit_successors(&NodeExit::Unresolved { targets }),
                    values: self.observed(block)?,
                }
            }
            NodeExit::Return => {
                let values = self.observed(block)?;
                self.arm32_vfp_result(block, &values);
                if self.return_assumption.is_none() {
                    let id = self.function.assumptions.len() as AssumptionId;
                    self.function.assumptions.push(Assumption {
                        id,
                        kind: AssumptionKind::ReturnObservation,
                    });
                    self.return_assumption = Some(id);
                }
                Terminator::Return {
                    values,
                    target: control.return_target.map(|target| target.id),
                    stack_pop_bytes: control.stack_pop_bytes,
                }
            }
            NodeExit::Trap => Terminator::NoReturn,
        };
        let (start, kind) = (self.cfg.nodes[block].start, self.cfg.nodes[block].kind);
        // The block keeps a copy at its final length; the scratch list
        // keeps its capacity for the next block instead of growing anew.
        let body = self.body.as_slice().to_vec();
        self.body.clear();
        // Phi inputs of successors read the state at the end of this block.
        let successors = self.cfg.successors[block].to_vec();
        for successor in &successors {
            // Renaming places no phi: the lists are read in place.
            for index in 0..self.block_phis[*successor as usize].len() {
                let (var, phi) = self.block_phis[*successor as usize][index];
                self.budget.spend(1)?;
                // An unknown is not created to feed a phi: a phi that
                // merges nothing else becomes one unknown itself.
                let reach = match self.stacks[usize::from(var)].last().copied() {
                    Some(reach) => reach,
                    None => Reach::Value(self.materialize(var)?),
                };
                self.phi_inputs
                    .entry(phi)
                    .or_default()
                    .push((block as BlockId, reach));
            }
        }
        self.function.blocks[block] = Block {
            start,
            kind,
            first_insn: first,
            insn_count: instructions.len() as u32,
            phis: self.block_phis[block].iter().map(|&(_, id)| id).collect(),
            body,
            term,
            preds: self.cfg.predecessors[block].to_vec(),
            succs: successors,
            idom: self.cfg.tree.idom[block],
            loop_header: None,
        };
        Ok(())
    }

    /// Rename along the dominator tree with an explicit stack.
    fn rename(&mut self) -> Result<(), Stop> {
        self.budget.enter(Stage::Rename);
        let blocks = self.cfg.nodes.len();
        // The list moves to the function; `var_list` reads it there from
        // now on.
        self.function.vars = std::mem::take(&mut self.vars.list);
        self.stacks = vec![smallvec::SmallVec::new(); self.function.vars.len()];
        self.live_in_values = vec![None; self.function.vars.len()];
        self.function.blocks = (0..blocks)
            .map(|_| Block {
                start: 0,
                kind: BlockKind::Code,
                first_insn: 0,
                insn_count: 0,
                phis: Vec::new(),
                body: Vec::new(),
                term: Terminator::NoReturn,
                preds: Vec::new(),
                succs: Vec::new(),
                idom: 0,
                loop_header: None,
            })
            .collect();
        // Each frame: block, next child, and how many definitions to pop.
        let mut frames: Vec<(usize, usize, usize)> = Vec::new();
        let mark = self.pushed.len();
        self.rename_block(0)?;
        frames.push((0, 0, mark));
        while let Some((block, child, mark)) = frames.last().copied() {
            self.budget.spend(1)?;
            if let Some(&next) = self.cfg.tree.children(block).get(child) {
                frames.last_mut().expect("frame exists").1 += 1;
                let mark = self.pushed.len();
                self.rename_block(next as usize)?;
                frames.push((next as usize, 0, mark));
            } else {
                while self.pushed.len() > mark {
                    let var = self.pushed.pop().expect("length checked");
                    self.stacks[usize::from(var)].pop();
                }
                frames.pop();
            }
        }
        self.function.insns = std::mem::take(&mut self.insns);
        Ok(())
    }

    /// Whether a phi input is an unknown: uncreated, created, or a phi
    /// already found to merge only unknowns.
    fn input_is_unknown(&self, reach: Reach, merged: &IdMap<ValueId, bool>) -> bool {
        match reach {
            Reach::Lazy { .. } | Reach::Dropped(_) => true,
            Reach::Value(id) => match &self.function.values[id as usize].op {
                Op::Unknown { .. } => true,
                Op::Phi { .. } => merged.get(&id).copied().unwrap_or(false),
                _ => false,
            },
        }
    }

    /// Give every phi its inputs. A phi that merges only unknown values,
    /// directly or through other such phis, says nothing a single unknown
    /// does not: it becomes one, with every merged cause in its origin.
    fn resolve_phis(&mut self) -> Result<(), LimitHit> {
        let phis: Vec<ValueId> = self
            .function
            .blocks
            .iter()
            .flat_map(|block| block.phis.iter().copied())
            .collect();
        // Greatest fixed point: assume every phi merges only unknowns and
        // withdraw the assumption wherever another value flows in.
        let mut merged: IdMap<ValueId, bool> = phis.iter().map(|&phi| (phi, true)).collect();
        loop {
            let mut changed = false;
            for &phi in &phis {
                if !merged[&phi] {
                    continue;
                }
                let inputs = self
                    .phi_inputs
                    .get(&phi)
                    .map_or(&[][..], |inputs| inputs.as_slice());
                self.budget.spend(inputs.len() as u64 + 1)?;
                if inputs
                    .iter()
                    .any(|&(_, reach)| !self.input_is_unknown(reach, &merged))
                {
                    merged.insert(phi, false);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // The causes behind each merged phi, through other merged phis.
        let mut stamp = vec![ValueId::MAX; self.function.values.len()];
        for &phi in &phis {
            if !merged[&phi] {
                continue;
            }
            let mut causes = BTreeSet::new();
            let mut pending = vec![phi];
            stamp[phi as usize] = phi;
            while let Some(current) = pending.pop() {
                let inputs = self
                    .phi_inputs
                    .get(&current)
                    .map_or(&[][..], |inputs| inputs.as_slice());
                self.budget.spend(inputs.len() as u64 + 1)?;
                for &(_, reach) in inputs {
                    match reach {
                        Reach::Dropped(_) => {}
                        Reach::Lazy { cause, .. } => {
                            causes.insert(cause);
                        }
                        Reach::Value(id) => match &self.function.values[id as usize].op {
                            Op::Unknown { .. } => {
                                let origin = self.function.values[id as usize].origin;
                                causes.extend(self.function.origins.members(origin));
                            }
                            _ if stamp[id as usize] != phi => {
                                stamp[id as usize] = phi;
                                pending.push(id);
                            }
                            _ => {}
                        },
                    }
                }
            }
            let Op::Phi { var, .. } = self.function.values[phi as usize].op else {
                continue;
            };
            let mut origin = EMPTY_ORIGIN;
            for &cause in &causes {
                let single = self.function.origins.single(cause);
                origin = self.function.origins.union(origin, single);
            }
            // A phi reached only around a cycle of merged phis has no cause
            // of its own; it is unreachable state and stays a phi.
            let Some(&cause) = causes.first() else {
                merged.insert(phi, false);
                continue;
            };
            let value = &mut self.function.values[phi as usize];
            value.op = Op::Unknown { var, cause };
            value.origin = origin;
            value.basis = Basis::Unknown;
        }
        // The remaining phis get their inputs in predecessor order.
        for block in 0..self.function.blocks.len() {
            // Read in place: a limit hit ends the build (`finish` takes the
            // builder), so the list is put back only on success.
            let preds = std::mem::take(&mut self.function.blocks[block].preds);
            let listed = std::mem::take(&mut self.function.blocks[block].phis);
            let mut kept = Vec::with_capacity(listed.len());
            for phi in listed {
                self.budget.spend(preds.len() as u64 + 1)?;
                let mut inputs = self.phi_inputs.remove(&phi).unwrap_or_default();
                if merged[&phi] {
                    continue;
                }
                kept.push(phi);
                inputs.sort_by_key(|(from, _)| {
                    preds
                        .iter()
                        .position(|pred| pred == from)
                        .unwrap_or(usize::MAX)
                });
                let mut resolved = Vec::with_capacity(inputs.len());
                for (from, reach) in inputs {
                    let id = match reach {
                        Reach::Value(id) => id,
                        // Only bindings hold removed unknowns.
                        Reach::Dropped(_) => continue,
                        Reach::Lazy { cause, var } => self
                            .unknown_value(cause, var)
                            .map_err(|_| self.budget.limit())?,
                    };
                    resolved.push((from, id));
                }
                let origin = match self.function.blocks[block].insn_count {
                    0 => EMPTY_ORIGIN,
                    _ => {
                        let first = self.function.blocks[block].first_insn;
                        self.function.origins.single(first)
                    }
                };
                let value = &mut self.function.values[phi as usize];
                value.origin = origin;
                if let Op::Phi { inputs: slot, .. } = &mut value.op {
                    *slot = resolved.into_boxed_slice();
                }
            }
            self.function.blocks[block].phis = kept;
            self.function.blocks[block].preds = preds;
        }
        Ok(())
    }

    /// A call's speculative arguments and the registers a leaving edge may
    /// pass on are listed only where they hold a value. A proved ARC input
    /// is a real read even when its value is unknown.
    fn drop_unread_unknowns(&mut self) -> Result<(), LimitHit> {
        let unknown: Vec<bool> = self
            .function
            .values
            .iter()
            .map(|value| matches!(value.op, Op::Unknown { .. }))
            .collect();
        let keep_all = self.options.observe_all_exits;
        let assumptions = &self.function.assumptions;
        for value in &mut self.function.values {
            if let Op::Call(site) = &mut value.op {
                let proved = site
                    .assumption
                    .and_then(|id| assumptions.get(id as usize))
                    .is_some_and(|assumption| {
                        matches!(assumption.kind, AssumptionKind::DarwinStackCheck { .. })
                    })
                    || !self.objc_arc_calls.is_empty()
                        && self
                            .function
                            .origins
                            .members(value.origin)
                            .first()
                            .and_then(|&instruction| self.function.insns.get(instruction as usize))
                            .is_some_and(|insn| self.objc_arc_calls.contains_key(&insn.address));
                if !proved {
                    site.args.retain(|arg| !unknown[arg.value as usize]);
                }
            }
        }
        for block in &mut self.function.blocks {
            if let Terminator::Return { values, .. }
            | Terminator::IndirectJump { values, .. }
            | Terminator::Unrecovered { values, .. } = &mut block.term
            {
                values.retain(|(loc, value)| {
                    keep_all || !matches!(loc, RetLoc::Live(_)) || !unknown[*value as usize]
                });
            }
        }
        let count = self.function.values.len();
        self.budget.spend(count as u64)?;
        let mut used = vec![false; count];
        for value in &self.function.values {
            value
                .op
                .for_each_operand(|operand| used[operand as usize] = true);
        }
        for block in &self.function.blocks {
            block
                .term
                .for_each_operand(|operand| used[operand as usize] = true);
        }
        if (0..count).all(|id| used[id] || !unknown[id]) {
            return Ok(());
        }
        // Renumber the surviving values densely, keeping their order.
        let mut remap = vec![ValueId::MAX; count];
        let mut next = 0;
        for id in 0..count {
            if used[id] || !unknown[id] {
                remap[id] = next;
                next += 1;
            }
        }
        if let Some(bindings) = &mut self.bindings {
            // What a binding to a removed unknown turns into.
            let mut removed: IdMap<ValueId, Reach> = IdMap::default();
            for (id, value) in self.function.values.iter().enumerate() {
                let Op::Unknown { var, cause } = value.op else {
                    continue;
                };
                if remap[id] != ValueId::MAX {
                    continue;
                }
                let causes = self.function.origins.members(value.origin);
                let reach = if causes.len() > 1 {
                    bindings.dropped.push((var, causes.to_vec()));
                    Reach::Dropped(bindings.dropped.len() as u32 - 1)
                } else {
                    Reach::Lazy { cause, var }
                };
                removed.insert(id as ValueId, reach);
            }
            let rebind = |reach: &mut Reach| {
                if let Reach::Value(id) = *reach {
                    *reach = match removed.get(&id) {
                        Some(reach) => *reach,
                        None => Reach::Value(remap[id as usize]),
                    };
                }
            };
            bindings
                .reads
                .iter_mut()
                .for_each(|(_, _, reach)| rebind(reach));
            bindings
                .writes
                .iter_mut()
                .for_each(|(_, _, reach)| rebind(reach));
            bindings
                .exit_reads
                .iter_mut()
                .for_each(|(_, _, reach)| rebind(reach));
        }
        let mut id = 0;
        self.function.values.retain(|_| {
            let keep = remap[id] != ValueId::MAX;
            id += 1;
            keep
        });
        for value in &mut self.function.values {
            value.op.map_operands(|operand| remap[operand as usize]);
        }
        for block in &mut self.function.blocks {
            block
                .phis
                .iter_mut()
                .for_each(|phi| *phi = remap[*phi as usize]);
            block
                .body
                .iter_mut()
                .for_each(|id| *id = remap[*id as usize]);
            block.term.map_operands(|operand| remap[operand as usize]);
        }
        Ok(())
    }

    /// The created unknown for a cause and variable.
    fn unknown_value(&mut self, cause: InsnIx, var: VarId) -> Result<ValueId, Stop> {
        if let Some(&id) = self.unknown_values.get(&(cause, var)) {
            return Ok(id);
        }
        let info = &self.var_list()[usize::from(var)];
        let (bits, class) = (info.bits, info.class);
        let origin = self.function.origins.single(cause);
        let id = self.new_value(
            Op::Unknown { var, cause },
            bits,
            class,
            origin,
            Basis::Unknown,
        )?;
        self.unknown_values.insert((cause, var), id);
        Ok(id)
    }

    fn finish(mut self) -> Result<Build, LimitHit> {
        self.budget.enter(Stage::Taint);
        self.resolve_phis()?;
        self.drop_unread_unknowns()?;
        self.function
            .recount_charging(|steps| self.budget.spend(steps))?;

        if self.ir.status != AnalysisStatus::Complete {
            self.add_issue(IssueKind::SourcePartial, None);
        }
        if self.cfg.missing_successor {
            self.add_issue(IssueKind::MissingSuccessor, None);
        }
        for &start in &self.cfg.unreachable.clone() {
            self.add_issue(IssueKind::UnreachableBlock, Some(start));
        }
        self.function
            .issues
            .sort_by_key(|issue| (issue.kind, issue.address));
        let partial = !self.function.issues.is_empty()
            || self.function.unknown_count() > 0
            || self.function.blocks.iter().any(|block| {
                matches!(
                    block.term,
                    Terminator::Unrecovered { .. } | Terminator::IndirectJump { .. }
                )
            });
        self.function.status = if partial {
            Status::Partial
        } else {
            Status::Complete
        };
        self.stats.blocks = self.function.blocks.len();
        self.stats.instructions = self.function.insns.len();
        self.stats.variables = self.function.vars.len();
        self.stats.values = self.function.values.len();
        self.stats.phis = self.function.phi_count();
        self.stats.unknowns = self.function.unknown_count();
        self.stats.work = self.options.work_budget - self.budget.remaining();
        Ok(Build {
            function: self.function,
            stats: self.stats,
            bindings: self.bindings,
        })
    }

    fn emit(&mut self, op: Op, bits: u16, class: Class, basis: Basis) -> Result<Val, Stop> {
        let origin = self.origin;
        let is_call = matches!(op, Op::Call(_));
        let id = self.new_value(op, bits, class, origin, basis)?;
        if is_call {
            self.last_call = Some(id);
        }
        self.body.push(id);
        Ok(Val { id, bits, class })
    }
}

/// The register a call leaves its first integer result in. An unresolved
/// Go call on arm64 names x0 too: whatever the callee is, x0 after it is
/// what the callee left there, which for a Go function is its first
/// result. It is not an argument register of that convention, so nothing
/// else changes for its calls.
fn call_result_register(convention: CallConvention) -> Option<&'static str> {
    match convention {
        CallConvention::GoUnresolved => Some("x0"),
        _ => integer_return_register(convention),
    }
}

/// The integer result registers of Go's register ABI after the first, in
/// assignment order ("Go internal ABI specification": arm64 R0-R15, amd64
/// RAX, RBX, RCX, RDI, RSI, R8-R11). A caller reads one after a call only
/// for a result there: the convention preserves no argument register. The
/// builder names such a read as a further result of the call
/// (`RetLoc::Live` of a `CallResult`); the first result keeps
/// `RetLoc::Integer`. Other conventions return one integer result.
pub fn go_further_result_registers(convention: CallConvention) -> &'static [&'static str] {
    match convention {
        CallConvention::GoInternalArm64 => &[
            "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
            "x14", "x15",
        ],
        CallConvention::GoInternalAmd64 => &["rbx", "rcx", "rdi", "rsi", "r8", "r9", "r10", "r11"],
        _ => &[],
    }
}

/// The register a convention returns a scalar integer in: for Go's register
/// ABI the first integer result (the others are
/// [`go_further_result_registers`]). The builder names it as the call's
/// result.
pub fn integer_return_register(convention: CallConvention) -> Option<&'static str> {
    match convention {
        CallConvention::SysvAmd64 | CallConvention::MicrosoftX64 => Some("rax"),
        // Go's ABIInternal on arm64 returns its first integer result in x0
        // ("Go internal ABI specification", arm64 architecture), on amd64
        // in RAX. A caller reads it after a call only for that result: the
        // convention preserves no argument register.
        CallConvention::Aapcs64 | CallConvention::GoInternalArm64 => Some("x0"),
        CallConvention::MipsO32 => Some("mips_r2"),
        CallConvention::RiscvLp64 => Some("a0"),
        CallConvention::Ppc64ElfV2 | CallConvention::Ppc64ElfV1 | CallConvention::Xbox360 => {
            Some("ppc_r3")
        }
        CallConvention::Ppc32Sysv => Some("ppc32_r3"),
        CallConvention::Sparc32 => Some("sparc32_o0"),
        CallConvention::Sparc64 => Some("sparc_o0"),
        CallConvention::AvrGcc => Some("avr_w24"),
        CallConvention::M68kGcc => Some("m68k_d0"),
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => Some("arm_r0"),
        CallConvention::XtensaCall0 | CallConvention::XtensaWindowed => Some("xt_a2"),
        CallConvention::XtensaCall4 => Some("xt_a6"),
        CallConvention::XtensaCall8 => Some("xt_a10"),
        CallConvention::XtensaCall12 => Some("xt_a14"),
        CallConvention::Mips32O32 | CallConvention::Mips32O32Be => Some("mips32_r2"),
        CallConvention::MipsN32
        | CallConvention::MipsN32Be
        | CallConvention::MipsN64
        | CallConvention::MipsN64Be => Some("mips64_r2"),
        CallConvention::R5900Eabi64 => Some("r5900_r2"),
        CallConvention::GoInternalAmd64 => Some("rax"),
        // The runtime write barrier's buffer pointer.
        CallConvention::GoWriteBarrierAmd64 => Some("r11"),
        CallConvention::GoWriteBarrierArm64 => Some("x25"),
        CallConvention::GoStackI386
        | CallConvention::GoUnresolved
        | CallConvention::GoMorestackAmd64
        | CallConvention::GoMorestackArm64 => None,
        CallConvention::I386(_) => Some("eax"),
    }
}

/// Pairs of identifiers are paired by the analysed binary, so a map keyed
/// by them keeps a randomly seeded keyed hasher (`id_hash`).
#[cfg(test)]
#[test]
fn unknown_values_keep_a_randomly_seeded_hasher() {
    fn check(builder: &Builder<'_>) {
        super::id_hash::randomly_keyed_map(&builder.unknown_values);
    }
    let _: fn(&Builder<'_>) = check;
}

#[cfg(test)]
#[path = "ssa_build_tests.rs"]
pub(crate) mod tests;

impl Sink for Builder<'_> {
    const KEEPS_INTRINSICS: bool = true;

    fn var(&mut self, variable: &Variable) -> Result<VarId, Stop> {
        self.vars
            .lookup(variable)
            .ok_or(Stop::Internal("renaming met a variable collection did not"))
    }

    fn register(&mut self, root: &str) -> Result<VarId, Stop> {
        self.vars
            .lookup_register(root)
            .ok_or(Stop::Internal("renaming met a variable collection did not"))
    }

    fn read(&mut self, var: VarId) -> Result<Val, Stop> {
        let id = self.materialize(var)?;
        self.record_read(var, Reach::Value(id));
        Ok(self.val(id))
    }

    fn read_after_slot(&mut self, var: VarId) -> Result<Val, Stop> {
        let Some(reach) = self
            .pending
            .iter()
            .find_map(|&(written, reach)| (written == var).then_some(reach))
        else {
            return self.read(var);
        };
        self.record_read(var, reach);
        match reach {
            Reach::Value(value) => Ok(self.val(value)),
            Reach::Lazy { cause, var } => self.unknown_value(cause, var).map(|id| self.val(id)),
            Reach::Dropped(_) => Err(Stop::Internal("dropped delay-slot write")),
        }
    }

    fn peek(&mut self, var: VarId) -> Result<Option<Val>, Stop> {
        if let Some(reach @ Reach::Lazy { .. }) = self.stacks[usize::from(var)].last().copied() {
            self.record_read(var, reach);
            return Ok(None);
        }
        self.read(var).map(Some)
    }

    fn emit(&mut self, op: Op, bits: u16, class: Class, basis: Basis) -> Result<Val, Stop> {
        Builder::emit(self, op, bits, class, basis)
    }

    fn constant(&mut self, value: u128, bits: u16) -> Result<Val, Stop> {
        let origin = self.origin;
        let id = self.new_value(
            Op::constant(value),
            bits,
            Class::Int,
            origin,
            Basis::Derived,
        )?;
        Ok(Val {
            id,
            bits,
            class: Class::Int,
        })
    }

    fn write(&mut self, var: VarId, value: Val) -> Result<(), Stop> {
        if self.pending.iter().any(|(written, _)| *written == var) {
            return Err(Stop::Internal("renaming met a conflicting write"));
        }
        self.pending.push((var, Reach::Value(value.id)));
        Ok(())
    }

    fn copy(&mut self, target: VarId, source: VarId) -> Result<(), Stop> {
        if self.pending.iter().any(|(written, _)| *written == target) {
            return Err(Stop::Internal("renaming met a conflicting write"));
        }
        let reach = match self.stacks[usize::from(source)].last().copied() {
            Some(reach @ Reach::Lazy { .. }) => reach,
            _ => Reach::Value(self.materialize(source)?),
        };
        self.record_read(source, reach);
        self.pending.push((target, reach));
        Ok(())
    }

    fn defer_store(&mut self, _effect: usize, address: Val, value: Val) -> Result<(), Stop> {
        self.deferred.push((address.id, value.id));
        Ok(())
    }

    fn flush_stores(&mut self) -> Result<(), Stop> {
        if self.deferred.is_empty() {
            return Ok(());
        }
        let var = Sink::var(self, &Variable::Memory)?;
        let mut memory = self.read(var)?;
        let mut deferred = std::mem::take(&mut self.deferred);
        for (addr, v) in deferred.drain(..) {
            memory = Builder::emit(
                self,
                Op::Store {
                    mem_in: memory.id,
                    addr,
                    v,
                },
                0,
                Class::Mem,
                Basis::Derived,
            )?;
        }
        if self.deferred.is_empty() {
            self.deferred = deferred;
        }
        self.write(var, memory)
    }

    fn call_args(&mut self, convention: CallConvention) -> Result<Vec<Arg>, Stop> {
        // A convention that passes nothing in its return register still
        // meets callees that read it or leave it in place: a stack probe,
        // a stack-cookie check, an indirect-call guard that is handed its
        // target there. What the register holds is recorded as a last
        // candidate, so call recovery can show it instead of losing it.
        let carried = integer_return_register(convention).filter(|root| {
            self.options.call_results
                && convention != CallConvention::MipsO32
                && convention != CallConvention::R5900Eabi64
                && !convention.input_registers().contains(root)
        });
        // The XMM registers that hold a floating-point argument nothing
        // else shows, at a Microsoft x64 call (`FloatSites`).
        let float_registers = float_argument_registers(convention).unwrap_or(&[]);
        let (float_arguments, float_spare) = match self.insns.get(self.current as usize) {
            Some(insn) if !float_registers.is_empty() => (
                self.float_sites.shown(insn.address),
                self.float_sites
                    .spare
                    .get(&insn.address)
                    .copied()
                    .unwrap_or(0),
            ),
            _ => (0, 0),
        };
        let float = float_registers
            .iter()
            .enumerate()
            .filter(|(index, _)| float_arguments & (1 << index) != 0)
            .map(|(_, root)| root);
        // At most one argument per register looked at.
        let mut args = Vec::with_capacity(
            convention.input_registers().len()
                + usize::from(carried.is_some())
                + float_arguments.count_ones() as usize,
        );
        let console_float = console_float_arguments(convention, self.ir.schema_version);
        for root in convention
            .input_registers()
            .iter()
            .chain(carried.iter())
            .chain(float)
            .chain(console_float.iter())
            .chain(console_vector_arguments(convention))
        {
            let Some(var) = self.vars.lookup_register(root) else {
                continue;
            };
            if convention == CallConvention::MipsO32
                && self.pending.iter().any(|(written, _)| *written == var)
            {
                let value = self.read_after_slot(var)?;
                args.push(Arg {
                    loc: ArgLoc::Register(var),
                    value: value.id,
                    written: true,
                    spare: false,
                });
                continue;
            }
            // A join that merges what the paths left in the register is
            // not itself a write; call recovery looks through it.
            let written = match self.stacks[usize::from(var)].last() {
                None => false,
                Some(Reach::Value(id)) => {
                    !matches!(self.function.values[*id as usize].op, Op::Phi { .. })
                }
                Some(_) => true,
            };
            let spare = float_spare != 0
                && float_registers
                    .iter()
                    .position(|name| name == root)
                    .is_some_and(|index| float_spare & (1 << index) != 0);
            if let Some(value) = self.peek(var)? {
                args.push(Arg {
                    loc: ArgLoc::Register(var),
                    value: value.id,
                    written,
                    spare,
                });
            }
        }
        Ok(args)
    }

    fn intrinsic(&mut self, def: impl FnOnce() -> IntrinsicDef) -> IntrinsicId {
        let def = def();
        let id = self.function.intrinsics.len() as IntrinsicId;
        if let IntrinsicDef::Value { op } = &def {
            if let Some(&(_, known)) = self.value_ops.iter().find(|(known, _)| known == op) {
                return known;
            }
            self.value_ops.push((*op, id));
        }
        self.function.intrinsics.push(def);
        id
    }

    fn symbol(&mut self, text: &str) -> Symbol {
        if let Some(&symbol) = self.symbols.get(text) {
            return symbol;
        }
        let symbol = self.function.symbols.len() as Symbol;
        self.function.symbols.push(text.to_owned());
        self.symbols.insert(text.to_owned(), symbol);
        symbol
    }

    fn assumption(&mut self, kind: AssumptionKind) -> AssumptionId {
        let AssumptionKind::CallAbi { convention } = kind else {
            if matches!(kind, AssumptionKind::DarwinStackCheck { .. }) {
                if let Some(known) = self
                    .function
                    .assumptions
                    .iter()
                    .find(|known| known.kind == kind)
                {
                    return known.id;
                }
                let id = self.function.assumptions.len() as AssumptionId;
                self.function.assumptions.push(Assumption { id, kind });
                return id;
            }
            return 0;
        };
        if let Some(&(_, id)) = self
            .assumptions
            .iter()
            .find(|(known, _)| *known == convention)
        {
            return id;
        }
        let id = self.function.assumptions.len() as AssumptionId;
        self.function.assumptions.push(Assumption { id, kind });
        self.assumptions.push((convention, id));
        id
    }

    fn issue(&mut self, kind: IssueKind) {
        let address = self
            .insns
            .get(self.current as usize)
            .map(|insn| insn.address);
        // Call ABI issues are one per function, as in the legacy builder.
        let address = match kind {
            IssueKind::InferredCallAbi | IssueKind::UnresolvedCallAbi => None,
            _ => address,
        };
        self.add_issue(kind, address);
    }

    fn note_intrinsic_effect(&mut self) {
        self.stats.intrinsic_effects += 1;
    }
}
