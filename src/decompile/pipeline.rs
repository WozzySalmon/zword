//! The single driver from a recorded function graph to semantic artifacts.
//!
//! Every caller that turns a graph into IR, SSA and pseudocode goes through
//! `run`. The semantic profile selects the pipeline. A legacy profile (35
//! and earlier) executes exactly the three legacy calls, so its output is
//! byte-identical to what those callers produced before this driver
//! existed. A native profile builds pruned SSA and HIR; when that hits a
//! resource cap the function is not failed: the driver falls back to the
//! legacy SSA and renderer under the native profile's header and records
//! which stage ran out.

use serde::{Deserialize, Serialize};

use crate::analysis::{
    AnalysisStatus, BoundaryConfidence, FunctionGraph, TAIL_JUMP_WARNING_PREFIX,
};
use crate::arm32::ArmMode;
use crate::ir::{CallConvention, Effect, FunctionIr, LiftStatus, lift_function_for_profile};
use crate::jump_table::JumpTableEvidence;
use crate::ssa::{FunctionSsa, SsaStatus, build_ssa};

use super::calls::{self, CallTable, CalleeSource, NoCallees, Source};
use super::confidence::{Confidence, ConfidenceSummary};
use super::emit::{EmitError, Tree};
use super::emit_text::{self, EmitStats};
use super::go_recovery::{self, GoRecoveryDocument};
use super::hir::{self, Fate, IssueKind, Op, Status, Target, Terminator};
use super::limits::{Budget, Stage};
use super::macho_cleanup::{self, MachoCleanupDocument};
use super::origin::Basis;
use super::pe_catch;
use super::profile::{self, PassSet, SemanticProfile};
use super::provenance::{self, Provenance};
use super::ssa_build::{self, BuildError, BuildOptions, BuildStats};
use super::summary::{self, FunctionSummary};
use super::{
    Decompilation, DecompilationStatus, listing, render, render_with_call_site_evidence, simplify,
};

/// Facts about the graph that are not carried by the IR.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GraphSideInfo {
    pub format: String,
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_mode: Option<ArmMode>,
    pub call_targets: Vec<u64>,
    /// Jump-table evidence by the address of its indirect jump.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jump_tables: Vec<(u64, JumpTableEvidence)>,
    /// The graph is partial for a reason the function's own issues do not
    /// account for: a limit, bytes that are missing or do not decode, or
    /// control flow that enters an instruction.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub graph_partial: bool,
    /// Direct jumps the graph does not follow because their target is the
    /// start of another function the image declares, by jump address.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tail_jumps: Vec<u64>,
    /// Named function starts the graph reached only by jumps, which the
    /// decompiler left out of the function: each such jump is a tail call
    /// (see `tailcall::trim`). The graph itself is not changed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tail_targets: Vec<u64>,
    /// The starts of other functions a tail call enters (the tail targets
    /// and the destinations of the tail jumps) that Go's function table
    /// lists: they are entered under Go's register convention.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub go_tail_targets: Vec<u64>,
    /// Direct callees and the registers outside the convention's preserved
    /// set each hands back unchanged, read from the callee's code by the
    /// analysis (see `crate::callee_effects`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept_across_calls: Vec<(u64, Vec<String>)>,
    /// Source-verified return contract by call instruction and import slot.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub(crate) darwin_stack_checks: std::collections::BTreeMap<u64, u64>,
    /// Call instruction and direct stub target certified by the graph's
    /// import-binding/no-return witness and the callee's fixed zero-argument
    /// prototype. This is a post-call effect certificate, not an arity guess.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) terminal_noreturn_zero_args: Vec<(u64, u64)>,
    /// Direct callees that call nothing and the registers each leaves a
    /// value of its own in, that this function reads after a call.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub callee_outputs: Vec<(u64, Vec<String>)>,
    /// Direct callees with a witnessed overwrite of an ABI-preserved register.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub callee_overwrites_preserved: Vec<(u64, Vec<String>)>,
    /// Calls through a pointer slot whose chained fixup rebases it to the
    /// image's own code, with that code's address (`profile::slot_calls_of`):
    /// direct calls under semantic profile bit 68.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slot_calls: Vec<(u64, u64)>,
    /// Jumps by which a compiler-split part continues in the function it
    /// belongs to, by jump address (see `analysis::fragment_exits`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fragment_exits: Vec<u64>,
    /// Calls after which the graph does not go on because the bytes there
    /// are another function's, by call address (see
    /// `analysis::function_end_calls`). The graph is partial for each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub function_ends: Vec<u64>,
    /// Known `$gp` constant for MIPS/R5900 images (`_gp` or `.reginfo`
    /// `ri_gp_value`), when the image provides one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mips_gp: Option<u64>,
    /// GameCube/Wii DOL small-data bases `(r13, r2)` the entry sets up
    /// (`CalleeSource::power_small_data`), under the PowerPC profile layer.
    #[serde(default, skip_serializing_if = "power_small_data_unknown")]
    pub power_small_data: (Option<u64>, Option<u64>),
    /// Where the function needs a floating-point value its text would not
    /// show (semantic row 74). Derived from the IR by `xmm_results::sites`
    /// for the build at hand, and not stored.
    #[serde(skip)]
    pub(crate) float_sites: super::xmm_results::Sites,
    /// This body shares the pseudocode limits with the unwind header and
    /// any landing pad routines. Recomputed from the report on replay.
    #[serde(skip)]
    pub(super) in_unwind_report: bool,
    /// An ARM32 ELF graph decompiled under semantic row 85 whose image
    /// declares the hard-float AAPCS32 (`CalleeSource::arm32_vfp_arguments`):
    /// its parameters, its result and its calls use the VFP registers too.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub arm32_vfp_arguments: bool,
}

/// Warnings of a partial graph whose cause is visible in the HIR itself.
/// An indirect call is a call through a computed value. An indirect branch
/// without destinations is an unresolved continuation, or a tail call
/// through an import slot. An interrupt is a trap or an instruction the
/// lifter marks unmodeled. A call that does not return ends its block
/// without a successor, which the HIR shows as a call followed by a trap,
/// and the warning names the evidence. A jump to another function's start
/// is a tail call, or an unrecovered continuation where the decompiler
/// cannot show it as one. Each is reported, or assumed and counted, where
/// it occurs, so none of them makes the whole function partial.
const ACCOUNTED_GRAPH_WARNINGS: [&str; 17] = [
    "unresolved indirect call at ",
    "unresolved indirect branch at ",
    "interrupt or exception at ",
    crate::analysis::NORETURN_WARNING_PREFIX,
    TAIL_JUMP_WARNING_PREFIX,
    crate::analysis::FRAGMENT_EXIT_WARNING_PREFIX,
    crate::analysis::REGISTER_SAVE_WARNING_PREFIX,
    // Evidence about callees, not gaps.
    crate::callee_effects::CALLEE_PRESERVES_WARNING_PREFIX,
    crate::callee_effects::CALLEE_WRITES_WARNING_PREFIX,
    crate::callee_effects::CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX,
    crate::x86_32_abi::CALLEE_STACK_WARNING_PREFIX,
    crate::analysis::PLT_EXPORT_WARNING_PREFIX,
    // Transfers resolved from the image's own encodings and fixups.
    crate::analysis::REGISTER_BRANCH_WARNING_PREFIX,
    crate::analysis::SLOT_CALL_WARNING_PREFIX,
    // Evidence about the function's language handler, not a gap.
    crate::analysis::HANDLER_PROVENANCE_PREFIX,
    // Evidence about a call's target (the profiling entry of `-pg`).
    crate::analysis::PROFILING_CALL_WARNING_PREFIX,
    // Which text a one-function request prints the returns in, not a gap.
    crate::analysis::BARE_RETURNS_WARNING,
];

fn has_unaccounted_gaps(graph: &FunctionGraph) -> bool {
    warnings_leave_gaps(graph.status, &graph.warnings)
}

fn warnings_leave_gaps(status: AnalysisStatus, warnings: &[String]) -> bool {
    status != AnalysisStatus::Complete
        && (warnings.is_empty()
            || warnings.iter().any(|warning| {
                !ACCOUNTED_GRAPH_WARNINGS
                    .iter()
                    .any(|prefix| warning.starts_with(prefix))
            }))
}

fn power_small_data_unknown(bases: &(Option<u64>, Option<u64>)) -> bool {
    *bases == (None, None)
}

impl GraphSideInfo {
    pub fn from_graph(graph: &FunctionGraph) -> Self {
        Self {
            format: graph.format.clone(),
            architecture: graph.architecture.clone(),
            arm_mode: graph.arm_mode,
            graph_partial: has_unaccounted_gaps(graph),
            call_targets: graph.call_targets.clone(),
            jump_tables: graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .filter_map(|instruction| {
                    instruction
                        .jump_table
                        .as_ref()
                        .map(|table| (instruction.address, (**table).clone()))
                })
                .collect(),
            tail_jumps: graph
                .warnings
                .iter()
                .filter_map(|warning| {
                    let rest = warning
                        .strip_prefix(TAIL_JUMP_WARNING_PREFIX)?
                        .strip_prefix("jump at 0x")?;
                    let end = rest.find(|c: char| !c.is_ascii_hexdigit())?;
                    u64::from_str_radix(&rest[..end], 16).ok()
                })
                .collect(),
            fragment_exits: graph
                .warnings
                .iter()
                .filter_map(|warning| {
                    let rest = warning
                        .strip_prefix(crate::analysis::FRAGMENT_EXIT_WARNING_PREFIX)?
                        .strip_prefix("jump at 0x")?;
                    let end = rest.find(|c: char| !c.is_ascii_hexdigit())?;
                    u64::from_str_radix(&rest[..end], 16).ok()
                })
                .collect(),
            function_ends: graph
                .warnings
                .iter()
                .filter_map(|warning| {
                    let rest = warning
                        .strip_prefix(crate::analysis::FUNCTION_END_WARNING_PREFIX)?
                        .strip_prefix("call at 0x")?;
                    let end = rest.find(|c: char| !c.is_ascii_hexdigit())?;
                    u64::from_str_radix(&rest[..end], 16).ok()
                })
                .collect(),
            tail_targets: Vec::new(),
            go_tail_targets: Vec::new(),
            mips_gp: None,
            power_small_data: (None, None),
            darwin_stack_checks: Default::default(),
            terminal_noreturn_zero_args: Vec::new(),
            kept_across_calls: graph
                .warnings
                .iter()
                .flat_map(|warning| {
                    crate::callee_effects::parse_warning(
                        crate::callee_effects::CALLEE_PRESERVES_WARNING_PREFIX,
                        warning,
                    )
                })
                .collect(),
            callee_outputs: graph
                .warnings
                .iter()
                .flat_map(|warning| {
                    crate::callee_effects::parse_warning(
                        crate::callee_effects::CALLEE_WRITES_WARNING_PREFIX,
                        warning,
                    )
                })
                .collect(),
            callee_overwrites_preserved: graph
                .warnings
                .iter()
                .flat_map(|warning| {
                    crate::callee_effects::parse_warning(
                        crate::callee_effects::CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX,
                        warning,
                    )
                })
                .collect(),
            slot_calls: profile::slot_calls_of(graph),
            float_sites: Default::default(),
            in_unwind_report: false,
            arm32_vfp_arguments: false,
        }
    }

    pub(super) fn for_semantics(
        graph: &FunctionGraph,
        profile: &SemanticProfile,
        callees: &dyn CalleeSource,
    ) -> Option<Self> {
        (!profile.is_legacy()).then(|| {
            let mut side = Self::from_graph(graph);
            side.arm32_vfp_arguments = profile.names_arm32_frame()
                && graph.format == "elf"
                && graph.architecture == "arm"
                && graph.arm_mode.is_some()
                && callees.arm32_vfp_arguments();
            if graph.architecture == crate::mips::R5900_ARCHITECTURE {
                side.mips_gp = callees.mips_gp();
            }
            if profile::has_power_float(profile.id) && graph.format == crate::dol::FORMAT {
                side.power_small_data = callees.power_small_data();
            }
            if profile::has_darwin_stack_check(profile.id) {
                side.darwin_stack_checks =
                    super::darwin_stack_check::verified_calls(graph, callees);
            }
            if profile.has_terminal_noreturn_abi() {
                side.terminal_noreturn_zero_args = terminal_noreturn_zero_args(graph, callees);
            }
            if profile.renders_pe_catch_continuations() && pe_catch::has_continuations(graph) {
                // The continuations are rendered after the body
                // (`with_exception_continuations`), each with the warnings
                // of its own traversal; one that is not is reported there.
                side.graph_partial = warnings_leave_gaps(graph.status, &pe_catch::warnings(graph));
            }
            if profile.has_landing_pads() && pe_catch::has_landing_pads(graph) {
                // The landing pads are rendered after the body, each with
                // the warnings of its own traversal (bit 71).
                side.graph_partial =
                    warnings_leave_gaps(graph.status, &pe_catch::pad_warnings(graph));
            }
            side
        })
    }
}

/// The warning is emitted only after graph construction decodes the direct
/// call and verifies the import stub's slot binding. Recheck its address and
/// target against the graph, then require a fixed zero-argument declaration.
fn terminal_noreturn_zero_args(
    graph: &FunctionGraph,
    callees: &dyn CalleeSource,
) -> Vec<(u64, u64)> {
    if graph.format != "macho" || graph.architecture != "aarch64" {
        return Vec::new();
    }
    graph
        .warnings
        .iter()
        .filter_map(|warning| {
            let rest = warning.strip_prefix("noreturn: call at 0x")?;
            let (at, rest) = rest.split_once(" to 0x")?;
            let (target, rest) = rest.split_once(": it is the import stub of slot 0x")?;
            let (slot, name) = rest.split_once(", and ")?;
            if !slot.bytes().all(|byte| byte.is_ascii_hexdigit())
                || name != "__stack_chk_fail does not return"
            {
                return None;
            }
            let at = u64::from_str_radix(at, 16).ok()?;
            let target = u64::from_str_radix(target, 16).ok()?;
            let prototype = callees.prototype(&calls::Callee::Address(target))?;
            if prototype.parameters != 0 || prototype.variadic {
                return None;
            }
            graph
                .blocks
                .iter()
                .any(|block| {
                    block.successors.is_empty()
                        && block.instructions.last().is_some_and(|record| {
                            record.address == at
                                && record.flow == "call"
                                && record.successors.is_empty()
                                && aarch64_bl_target(record) == Some(target)
                        })
                })
                .then_some((at, target))
        })
        .collect()
}

fn aarch64_bl_target(record: &crate::analysis::InstructionRecord) -> Option<u64> {
    if record.size != 4 || record.bytes.byte_len() != 4 {
        return None;
    }
    let mut bytes = [0u8; 4];
    if crate::ir::decode_hex_into(&record.bytes, &mut bytes) != Some(4) {
        return None;
    }
    let word = u32::from_le_bytes(bytes);
    if word & 0xfc00_0000 != 0x9400_0000 {
        return None;
    }
    let displacement = ((word << 6) as i32 >> 4) as i64;
    Some(record.address.wrapping_add_signed(displacement))
}

/// No instruction after a certified terminal call can observe its ABI
/// clobbers or return register. The exact prototype proves it reads no ABI
/// argument registers. Retain the convention as descriptive metadata, but
/// remove the unused candidate inputs and the HIR assumption.
fn discharge_terminal_noreturn_abi(function: &mut hir::Function, side: &GraphSideInfo) {
    for block in &function.blocks {
        if !matches!(block.term, Terminator::NoReturn) || block.insn_count == 0 {
            continue;
        }
        let instruction = block.first_insn + block.insn_count - 1;
        let Some(at) = function
            .insns
            .get(instruction as usize)
            .map(|insn| insn.address)
        else {
            continue;
        };
        let Some(&(_, target)) = side
            .terminal_noreturn_zero_args
            .iter()
            .find(|&&(candidate, _)| candidate == at)
        else {
            continue;
        };
        for &id in &block.body {
            let value = &mut function.values[id as usize];
            if let Op::Call(site) = &mut value.op
                && site.target == (Target::Direct { address: target })
                && site.assumption.is_some()
                && function
                    .origins
                    .members(value.origin)
                    .contains(&instruction)
            {
                site.args.clear();
                site.assumption = None;
                value.basis = Basis::Derived;
            }
        }
    }
}

/// Why a function whose body reads both register classes is partial.
const MIXED_PARAMETERS: &str = "the order between integer and floating-point parameters is not determined by the registers the body reads";

/// Everything outside the function body that decides the output.
#[derive(Debug, Clone, Copy)]
pub struct Context {
    pub profile: &'static SemanticProfile,
    /// Cooperative cancellation, checked between stages. See
    /// [`super::cancel`]: the output of a cancelled run must be discarded.
    pub cancel: Option<super::cancel::CancelId>,
}

impl Context {
    /// The profile new artifacts are generated under.
    pub fn current() -> Self {
        Self::for_profile(profile::current())
    }

    pub fn for_profile(profile: &'static SemanticProfile) -> Self {
        Self {
            profile,
            cancel: None,
        }
    }

    /// The legacy profile of an IR schema, as sweep profiles up to v45 pin it.
    pub fn legacy_for_ir(ir_schema: u32) -> Self {
        Self::for_profile(profile::legacy_for_ir(ir_schema))
    }

    /// This context with a cancellation token.
    pub fn with_cancel(self, cancel: super::cancel::CancelId) -> Self {
        Self {
            cancel: Some(cancel),
            ..self
        }
    }

    /// True when the token was cancelled: an output produced under this
    /// context may be incomplete and must not be saved. Without a token of
    /// its own the context uses the thread's ambient one (see
    /// [`super::cancel::with_ambient`]), as the run does.
    pub fn is_cancelled(&self) -> bool {
        self.token()
            .is_some_and(super::cancel::CancelId::is_cancelled)
    }

    /// The token a run under this context checks.
    fn token(&self) -> Option<super::cancel::CancelId> {
        self.cancel.or_else(super::cancel::ambient)
    }
}

/// Pruned SSA document, schema 9: the HIR after the passes of its profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrunedSsa {
    pub schema_version: u32,
    pub source_schema_version: u32,
    pub entry: u64,
    pub status: SsaStatus,
    pub boundary_confidence: BoundaryConfidence,
    pub function: hir::Function,
}

/// The SSA document stored in a manifest's `ssa` slot.
#[derive(Debug, Clone)]
pub enum SsaDocument {
    Legacy(FunctionSsa),
    Pruned(Box<PrunedSsa>),
}

impl SsaDocument {
    pub fn schema_version(&self) -> u32 {
        match self {
            Self::Legacy(ssa) => ssa.schema_version,
            Self::Pruned(ssa) => ssa.schema_version,
        }
    }

    pub fn source_schema_version(&self) -> u32 {
        match self {
            Self::Legacy(ssa) => ssa.source_schema_version,
            Self::Pruned(ssa) => ssa.source_schema_version,
        }
    }

    pub fn entry(&self) -> u64 {
        match self {
            Self::Legacy(ssa) => ssa.entry,
            Self::Pruned(ssa) => ssa.entry,
        }
    }

    pub fn status(&self) -> SsaStatus {
        match self {
            Self::Legacy(ssa) => ssa.status,
            Self::Pruned(ssa) => ssa.status,
        }
    }

    pub fn legacy(&self) -> Option<&FunctionSsa> {
        match self {
            Self::Legacy(ssa) => Some(ssa),
            Self::Pruned(_) => None,
        }
    }

    pub fn hir(&self) -> Option<&hir::Function> {
        match self {
            Self::Legacy(_) => None,
            Self::Pruned(ssa) => Some(&ssa.function),
        }
    }
}

/// Why a native profile's output came from an earlier stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback {
    /// A resource cap was hit in this stage.
    ResourceLimit { stage: Stage },
    /// The source IR is outside what the builder accepts.
    Rejected { error: BuildError },
    /// The emitter stopped: the output is the flat listing of the
    /// simplified function.
    Emitter { error: EmitError },
}

/// What the emitter stage produced beside the pseudocode.
#[derive(Debug, Clone)]
pub struct Emitted {
    pub calls: CallTable,
    pub summary: FunctionSummary,
    pub tree: Tree,
    pub stats: EmitStats,
    /// The library types the text was printed with (`library_types`).
    pub types: Option<super::library_types::Typing>,
}

#[derive(Debug, Clone)]
pub struct Output {
    pub profile: &'static SemanticProfile,
    pub ir: FunctionIr,
    pub ssa: SsaDocument,
    /// A separate HIR document, for a stage whose output is not SSA. The
    /// simplified function is the pruned SSA document itself.
    pub hir: Option<hir::Function>,
    pub decompilation: Decompilation,
    /// Present for native profiles only.
    pub side: Option<GraphSideInfo>,
    pub fallback: Option<Fallback>,
    pub stats: Option<BuildStats>,
    /// What simplification did, for a profile that runs it.
    pub simplify: Option<simplify::Stats>,
    /// The emitter's tree, call table and summary, for a profile that
    /// runs the emitter and when it did not fall back.
    pub emitted: Option<Box<Emitted>>,
    /// The document stored in the `ssa` slot instead of the SSA values,
    /// for a profile that runs the emitter. Token origins of the
    /// pseudocode index its origin sets.
    pub provenance: Option<Box<Provenance>>,
    pub go_recovery: Option<Box<GoRecoveryDocument>>,
    pub macho_cleanup: Option<Box<MachoCleanupDocument>>,
    /// The decompilation's status, unknown count and omitted unknowns
    /// before the unwind-parts layer added its header, routines and
    /// reasons (`with_unwind_parts`); `None` where it added none.
    pub before_unwind_parts: Option<(DecompilationStatus, usize, usize)>,
}

impl Output {
    /// Release what no stored document reads, for a caller that stores the
    /// output and reads nothing else of it, as a sweep does: the emitter's
    /// tree, call table and summary, and the body of the simplified
    /// function where the provenance document fills the `ssa` slot in its
    /// place. The IR, the pseudocode, the provenance and detached documents
    /// and the header of the SSA document stay as they are.
    ///
    /// For a large function this is several megabytes that would
    /// otherwise stay allocated while the documents are encoded.
    pub(crate) fn release_working_state(&mut self) {
        self.emitted = None;
        if self.provenance.is_some()
            && let SsaDocument::Pruned(ssa) = &mut self.ssa
        {
            ssa.function.release_body();
        }
    }
}

/// Run the pipeline the profile selects. The graph is only read while
/// lifting.
pub fn run(graph: &FunctionGraph, context: &Context) -> Output {
    run_with(graph, context, &NoCallees)
}

/// As `run`, with names and prototypes of callees from `callees`; see
/// `run_owned_with`.
pub fn run_with(graph: &FunctionGraph, context: &Context, callees: &dyn CalleeSource) -> Output {
    super::cancel::scoped(context.token(), || {
        let profile = profile::for_graph_with_callees(context.profile, graph, callees);
        let thunks = super::pe32_thunks::Pe32ImportThunks::for_profile(profile, callees);
        let callees: &dyn CalleeSource = match &thunks {
            Some(thunks) => thunks,
            None => callees,
        };
        // The graph's evidence names the PLT stubs of the image's own
        // exports that it calls (issue #25).
        let exports = super::elf_plt_exports::ElfPltExports::for_profile(graph, callees, profile);
        let callees: &dyn CalleeSource = match &exports {
            Some(exports) => exports,
            None => callees,
        };
        // Bit 98 decodes the Itanium names the table leaves mangled.
        let spelled = super::itanium_names::ItaniumNames::for_profile(profile, callees);
        let callees: &dyn CalleeSource = match &spelled {
            Some(spelled) => spelled,
            None => callees,
        };
        let ir = lift_function_for_profile(graph, profile);
        let mut side = GraphSideInfo::for_semantics(graph, profile, callees);
        let expected =
            profile::has_go_recovery_profile(profile.id) && profile::graph_has_go_recovery(graph);
        let recovery = recovery_document(graph, profile, expected);
        let cleanup = cleanup_document(graph, profile);
        let continuations = exception_continuations(graph, profile);
        let parts = unwind_report(graph, profile, callees, &mut side);
        with_unwind_parts(
            with_detached_documents(
                with_exception_continuations(
                    run_lifted(ir, side, profile, callees),
                    continuations,
                    profile,
                    callees,
                ),
                recovery,
                expected,
                cleanup,
            ),
            parts,
            profile,
            callees,
        )
    })
}

/// On x86-64 ELF the personality sets RAX and RDX. The unwinder restores
/// the stack pointer and the callee-saved registers at the guarded call.
/// System V preserves the MXCSR controls (`mxcsr`). The cumulative flags
/// have their own volatile root (`mxcsr_status`).
fn elf_pad_live_ins(profile: &SemanticProfile) -> &'static [&'static str] {
    const DEFINED: [&str; 10] = [
        "rax", "rdx", "rsp", "rbx", "rbp", "r12", "r13", "r14", "r15", "mxcsr",
    ];
    if profile.has_x64_call_evidence() {
        &DEFINED
    } else {
        // Older plans diagnosed an undefined read of the control fields.
        &DEFINED[..DEFINED.len() - 1]
    }
}

/// Check the routine while its simplified function and call table are
/// available. These entry-state gaps belong to the enclosing function.
fn check_pad_live_ins(owner: &mut Decompilation, address: u64, routine: &Output, defined: &[&str]) {
    match pe_catch::undefined_live_ins(
        routine.hir.as_ref().or_else(|| routine.ssa.hir()),
        routine.emitted.as_deref(),
        routine.profile.has_call_boundaries(),
        defined,
    ) {
        None => owner.unknown(
            Some(address),
            "the registers a landing pad reads at its entry are not known",
        ),
        Some(names) => {
            for name in names {
                owner.unknown(
                    Some(address),
                    format!(
                        "a landing pad reads {name} before writing it; the unwinder leaves it undefined"
                    ),
                );
            }
        }
    }
}

/// A chained or split entry can look like a complete scalar function until
/// the outer layers identify its inputs as the owning function's state.
fn finish_parameters(mut output: Output) -> Output {
    if let Some(emitted) = output.emitted.as_mut()
        && let Some(types) = emitted.types.as_mut()
    {
        types
            .scalar_inputs
            .finish(&mut output.decompilation, &emitted.summary);
    }
    output
}

/// Keep the body compact whenever a header or pad can follow printing.
/// A replay can reconstruct the report from the graph and callee log,
/// even when it cannot decode the pads. Its token counts must still match.
fn unwind_report(
    graph: &FunctionGraph,
    profile: &SemanticProfile,
    callees: &dyn CalleeSource,
    side: &mut Option<GraphSideInfo>,
) -> Option<super::unwind_parts::Report> {
    let parts = super::unwind_parts::report(graph, profile, callees);
    if let Some(side) = side {
        side.in_unwind_report = parts.is_some();
    }
    parts
}

/// The unwind-parts layer (`unwind_parts`), put into the finished output:
/// each landing pad of the function's exception table decompiled as a
/// routine of its own after the body, the header, and the reasons for what
/// the text still does not show (a pad that could not be shown, the
/// function a part of it belongs to). The function's IR, SSA and provenance
/// documents stay those of the ordinary body; the lines of a routine carry
/// their source spans and call sites and no tokens, as an exception
/// continuation's do. The status before the layer is kept for the
/// function's signature (`callee_reads::signature_of_output`).
fn with_unwind_parts(
    mut output: Output,
    parts: Option<super::unwind_parts::Report>,
    profile: &'static SemanticProfile,
    callees: &dyn CalleeSource,
) -> Output {
    let Some(parts) = parts else {
        return finish_parameters(output);
    };
    output.before_unwind_parts = Some((
        output.decompilation.status,
        output.decompilation.unknowns.len(),
        output.decompilation.omitted_unknowns,
    ));
    let mut routines = std::collections::BTreeMap::new();
    if let Some(pads) = &parts.pads {
        let renders = profile.passes.contains(PassSet::EMIT) && output.fallback.is_none();
        // The routines repeat the body's blocks they reach, as exception
        // continuations do: their instructions together are bounded.
        let own: usize = output
            .ir
            .blocks
            .iter()
            .map(|block| block.instructions.len())
            .sum();
        let budget = own.saturating_mul(4).max(8192);
        let mut spent = 0_usize;
        for pad in pads.to_show() {
            let routine = if !renders {
                Err("the function's own text is a fallback".to_owned())
            } else if super::cancel::ambient_cancelled() {
                Err("cancelled at a stage boundary".to_owned())
            } else {
                match callees.landing_pad_graph(pad) {
                    None => Err("its code could not be decoded".to_owned()),
                    Some(graph) => {
                        spent = spent.saturating_add(graph.instruction_count);
                        if spent > budget {
                            Err(format!(
                                "the landing pads together repeat more than {budget} instructions"
                            ))
                        } else {
                            let ir = lift_function_for_profile(&graph, profile);
                            let mut side = GraphSideInfo::for_semantics(&graph, profile, callees);
                            if let Some(side) = &mut side {
                                side.in_unwind_report = true;
                            }
                            drop(graph);
                            let routine = run_lifted(ir, side, profile, callees);
                            if routine.fallback.is_some()
                                || matches!(
                                    routine.decompilation.status,
                                    DecompilationStatus::Unsupported | DecompilationStatus::Failed
                                )
                            {
                                Err("its routine has no structured text".to_owned())
                            } else {
                                check_pad_live_ins(
                                    &mut output.decompilation,
                                    pad,
                                    &routine,
                                    elf_pad_live_ins(profile),
                                );
                                Ok(routine.decompilation)
                            }
                        }
                    }
                }
            };
            routines.insert(pad, routine);
        }
    }
    super::unwind_parts::apply(&mut output.decompilation, parts, routines);
    finish_parameters(output)
}

/// As `run`, releasing the graph before SSA construction.
pub fn run_owned(graph: FunctionGraph, context: &Context) -> Output {
    run_owned_with(graph, context, &NoCallees)
}

/// As `run_owned`, with names and prototypes of callees from `callees`.
///
/// The output depends on what the source answers. A caller that saves the
/// output under the profile's cache key must pass a source whose answers
/// are a function of the pinned graph and profile alone; `NoCallees` is
/// one.
pub fn run_owned_with(
    graph: FunctionGraph,
    context: &Context,
    callees: &dyn CalleeSource,
) -> Output {
    super::cancel::scoped(context.token(), || {
        let profile = profile::for_graph_with_callees(context.profile, &graph, callees);
        // Row 84 names the PE32 import thunks a direct call reaches.
        let thunks = super::pe32_thunks::Pe32ImportThunks::for_profile(profile, callees);
        let callees: &dyn CalleeSource = match &thunks {
            Some(thunks) => thunks,
            None => callees,
        };
        // The graph's evidence names the PLT stubs of the image's own
        // exports that it calls (issue #25).
        let exports = super::elf_plt_exports::ElfPltExports::for_profile(&graph, callees, profile);
        let callees: &dyn CalleeSource = match &exports {
            Some(exports) => exports,
            None => callees,
        };
        // Bit 98 decodes the Itanium names the table leaves mangled.
        let spelled = super::itanium_names::ItaniumNames::for_profile(profile, callees);
        let callees: &dyn CalleeSource = match &spelled {
            Some(spelled) => spelled,
            None => callees,
        };
        let ir = lift_function_for_profile(&graph, profile);
        let mut side = GraphSideInfo::for_semantics(&graph, profile, callees);
        let expected =
            profile::has_go_recovery_profile(profile.id) && profile::graph_has_go_recovery(&graph);
        let recovery = recovery_document(&graph, profile, expected);
        let cleanup = cleanup_document(&graph, profile);
        let continuations = exception_continuations(&graph, profile);
        let parts = unwind_report(&graph, profile, callees, &mut side);
        drop(graph);
        with_unwind_parts(
            with_detached_documents(
                with_exception_continuations(
                    run_lifted(ir, side, profile, callees),
                    continuations,
                    profile,
                    callees,
                ),
                recovery,
                expected,
                cleanup,
            ),
            parts,
            profile,
            callees,
        )
    })
}

/// The signature the callee-types layer reads for a function
/// (`callee_reads::body_signature`), answered by the function's own run
/// from the run's own recovered function: the text is typed and printed a
/// second time under `profile`, the run's profile without that layer, and
/// with the unrecorded source `callees` a read would ask.
///
/// A read decompiles the function's graph again under `profile`. Every
/// stage before the typed text is the same under both profiles (only
/// `PassSet::CALLEE_TYPES` differs, and only the typed text reads it), so
/// the answer is the read's when the read would make the same graph: the
/// caller answers for that, [`run_owned_with_signature`] for the rest.
pub(crate) struct SignatureFork<'a> {
    profile: &'static SemanticProfile,
    callees: &'a dyn CalleeSource,
    format: String,
    architecture: String,
    entry: u64,
    /// The run is the read itself (`read_signature`): its own text is the
    /// one typed under `profile`.
    only: bool,
    /// The answer, when the run made one: `Some(None)` is the answer that
    /// there is no signature.
    answer: Option<Option<super::library_types::BodySignature>>,
}

impl<'a> SignatureFork<'a> {
    pub(crate) fn new(profile: &'static SemanticProfile, callees: &'a dyn CalleeSource) -> Self {
        Self {
            profile,
            callees,
            format: String::new(),
            architecture: String::new(),
            entry: 0,
            only: false,
            answer: None,
        }
    }

    /// The answer the run made, if it made one.
    pub(crate) fn answer(self) -> Option<Option<super::library_types::BodySignature>> {
        self.answer
    }

    /// The same fork, typing its text with `callees` (the same source with
    /// the graph's PLT export names, see [`run_owned_with_signature`]).
    fn with_callees<'b>(&self, callees: &'b dyn CalleeSource) -> SignatureFork<'b> {
        SignatureFork {
            profile: self.profile,
            callees,
            format: self.format.clone(),
            architecture: self.architecture.clone(),
            entry: self.entry,
            only: self.only,
            answer: None,
        }
    }

    /// What the read finds in the second text: the steps of [`native`]
    /// after the typed text that decide its status, then
    /// `callee_reads::signature_of_output`.
    fn signature(
        &self,
        text: &TypedText,
        function: &hir::Function,
    ) -> Option<super::library_types::BodySignature> {
        // The unknown the run adds for parameters of both register classes
        // is no floating-point value's, so the text answers nothing.
        if text.mixed_parameters {
            return None;
        }
        if let Some(settled) = &text.settled {
            return settled.clone();
        }
        super::callee_reads::signature_of_text(
            &text.decompilation,
            self.profile,
            text.emitted.as_deref(),
            Some(function),
            self.entry,
            &self.format,
            &self.architecture,
        )
    }
}

/// [`run_owned_with`], answering `fork` when the run can (see
/// [`SignatureFork`]): the run's profile has the callee-types layer and
/// `fork`'s profile is the same profile without it, which the graph selects
/// unchanged; no stage after [`native`] can change the second text's
/// status (no exception continuation, Go recovery document or PE resource
/// note); and the run reaches the typed text.
#[cfg(test)]
pub(crate) fn run_owned_with_signature(
    graph: FunctionGraph,
    context: &Context,
    callees: &dyn CalleeSource,
    fork: Option<&mut SignatureFork<'_>>,
) -> Output {
    let facts = super::graph_facts::GraphFacts::default();
    run_owned_selected_with_signature(graph, context, callees, fork, false, &facts)
}

/// [`run_owned_with_signature`] for a caller that may already have selected
/// the context's profile from this graph. With `selected` set,
/// `context.profile` is what `profile::for_graph_with_callees` chose for
/// `graph` from the caller's own request, and the run does not select
/// again: a graph selects from its selection that selection itself.
///
/// A Mach-O AArch64 graph with a call or a stack-check candidate selects
/// here as before. Its selection asks the source about the image
/// (`profile::has_macho_callee_candidates`), and a recording source keeps
/// those answers with the documents, so the questions are asked of
/// `callees` again.
///
/// `facts` are what the caller's selections found in `graph`
/// (`graph_facts::GraphFacts`): the selections made here read the graph
/// only for what those did not ask.
pub(crate) fn run_owned_selected_with_signature(
    graph: FunctionGraph,
    context: &Context,
    callees: &dyn CalleeSource,
    mut fork: Option<&mut SignatureFork<'_>>,
    selected: bool,
    facts: &super::graph_facts::GraphFacts,
) -> Output {
    super::cancel::scoped(context.token(), || {
        let profile = if selected && !profile::has_macho_callee_candidates(&graph) {
            debug_assert_eq!(
                profile::for_graph_with_callees(context.profile, &graph, callees).id,
                context.profile.id,
                "a selected profile selects itself",
            );
            context.profile
        } else {
            facts.select_with_callees(context.profile, &graph, callees)
        };
        // Row 84 names the PE32 import thunks a direct call reaches.
        let thunks = super::pe32_thunks::Pe32ImportThunks::for_profile(profile, callees);
        let callees: &dyn CalleeSource = match &thunks {
            Some(thunks) => thunks,
            None => callees,
        };
        // The graph's evidence names the PLT stubs of the image's own
        // exports that it calls (issue #25).
        let exports = super::elf_plt_exports::ElfPltExports::for_profile(&graph, callees, profile);
        let callees: &dyn CalleeSource = match &exports {
            Some(exports) => exports,
            None => callees,
        };
        // Bit 98 decodes the Itanium names the table leaves mangled.
        let spelled = super::itanium_names::ItaniumNames::for_profile(profile, callees);
        let callees: &dyn CalleeSource = match &spelled {
            Some(spelled) => spelled,
            None => callees,
        };
        let ir = lift_function_for_profile(&graph, profile);
        let mut side = GraphSideInfo::for_semantics(&graph, profile, callees);
        let expected =
            profile::has_go_recovery_profile(profile.id) && profile::graph_has_go_recovery(&graph);
        let recovery = recovery_document(&graph, profile, expected);
        let cleanup = cleanup_document(&graph, profile);
        let continuations = exception_continuations(&graph, profile);
        let parts = unwind_report(&graph, profile, callees, &mut side);
        // A read sees the fork's own source. Under the
        // current-signature-reads layer the read analyzes the function as
        // the run did, so its graph names the same PLT stubs of the image's
        // own exports and its text names them as the run's does: the fork
        // types its text with the same names. Before that layer the read's
        // graph names none, and the fork answers only where the run's names
        // none either.
        let fork = fork.as_deref_mut().filter(|fork| {
            profile.has_callee_types()
                && !profile.is_legacy()
                && fork.profile.id == profile::callee_reader(profile).id
                && facts
                    .select_with_callees(fork.profile, &graph, fork.callees)
                    .id
                    == fork.profile.id
                && thunks.is_none()
                && (exports.is_none() || fork.profile.has_current_signature_reads())
                && super::pe32_thunks::Pe32ImportThunks::for_profile(fork.profile, fork.callees)
                    .is_none()
                && continuations.is_empty()
                && !expected
                && !profile.annotates_pe_resource_calls()
                && !fork.profile.annotates_pe_resource_calls()
        });
        let fork = fork.map(|fork| {
            fork.format = graph.format.clone();
            fork.architecture = graph.architecture.clone();
            fork.entry = graph.entry;
            fork
        });
        let fork_exports = fork
            .as_ref()
            .filter(|_| exports.is_some())
            .and_then(|fork| {
                super::elf_plt_exports::ElfPltExports::for_profile(
                    &graph,
                    fork.callees,
                    fork.profile,
                )
            });
        drop(graph);
        // The fork's text takes its names as the run's does: the graph's
        // PLT export names, and under bit 98 the decoded Itanium names.
        let fork_named: Option<&dyn CalleeSource> = match (&fork, fork_exports.as_ref()) {
            (Some(_), Some(named)) => Some(named),
            _ => None,
        };
        let fork_spelled = fork.as_ref().and_then(|fork| {
            super::itanium_names::ItaniumNames::for_profile(
                fork.profile,
                fork_named.unwrap_or(fork.callees),
            )
        });
        let fork_named: Option<&dyn CalleeSource> = match &fork_spelled {
            Some(spelled) => Some(spelled),
            None => fork_named,
        };
        let output = match (fork, fork_named) {
            (Some(fork), Some(named)) => {
                let mut named_fork = fork.with_callees(named);
                let output = run_lifted_forked(ir, side, profile, callees, Some(&mut named_fork));
                fork.answer = named_fork.answer;
                output
            }
            (fork, _) => run_lifted_forked(ir, side, profile, callees, fork),
        };
        with_unwind_parts(
            with_detached_documents(
                with_exception_continuations(output, continuations, profile, callees),
                recovery,
                expected,
                cleanup,
            ),
            parts,
            profile,
            callees,
        )
    })
}

/// The signature `callee_reads::body_signature` reads from the graph of a
/// function decompiled on its own under `requested`:
/// `callee_reads::signature_of_output` of [`run_owned_with`]'s output,
/// computed without the stages that cannot change it. The text is typed
/// once ([`SignatureFork`] on the run itself), its provenance is not built,
/// and it is not printed when what precedes printing already decides that
/// there is no signature (`signature_needs_text`). Where a stage after the
/// text may change its status (an exception continuation, a Go recovery
/// document, a PE resource note, PE32 import thunks), the whole run is
/// made. The unwind-parts layer changes no signature: the status it read
/// before the layer is the one the signature reads.
pub(crate) fn read_signature(
    graph: FunctionGraph,
    requested: &'static SemanticProfile,
    callees: &dyn CalleeSource,
) -> Option<super::library_types::BodySignature> {
    let context = Context::for_profile(requested);
    super::cancel::scoped(context.token(), || {
        let profile = profile::for_graph_with_callees(requested, &graph, callees);
        let expected =
            profile::has_go_recovery_profile(profile.id) && profile::graph_has_go_recovery(&graph);
        if profile.is_legacy()
            || expected
            || profile.annotates_pe_resource_calls()
            || super::pe32_thunks::Pe32ImportThunks::for_profile(profile, callees).is_some()
            || !exception_continuations(&graph, profile).is_empty()
        {
            let (entry, format, architecture) = (
                graph.entry,
                graph.format.clone(),
                graph.architecture.clone(),
            );
            let output = run_owned_with(graph, &context, callees);
            return super::callee_reads::signature_of_output(
                &output,
                entry,
                &format,
                &architecture,
            );
        }
        // The graph's evidence names the PLT stubs of the image's own
        // exports that it calls (issue #25), as in `run_owned_with`.
        let exports = super::elf_plt_exports::ElfPltExports::for_profile(&graph, callees, profile);
        let callees: &dyn CalleeSource = match &exports {
            Some(exports) => exports,
            None => callees,
        };
        // Bit 98 decodes the Itanium names the table leaves mangled.
        let spelled = super::itanium_names::ItaniumNames::for_profile(profile, callees);
        let callees: &dyn CalleeSource = match &spelled {
            Some(spelled) => spelled,
            None => callees,
        };
        let mut fork = SignatureFork {
            profile,
            callees,
            format: graph.format.clone(),
            architecture: graph.architecture.clone(),
            entry: graph.entry,
            only: true,
            answer: None,
        };
        let ir = lift_function_for_profile(&graph, profile);
        let side = GraphSideInfo::for_semantics(&graph, profile, callees);
        drop(graph);
        drop(run_lifted_forked(
            ir,
            side,
            profile,
            callees,
            Some(&mut fork),
        ));
        // A run that did not reach the typed text (a fallback, no emitter,
        // cancellation) has no emitted text, hence no signature.
        fork.answer.flatten()
    })
}

fn recovery_document(
    graph: &FunctionGraph,
    profile: &SemanticProfile,
    expected: bool,
) -> Option<Box<GoRecoveryDocument>> {
    if !expected || super::cancel::ambient_cancelled() {
        return None;
    }
    go_recovery::build(graph, profile.ir_schema).map(Box::new)
}

fn cleanup_document(
    graph: &FunctionGraph,
    profile: &SemanticProfile,
) -> Option<Box<MachoCleanupDocument>> {
    if super::cancel::ambient_cancelled() {
        return None;
    }
    macho_cleanup::build(graph, profile::macho_cleanup_schema(profile.id)?).map(Box::new)
}

/// The continuations of a PE32+ x86-64 function that only an exception
/// reaches, for a profile that renders them (`pe_catch`).
fn exception_continuations(
    graph: &FunctionGraph,
    profile: &SemanticProfile,
) -> Vec<pe_catch::Section> {
    if profile.renders_pe_catch_continuations() {
        pe_catch::sections(graph)
    } else if profile.has_landing_pads() {
        pe_catch::pad_sections(graph)
    } else {
        Vec::new()
    }
}

/// Decompile each continuation as a routine of its own and put its text
/// after the function's. The function's IR, SSA and provenance documents
/// stay those of the ordinary body; the lines of a routine carry their
/// source spans and call sites and no tokens.
///
/// The function is complete only when every routine is: a continuation
/// that could not be cut out of the graph, a routine that is partial and a
/// text that does not fit are each a reason of the function.
fn with_exception_continuations(
    mut output: Output,
    sections: Vec<pe_catch::Section>,
    profile: &'static SemanticProfile,
    callees: &dyn CalleeSource,
) -> Output {
    if sections.is_empty() {
        return output;
    }
    if !profile.passes.contains(PassSet::EMIT) || output.fallback.is_some() {
        // No structured text to put the routines after.
        output.decompilation.unknown(
            None,
            "exception continuations are not rendered: the function's own text is a fallback",
        );
        return output;
    }
    let mut bytes: usize = output
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.len() + 1)
        .sum();
    for section in sections {
        let address = section.address;
        let kind = section.kind;
        let label = kind.label();
        for reason in section.open {
            output.decompilation.unknown(Some(address), reason);
        }
        if super::cancel::ambient_cancelled() {
            output.decompilation.unknown(
                Some(address),
                format!("{label} is not rendered: cancelled at a stage boundary"),
            );
            continue;
        }
        let not_rendered = |output: &mut Output, reason: &str| {
            if output.decompilation.lines.len() + 1 < super::MAX_LINES {
                output.decompilation.lines.push(pe_catch::comment(format!(
                    "// {label} 0x{address:x}: code of this function that only an exception reaches; not rendered: {reason}"
                )));
            }
            output
                .decompilation
                .unknown(Some(address), format!("{label} is not rendered: {reason}"));
        };
        let graph = match section.graph {
            Ok(graph) => graph,
            Err(reason) => {
                not_rendered(&mut output, &reason);
                continue;
            }
        };
        // The owner's ordinary blocks can all return while a detached
        // cleanup ends in _Unwind_Resume. Select the synthetic terminator
        // from that routine's own calls only for the bit 71 pad renderer.
        let profile = match kind {
            pe_catch::Kind::LandingPad => profile::with_precise_noreturn_for_graph(profile, &graph),
            pe_catch::Kind::Continuation => profile,
        };
        let ir = lift_function_for_profile(&graph, profile);
        let side = GraphSideInfo::for_semantics(&graph, profile, callees);
        drop(graph);
        let routine = run_lifted(ir, side, profile, callees);
        if routine.fallback.is_some()
            || matches!(
                routine.decompilation.status,
                DecompilationStatus::Unsupported | DecompilationStatus::Failed
            )
        {
            not_rendered(&mut output, "its routine has no structured text");
            continue;
        }
        if let Some(defined) = kind.defined_live_ins() {
            check_pad_live_ins(&mut output.decompilation, address, &routine, defined);
        }
        let routine = routine.decompilation;
        let added: usize = section
            .notes
            .iter()
            .map(|note| note.len() + 1)
            .chain(routine.lines.iter().map(|line| line.text.len() + 1))
            .sum();
        let lines = output.decompilation.lines.len() + section.notes.len() + routine.lines.len();
        if lines >= super::MAX_LINES || bytes + added >= super::MAX_TEXT_BYTES {
            not_rendered(&mut output, "the text would exceed the pseudocode limit");
            continue;
        }
        bytes += added;
        output
            .decompilation
            .lines
            .extend(section.notes.into_iter().map(pe_catch::comment));
        let (from, to) = pe_catch::routine_names_of(kind, address);
        output
            .decompilation
            .lines
            .extend(routine.lines.into_iter().map(|mut line| {
                // The tokens index the routine's own provenance document,
                // which is not stored.
                line.tokens = Vec::new();
                if line.text.contains(&from) {
                    line.text = line.text.replace(&from, &to);
                }
                line
            }));
        if routine.status != DecompilationStatus::Complete && routine.unknowns.is_empty() {
            output
                .decompilation
                .unknown(Some(address), format!("{label} is partial"));
        }
        for unknown in routine.unknowns {
            let article = if kind == pe_catch::Kind::Continuation {
                "an"
            } else {
                "a"
            };
            output.decompilation.unknown(
                unknown.address.or(Some(address)),
                format!("in {article} {label}: {}", unknown.reason),
            );
        }
        output.decompilation.omitted_unknowns += routine.omitted_unknowns;
        if let (Some(total), Some(part)) =
            (output.decompilation.confidence.as_mut(), routine.confidence)
        {
            total.abi_assumed_calls += part.abi_assumed_calls;
            total.prototype_calls += part.prototype_calls;
            total.documented_arc_signature_calls += part.documented_arc_signature_calls;
            total.summary_calls += part.summary_calls;
            total.heuristic_arity_calls += part.heuristic_arity_calls;
            total.alias_assumptions += part.alias_assumptions;
            total.live_unknown_values += part.live_unknown_values;
            total.unstructured_edges += part.unstructured_edges;
            total.min = total.min.min(part.min);
        }
    }
    output
}

fn with_detached_documents(
    mut output: Output,
    recovery: Option<Box<GoRecoveryDocument>>,
    expected: bool,
    cleanup: Option<Box<MachoCleanupDocument>>,
) -> Output {
    if expected && recovery.is_none() && !super::cancel::ambient_cancelled() {
        output.decompilation.unknown(
            None,
            "Go panic recovery evidence could not be lifted as an isolated continuation",
        );
    }
    output.go_recovery = recovery;
    output.macho_cleanup = cleanup;
    output
}

/// Select the full cache key for a freshly staged graph through the same
/// dispatcher as `run_with`. Only Mach-O ARC and Darwin stack-check
/// candidates need the image's callee evidence to select a profile. A fresh
/// graph is usually rendered next, with the image's names: they are built
/// here and kept for it.
pub(crate) fn current_profile_for_graph(
    root: &std::path::Path,
    binary_id: &str,
    graph: &FunctionGraph,
) -> &'static SemanticProfile {
    let requested = profile::current();
    if profile::has_macho_callee_candidates(graph) {
        let callees = super::callees::for_binary(root, binary_id, None);
        profile::for_graph_with_callees(requested, graph, callees.as_ref())
    } else {
        profile::for_graph_with_callees(requested, graph, &NoCallees)
    }
}

/// [`current_profile_for_graph`] for a pinned graph, whose decompilation is
/// usually saved: the selection reads only the callee answers it asks for
/// (`callees::for_profile`), the same answers the image's names give.
pub(crate) fn current_profile_for_pinned_graph(
    root: &std::path::Path,
    binary_id: &str,
    graph: &FunctionGraph,
) -> &'static SemanticProfile {
    let requested = profile::current();
    if profile::has_macho_callee_candidates(graph) {
        let callees = super::callees::for_profile(root, binary_id);
        profile::for_graph_with_callees(requested, graph, &callees)
    } else {
        profile::for_graph_with_callees(requested, graph, &NoCallees)
    }
}

/// Look up today's semantic profile for a pinned graph. An older base
/// artifact may predate a supported call or detached continuation.
pub fn cached_current_for_pin(
    root: &std::path::Path,
    binary_id: &str,
    address: u64,
    graph_id: &str,
) -> anyhow::Result<Option<crate::decomp_store::SavedDecompilation>> {
    let selected = crate::store::pinned_graph_semantic_profile(root, binary_id, address, graph_id)?;
    cached_current_for_graph(root, binary_id, address, graph_id, selected)
}

/// Look up the profile selected from the verified pin or staged graph.
pub(crate) fn cached_current_for_graph(
    root: &std::path::Path,
    binary_id: &str,
    address: u64,
    graph_id: &str,
    selected: &'static SemanticProfile,
) -> anyhow::Result<Option<crate::decomp_store::SavedDecompilation>> {
    let cached = |profile| {
        crate::decomp_store::cached_decompilation_for_profile(
            root, binary_id, address, graph_id, profile,
        )
    };
    let hit = cached(selected)?;
    if hit.is_none()
        && selected.has_call_site_evidence()
        && let Some(previous) = profile::profile(profile::evidence_base_id(selected.id))
    {
        // A sweep may have published the same lift and call contract
        // without site evidence. Unrelated native hints cannot serve it.
        return cached(previous);
    }
    Ok(hit)
}

fn run_lifted(
    ir: FunctionIr,
    side: Option<GraphSideInfo>,
    profile: &'static SemanticProfile,
    callees: &dyn CalleeSource,
) -> Output {
    run_lifted_forked(ir, side, profile, callees, None)
}

/// [`run_lifted`], answering `fork` (see [`native_forked`]).
fn run_lifted_forked(
    ir: FunctionIr,
    side: Option<GraphSideInfo>,
    profile: &'static SemanticProfile,
    callees: &dyn CalleeSource,
    fork: Option<&mut SignatureFork<'_>>,
) -> Output {
    if profile.is_legacy() {
        let ssa = build_ssa(&ir);
        let decompilation = render(&ir, &ssa);
        return Output {
            profile,
            ir,
            ssa: SsaDocument::Legacy(ssa),
            hir: None,
            decompilation,
            side: None,
            fallback: None,
            stats: None,
            simplify: None,
            emitted: None,
            provenance: None,
            go_recovery: None,
            macho_cleanup: None,
            before_unwind_parts: None,
        };
    }
    debug_assert!(profile.passes.contains(PassSet::PRUNED_SSA));
    let options = BuildOptions {
        mips_gp: side.as_ref().and_then(|side| side.mips_gp),
        power_small_data: side
            .as_ref()
            .map_or((None, None), |side| side.power_small_data),
        ..build_options(profile)
    };
    let mut output = match fork {
        Some(fork) => native_forked(ir, side, profile, &options, callees, Some(fork)),
        None => native(ir, side, profile, &options, callees),
    };
    super::resource_calls::annotate(&mut output, callees);
    output
}

fn ssa_status(status: Status) -> SsaStatus {
    match status {
        Status::Complete => SsaStatus::Complete,
        Status::Partial => SsaStatus::Partial,
        Status::Unsupported => SsaStatus::Unsupported,
        Status::Failed => SsaStatus::Failed,
    }
}

/// Whether the IR is partial for one reason only: calls lifted under the
/// convention inferred from the image. Such a call is an assumption, which
/// the confidence summary counts, and its results are named values. The
/// lifter marks the instruction and the function partial all the same,
/// because the IR alone cannot say what the callee does.
fn only_assumed_calls_are_inexact(ir: &FunctionIr, side: Option<&GraphSideInfo>) -> bool {
    side.is_some_and(|side| !side.graph_partial)
        && ir
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .all(|instruction| {
                instruction.status == LiftStatus::Exact
                    // PowerPC divisions and float conversions, exact but for
                    // operands whose result nothing defines: the text prints
                    // the condition, or the operation by its name.
                    || (ir.schema_version >= crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION
                        && crate::ir::power_defined_domain_partial(instruction))
                    // A call and what its callee hands back.
                    || crate::callee_effects::kept_call(&instruction.effects)
                        .is_some_and(calls::names_integer_result)
                    || matches!(
                        instruction.effects.as_slice(),
                        // An authenticated call (IR schema 33) checks its
                        // target first; the check writes nothing.
                        [checks @ .., Effect::AbiCall { convention, .. }]
                            if (calls::names_integer_result(*convention)
                                // The stack growth call of a Go prologue
                                // returns no value.
                                || matches!(
                                    convention,
                                    CallConvention::GoMorestackAmd64
                                        | CallConvention::GoMorestackArm64
                                ))
                                && checks.iter().all(|effect| matches!(
                                    effect,
                                    Effect::Aarch64PointerAuth { destination: None, .. }
                                ))
                    )
            })
}

/// The second status axis of a function: what its output assumes.
fn confidence(calls: &CallTable, stats: &EmitStats, hidden_saves: usize) -> ConfidenceSummary {
    let count = |test: fn(&calls::RecoveredCall) -> bool| {
        calls.calls.iter().filter(|call| test(call)).count() as u32
    };
    let abi_assumed_calls = count(|call| call.assumption.is_some());
    // A stack argument is a guess, and so is the convention of a callee
    // that is handed a register the convention does not pass or that is
    // taken to keep the return register.
    let low_argument = calls.calls.iter().any(|call| {
        call.lowest_confidence() == Some(Confidence::Low)
            || call
                .carried
                .is_some_and(|carried| carried.confidence == Confidence::Low)
            || call.keeps_result
    });
    ConfidenceSummary {
        abi_assumed_calls,
        prototype_calls: count(|call| call.arity == Source::Prototype),
        documented_arc_signature_calls: count(|call| {
            call.signature_evidence == Some(calls::SignatureEvidence::ObjcArcRuntimeContract)
        }),
        summary_calls: count(|call| call.arity == Source::Summary),
        heuristic_arity_calls: count(|call| call.arity == Source::Heuristic),
        // Each register save left out of the text assumes that nothing
        // reaches its slot through another pointer.
        alias_assumptions: hidden_saves as u32,
        live_unknown_values: stats.live_unknowns,
        unstructured_edges: stats.tree.gotos,
        min: if stats.live_unknowns > 0 || low_argument {
            Confidence::Low
        } else if abi_assumed_calls > 0 || hidden_saves > 0 {
            Confidence::Medium
        } else {
            Confidence::High
        },
    }
}

#[cfg(test)]
thread_local! {
    /// Tail-start retry rounds run on this thread and the work charged for
    /// their own passes (tests only).
    pub(crate) static TAIL_RETRY: std::cell::Cell<(u32, u64)> =
        const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;

#[cfg(test)]
mod frame_declaration_tests;

/// The starts of other functions Go's function table lists among those a
/// tail call may enter: the starts left out of `ir` and the destinations of
/// the graph's tail jumps.
fn go_tail_targets(ir: &FunctionIr, side: &GraphSideInfo, callees: &dyn CalleeSource) -> Vec<u64> {
    let jumped = ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|instruction| side.tail_jumps.contains(&instruction.address))
        .filter_map(|instruction| super::tailcall::jump_destination(&instruction.effects));
    let mut starts: Vec<u64> = side
        .tail_targets
        .iter()
        .copied()
        .chain(jumped)
        .filter(|&start| callees.start(start) == Some(calls::Start::Go))
        .collect();
    starts.sort_unstable();
    starts.dedup();
    starts
}

/// The SSA construction options `profile` selects.
pub(crate) fn build_options(profile: &SemanticProfile) -> BuildOptions {
    BuildOptions {
        call_results: profile.passes.contains(PassSet::CALLS),
        aarch64_ccmp_flags: profile.has_readable_structure(),
        arm32_svc_registers: profile.has_svc_registers(),
        ..BuildOptions::default()
    }
}

/// The call passes run on a built function before simplification, so that
/// state only an unknown continuation could observe is free to be removed:
/// tail calls, direct and indirect, and Go runtime routines' contracts.
#[allow(clippy::too_many_arguments)]
fn call_shapes(
    function: &mut hir::Function,
    side: Option<&GraphSideInfo>,
    callees: &dyn CalleeSource,
    objc_arc_calls: &std::collections::BTreeMap<u64, calls::ObjcArcRegister>,
    arc_contracts: bool,
    use_types: bool,
    tail_pointers: bool,
    repeated_tail_jumps: bool,
    mixed_tail_jumps: bool,
    apcs_frames: bool,
    schema: u32,
) {
    // The variables the builder named: `calls::prepare` names more.
    let built = mixed_tail_jumps.then_some(function.vars.len());
    // Bit 101: a register jump to a constant address a table declares a
    // function start is judged as the direct jump it is.
    let constant = if repeated_tail_jumps && mixed_tail_jumps && side.is_some() {
        super::structure_tail::constant_jumps(function, callees)
    } else {
        Vec::new()
    };
    let widened = (!constant.is_empty())
        .then(|| side.cloned())
        .flatten()
        .map(|mut side| {
            for jump in &constant {
                side.tail_jumps.push(jump.jump);
                if jump.go && !side.go_tail_targets.contains(&jump.target) {
                    side.go_tail_targets.push(jump.target);
                }
            }
            side
        });
    let side = widened.as_ref().or(side);
    calls::prepare_with(
        function,
        side,
        schema,
        repeated_tail_jumps,
        mixed_tail_jumps,
        apcs_frames,
    );
    super::structure_tail::restore_constant_jumps(function, constant);
    super::structure_tail::indirect_tail_calls_after(
        function,
        side,
        use_types,
        tail_pointers,
        schema,
        built,
    );
    super::structure_tail::fragment_exits(function, side);
    super::structure_tail::function_ends(function, side);
    calls::complete_tail_inputs(function);
    calls::complete_console_floats(function, callees);
    calls::keep_go_runtime_registers(function, callees);
    super::narrow_args::narrow_arguments(function);
    super::call_results::name_extra_results_with_objc_arc(function, side, objc_arc_calls);
    if arc_contracts {
        calls::forget_void_results(function, callees);
    }
}

/// The floating-point registers this profile reports under, when it has
/// such a pass for the function.
///
/// Rows 72 to 82 select only PE32+ x86-64 graphs and use the Microsoft x64
/// registers. Row 83 selects the System V AMD64 and AAPCS64 graphs. A
/// function of such a graph that follows Go's register convention returns
/// its floating-point result in XMM0 (amd64) or V0 (arm64): row 83 reads
/// that return register only, since Go assigns argument registers by its
/// own signature.
fn float_convention(
    profile: &'static SemanticProfile,
    ir: &FunctionIr,
    side: Option<&GraphSideInfo>,
) -> Option<super::xmm_results::FloatConvention> {
    let base = profile::base_profile_id(profile.id);
    if profile.renders_xmm_values()
        || matches!(
            base,
            profile::X86_PACKED_CONVERT_PROFILE | profile::PE_CATCH_CONTINUATION_PROFILE
        )
    {
        return Some(super::xmm_results::FloatConvention::MicrosoftX64);
    }
    if base != profile::SYSTEM_FLOAT_VALUES_PROFILE {
        return None;
    }
    let side = side?;
    let convention = calls::function_convention(ir, Some(side))?;
    super::xmm_results::FloatConvention::of(convention)
        .filter(|convention| *convention != super::xmm_results::FloatConvention::MicrosoftX64)
}

/// The native pipeline with explicit build options. Tests use it to reach
/// the resource fallback.
pub(crate) fn native(
    ir: FunctionIr,
    side: Option<GraphSideInfo>,
    profile: &'static SemanticProfile,
    options: &BuildOptions,
    callees: &dyn CalleeSource,
) -> Output {
    native_forked(ir, side, profile, options, callees, None)
}

/// The mode and enabled evidence for tail-call boundaries of an ARM32 graph.
fn arm_starts(
    profile: &SemanticProfile,
    side: Option<&GraphSideInfo>,
) -> Option<super::tailcall::ArmStarts> {
    let side = side?;
    (profile.has_called_starts() && side.architecture == "arm").then_some(
        super::tailcall::ArmStarts {
            mode: side.arm_mode?,
            frame_entries: profile.has_arm32_tail_entries() && side.format == "elf",
        },
    )
}

/// [`native`], answering `fork` from the same recovered function when the
/// run reaches the typed-text stage.
fn native_forked(
    mut ir: FunctionIr,
    mut side: Option<GraphSideInfo>,
    profile: &'static SemanticProfile,
    options: &BuildOptions,
    callees: &dyn CalleeSource,
    mut fork: Option<&mut SignatureFork<'_>>,
) -> Output {
    // The Thumb coprocessor layer: what a callee's body reads is asked of
    // its lift under the layer (`callee_reads::thumb_coprocessor_reads`).
    let _thumb_coprocessor_reads =
        super::callee_reads::thumb_coprocessor_reads(profile.has_thumb_coprocessors());
    let _pe_zeroed_arguments =
        super::callee_reads::pe_zeroed_arguments(profile.has_pe_zeroed_arguments());
    // The valid-C layer: the x87 register-clearing runs change no tracked
    // state (`x87`). Before everything else, so the stored IR is the one
    // the HIR was built from.
    if profile.has_valid_c()
        && side
            .as_ref()
            .is_some_and(|side| super::x87::is_x86(&side.architecture))
    {
        super::x87::model_clearing(&mut ir);
    }
    // The slot-call layer: a call through a slot its chained fixup rebases
    // to the image's own code calls that code, before anything reads the
    // calls (`calls::resolve_slot_calls`).
    if profile.has_slot_calls()
        && let Some(side) = side.as_ref()
    {
        calls::resolve_slot_calls(&mut ir, &side.slot_calls);
    }
    let calls_pass = profile.passes.contains(PassSet::CALLS);
    let objc_arc_calls = if profile::has_objc_arc_register_profile(profile.id) {
        calls::objc_arc_calls(&ir, callees)
    } else {
        Default::default()
    };
    // The IR before any start was left out, kept while some was.
    let mut untrimmed = None;
    // The called-starts layer: an ARM32 function's jump to a start a direct
    // call of the image enters, in the function's own instruction set, may
    // be a tail call (`tailcall`).
    let arm_starts = arm_starts(profile, side.as_ref());
    if calls_pass {
        // Before construction, so that the stored IR is the one the HIR
        // was built from.
        if let Some(side) = side.as_mut() {
            let starts = super::tailcall::tail_starts(&ir, callees, &[], arm_starts);
            if !starts.is_empty() {
                untrimmed = Some(ir.clone());
                super::tailcall::leave_out(&mut ir, &starts);
            }
            side.tail_targets = starts;
            side.go_tail_targets = go_tail_targets(&ir, side, callees);
        }
        calls::assume_go_register_abi(&mut ir, side.as_ref());
        if let Some(side) = side.as_ref() {
            crate::callee_effects::keep_across_calls(&mut ir, &side.kept_across_calls);
        }
        if profile.has_use_types() {
            super::pe_stack_probe::keep_registers(&mut ir, callees);
        }
    }
    // An ARM32 image that declares the hard-float AAPCS32 passes
    // floating-point arguments in D0-D7 at its calls.
    calls::assume_aapcs32_vfp(&mut ir, side.as_ref());
    let stack_checks = side
        .as_ref()
        .filter(|_| profile::has_darwin_stack_check(profile.id))
        .map_or_else(std::collections::BTreeMap::new, |side| {
            side.darwin_stack_checks.clone()
        });
    let keeps_stack_check_x12 = profile::keeps_darwin_stack_check_x12(profile.id);
    // The floating-point registers whose values the text will show: the
    // Microsoft x64 rows render arguments and returns (row 74), row 83
    // renders only the return values of the System V AMD64 and AAPCS64
    // conventions.
    let float_convention = float_convention(profile, &ir, side.as_ref());
    // Row 83 also observes the value the function received in its
    // floating-point return register and the value a call leaves there;
    // the Microsoft x64 rows report only values an instruction wrote.
    // Row 83's entry and call-result observation reads effects the schema
    // 60 lift records. An older IR (a stored legacy graph or a synthetic
    // test IR) has no such evidence: only what its instructions wrote is
    // observed, as under the Microsoft rows.
    let observed = if profile::base_profile_id(profile.id) == profile::SYSTEM_FLOAT_VALUES_PROFILE
        && ir.schema_version >= profile.ir_schema
    {
        super::xmm_results::Observed::EntryAndResults
    } else {
        super::xmm_results::Observed::Definitions
    };
    let renders_float_returns = profile.renders_float_returns();
    let float_sites_from =
        |ir: &FunctionIr, entries: &[super::xmm_results::Hidden]| match float_convention {
            Some(_) if renders_float_returns && profile.renders_xmm_values() => {
                super::xmm_results::sites_from(entries)
            }
            // Row 83 places no argument: the positional rule its calls
            // would use does not hold for these conventions. The values are
            // reported instead (see `xmm_results::report`). The places
            // observe the entry value and call results even where the
            // report falls back to definitions for an older IR. The
            // floats-and-saves layer lists a System V AMD64 call's XMM
            // registers too where the function wrote one of them for it,
            // and call recovery places them by the callee's evidence
            // (`calls::sysv_float_arguments`).
            Some(convention) if renders_float_returns => {
                let observed_entries;
                let entries = if observed == super::xmm_results::Observed::EntryAndResults {
                    entries
                } else {
                    observed_entries = super::xmm_results::hidden(
                        ir,
                        &super::xmm_results::Sites::NONE,
                        convention,
                        super::xmm_results::Observed::EntryAndResults,
                    );
                    &observed_entries[..]
                };
                if profile.has_floats_and_saves()
                    && convention == super::xmm_results::FloatConvention::SysVAmd64
                {
                    super::float_calls::written_sites(entries)
                } else {
                    super::xmm_results::return_sites_from(entries)
                }
            }
            _ => super::xmm_results::Sites::default(),
        };
    // One analysis serves the sites, the report and the discharge of this
    // function; only the discharge's shown-place merge needs a second one.
    let mut float_hidden = float_convention
        .map(|convention| {
            super::xmm_results::hidden(&ir, &super::xmm_results::Sites::NONE, convention, observed)
        })
        .unwrap_or_default();
    // The pair-results layer: the returns at which the builder observes
    // the second integer return register, and what the evidence says of
    // it (`pair_results`).
    let pair_plan_of = |ir: &FunctionIr, side: Option<&GraphSideInfo>| {
        if !(calls_pass && profile.has_pair_results()) {
            return None;
        }
        let convention = calls::function_convention(ir, Some(side?))?;
        super::pair_results::plan(
            ir,
            convention,
            callees,
            profile.has_call_boundaries(),
            profile.has_x1_past_branches(),
            profile.has_a64_gaps(),
            profile.has_call_reads(),
            profile.unread_view(),
        )
    };
    let mut pair_plan = pair_plan_of(&ir, side.as_ref());
    let mut sites = float_sites_from(&ir, &float_hidden);
    // The hard-float AAPCS32 returns a floating-point result in D0.
    sites
        .returns
        .extend(calls::arm32_vfp_returns(&ir, side.as_ref()));
    if let Some(plan) = &pair_plan {
        sites.second_returns = plan.returns.clone();
    }
    // 68000 family: the registers and condition codes each return is
    // reached with holding a value the function wrote (`m68k_results`).
    let m68k_plan_of = |ir: &FunctionIr, side: Option<&GraphSideInfo>| {
        let side = side?;
        let cpu = crate::m68k::Cpu::for_architecture(&side.architecture)?;
        let abi = crate::m68k::Abi::for_architecture(&side.architecture)?;
        Some(super::m68k_results::plan(ir, cpu, abi))
    };
    let mut m68k_plan = m68k_plan_of(&ir, side.as_ref());
    if let Some(plan) = &m68k_plan {
        sites.left_returns = plan.observed();
    }
    if let Some(side) = side.as_mut() {
        side.float_sites = sites.clone();
    }
    let mut built = ssa_build::build_with_float_sites(
        &ir,
        options,
        &objc_arc_calls,
        &stack_checks,
        keeps_stack_check_x12,
        side.as_ref()
            .map_or(&[][..], |side| &side.callee_overwrites_preserved),
        &sites,
    );
    // Construction work spent on builds that were discarded for a retry,
    // charged against the function's budget with the kept build's own.
    let mut discarded_work = 0u64;
    if calls_pass && let Ok(build) = built.as_mut() {
        call_shapes(
            &mut build.function,
            side.as_ref(),
            callees,
            &objc_arc_calls,
            profile.has_objc_arc_contracts(),
            profile.has_use_types(),
            profile.has_tail_pointers(),
            profile.has_repeated_tail_jumps(),
            profile.has_mixed_tail_jumps(),
            profile.has_arm32_apcs_frames(),
            ir.schema_version,
        );
        // A start left out whose jump is not in tail position is no tail
        // call: decompile its blocks as part of the function again. Putting
        // a start back exposes the jumps inside it, which may refuse a start
        // further on (a frame-live chain A -> S1 -> S2), so this repeats
        // until no jump is refused. `kept` only grows, and only with starts
        // of the first trim, so it ends within that many rounds.
        if let (Some(untrimmed), Some(side)) = (untrimmed, side.as_mut()) {
            let mut kept: Vec<u64> = Vec::new();
            // What a round does besides construction: it copies the
            // untrimmed IR and walks it to trim it, to find Go tail targets
            // and to shape calls. Construction charges its own work; these
            // passes are charged here as one unit per instruction and block
            // of the untrimmed IR, so that a chain which puts back one start
            // per round cannot repeat them unpaid as many times as the
            // function has starts.
            let round_work = untrimmed
                .blocks
                .iter()
                .map(|block| 1 + block.instructions.len() as u64)
                .sum::<u64>();
            for _ in 0..side.tail_targets.len() {
                let Ok(build) = built.as_ref() else {
                    break;
                };
                let refused = calls::refused_tail_targets(&build.function, Some(side));
                if refused.is_empty() {
                    break;
                }
                let earlier = discarded_work
                    .saturating_add(build.stats.work)
                    .saturating_add(round_work);
                if earlier >= options.work_budget {
                    // Out of budget before the round's own passes: keep the
                    // build already made, whose refused jumps stay explicit
                    // unrecovered jumps.
                    break;
                }
                #[cfg(test)]
                TAIL_RETRY.with(|retry| {
                    let (rounds, charged) = retry.get();
                    retry.set((rounds + 1, charged + round_work));
                });
                kept.extend(refused);
                kept.sort_unstable();
                kept.dedup();
                let mut again = untrimmed.clone();
                let mut trimmed_side = side.clone();
                trimmed_side.tail_targets =
                    super::tailcall::trim_except(&mut again, callees, &kept, arm_starts);
                trimmed_side.go_tail_targets = go_tail_targets(&again, &trimmed_side, callees);
                calls::assume_go_register_abi(&mut again, Some(&trimmed_side));
                calls::assume_aapcs32_vfp(&mut again, Some(&trimmed_side));
                crate::callee_effects::keep_across_calls(
                    &mut again,
                    &trimmed_side.kept_across_calls,
                );
                if profile.has_use_types() {
                    super::pe_stack_probe::keep_registers(&mut again, callees);
                }
                let retry_options = BuildOptions {
                    work_budget: options.work_budget.saturating_sub(earlier),
                    ..options.clone()
                };
                let retry_hidden = float_convention
                    .map(|convention| {
                        super::xmm_results::hidden(
                            &again,
                            &super::xmm_results::Sites::NONE,
                            convention,
                            observed,
                        )
                    })
                    .unwrap_or_default();
                let retry_plan = pair_plan_of(&again, Some(&trimmed_side));
                let mut retry_sites = float_sites_from(&again, &retry_hidden);
                retry_sites
                    .returns
                    .extend(calls::arm32_vfp_returns(&again, Some(&trimmed_side)));
                if let Some(plan) = &retry_plan {
                    retry_sites.second_returns = plan.returns.clone();
                }
                let retry_m68k = m68k_plan_of(&again, Some(&trimmed_side));
                if let Some(plan) = &retry_m68k {
                    retry_sites.left_returns = plan.observed();
                }
                trimmed_side.float_sites = retry_sites.clone();
                let Ok(mut retried) = ssa_build::build_with_float_sites(
                    &again,
                    &retry_options,
                    &objc_arc_calls,
                    &stack_checks,
                    keeps_stack_check_x12,
                    &trimmed_side.callee_overwrites_preserved,
                    &retry_sites,
                ) else {
                    // Out of budget (or otherwise failed): keep the build
                    // already made, whose refused jumps stay explicit
                    // unrecovered jumps.
                    break;
                };
                call_shapes(
                    &mut retried.function,
                    Some(&trimmed_side),
                    callees,
                    &objc_arc_calls,
                    profile.has_objc_arc_contracts(),
                    profile.has_use_types(),
                    profile.has_tail_pointers(),
                    profile.has_repeated_tail_jumps(),
                    profile.has_mixed_tail_jumps(),
                    profile.has_arm32_apcs_frames(),
                    again.schema_version,
                );
                discarded_work = earlier;
                *side = trimmed_side;
                ir = again;
                float_hidden = retry_hidden;
                pair_plan = retry_plan;
                m68k_plan = retry_m68k;
                built = Ok(retried);
            }
        }
    }
    match built {
        Ok(build) => {
            let mut function = build.function;
            if calls_pass {
                if only_assumed_calls_are_inexact(&ir, side.as_ref()) {
                    function
                        .issues
                        .retain(|issue| issue.kind != IssueKind::SourcePartial);
                }
            }
            // A floating-point result the text will not show makes the
            // function partial, with the instruction that left it.
            if float_convention.is_some() {
                super::xmm_results::report_from(&float_hidden, &mut function);
            }
            // A pair the evidence does not prove makes the function
            // partial, at each return that leaves a value in the second
            // register.
            if let Some(plan) = &pair_plan {
                super::pair_results::settle(&mut function, plan);
            }
            // A 68000-family value left for the caller outside D0 makes
            // the function partial, at each return that leaves it.
            if let Some(plan) = &m68k_plan {
                super::m68k_results::settle(&mut function, plan);
            }
            // Simplification spends what construction left of the
            // function's budget. At a cap it stops with a valid, partially
            // simplified function and records the issue itself.
            // Cancellation is checked at each stage boundary below: a
            // cancelled run skips the stages left and returns the flat
            // listing, which its caller discards.
            let mut cancelled = super::cancel::requested();
            let simplify = (profile.passes.contains(PassSet::SIMPLIFY) && !cancelled).then(|| {
                let options = simplify::Options {
                    work_budget: options
                        .work_budget
                        .saturating_sub(discarded_work.saturating_add(build.stats.work)),
                    constants: true,
                    conditions: profile.passes.contains(PassSet::CONDITIONS),
                    aarch64_signed_add: profile.passes.contains(PassSet::AARCH64_SIGNED_ADD),
                    mba_add: profile.has_mba_add(),
                    mba_carry_add: profile.has_mba_carry_add(),
                    arm_predicated_selects: profile.has_arm_predicated_selects(),
                    arm_subtract_zero_selects: profile.has_arm_subtract_zero_selects(),
                };
                let mut stats = simplify::run(&mut function, &options);
                // The use-types layer also folds the loads of constant data
                // and Darwin's stack canary, which the image's own tables
                // decide (`LiteralSource`). Both fold here, where every
                // address simplification can make a constant is one, so
                // that the simplification after pointer-authentication
                // cleanup propagates them when it runs; the canary pass
                // runs one when it did not.
                let layer = callees
                    .constant_literals()
                    .filter(|_| profile.has_use_types());
                let (folded, canary) = match layer {
                    Some(source) if stats.limit.is_none() => (
                        super::sccp::fold_read_only(&mut function, &|address, bits| {
                            source.read_only_value(address, bits)
                        }),
                        super::condense_canary::run_darwin(&mut function, source),
                    ),
                    _ => (0, false),
                };
                stats.constants += folded;
                let rounds = stats.rounds;
                let stats = super::pac::run_and_simplify(&mut function, &ir, &options, stats);
                let pending = (folded > 0 || canary) && stats.rounds == rounds;
                super::condense_canary::run_and_simplify(
                    &mut function,
                    &options,
                    stats,
                    pending,
                    profile.has_float_slices(),
                )
            });
            if simplify.is_some() {
                super::vectors::run(
                    &mut function,
                    calls::function_convention(&ir, side.as_ref()),
                );
            }
            // Bit 101: a jump in a block simplification proved never to
            // run has no continuation to resolve.
            if simplify.is_some() && profile.has_mixed_tail_jumps() {
                super::structure_tail::never_executed_exits(&mut function);
            }
            let mut fallback = None;
            let mut emitted = None;
            let mut provenance = None;
            let mut mixed_parameters = false;
            cancelled = cancelled || super::cancel::requested();
            let decompilation = if profile.passes.contains(PassSet::EMIT) && !cancelled {
                if profile.has_terminal_noreturn_abi()
                    && let Some(side) = side.as_ref()
                {
                    discharge_terminal_noreturn_abi(&mut function, side);
                }
                // The return-targets layer: a register return whose target
                // provably is not the caller's link is an indirect jump.
                if profile.has_return_targets()
                    && let Some(convention) = calls::function_convention(&ir, side.as_ref())
                {
                    super::return_targets::run(&mut function, convention);
                }
                calls::keep_checked_results(&mut function);
                // The floats-and-saves layer: a `pop rax` that drops an
                // alignment push before a return leaves no result there.
                if profile.has_floats_and_saves()
                    && let Some(convention) = calls::function_convention(&ir, side.as_ref())
                {
                    super::float_calls::restore_popped_returns(&ir, &mut function, convention);
                }
                // The arena still has the room construction and rewriting
                // needed; most of those values are gone, and nothing from
                // here on adds one.
                function.values.shrink_to_fit();
                let table = calls::recover_with_objc_arc(
                    &function,
                    callees,
                    &objc_arc_calls,
                    profile.has_explicit_call_arguments(),
                    profile.has_objc_arc_contracts(),
                    profile.carries_registers_through_loads(),
                    profile.dispatches_guard_targets(),
                    side.as_ref()
                        .filter(|_| profile.has_use_types())
                        .map(|side| side.format.as_str()),
                    profile.has_valid_c(),
                    profile.has_call_boundaries(),
                    profile.has_floats_and_saves(),
                    profile.has_stack_store_coverage(),
                    profile.has_x64_call_evidence(),
                );
                // The floating-point values the recovered calls and
                // returns show are no longer missing from the text.
                let float_kept = if profile.renders_float_returns()
                    && let Some(convention) = float_convention
                {
                    super::xmm_results::discharge(
                        &ir,
                        &mut function,
                        &table,
                        convention,
                        observed,
                        &float_hidden,
                    )
                } else {
                    None
                };
                // A register a tail call passes on as the function
                // received it holds no value of the function's own.
                let float_kept = match (float_kept, float_convention) {
                    (Some(kept), Some(convention))
                        if profile.has_forwarded_floats()
                            && convention == super::xmm_results::FloatConvention::MicrosoftX64
                            && observed == super::xmm_results::Observed::Definitions =>
                    {
                        Some(super::xmm_results::forwarded(
                            &mut function,
                            convention,
                            &kept,
                        ))
                    }
                    (kept, _) => kept,
                };
                let float_kept = float_kept.as_deref();
                let spent = discarded_work
                    .saturating_add(build.stats.work)
                    .saturating_add(simplify.as_ref().map_or(0, |stats| stats.work));
                let text = match fork.as_deref_mut() {
                    // A read of the signature alone (`read_signature`): the
                    // run's own text is the one it reads.
                    Some(fork) if fork.only => {
                        let text = typed_text(
                            &ir,
                            &mut function,
                            table,
                            side.as_ref(),
                            fork.profile,
                            fork.callees,
                            float_convention,
                            observed,
                            float_kept,
                            pair_plan.as_ref(),
                            spent,
                            options.work_budget,
                            Purpose::Signature,
                        );
                        fork.answer = Some(fork.signature(&text, &function));
                        text
                    }
                    fork => {
                        if let Some(fork) = fork {
                            // The callee-types layer reads this function's
                            // own signature under the profile without that
                            // layer: the same recovered function, typed and
                            // printed again.
                            let mut shadow = function.clone();
                            let text = typed_text(
                                &ir,
                                &mut shadow,
                                table.clone(),
                                side.as_ref(),
                                fork.profile,
                                fork.callees,
                                float_convention,
                                observed,
                                float_kept,
                                pair_plan.as_ref(),
                                spent,
                                options.work_budget,
                                Purpose::Signature,
                            );
                            fork.answer = Some(fork.signature(&text, &shadow));
                        }
                        typed_text(
                            &ir,
                            &mut function,
                            table,
                            side.as_ref(),
                            profile,
                            callees,
                            float_convention,
                            observed,
                            float_kept,
                            pair_plan.as_ref(),
                            spent,
                            options.work_budget,
                            Purpose::Output,
                        )
                    }
                };
                fallback = text.fallback;
                emitted = text.emitted;
                provenance = text.provenance;
                mixed_parameters = text.mixed_parameters;
                text.decompilation
            } else if cancelled {
                let mut decompilation = listing::render(&ir, &function, profile);
                decompilation.unknown(
                    None,
                    "cancelled at a stage boundary: output is the flat listing".to_owned(),
                );
                function.status = Status::Partial;
                decompilation
            } else {
                listing::render(&ir, &function, profile)
            };
            let mut decompilation = decompilation;
            if mixed_parameters {
                // The parameters of the two register classes are known, the
                // order between them is not: the signature states a C
                // parameter order the body does not show.
                decompilation.unknown(None, MIXED_PARAMETERS);
                if function.status == Status::Complete {
                    function.status = Status::Partial;
                    // The emitter built provenance before this diagnostic.
                    // Earlier profiles replay the status it recorded then.
                    if profile.has_ssa_provenance()
                        && let Some(document) = &mut provenance
                    {
                        document.status = SsaStatus::Partial;
                    }
                }
            }
            let ssa = PrunedSsa {
                schema_version: profile.ssa_schema,
                source_schema_version: ir.schema_version,
                entry: ir.entry,
                status: ssa_status(function.status),
                boundary_confidence: ir.boundary_confidence,
                function,
            };
            Output {
                profile,
                ir,
                ssa: SsaDocument::Pruned(Box::new(ssa)),
                hir: None,
                decompilation,
                side,
                fallback,
                stats: Some(build.stats),
                simplify,
                emitted,
                provenance,
                go_recovery: None,
                macho_cleanup: None,
                before_unwind_parts: None,
            }
        }
        Err(error) => {
            // Previous completed stage: the legacy SSA and renderer, which
            // report unsupported and failed inputs themselves.
            let ssa = build_ssa(&ir);
            let mut decompilation =
                render_with_call_site_evidence(&ir, &ssa, profile.has_call_site_evidence());
            let fallback = match error {
                BuildError::Limit(limit) => Fallback::ResourceLimit { stage: limit.stage },
                error => Fallback::Rejected { error },
            };
            decompilation.unknown(
                None,
                match fallback {
                    Fallback::ResourceLimit { stage } => format!(
                        "resource limit in {}: output is the legacy pipeline's",
                        stage.name()
                    ),
                    Fallback::Rejected { error } => {
                        format!("native pipeline rejected the IR ({error:?}): output is the legacy pipeline's")
                    }
                    Fallback::Emitter { .. } => String::new(),
                },
            );
            Output {
                profile,
                ir,
                ssa: SsaDocument::Legacy(ssa),
                hir: None,
                decompilation,
                side,
                fallback: Some(fallback),
                stats: None,
                simplify: None,
                emitted: None,
                provenance: None,
                go_recovery: None,
                macho_cleanup: None,
                before_unwind_parts: None,
            }
        }
    }
}

/// What a typed text is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Purpose {
    /// The run's own output.
    Output,
    /// Only the signature `callee_reads::signature_of_output` reads from it
    /// (a [`SignatureFork`]): no provenance, and no printing where the
    /// answer is decided before it (`signature_needs_text`).
    Signature,
}

/// Whether the signature `callee_reads::signature_of_output` would read
/// from the text still depends on printing it. It does not when the text
/// has no library types or no convention (no signature), when it will
/// report an unknown that is not a floating-point value's (a partial text
/// answers nothing), or when the signature is empty whatever the status:
/// no parameter is typed, and the result is neither typed without `void`
/// nor `void` without a type. The parameters, the result type and `void`
/// are what the emitter reports them to be: `Typing::body_types` reads
/// only the typing and the function's values, and the report declares
/// `void` exactly when the summary returns nothing, the readable
/// declarations find a `void` return (`readable_declarations::void_return`)
/// or every caller ignores the result.
fn signature_needs_text(
    function: &hir::Function,
    summary: &FunctionSummary,
    types: Option<&super::library_types::Typing>,
    side: Option<&GraphSideInfo>,
    profile: &'static SemanticProfile,
    unread: bool,
    mixed_parameters: bool,
) -> bool {
    let (Some(types), Some(side)) = (types, side) else {
        return false;
    };
    let Some(convention) = calls::convention_for_image(&side.format, &side.architecture) else {
        return false;
    };
    let float_reasons = [
        super::listing::issue_reason(IssueKind::FloatReturnNotRendered),
        super::listing::issue_reason(IssueKind::FloatCallArgumentNotRendered),
    ];
    let floats_answer =
        profile::base_profile_id(profile.id) >= profile::SYSTEM_FLOAT_VALUES_PROFILE;
    // Under the pair-results layer a value left in the second integer
    // return register answers as a floating-point one does
    // (`callee_reads::signature_of_text`).
    let pairs = profile.has_pair_results();
    let other_unknown = mixed_parameters
        || function.omitted_issues > 0
        || function.issues.iter().any(|issue| {
            issue.kind != IssueKind::InferredCallAbi
                && !(floats_answer
                    && float_reasons.contains(&super::listing::issue_reason(issue.kind)))
                && !(pairs
                    && matches!(
                        issue.kind,
                        IssueKind::SecondResultInX1 | IssueKind::SecondResultInRdx
                    ))
        });
    if other_unknown {
        return false;
    }
    let (params, typed) = types.body_types(function, convention);
    if params.iter().any(Option::is_some) {
        return true;
    }
    typed.is_some() != declares_void(function, summary, types, profile, unread)
}

/// Whether the text of the function declares `void`.
fn declares_void(
    function: &hir::Function,
    summary: &FunctionSummary,
    types: &super::library_types::Typing,
    profile: &'static SemanticProfile,
    unread: bool,
) -> bool {
    matches!(summary.returns, summary::Returns::Nothing)
        || unread
        || (profile.has_readable_declarations()
            && super::readable_declarations::void_return(function, summary, types.void_exits())
                .is_some())
}

/// The decompilation of a text typed only for its signature and not
/// printed: it reports nothing, and no stored document holds it.
fn unprinted(ir: &FunctionIr, profile: &SemanticProfile) -> Decompilation {
    Decompilation {
        schema_version: profile.decompilation_schema,
        ir_schema_version: ir.schema_version,
        ssa_schema_version: profile.ssa_schema,
        entry: ir.entry,
        status: DecompilationStatus::Partial,
        boundary_confidence: ir.boundary_confidence,
        coverage: super::Coverage::default(),
        lines: Vec::new(),
        unknowns: Vec::new(),
        omitted_unknowns: 0,
        confidence: None,
        library_types: None,
    }
}

/// What the typed-text stage of [`native`] made of a recovered function.
struct TypedText {
    decompilation: Decompilation,
    emitted: Option<Box<Emitted>>,
    provenance: Option<Box<Provenance>>,
    fallback: Option<Fallback>,
    mixed_parameters: bool,
    /// The signature, where it is known without the text.
    settled: Option<Option<super::library_types::BodySignature>>,
}

/// The bit-123 pointer mask without the parameters `lines` convert to an
/// integer (`(uint64_t)rdi`, any `(..._t)` before the name). A pointer
/// cast (`(uint8_t *)rdi`), an access (`*(uint64_t*)(rdi)`) or a cast of
/// a member (`(int32_t)rdi->field_1c`, `(uint32_t)rdi[1]`) is no such
/// conversion.
fn without_cast_pointers<'a>(
    lines: impl Iterator<Item = &'a str>,
    registers: &[&str],
    mask: u16,
) -> u16 {
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut kept = mask;
    for line in lines {
        // The text after each parenthesis, up to the next one.
        let mut parts = line.split(')');
        let mut cast = parts.next().is_some_and(|part| part.ends_with("_t"));
        for part in parts {
            let converted = if cast { registers } else { &[] };
            for (i, name) in converted.iter().enumerate().take(8) {
                if kept & (1 << i) != 0
                    && let Some(rest) = part.strip_prefix(name)
                    && !rest.as_bytes().first().copied().is_some_and(ident)
                    && !rest.starts_with("->")
                    && !rest.starts_with(['[', '.'])
                {
                    kept &= !((1 << i) | (1 << (i + 8)));
                }
            }
            cast = part.ends_with("_t");
        }
    }
    kept
}

/// The stage of [`native`] after call recovery: constants, the library
/// types and the text. It is the only stage the callee-types layer changes
/// (`PassSet::CALLEE_TYPES`), so a [`SignatureFork`] runs it a second time
/// from the same recovered function. `spent` is the construction and
/// simplification work already charged to the function's `work_budget`.
/// Without `with_provenance` the provenance document, which decides nothing
/// else, is not built.
#[allow(clippy::too_many_arguments)]
fn typed_text(
    ir: &FunctionIr,
    function: &mut hir::Function,
    mut table: CallTable,
    side: Option<&GraphSideInfo>,
    profile: &'static SemanticProfile,
    callees: &dyn CalleeSource,
    float_convention: Option<super::xmm_results::FloatConvention>,
    observed: super::xmm_results::Observed,
    float_kept: Option<&[super::xmm_results::Hidden]>,
    pair_plan: Option<&super::pair_results::Plan>,
    spent: u64,
    work_budget: u64,
    purpose: Purpose,
) -> TypedText {
    let with_provenance = purpose == Purpose::Output;
    let mut fallback = None;
    let mut emitted = None;
    let provenance;
    let mixed_parameters;
    if profile.renders_constant_literals() {
        table.constants = if profile.has_names() {
            super::names::resolve(
                function,
                callees,
                ir,
                &table,
                profile,
                profile.has_readable_structure(),
            )
        } else {
            super::literals::resolve_layered(
                function,
                callees,
                profile.has_readable_structure(),
                None,
                Some(profile),
            )
        };
    }
    // The callee-types layer reads each callee of the image
    // under the profile without it (`PassSet::CALLEE_TYPES`).
    let callee_types = profile
        .has_callee_types()
        .then(|| profile::callee_reader(profile));
    // The readable-declarations layer: a `void` callee's
    // leftover register that only reaches returns is no result.
    let forgotten = match side {
        Some(side) if profile.has_readable_declarations() => {
            let results = super::library_types::void_call_results(
                function,
                &table,
                callees,
                &side.format,
                &side.architecture,
                callee_types,
            );
            super::readable_declarations::forget_void_results(function, &results)
        }
        _ => Vec::new(),
    };
    // The return-types layer: a result every caller in the
    // image ignores is no result.
    let unread = (profile.has_return_types() && profile.has_library_types())
        .then(|| {
            super::return_uses::forget_unread_result(
                ir,
                function,
                callees,
                profile.has_source_structure(),
                profile.has_call_boundaries(),
                profile.unread_view(),
                float_kept,
            )
        })
        .flatten();
    // A return those layers left no value names no second
    // register either.
    if let Some(plan) = pair_plan {
        super::pair_results::unsettle(function, plan);
    }
    // The explicit-returns layer: a function some of whose returns show
    // the integer return register states it at every return. One whose
    // result the layers above dropped shows none. The layer is one of the
    // printed text alone: a read of the signature (`Purpose::Signature`)
    // answers as it did, so the callee answers do not depend on it. The
    // summary is read before the layer is set: a register the function
    // reads nowhere but hands back at such a return is no parameter of
    // it, and the callers that read the signature pass none.
    super::explicit_returns::settle(function, false, false, callees);
    let convention = calls::function_convention(ir, side);
    let mut summary = summary::summarize(
        function,
        &table,
        convention,
        profile.renders_float_parameters() || side.is_some_and(|side| side.arm32_vfp_arguments),
        profile.has_use_types(),
        profile.has_call_boundaries(),
    );
    if convention == Some(crate::ir::CallConvention::Xbox360)
        && let Some(taken) = callees
            .argument_reads(function.entry, crate::ir::CallConvention::Xbox360)
            .filter(|&taken| taken != super::callee_reads::NO_ARGUMENTS)
    {
        summary::add_unread_parameters(&mut summary, function, taken);
    }
    if profile.has_argument_slots() {
        summary::argument_slots(
            &mut summary,
            function,
            &table,
            profile.has_call_boundaries(),
        );
    }
    let explicit = profile.has_explicit_returns() && unread.is_none() && purpose == Purpose::Output;
    super::explicit_returns::settle(
        function,
        explicit,
        explicit
            && convention.is_some_and(|convention| {
                super::explicit_returns::result_is_argument(function, convention)
            }),
        callees,
    );
    if unread.is_some() {
        // Its tail calls hand on no result either.
        summary.returns = summary::Returns::Nothing;
    }
    summary.name = callees
        .name(function.entry)
        .map(|name| super::callees::c_identifier(&name));
    let mut stack_words = profile.has_elf_i386_stack_words()
        && side.is_some_and(|side| {
            side.format == "elf" && side.architecture == "i386" && !side.graph_partial
        })
        && ir.boundary_confidence == BoundaryConfidence::Verified
        && callees.elf_i386_stack_entry(function.entry)
        && super::elf_i386_words::infer(ir, function, &table, &mut summary);
    // The floats-and-saves layer: what the unwind codes of a Microsoft x64
    // function that saves one of XMM6-XMM15 say it saves (`float_calls`).
    if profile.has_floats_and_saves()
        && convention == Some(crate::ir::CallConvention::MicrosoftX64)
        && super::float_calls::saves_vector_registers(function)
    {
        summary.saved_vectors = callees.saved_vector_registers(function.entry);
    }
    // Row 83: a floating-point argument register that only a
    // variadic prologue's save-area store reads is spilled for
    // `va_arg`, not a parameter the body uses
    // (`xmm_results::variadic_spill`).
    if observed == super::xmm_results::Observed::EntryAndResults
        && float_convention == Some(super::xmm_results::FloatConvention::SysVAmd64)
        && let Some(spill) = super::xmm_results::variadic_spill(ir)
    {
        let spilled = super::xmm_results::spilled_only(ir, &spill);
        summary.params.retain(|param| {
            !matches!(param.place, summary::ParamPlace::Register(_))
                || super::xmm_results::argument_register(
                    super::xmm_results::FloatConvention::SysVAmd64,
                    &param.name,
                )
                .is_none_or(|register| spilled & (1 << register) == 0)
        });
    }
    // The two register classes the body reads, with no order
    // between them: the signature lists a parameter order the
    // body does not establish.
    mixed_parameters = summary.mixed_parameter_classes();
    // Row 83: an entry value or a call's result the function
    // never touched stays reported only where evidence says it
    // is a floating-point value of the function's.
    if observed == super::xmm_results::Observed::EntryAndResults
        && let (Some(convention), Some(kept)) = (float_convention, float_kept)
    {
        let float_parameter = summary.params.iter().any(|param| {
            matches!(param.place, summary::ParamPlace::Register(var) if var != super::hir::VarId::MAX)
                && super::xmm_results::argument_register(convention, &param.name)
                    .is_some()
        });
        super::xmm_results::excuse(
            ir,
            function,
            &table,
            convention,
            kept,
            float_parameter,
            callees,
            profile.has_explicit_call_arguments(),
            profile.has_call_boundaries(),
            profile.unread_view(),
        );
    }
    let budget = Budget::new(work_budget.saturating_sub(spent));
    let counts = provenance::Counts {
        blocks: function.blocks.len() as u32,
        values: function.values.len() as u32,
        phis: function.phi_count() as u32,
        ..provenance::Counts::default()
    };
    let jump_tables = side.map_or(&[][..], |side| &side.jump_tables[..]);
    let mut types = side.filter(|_| profile.has_library_types()).map(|side| {
        let mut typing = super::library_types::infer_all(
            function,
            &table,
            callees,
            &side.format,
            &side.architecture,
            profile.has_readable_text(),
            profile.has_readable_declarations(),
            profile.has_named_types(),
            profile.has_propagated_types(),
            callee_types,
            profile.has_array_types(),
            profile.has_use_types(),
            profile.has_entry_spill_types(),
            profile.has_slot_types(),
            profile.has_byte_access(),
            profile.has_named_objects(),
            profile.has_caller_structs() && profile.has_call_pointers(),
            profile.has_pointer_evidence(),
            profile.has_forwarded_pointers(),
        );
        typing.forgot_void_results(forgotten.clone());
        typing.unread_by_callers(unread.clone());
        typing.share_struct_pointees(profile.has_wrapper_struct_pointers());
        typing
    });
    if purpose == Purpose::Signature
        && !signature_needs_text(
            function,
            &summary,
            types.as_ref(),
            side,
            profile,
            unread.is_some(),
            mixed_parameters,
        )
    {
        return TypedText {
            decompilation: unprinted(ir, profile),
            emitted: None,
            provenance: None,
            fallback: None,
            mixed_parameters,
            settled: None,
        };
    }
    if purpose == Purpose::Signature
        && profile.has_slot_types()
        && let (Some(types), Some(side)) = (types.as_ref(), side)
        && matches!(side.architecture.as_str(), "x86_64" | "aarch64")
        && let Some(convention) = calls::convention_for_image(&side.format, &side.architecture)
        && let Some(signature) = super::callee_reads::signature_without_text(
            function,
            &table,
            &summary,
            types,
            convention,
            declares_void(function, &summary, types, profile, unread.is_some()),
        )
    {
        return TypedText {
            decompilation: unprinted(ir, profile),
            emitted: None,
            provenance: None,
            fallback: None,
            mixed_parameters,
            settled: Some(signature),
        };
    }
    // Keep this image answer with the typing so a recorded printing reads
    // the same facts. A signature answered without printing never asks.
    if profile.has_call_pointers()
        && profile.has_inferred_types()
        && (!profile.has_arm_call_arguments() || super::return_uses::call_pointers::arm::fits(ir))
        && let Some(abi) = convention
        && calls::call_evidence_bits(abi).is_some()
        && let Some(typing) = &mut types
        && summary.params.iter().any(|param| {
            matches!(param.place, summary::ParamPlace::Register(_))
                && calls::call_evidence_types(abi, param.confidence)
                && calls::argument_registers(abi).contains(&param.name.as_str())
        })
    {
        // An ARM32 start also says which instruction set it is in.
        let thumb = side.and_then(|side| side.arm_mode) == Some(ArmMode::Thumb);
        let start = function.entry | u64::from(thumb);
        typing.call_pointers = callees.call_pointers(start);
        if profile.has_string_slots() && abi == CallConvention::SysvAmd64 {
            let slots = callees.string_slots(function.entry);
            // A normal ABI call is a partial lift. Require the graph to
            // be closed and each other instruction to be exact.
            let translated = if !mixed_parameters
                && side.is_some_and(|side| side.format == "elf" && side.architecture == "x86_64")
            {
                super::library_types::translated::parameters(function, &table, callees)
            } else {
                0
            };
            if (slots | translated) != 0 && only_assumed_calls_are_inexact(ir, side) {
                // A weaker message hint never replaces existing pointer evidence.
                typing.translated_strings = translated & !(slots | typing.call_pointers as u8);
                typing.string_slots = slots;
            }
        }
        if profile.has_call_widths() && profile.has_use_types() {
            typing.call_widths = callees.call_widths(start);
            if profile.has_arm32_caller_widths() && thumb {
                typing.caller_widths = callees.caller_widths(start);
            }
        }
    }
    // A verified ELF forwarding pair can name the width of an argument
    // that reaches a PLT stub unmodified. Keep the complete register in
    // the call and the HIR, even when its declaration is narrower.
    if super::elf_plt_exports::prints_parameters(profile, ir, summary.convention)
        && let Some(typing) = &mut types
    {
        typing.plt_parameters(function, &table, &summary, callees);
    }
    table.aarch64 = side.is_some_and(|side| crate::aarch64::is_aarch64(&side.architecture));
    table.arm32 = side.is_some_and(|side| side.architecture == "arm");
    // A signature reads no local declarations. Both its fork and its
    // standalone read can keep them compact without asking about unwind.
    table.compact_frame_declarations =
        purpose == Purpose::Signature || side.is_some_and(|side| side.in_unwind_report);
    // The VFP flag is already recorded. A positive image-layout check
    // is separate evidence, asked only for possible local stores.
    table.arm32_output_layout = table.arm32
        && super::callees::arm32_output_profile(profile)
        && side.is_some_and(|side| side.format == "elf" && side.arm32_vfp_arguments)
        && emit_text::arm32_output::candidate(ir, function, &summary)
        && callees.arm32_output_layout();
    // The second printing, when there is one, starts from the same budget.
    let mut printed = emit_text::emit_pending(
        ir,
        function,
        &table,
        &summary,
        profile,
        jump_tables,
        budget.clone(),
        types.as_ref(),
    );
    // A word is only a parameter when the finished body reads it by
    // name. Keep the original summary and print on any incomplete proof.
    if stack_words
        && !printed.as_ref().is_ok_and(|(result, _)| {
            super::elf_i386_words::printed(&result.decompilation, &summary)
        })
    {
        stack_words = false;
        summary.params.clear();
        printed = emit_text::emit_pending(
            ir,
            function,
            &table,
            &summary,
            profile,
            jump_tables,
            budget.clone(),
            types.as_ref(),
        );
    }
    // Bit 123 never types a parameter the text then converts back to an
    // integer: that use costs the cast the local pointer rule also counts,
    // and changes the C. Print again without it.
    if let (Ok((first, _)), Some(typing), Some(abi)) = (&printed, &mut types, convention)
        && first.call_pointers != 0
    {
        let lines = &first.decompilation.lines;
        let kept = without_cast_pointers(
            lines.iter().map(|line| line.text.as_str()),
            calls::argument_registers(abi),
            first.call_pointers,
        );
        // Unknown operands and output limits can first surface in the
        // emitted text. Drop only translation evidence on a partial print.
        let mut vetoed = first.call_pointers & !kept;
        if first.decompilation.status != DecompilationStatus::Complete {
            vetoed |= first.call_pointers & u16::from(typing.translated_strings);
        }
        if vetoed != 0 {
            typing.call_pointers &= !vetoed;
            typing.string_slots &= !(vetoed as u8);
            typing.translated_strings &= !(vetoed as u8);
            printed = emit_text::emit_pending(
                ir,
                function,
                &table,
                &summary,
                profile,
                jump_tables,
                budget,
                types.as_ref(),
            );
        }
    }
    let decompilation = match printed {
        Ok((result, inputs)) => {
            if let Some(types) = &mut types {
                types.scalar_inputs = inputs;
            }
            let mut decompilation = result.decompilation;
            if profile.renders_objc_messages() {
                super::objc_messages::annotate(function, &table, callees, &mut decompilation);
            }
            // A 32-bit x86 call shown with fewer arguments than
            // its evidence fixes (`calls::i386`).
            for (address, reason) in calls::i386::unlocated(function, &table) {
                decompilation.unknown(Some(address), reason);
            }
            for &(instruction, reason) in &result.elided {
                if let Some(insn) = function.insns.get_mut(instruction as usize) {
                    insn.fate = Fate::Eliminated { reason };
                }
            }
            // The status of the function is the status of what
            // was emitted: an assumed convention alone does not
            // make it partial, and is counted instead.
            function.status = match decompilation.status {
                DecompilationStatus::Complete => Status::Complete,
                DecompilationStatus::Partial => Status::Partial,
                DecompilationStatus::Unsupported => Status::Unsupported,
                DecompilationStatus::Failed => Status::Failed,
            };
            let mut assumed = confidence(&table, &result.stats, result.tree.hidden_saves.len());
            if stack_words {
                assumed.min = Confidence::Low;
            }
            decompilation.confidence = Some(assumed.clone());
            provenance = with_provenance.then(|| {
                Box::new(provenance::build(
                    function,
                    &table,
                    Some(summary.clone()),
                    Some(assumed),
                    &mut decompilation.lines,
                    profile.ssa_schema,
                    ssa_status(function.status),
                    provenance::Counts {
                        variables: result.stats.tree.variables,
                        tokens: result.stats.tokens,
                        ..counts
                    },
                ))
            });
            emitted = Some(Box::new(Emitted {
                calls: table,
                summary,
                tree: result.tree,
                stats: result.stats,
                types,
            }));
            decompilation
        }
        Err(error) => {
            // Previous completed stage: the flat listing of the
            // simplified function.
            let mut decompilation = listing::render(ir, function, profile);
            // The flat listing prints no return type and no
            // assumes line: the dropped result stays in the reply
            // metadata and is named in an unknown, so the
            // fallback does not hide what the typed text would
            // disclose.
            if let Some(returns) = unread.as_ref().map(super::library_types::callers_return) {
                let sites = unread.as_ref().map_or(0, |unread| unread.calls.len());
                let handed = unread
                    .as_ref()
                    .map(|unread| unread.handed_on_clause())
                    .unwrap_or_default();
                decompilation.library_types = Some(super::library_types::LibraryTypes {
                    basis: "inferred".to_owned(),
                    returns: Some(returns),
                    ..Default::default()
                });
                let vector = unread.as_ref().and_then(|unread| unread.vector);
                let leftover = unread.as_ref().and_then(|unread| unread.leftover);
                decompilation.unknown(
                    None,
                    match vector {
                        Some(slot) => format!(
                            "the return value is not shown: a Cortex-M exception handler only its vector at 0x{slot:x} names, whose R0 exception return restores (the flat listing shows no return type)"
                        ),
                        None if let Some(leftover) = leftover => format!(
                            "the return value is not shown: {} (the flat listing shows no return type)",
                            leftover.clause()
                        ),
                        None => format!(
                            "the return value is not shown: every call in the image ({sites} site{}) overwrites the result registers before reading them{handed} (the flat listing shows no return type)",
                            if sites == 1 { "" } else { "s" }
                        ),
                    },
                );
            }
            decompilation.unknown(
                None,
                match error {
                    EmitError::Limit(limit) => format!(
                        "resource limit in the emitter ({}): output is the flat listing",
                        limit.stage.name()
                    ),
                    EmitError::Internal(what) => {
                        format!("the emitter stopped ({what}): output is the flat listing")
                    }
                },
            );
            function.status = Status::Partial;
            fallback = Some(Fallback::Emitter { error });
            provenance = with_provenance.then(|| {
                Box::new(provenance::build(
                    function,
                    &CallTable::default(),
                    None,
                    None,
                    &mut decompilation.lines,
                    profile.ssa_schema,
                    SsaStatus::Partial,
                    counts,
                ))
            });
            decompilation
        }
    };
    TypedText {
        decompilation,
        emitted,
        provenance,
        fallback,
        mixed_parameters,
        settled: None,
    }
}
