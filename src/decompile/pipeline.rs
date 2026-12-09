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
use crate::ir::{CallConvention, Effect, FunctionIr, LiftStatus, lift_function_for_schema};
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
    /// Jumps by which a compiler-split part continues in the function it
    /// belongs to, by jump address (see `analysis::fragment_exits`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fragment_exits: Vec<u64>,
    /// Known `$gp` constant for MIPS/R5900 images (`_gp` or `.reginfo`
    /// `ri_gp_value`), when the image provides one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mips_gp: Option<u64>,
    /// GameCube/Wii DOL small-data bases `(r13, r2)` the entry sets up
    /// (`CalleeSource::power_small_data`), under semantic row 85.
    #[serde(default, skip_serializing_if = "power_small_data_unknown")]
    pub power_small_data: (Option<u64>, Option<u64>),
    /// Where the function needs a floating-point value its text would not
    /// show (semantic row 74). Derived from the IR by `xmm_results::sites`
    /// for the build at hand, and not stored.
    #[serde(skip)]
    pub(crate) float_sites: super::xmm_results::Sites,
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
const ACCOUNTED_GRAPH_WARNINGS: [&str; 11] = [
    "unresolved indirect call at ",
    "unresolved indirect branch at ",
    "interrupt or exception at ",
    crate::analysis::NORETURN_WARNING_PREFIX,
    TAIL_JUMP_WARNING_PREFIX,
    crate::analysis::FRAGMENT_EXIT_WARNING_PREFIX,
    // Evidence about callees, not gaps.
    crate::callee_effects::CALLEE_PRESERVES_WARNING_PREFIX,
    crate::callee_effects::CALLEE_WRITES_WARNING_PREFIX,
    crate::callee_effects::CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX,
    crate::x86_32_abi::CALLEE_STACK_WARNING_PREFIX,
    // Evidence about the function's language handler, not a gap.
    crate::analysis::HANDLER_PROVENANCE_PREFIX,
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
                        .map(|table| (instruction.address, table.clone()))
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
            float_sites: Default::default(),
        }
    }

    pub(super) fn for_semantics(
        graph: &FunctionGraph,
        profile: &SemanticProfile,
        callees: &dyn CalleeSource,
    ) -> Option<Self> {
        (!profile.is_legacy()).then(|| {
            let mut side = Self::from_graph(graph);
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
    if record.size != 4 || record.bytes.len() != 8 {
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
        let ir = lift_function_for_schema(graph, profile.ir_schema);
        let side = GraphSideInfo::for_semantics(graph, profile, callees);
        let expected =
            profile::has_go_recovery_profile(profile.id) && profile::graph_has_go_recovery(graph);
        let recovery = recovery_document(graph, profile, expected);
        let cleanup = cleanup_document(graph, profile);
        let continuations = exception_continuations(graph, profile);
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
        )
    })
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
        let ir = lift_function_for_schema(&graph, profile.ir_schema);
        let side = GraphSideInfo::for_semantics(&graph, profile, callees);
        let expected =
            profile::has_go_recovery_profile(profile.id) && profile::graph_has_go_recovery(&graph);
        let recovery = recovery_document(&graph, profile, expected);
        let cleanup = cleanup_document(&graph, profile);
        let continuations = exception_continuations(&graph, profile);
        drop(graph);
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
        )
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
        for reason in section.open {
            output.decompilation.unknown(Some(address), reason);
        }
        if super::cancel::ambient_cancelled() {
            output.decompilation.unknown(
                Some(address),
                "exception continuation is not rendered: cancelled at a stage boundary",
            );
            continue;
        }
        let not_rendered = |output: &mut Output, reason: &str| {
            if output.decompilation.lines.len() + 1 < super::MAX_LINES {
                output.decompilation.lines.push(pe_catch::comment(format!(
                    "// exception continuation 0x{address:x}: code of this function that only an exception reaches; not rendered: {reason}"
                )));
            }
            output.decompilation.unknown(
                Some(address),
                format!("exception continuation is not rendered: {reason}"),
            );
        };
        let graph = match section.graph {
            Ok(graph) => graph,
            Err(reason) => {
                not_rendered(&mut output, &reason);
                continue;
            }
        };
        let ir = lift_function_for_schema(&graph, profile.ir_schema);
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
        let (from, to) = pe_catch::routine_names(address);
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
                .unknown(Some(address), "exception continuation is partial");
        }
        for unknown in routine.unknowns {
            output.decompilation.unknown(
                unknown.address.or(Some(address)),
                format!("in an exception continuation: {}", unknown.reason),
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

/// Look up today's semantic profile for a pinned graph. An older base
/// artifact may predate a supported call or detached continuation.
pub fn cached_current_for_pin(
    root: &std::path::Path,
    binary_id: &str,
    address: u64,
    graph_id: &str,
) -> anyhow::Result<Option<crate::decomp_store::SavedDecompilation>> {
    cached_current_for_graph(root, binary_id, address, graph_id, |complete_base| {
        // The store selects the lift and call contract; current text uses
        // the readable twin with explicit call argument uncertainty.
        crate::store::pinned_graph_semantic_profile(
            root,
            binary_id,
            address,
            graph_id,
            complete_base,
        )
        .map(profile::with_readable)
        .map(profile::with_explicit_call_arguments)
        .map(profile::with_objc_arc_contracts)
        .map(profile::with_terminal_noreturn_abi)
        .map(profile::with_qualified_abi_header)
        .map(profile::with_constant_literals)
        .map(profile::with_library_types)
        .map(profile::with_readable_text)
        .map(profile::with_inferred_types)
        .map(profile::with_readable_structure)
        .map(profile::with_readable_declarations)
        .map(profile::with_named_types)
        .map(profile::with_exact_casts)
        .map(profile::with_struct_types)
        .map(profile::with_propagated_types)
        .map(profile::with_callee_types)
        .map(profile::with_array_types)
        .map(profile::with_cast_types)
        .map(profile::with_names)
        .map(profile::with_return_types)
        .map(profile::with_use_types)
        .map(profile::with_mba_add)
    })
}

/// Select the profile using the verified pin or the graph staged under that ID.
pub(crate) fn cached_current_for_graph(
    root: &std::path::Path,
    binary_id: &str,
    address: u64,
    graph_id: &str,
    selected: impl FnOnce(bool) -> anyhow::Result<&'static SemanticProfile>,
) -> anyhow::Result<Option<crate::decomp_store::SavedDecompilation>> {
    let cached = |profile| {
        crate::decomp_store::cached_decompilation_for_profile(
            root, binary_id, address, graph_id, profile,
        )
    };
    let native = profile::with_call_site_evidence(profile::native());
    let base = cached(native);
    let old = if matches!(&base, Ok(None)) {
        cached(profile::native())
    } else {
        Ok(None)
    };
    let complete = |result: &anyhow::Result<Option<crate::decomp_store::SavedDecompilation>>| matches!(result, Ok(Some(saved)) if saved.ir_status == AnalysisStatus::Complete);
    let selected = selected(complete(&base) || complete(&old))?;
    if selected == native {
        return if matches!(&base, Ok(None)) { old } else { base };
    }

    let mut hit = cached(selected);
    if matches!(&hit, Ok(None))
        && selected.has_call_site_evidence()
        && let Some(previous) = profile::profile(profile::evidence_base_id(selected.id))
    {
        // A sweep may already have published a verified answer under the
        // same lift and call contract. Keep its pin rather than rendering a
        // second copy on a warm request.
        hit = cached(previous);
    }

    // A damaged base hint cannot hide a verified hit for the selected profile.
    let base_error = base.err().or_else(|| old.err());
    match (base_error, hit) {
        (None, result) | (Some(_), result @ Ok(Some(_))) => result,
        (Some(base), Ok(None)) => Err(base),
        (Some(base), Err(extended)) => Err(base.context(format!(
            "current semantic cache lookup failed: {extended:#}"
        ))),
    }
}

fn run_lifted(
    ir: FunctionIr,
    side: Option<GraphSideInfo>,
    profile: &'static SemanticProfile,
    callees: &dyn CalleeSource,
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
        };
    }
    debug_assert!(profile.passes.contains(PassSet::PRUNED_SSA));
    let options = BuildOptions {
        call_results: profile.passes.contains(PassSet::CALLS),
        aarch64_ccmp_flags: profile.has_readable_structure(),
        mips_gp: side.as_ref().and_then(|s| s.mips_gp),
        power_small_data: side
            .as_ref()
            .map_or((None, None), |side| side.power_small_data),
        ..BuildOptions::default()
    };
    let mut output = native(ir, side, profile, &options, callees);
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

/// The call passes run on a built function before simplification, so that
/// state only an unknown continuation could observe is free to be removed:
/// tail calls, direct and indirect, and Go runtime routines' contracts.
fn call_shapes(
    function: &mut hir::Function,
    side: Option<&GraphSideInfo>,
    callees: &dyn CalleeSource,
    objc_arc_calls: &std::collections::BTreeMap<u64, calls::ObjcArcRegister>,
    arc_contracts: bool,
    use_types: bool,
) {
    calls::prepare(function, side);
    super::structure_tail::indirect_tail_calls(function, side, use_types);
    super::structure_tail::fragment_exits(function, side);
    calls::complete_tail_inputs(function);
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
    mut ir: FunctionIr,
    mut side: Option<GraphSideInfo>,
    profile: &'static SemanticProfile,
    options: &BuildOptions,
    callees: &dyn CalleeSource,
) -> Output {
    let calls_pass = profile.passes.contains(PassSet::CALLS);
    let objc_arc_calls = if profile::has_objc_arc_register_profile(profile.id) {
        calls::objc_arc_calls(&ir, callees)
    } else {
        Default::default()
    };
    // The IR before any start was left out, kept while some was.
    let mut untrimmed = None;
    if calls_pass {
        // Before construction, so that the stored IR is the one the HIR
        // was built from.
        if let Some(side) = side.as_mut() {
            let starts = super::tailcall::tail_starts(&ir, callees, &[]);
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
            // report falls back to definitions for an older IR.
            Some(convention) if renders_float_returns => {
                if observed == super::xmm_results::Observed::EntryAndResults {
                    super::xmm_results::return_sites_from(entries)
                } else {
                    super::xmm_results::return_sites_from(&super::xmm_results::hidden(
                        ir,
                        &super::xmm_results::Sites::NONE,
                        convention,
                        super::xmm_results::Observed::EntryAndResults,
                    ))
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
    let sites = float_sites_from(&ir, &float_hidden);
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
                    super::tailcall::trim_except(&mut again, callees, &kept);
                trimmed_side.go_tail_targets = go_tail_targets(&again, &trimmed_side, callees);
                calls::assume_go_register_abi(&mut again, Some(&trimmed_side));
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
                let retry_sites = float_sites_from(&again, &retry_hidden);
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
                );
                discarded_work = earlier;
                *side = trimmed_side;
                ir = again;
                float_hidden = retry_hidden;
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
                super::condense_canary::run_and_simplify(&mut function, &options, stats, pending)
            });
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
                calls::keep_checked_results(&mut function);
                // The arena still has the room construction and rewriting
                // needed; most of those values are gone, and nothing from
                // here on adds one.
                function.values.shrink_to_fit();
                let mut table = calls::recover_with_objc_arc(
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
                if profile.renders_constant_literals() {
                    table.constants = if profile.has_names() {
                        super::names::resolve(
                            &function,
                            callees,
                            &ir,
                            &table,
                            profile,
                            profile.has_readable_structure(),
                        )
                    } else {
                        super::literals::resolve_with(
                            &function,
                            callees,
                            profile.has_readable_structure(),
                        )
                    };
                }
                // The callee-types layer reads each callee of the image
                // under the profile without it (`PassSet::CALLEE_TYPES`).
                let callee_types = profile
                    .has_callee_types()
                    .then(|| profile::without_callee_types(profile));
                // The readable-declarations layer: a `void` callee's
                // leftover register that only reaches returns is no result.
                let forgotten = match side.as_ref() {
                    Some(side) if profile.has_readable_declarations() => {
                        let results = super::library_types::void_call_results(
                            &function,
                            &table,
                            callees,
                            &side.format,
                            &side.architecture,
                            callee_types,
                        );
                        super::readable_declarations::forget_void_results(&mut function, &results)
                    }
                    _ => Vec::new(),
                };
                // The return-types layer: a result every caller in the
                // image ignores is no result.
                let unread = (profile.has_return_types() && profile.has_library_types())
                    .then(|| super::return_uses::forget_unread_result(&ir, &mut function, callees))
                    .flatten();
                let convention = calls::function_convention(&ir, side.as_ref());
                let mut summary = summary::summarize(
                    &function,
                    &table,
                    convention,
                    profile.renders_float_parameters(),
                    profile.has_use_types(),
                );
                if unread.is_some() {
                    // Its tail calls hand on no result either.
                    summary.returns = summary::Returns::Nothing;
                }
                summary.name = callees
                    .name(function.entry)
                    .map(|name| super::callees::c_identifier(&name));
                // Row 83: a floating-point argument register that only a
                // variadic prologue's save-area store reads is spilled for
                // `va_arg`, not a parameter the body uses
                // (`xmm_results::variadic_spill`).
                if observed == super::xmm_results::Observed::EntryAndResults
                    && float_convention == Some(super::xmm_results::FloatConvention::SysVAmd64)
                    && let Some(spill) = super::xmm_results::variadic_spill(&ir)
                {
                    let spilled = super::xmm_results::spilled_only(&ir, &spill);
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
                    && let (Some(convention), Some(kept)) = (float_convention, float_kept.as_ref())
                {
                    let float_parameter = summary.params.iter().any(|param| {
                        matches!(param.place, summary::ParamPlace::Register(var) if var != super::hir::VarId::MAX)
                            && super::xmm_results::argument_register(convention, &param.name)
                                .is_some()
                    });
                    super::xmm_results::excuse(
                        &ir,
                        &mut function,
                        &table,
                        convention,
                        kept,
                        float_parameter,
                        callees,
                        profile.has_explicit_call_arguments(),
                    );
                }
                let spent = discarded_work
                    .saturating_add(build.stats.work)
                    .saturating_add(simplify.as_ref().map_or(0, |stats| stats.work));
                let budget = Budget::new(options.work_budget.saturating_sub(spent));
                let counts = provenance::Counts {
                    blocks: function.blocks.len() as u32,
                    values: function.values.len() as u32,
                    phis: function.phi_count() as u32,
                    ..provenance::Counts::default()
                };
                let jump_tables = side.as_ref().map_or(&[][..], |side| &side.jump_tables[..]);
                let types = side
                    .as_ref()
                    .filter(|_| profile.has_library_types())
                    .map(|side| {
                        let mut typing = super::library_types::infer_all(
                            &function,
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
                        );
                        typing.forgot_void_results(forgotten.clone());
                        typing.unread_by_callers(unread.clone());
                        typing
                    });
                match emit_text::emit_typed(
                    &ir,
                    &function,
                    &table,
                    &summary,
                    profile,
                    jump_tables,
                    budget,
                    types.as_ref(),
                ) {
                    Ok(result) => {
                        let mut decompilation = result.decompilation;
                        if profile.renders_objc_messages() {
                            super::objc_messages::annotate(
                                &function,
                                &table,
                                callees,
                                &mut decompilation,
                            );
                        }
                        // A 32-bit x86 call shown with fewer arguments than
                        // its evidence fixes (`calls::i386`).
                        for (address, reason) in calls::i386::unlocated(&function, &table) {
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
                        let assumed =
                            confidence(&table, &result.stats, result.tree.hidden_saves.len());
                        decompilation.confidence = Some(assumed.clone());
                        provenance = Some(Box::new(provenance::build(
                            &function,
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
                        )));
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
                        let mut decompilation = listing::render(&ir, &function, profile);
                        // The flat listing prints no return type and no
                        // assumes line: the dropped result stays in the reply
                        // metadata and is named in an unknown, so the
                        // fallback does not hide what the typed text would
                        // disclose.
                        if let Some(returns) =
                            unread.as_ref().map(super::library_types::callers_return)
                        {
                            let sites = unread.as_ref().map_or(0, |unread| unread.calls.len());
                            decompilation.library_types =
                                Some(super::library_types::LibraryTypes {
                                    basis: "inferred".to_owned(),
                                    returns: Some(returns),
                                    ..Default::default()
                                });
                            decompilation.unknown(
                                None,
                                format!(
                                    "the return value is not shown: every call in the image ({sites} site{}) overwrites the result registers before reading them (the flat listing shows no return type)",
                                    if sites == 1 { "" } else { "s" }
                                ),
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
                        provenance = Some(Box::new(provenance::build(
                            &function,
                            &CallTable::default(),
                            None,
                            None,
                            &mut decompilation.lines,
                            profile.ssa_schema,
                            SsaStatus::Partial,
                            counts,
                        )));
                        decompilation
                    }
                }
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
                decompilation.unknown(
                    None,
                    "the order between integer and floating-point parameters is not determined by the registers the body reads",
                );
                if function.status == Status::Complete {
                    function.status = Status::Partial;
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
            }
        }
    }
}
