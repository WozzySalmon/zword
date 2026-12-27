//! Bounded C-like rendering of the recorded CFG and SSA state.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::analysis::{AnalysisStatus, BoundaryConfidence};
use crate::ir::{
    Aarch64BtiTarget, Aarch64Condition, Aarch64VectorFloatOp, Arm32Condition, BinaryOp,
    CallConvention, ControlTarget, Effect, EffectiveAddress, FlagRule, FunctionIr, InstructionIr,
    IrBlock, LiftStatus, Location, PackedBinaryOp, RegisterSlice, SelectCondition, Value,
    X86BitCountOp, X86BitUpdate, X86Flag, X86Repeat, X86StringOp, X86SystemOp, supports_schema,
};
use crate::pe_metadata::{PeImportTable, PeImportTarget};
use crate::ssa::{
    DefinitionOrigin, EffectBindings, FunctionSsa, SSA_SCHEMA_VERSION, SsaBlock, SsaStatus,
    Variable,
};
pub mod abi;
#[cfg(test)]
mod argument_slots_tests;
#[cfg(test)]
mod arm32_apcs_tests;
#[cfg(test)]
mod arm32_call_argument_tests;
pub mod arm32_caller_widths;
pub mod arm32_calls;
#[cfg(test)]
mod arm_semantics_tests;
#[cfg(test)]
mod array_types_tests;
pub mod ast;
pub mod atomic;
#[cfg(test)]
mod bit_count_text_tests;
pub(crate) mod by_value;
#[cfg(test)]
mod byte_run_tests;
#[cfg(test)]
mod call_contracts_tests;
#[cfg(test)]
mod call_pointer_render_tests;
pub mod call_results;
pub mod callee_reads;
pub mod callees;
#[cfg(test)]
mod caller_structs_tests;
pub mod calls;
pub mod cancel;
#[cfg(test)]
mod cast_types_tests;
pub mod condense;
pub(crate) mod condense_alias;
pub mod condense_canary;
pub mod condense_demand;
mod condense_inline;
mod condense_layout;
pub mod condense_loads;
pub mod condense_status;
pub mod conditions;
pub mod confidence;
mod darwin_stack_check;
#[cfg(test)]
mod data_symbols_tests;
pub mod dce;
#[cfg(test)]
mod decl_folds_tests;
#[cfg(test)]
mod declaration_order_tests;
mod divide_facts;
#[cfg(test)]
mod divide_tests;
pub mod dom;
mod elf_i386_words;
pub(crate) mod elf_plt_exports;
pub mod emit;
pub mod emit_text;
#[cfg(test)]
mod emit_text_inferred_tests;
#[cfg(test)]
mod entry_spill_types_tests;
pub mod eval;
pub(crate) mod explicit_returns;
#[cfg(test)]
mod explicit_returns_tests;
pub(crate) mod float_calls;
#[cfg(test)]
mod float_calls_tests;
#[cfg(test)]
mod forwarded_floats_tests;
#[cfg(test)]
mod forwarded_pointers_tests;
#[cfg(test)]
mod frame_cursor_tests;
#[cfg(test)]
mod frame_local_tests;
#[cfg(test)]
mod frame_stack_tests;
#[cfg(test)]
mod globals_protos_tests;
pub mod go_recovery;
pub(crate) mod graph_facts;
pub mod hir;
pub mod id_hash;
pub mod inferred_types;
pub(crate) mod itanium_names;
pub mod library_types;
pub mod limits;
pub mod listing;
pub mod literals;
pub mod liveness;
#[cfg(test)]
mod load_reuse_tests;
#[cfg(test)]
mod loop_counter_names_tests;
pub(crate) mod m68k_results;
pub mod macho_cleanup;
#[cfg(test)]
mod named_objects_tests;
pub mod names;
pub mod narrow_args;
pub mod objc_messages;
#[cfg(test)]
mod objc_messages_tests;
pub mod origin;
pub mod pac;
pub mod pair_results;
#[cfg(test)]
mod partial_causes_tests;
pub(crate) mod pe32_thunks;
pub(crate) mod pe_catch;
mod pe_stack_probe;
#[cfg(test)]
mod pe_stack_probe_tests;
pub mod pipeline;
#[cfg(test)]
mod pointer_evidence_tests;
pub(crate) mod printer_names;
pub mod profile;
pub mod protos;
#[cfg(test)]
mod prototype_width_tests;
pub mod provenance;
pub(crate) mod readable_declarations;
pub mod readable_text;
pub(crate) mod resource_calls;
mod return_targets;
pub mod return_uses;
pub mod rules;
#[cfg(test)]
mod same_callee_answers_tests;
#[cfg(test)]
mod scalar_float_tests;
pub mod sccp;
#[cfg(test)]
mod shared_void_exit_tests;
pub mod simplify;
#[cfg(test)]
mod slot_types_tests;
#[cfg(test)]
mod source_conditions_tests;
#[cfg(test)]
mod source_expressions_tests;
#[cfg(test)]
mod spill_width_tests;
pub mod ssa_build;
mod stack;
pub mod stack_arguments;
pub mod stmt;
mod structure;
#[cfg(test)]
mod structure_causes_tests;
pub mod structure_check;
mod structure_loops;
mod structure_merge;
pub mod structure_tail;
pub mod summary;
pub mod switch;
#[cfg(test)]
mod system_float_values_tests;
pub(crate) mod tail_entry;
#[cfg(test)]
mod tail_mixed_tests;
#[cfg(test)]
mod tail_paths_tests;
#[cfg(test)]
mod tail_register_tests;
pub mod tailcall;
pub mod tokens;
pub mod unwind_parts;
#[cfg(test)]
mod use_types_tests;
pub(crate) mod vectors;
#[cfg(test)]
mod wide_operand_text_tests;
mod x87;
mod xmm_results;
#[cfg(test)]
mod xmm_values_tests;
pub use self::confidence::ConfidenceSummary;
pub use self::stack::{StackAccess, StackAccessKind, StackRegister};
use self::structure::{Copies, Structure};
pub use self::tokens::Token;

pub const DECOMPILATION_SCHEMA_VERSION: u32 = 10;
const MAX_LINES: usize = 32_768;
const MAX_TEXT_BYTES: usize = 2 * 1024 * 1024;
const MAX_UNKNOWNS: usize = 1_024;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DecompilationStatus {
    Complete,
    Partial,
    Unsupported,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Decompilation {
    pub schema_version: u32,
    pub ir_schema_version: u32,
    pub ssa_schema_version: u32,
    pub entry: u64,
    /// Completeness applies to the recorded input and modeled effects.
    pub status: DecompilationStatus,
    pub boundary_confidence: BoundaryConfidence,
    pub coverage: Coverage,
    pub lines: Vec<SourceLine>,
    pub unknowns: Vec<Unknown>,
    pub omitted_unknowns: usize,
    /// Assumption and unknown counts of the native pipeline. Absent from
    /// legacy profiles, whose encoding is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<ConfidenceSummary>,
    /// Types taken from known prototypes and where each came from
    /// (`library_types`). Absent from profiles without library types,
    /// whose encoding is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library_types: Option<library_types::LibraryTypes>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct Coverage {
    pub blocks: usize,
    pub recorded_instructions: usize,
    pub rendered_instructions: usize,
    pub rendered_exact: usize,
    pub rendered_partial: usize,
    pub rendered_opaque: usize,
    #[serde(default)]
    pub structured_diamonds: usize,
    #[serde(default)]
    pub structured_loops: usize,
    #[serde(default)]
    pub stack_accesses: usize,
    pub output_limited: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceLine {
    pub text: String,
    pub source: Option<SourceSpan>,
    /// Original instruction spans for native calls rendered on this line.
    /// A structured copy of a call cites the same span as the original.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub call_sites: Vec<CallSiteEvidence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stack_accesses: Vec<StackAccess>,
    /// Tokens of the native pipeline with per-token provenance. Absent from
    /// legacy profiles, whose encoding is unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tokens: Vec<Token>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceSpan {
    pub address: u64,
    pub size: u32,
    pub bytes: String,
}

/// Bytes and the control-transfer kind of one rendered native call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallSiteEvidence {
    #[serde(flatten)]
    pub source: SourceSpan,
    /// The transfer computes its destination at runtime. An observed
    /// import name can identify a slot without supplying the destination.
    pub indirect: bool,
    /// The transfer is rendered as a call that returns to the caller.
    pub tail: bool,
}

impl CallSiteEvidence {
    pub(super) fn encoded_size_hint(&self) -> usize {
        96 + self.source.bytes.len()
    }
}

fn original_instruction<'a>(
    ir: &'a FunctionIr,
    function: &hir::Function,
    instruction: origin::InsnIx,
) -> Option<&'a crate::ir::InstructionIr> {
    let insn = function.insns.get(instruction as usize)?;
    ir.blocks
        .get(insn.ir_block as usize)?
        .instructions
        .get(insn.ir_index as usize)
}

fn call_site_evidence(
    ir: &FunctionIr,
    function: &hir::Function,
    instruction: origin::InsnIx,
    target: hir::Target,
    tail: bool,
) -> Option<CallSiteEvidence> {
    let mut source = original_instruction(ir, function, instruction)?;
    if let Some(Effect::MipsDelaySlot { transfer_address }) = source.effects.first() {
        // A lifted delayed transfer can live with the slot's effects. Cite
        // the instruction selecting the transfer, not the delay slot.
        let transfer = original_instruction(ir, function, instruction.checked_sub(1)?)?;
        if transfer.address != *transfer_address
            || transfer_address.checked_add(4) != Some(source.address)
        {
            return None;
        }
        source = transfer;
    }
    Some(evidence_from_instruction(
        source,
        matches!(target, hir::Target::Indirect { .. }),
        tail,
    ))
}

fn evidence_from_instruction(
    instruction: &InstructionIr,
    indirect: bool,
    tail: bool,
) -> CallSiteEvidence {
    CallSiteEvidence {
        source: SourceSpan {
            address: instruction.address,
            size: instruction.size,
            bytes: instruction.bytes.as_str().to_owned(),
        },
        indirect,
        tail,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Unknown {
    pub address: Option<u64>,
    pub reason: String,
}

impl Decompilation {
    pub fn text(&self) -> String {
        self.lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn unknown(&mut self, address: Option<u64>, reason: impl Into<String>) {
        if self.status == DecompilationStatus::Complete {
            self.status = DecompilationStatus::Partial;
        }
        if self.unknowns.len() < MAX_UNKNOWNS {
            self.unknowns.push(Unknown {
                address,
                reason: reason.into(),
            });
        } else {
            self.omitted_unknowns += 1;
        }
    }
}

struct Output {
    result: Decompilation,
    bytes: usize,
    call_site_evidence: bool,
}

impl Output {
    fn push(&mut self, text: String, instruction: Option<&InstructionIr>) -> bool {
        self.push_with_stack(text, instruction, Vec::new(), None)
    }

    fn push_with_stack(
        &mut self,
        text: String,
        instruction: Option<&InstructionIr>,
        stack_accesses: Vec<StackAccess>,
        call_site: Option<CallSiteEvidence>,
    ) -> bool {
        self.bytes += text.len()
            + 1
            + stack_accesses.len() * 150
            + call_site
                .as_ref()
                .map_or(0, CallSiteEvidence::encoded_size_hint);
        // Reserve one line and enough text for a truncation marker.
        if self.bytes > MAX_TEXT_BYTES - 64 || self.result.lines.len() >= MAX_LINES - 1 {
            self.result.coverage.output_limited = true;
            return false;
        }
        let source = instruction.map(|instruction| SourceSpan {
            address: instruction.address,
            size: instruction.size,
            bytes: instruction.bytes.as_str().to_owned(),
        });
        self.result.coverage.stack_accesses += stack_accesses.len();
        self.result.lines.push(SourceLine {
            text,
            source,
            call_sites: call_site.into_iter().collect(),
            stack_accesses,
            tokens: Vec::new(),
        });
        true
    }
}

pub fn render(ir: &FunctionIr, ssa: &FunctionSsa) -> Decompilation {
    render_with_call_site_evidence(ir, ssa, false)
}

fn render_with_call_site_evidence(
    ir: &FunctionIr,
    ssa: &FunctionSsa,
    call_site_evidence: bool,
) -> Decompilation {
    let mut output = Output {
        bytes: 0,
        call_site_evidence,
        result: Decompilation {
            schema_version: if call_site_evidence {
                profile::CALL_SITE_DECOMPILATION_SCHEMA_VERSION
            } else {
                DECOMPILATION_SCHEMA_VERSION
            },
            ir_schema_version: ir.schema_version,
            ssa_schema_version: ssa.schema_version,
            entry: ir.entry,
            status: DecompilationStatus::Complete,
            boundary_confidence: ir.boundary_confidence,
            coverage: Coverage {
                blocks: ir.blocks.len(),
                recorded_instructions: ir.blocks.iter().map(|block| block.instructions.len()).sum(),
                ..Coverage::default()
            },
            lines: Vec::new(),
            unknowns: Vec::new(),
            omitted_unknowns: 0,
            confidence: None,
            library_types: None,
        },
    };
    if !supports_schema(ir.schema_version)
        || ssa.schema_version != SSA_SCHEMA_VERSION
        || ssa.source_schema_version != ir.schema_version
        || ssa.status == SsaStatus::Unsupported
    {
        output.result.status = DecompilationStatus::Unsupported;
        output.result.unknown(None, "unsupported IR or SSA schema");
        return output.result;
    }
    if ssa.entry != ir.entry || ssa.status == SsaStatus::Failed {
        output.result.status = DecompilationStatus::Failed;
        output.result.unknown(
            None,
            "SSA construction failed or describes a different entry",
        );
        return output.result;
    }
    if ir.status != AnalysisStatus::Complete {
        output.result.unknown(None, "source IR coverage is partial");
    }
    if ssa.status == SsaStatus::Partial {
        output
            .result
            .unknown(None, format!("partial SSA: {:?}", ssa.issues));
    }
    if ssa.blocks.is_empty() {
        output.result.unknown(None, "SSA contains no blocks");
        return output.result;
    }

    render_blocks(ir, ssa, &mut output);
    if output.result.coverage.output_limited {
        output
            .result
            .unknown(None, "pseudocode output limit reached");
        output.result.lines.push(SourceLine {
            text: "    /* output limit reached */".to_owned(),
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens: Vec::new(),
        });
    }
    output.result
}

fn render_blocks(ir: &FunctionIr, ssa: &FunctionSsa, output: &mut Output) {
    let ssa_blocks: BTreeMap<_, _> = ssa
        .blocks
        .iter()
        .map(|block| (block.start, block))
        .collect();
    let blocks: BTreeMap<_, _> = ir.blocks.iter().map(|block| (block.start, block)).collect();
    let mut stack = stack::Resolver::new(&blocks, &ssa_blocks, ssa, ir.schema_version);
    // The structuring pass recognizes only flag and register-test branches.
    // A counted branch in any other position than a two-way block end could
    // be folded into an arm and jump past that arm's phi copies.
    let structure = if counted_branches_end_two_way_blocks(ir) {
        Structure::find(ir, &blocks, ssa, &ssa_blocks)
    } else {
        Structure::default()
    };
    let labels: BTreeSet<_> = blocks
        .keys()
        .copied()
        .filter(|start| !structure.inlined.contains(start))
        .collect();
    if !output.push(format!("function sub_{:x}() {{", ir.entry), None) {
        return;
    }
    for definition in &ssa.definitions {
        if definition.origin == DefinitionOrigin::LiveIn
            && !output.push(
                format!(
                    "    d{} = live_in({:?});",
                    definition.id, definition.variable
                ),
                None,
            )
        {
            return;
        }
    }
    if !output.push(format!("    goto L_{:x};", ir.entry), None) {
        return;
    }
    for block in &ir.blocks {
        if structure.inlined.contains(&block.start) {
            continue;
        }
        if !output.push(format!("L_{:x}:", block.start), None) {
            return;
        }
        let Some(ssa_block) = ssa_blocks.get(&block.start) else {
            output
                .result
                .unknown(Some(block.start), "block lacks SSA state");
            if !output.push("    unknown_block();".to_owned(), None) {
                return;
            }
            continue;
        };
        for &id in ssa_block
            .phis
            .iter()
            .filter(|_| !structure.lowered_phis.contains(&block.start))
        {
            let Some(DefinitionOrigin::Phi { inputs, .. }) = ssa
                .definitions
                .get(id as usize)
                .map(|definition| &definition.origin)
            else {
                output
                    .result
                    .unknown(Some(block.start), "missing SSA phi definition");
                if !output.push(format!("    d{id} = unknown_value();"), None) {
                    return;
                }
                continue;
            };
            let inputs = inputs
                .iter()
                .map(|input| {
                    let edge = input
                        .predecessor
                        .map_or_else(|| "entry".to_owned(), |pred| format!("L_{pred:x}"));
                    format!("{edge}: d{}", input.definition)
                })
                .collect::<Vec<_>>()
                .join(", ");
            if !output.push(format!("    d{id} = phi({inputs});"), None) {
                return;
            }
        }
        if let Some(natural_loop) = structure.loops.get(&block.start) {
            if !render_copies(output, "    ", &natural_loop.initialize)
                || !output.push("    while (true) {".to_owned(), None)
                || !render_instructions(
                    block,
                    ssa_block,
                    ssa,
                    &mut stack,
                    &labels,
                    output,
                    BlockEnd::LoopGuard {
                        exit_on_taken: natural_loop.exit_on_taken,
                    },
                )
            {
                return;
            }
            for address in &natural_loop.body.blocks {
                if !render_instructions(
                    blocks[address],
                    ssa_blocks[address],
                    ssa,
                    &mut stack,
                    &labels,
                    output,
                    BlockEnd::Inline,
                ) {
                    return;
                }
            }
            if !render_copies(output, "        ", &natural_loop.body.copies)
                || !output.push("    }".to_owned(), None)
                || !output.push(format!("    goto L_{:x};", natural_loop.exit), None)
            {
                return;
            }
            output.result.coverage.structured_loops += 1;
        } else if let Some(diamond) = structure.diamonds.get(&block.start) {
            if !render_instructions(
                block,
                ssa_block,
                ssa,
                &mut stack,
                &labels,
                output,
                BlockEnd::IfElse,
            ) {
                return;
            }
            for (index, arm) in diamond.arms.iter().enumerate() {
                if index == 1 && !output.push("    } else {".to_owned(), None) {
                    return;
                }
                for address in &arm.blocks {
                    if !render_instructions(
                        blocks[address],
                        ssa_blocks[address],
                        ssa,
                        &mut stack,
                        &labels,
                        output,
                        BlockEnd::Inline,
                    ) {
                        return;
                    }
                }
                if !render_copies(output, "        ", &arm.copies) {
                    return;
                }
            }
            if !output.push("    }".to_owned(), None)
                || !output.push(format!("    goto L_{:x};", diamond.join), None)
            {
                return;
            }
            output.result.coverage.structured_diamonds += 1;
        } else if !render_instructions(
            block,
            ssa_block,
            ssa,
            &mut stack,
            &labels,
            output,
            BlockEnd::Original,
        ) {
            return;
        }
    }
    output.push("}".to_owned(), None);
}

fn render_copies(output: &mut Output, indent: &str, copies: &Copies) -> bool {
    copies
        .iter()
        .all(|&(target, source)| output.push(format!("{indent}d{target} = d{source};"), None))
}

/// Whether every counted x86 branch is the last instruction of a block
/// whose recorded successors are exactly its distinct taken and
/// fallthrough targets.
fn counted_branches_end_two_way_blocks(ir: &FunctionIr) -> bool {
    ir.blocks.iter().all(|block| {
        let last = block.instructions.len().saturating_sub(1);
        block
            .instructions
            .iter()
            .enumerate()
            .all(|(index, instruction)| {
                instruction.effects.iter().all(|effect| {
                    let Effect::X86CountBranch { target, .. } = effect else {
                        return true;
                    };
                    let fallthrough = instruction.address.checked_add(u64::from(instruction.size));
                    index == last
                        && fallthrough.is_some_and(|next| {
                            next != *target
                                && block.successors.len() == 2
                                && block.successors.contains(target)
                                && block.successors.contains(&next)
                        })
                })
            })
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockEnd {
    Original,
    IfElse,
    Inline,
    LoopGuard { exit_on_taken: bool },
}

impl BlockEnd {
    fn render_condition(self, predicate: &str) -> Option<String> {
        match self {
            Self::IfElse => Some(format!("if ({predicate}) {{")),
            Self::LoopGuard {
                exit_on_taken: true,
            } => Some(format!("if ({predicate}) break;")),
            Self::LoopGuard {
                exit_on_taken: false,
            } => Some(format!("if (!({predicate})) break;")),
            _ => None,
        }
    }
}

fn render_instructions(
    block: &IrBlock,
    ssa_block: &SsaBlock,
    ssa: &FunctionSsa,
    stack: &mut stack::Resolver<'_>,
    labels: &BTreeSet<u64>,
    output: &mut Output,
    end: BlockEnd,
) -> bool {
    let indent = if matches!(end, BlockEnd::Inline | BlockEnd::LoopGuard { .. }) {
        "        "
    } else {
        "    "
    };
    let mut lines = Vec::new();
    let mut observed_stack = Vec::new();
    for (index, instruction) in block.instructions.iter().enumerate() {
        let last = index + 1 == block.instructions.len();
        let Some(binding) = ssa_block
            .instructions
            .get(index)
            .filter(|binding| binding.address == instruction.address)
        else {
            output
                .result
                .unknown(Some(instruction.address), "instruction lacks SSA bindings");
            if !output.push(format!("{indent}unknown_effects();"), Some(instruction)) {
                return false;
            }
            continue;
        };
        let mut branch = None;
        observed_stack.clear();
        let return_register = binding
            .integer_return_register
            .and_then(|id| ssa.definitions.get(id as usize));
        let vector_return_register = binding
            .vector_return_register
            .and_then(|id| ssa.definitions.get(id as usize));
        let return_memory = binding.memory_at_return.filter(|id| {
            ssa.definitions
                .get(*id as usize)
                .is_some_and(|definition| definition.variable == Variable::Memory)
        });
        for (effect_index, effect) in instruction.effects.iter().enumerate() {
            let Some(binding) = binding
                .effects
                .get(effect_index)
                .filter(|binding| binding.effect_index == effect_index)
            else {
                output
                    .result
                    .unknown(Some(instruction.address), "effect lacks SSA bindings");
                lines.push(("unknown_effects();".to_owned(), Vec::new(), None));
                continue;
            };
            let mut expression = Expression {
                ssa,
                binding,
                missing: false,
                missing_outputs: false,
            };
            let mut text = match effect {
                Effect::Write {
                    destination,
                    value,
                    zero_extend_upper,
                } => {
                    let value = expression.value(value);
                    let rhs = match destination {
                        Location::Register { slice }
                            if slice.low_bit == 0 && slice.bits == slice.root_bits() =>
                        {
                            value
                        }
                        Location::Register { slice } if *zero_extend_upper => {
                            format!("zext{}({value})", slice.root_bits())
                        }
                        Location::Register { slice } => {
                            let old = expression.register(slice);
                            format!(
                                "insert_bits({old}, {}, {}, {value})",
                                slice.low_bit, slice.bits
                            )
                        }
                        Location::Memory { address, bits } => {
                            let memory = expression.read(&Variable::Memory);
                            format!(
                                "store{bits}({memory}, {}, {value})",
                                expression.address(address)
                            )
                        }
                    };
                    assignment(binding, rhs)
                }
                Effect::StorePair {
                    address,
                    element_bits,
                    first,
                    second,
                } => {
                    let memory = expression.read(&Variable::Memory);
                    let address = expression.address(address);
                    let first = expression.value(first);
                    let second = expression.value(second);
                    assignment(
                        binding,
                        format!("store_pair{element_bits}({memory}, {address}, {first}, {second})"),
                    )
                }
                Effect::StoreMemoryLanes {
                    address,
                    register_bits,
                    lane_bits,
                    values,
                } => {
                    use std::fmt::Write as _;

                    let memory = expression.read(&Variable::Memory);
                    let address = expression.address(address);
                    let mut rhs =
                        format!("store_lanes{register_bits}x{lane_bits}({memory}, {address}");
                    for value in values {
                        let _ = write!(rhs, ", {}", expression.value(value));
                    }
                    rhs.push(')');
                    assignment(binding, rhs)
                }
                Effect::SpuLocalStoreQuadword {
                    address,
                    lanes,
                    store,
                } => {
                    let memory = expression.read(&Variable::Memory);
                    let address = expression.value(address);
                    if *store {
                        let words = lanes.each_ref().map(|lane| expression.register(lane));
                        assignment(
                            binding,
                            format!(
                                "spu_store_quadword({memory}, {address}, {}, {}, {}, {})",
                                words[0], words[1], words[2], words[3]
                            ),
                        )
                    } else {
                        match binding.writes.as_slice() {
                            [a, b, c, d] => {
                                format!(
                                    "(d{a}, d{b}, d{c}, d{d}) = spu_load_quadword({memory}, {address});"
                                )
                            }
                            _ => format!("observe_effect(spu_load_quadword({memory}, {address}));"),
                        }
                    }
                }
                Effect::R5900Quadword {
                    address,
                    register,
                    store,
                } => {
                    let memory = expression.read(&Variable::Memory);
                    let address = expression.value(address);
                    if *store {
                        let value = if *register == 0 {
                            "0".to_owned()
                        } else {
                            expression.slice(&crate::ir::r5900_gpr_slice(*register, 128))
                        };
                        assignment(binding, format!("store128({memory}, {address}, {value})"))
                    } else {
                        assignment(binding, format!("load128({memory}, {address})"))
                    }
                }
                Effect::R5900Float { op, sources, .. } => {
                    let args: Vec<String> = sources.iter().map(|s| expression.value(s)).collect();
                    assignment(binding, format!("r5900_{}({})", op.name(), args.join(", ")))
                }
                Effect::R5900Vector {
                    op,
                    mask,
                    destination,
                    sources,
                } => {
                    let mut args: Vec<String> =
                        sources.iter().map(|s| expression.value(s)).collect();
                    if *mask != 15 {
                        args.push(expression.slice(destination));
                    }
                    assignment(
                        binding,
                        format!("r5900_v{}_{mask:x}({})", op.name(), args.join(", ")),
                    )
                }
                Effect::R5900System {
                    op,
                    immediate,
                    source,
                } => {
                    let mut args: Vec<String> =
                        source.iter().map(|s| expression.value(s)).collect();
                    args.extend(op.argument_registers(*immediate).iter().map(|root| {
                        expression.read(&Variable::Register {
                            root: (*root).into(),
                        })
                    }));
                    format!("{}({});", op.intrinsic(*immediate), args.join(", "))
                }
                Effect::R5900Unaligned {
                    op,
                    address,
                    register,
                } => {
                    let memory = expression.read(&Variable::Memory);
                    let address = expression.address(address);
                    let value = if *register == 0 {
                        "0".to_owned()
                    } else {
                        expression.slice(&crate::ir::r5900_gpr_slice(*register, 64))
                    };
                    assignment(
                        binding,
                        format!("r5900_{}({memory}, {address}, {value})", op.name()),
                    )
                }
                Effect::StoreAligned {
                    address,
                    bits,
                    value,
                } => {
                    let memory = expression.read(&Variable::Memory);
                    let address = expression.address(address);
                    let value = expression.value(value);
                    assignment(
                        binding,
                        format!("store_aligned{bits}({memory}, {address}, {value})"),
                    )
                }
                Effect::StoreWords32 { address, values } => {
                    use std::fmt::Write as _;

                    let memory = expression.read(&Variable::Memory);
                    let address = expression.address(address);
                    let mut rhs = format!("store_words32({memory}, {address}");
                    for value in values {
                        let _ = write!(rhs, ", {}", expression.value(value));
                    }
                    rhs.push(')');
                    assignment(binding, rhs)
                }
                Effect::DiscardLoad { address, bits } => {
                    let memory = expression.read(&Variable::Memory);
                    format!(
                        "discard(load{bits}({memory}, {}));",
                        expression.address(address)
                    )
                }
                Effect::Flags {
                    op,
                    rule,
                    left,
                    right,
                    bits,
                }
                | Effect::Arm32GuardedFlags {
                    op,
                    rule,
                    left,
                    right,
                    bits,
                    ..
                } => {
                    let intrinsic = match rule {
                        FlagRule::Aarch64Add => "aarch64_add_nzcv",
                        FlagRule::Aarch64Subtract => "aarch64_sub_nzcv",
                        FlagRule::Aarch64AddCarry => "aarch64_adc_nzcv",
                        FlagRule::Aarch64SubtractCarry => "aarch64_sbc_nzcv",
                        FlagRule::Aarch64Logic => "aarch64_logic_nzcv",
                        FlagRule::Arm32Add => "arm32_add_nzcv",
                        FlagRule::Arm32Subtract => "arm32_sub_nzcv",
                        FlagRule::Arm32LogicKeepCv => "arm32_logic_keep_cv",
                        FlagRule::Arm32LogicClearC => "arm32_logic_clear_c",
                        FlagRule::Arm32LogicSetC => "arm32_logic_set_c",
                        FlagRule::Arm32ShiftCarry => "arm32_shift_carry",
                        FlagRule::X86Add => "x86_add_flags",
                        FlagRule::X86Subtract => "x86_sub_flags",
                        FlagRule::X86AddCarry => "x86_adc_flags",
                        FlagRule::X86SubtractBorrow => "x86_sbb_flags",
                        FlagRule::X86Logic => "x86_logic_flags",
                        FlagRule::X86Increment => "x86_inc_flags",
                        FlagRule::X86Decrement => "x86_dec_flags",
                        FlagRule::X86Shift => "x86_shift_flags",
                        FlagRule::X86SignedMultiply => "x86_imul_flags",
                        FlagRule::X86Rotate => "x86_rotate_flags",
                        FlagRule::X86Andn => "x86_andn_flags",
                        FlagRule::X86Blsi => "x86_blsi_flags",
                        FlagRule::X86Blsr => "x86_blsr_flags",
                        FlagRule::X86Blsmsk => "x86_blsmsk_flags",
                        FlagRule::X86Bextr => "x86_bextr_flags",
                        FlagRule::X86Bzhi => "x86_bzhi_flags",
                        FlagRule::X86StoreAh => "x86_sahf_flags",
                    };
                    let lhs = expression.value(left);
                    let rhs = expression.value(right);
                    let arguments = if rule.reads_previous() {
                        let flags = if rule.uses_nzcv() {
                            Variable::Nzcv
                        } else {
                            Variable::Flags
                        };
                        let prior = expression.read(&flags);
                        format!("{bits}, {op:?}, {lhs}, {rhs}, {prior}")
                    } else {
                        format!("{bits}, {op:?}, {lhs}, {rhs}")
                    };
                    let computed = format!("{intrinsic}({arguments})");
                    if let Effect::Arm32GuardedFlags { condition, .. } = effect {
                        let prior = expression.read(&Variable::Nzcv);
                        assignment(
                            binding,
                            format!("arm32_condition({condition}, {prior}) ? {computed} : {prior}"),
                        )
                    } else {
                        assignment(binding, computed)
                    }
                }
                Effect::X86Divide {
                    divisor,
                    bits,
                    signed,
                } => match expression.x86_divide(divisor, *bits, *signed) {
                    Some(text) => text,
                    None => {
                        output.result.unknown(
                            Some(instruction.address),
                            "divide result lacks SSA bindings or has an unsupported width",
                        );
                        "unknown_effects();".to_owned()
                    }
                },
                Effect::X86BitTest {
                    target,
                    index,
                    update,
                    bits,
                } => expression.x86_bit_test(target, index, *update, *bits),
                Effect::X86BitCount {
                    op,
                    destination,
                    source,
                } => expression.x86_bit_count(*op, destination, source),
                // IR schema 33 only, which no legacy profile lifts.
                Effect::X86Float { .. } => {
                    output.result.unknown(
                        Some(instruction.address),
                        "x86 floating-point effects are outside the legacy renderer",
                    );
                    "unknown_effects();".to_owned()
                }
                Effect::X86WideMultiply {
                    multiplier,
                    bits,
                    signed,
                } => expression.x86_multiply(multiplier, *bits, *signed),
                Effect::X86Endbranch => "x86_endbranch64();".to_owned(),
                Effect::Aarch64Float {
                    op,
                    bits,
                    operands,
                    merge_from,
                    ..
                } => {
                    let system_register = |root: &str| Variable::Register { root: root.into() };
                    let mut args: Vec<_> = operands
                        .iter()
                        .map(|operand| expression.value(operand))
                        .collect();
                    args.push(format!(
                        "fpcr={}",
                        expression.read(&system_register("fpcr"))
                    ));
                    if op.updates_fpsr() {
                        args.push(format!(
                            "fpsr={}",
                            expression.read(&system_register("fpsr"))
                        ));
                    }
                    if let Some(merge) = merge_from {
                        args.push(format!("merge={}", expression.register(merge)));
                    }
                    let rhs = format!("a64_{}_f{bits}({})", op.mnemonic(), args.join(", "));
                    expression.float_result(binding, &rhs, op.updates_fpsr())
                }
                Effect::Aarch64VectorFloat {
                    op,
                    bits,
                    lane_bits,
                    operands,
                    destination,
                } => {
                    let mut args: Vec<_> = operands
                        .iter()
                        .map(|operand| expression.slice(operand))
                        .collect();
                    let system_register = |root: &str| Variable::Register { root: root.into() };
                    args.push(format!(
                        "fpcr={}",
                        expression.read(&system_register("fpcr"))
                    ));
                    if op.updates_fpsr() {
                        args.push(format!(
                            "fpsr={}",
                            expression.read(&system_register("fpsr"))
                        ));
                    }
                    if matches!(op, Aarch64VectorFloatOp::NarrowConvert { upper: true }) {
                        let low = RegisterSlice {
                            bits: 64,
                            ..destination.clone()
                        };
                        args.push(format!("preserve_low={}", expression.slice(&low)));
                    }
                    let rhs = format!(
                        "a64_{}_v{bits}_lane{lane_bits}({})",
                        op.mnemonic(),
                        args.join(", ")
                    );
                    expression.float_result(binding, &rhs, op.updates_fpsr())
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
                    let rounding = op.to_integer_rounding();
                    let integer = if op.is_signed() { 'i' } else { 'u' };
                    let name = match rounding {
                        Some(_) => format!("a64_f{floating_bits}_to_{integer}{integer_bits}_xreg"),
                        None => format!("a64_{integer}{integer_bits}_to_f{floating_bits}"),
                    };
                    let round = rounding.map_or("fpcr", |mode| mode.name());
                    let source = expression.value(source);
                    let fpcr = expression.read(&Variable::Register {
                        root: "fpcr".into(),
                    });
                    let fpsr = expression.read(&Variable::Register {
                        root: "fpsr".into(),
                    });
                    let merge = merge_from.as_ref().map_or_else(String::new, |slice| {
                        format!(", merge={}", expression.register(slice))
                    });
                    let rhs = format!(
                        "{name}({source}, frac={fractional_bits}, round={round}, fpcr={fpcr}, fpsr={fpsr}{merge})"
                    );
                    match binding.writes.as_slice() {
                        [result, fpsr] if destination.is_some() => {
                            format!("(d{result}, d{fpsr}) = {rhs};")
                        }
                        [fpsr] if destination.is_none() => format!("(_, d{fpsr}) = {rhs};"),
                        _ => {
                            expression.missing_outputs = true;
                            "unknown_effects();".to_owned()
                        }
                    }
                }
                Effect::PowerFloat {
                    op,
                    single,
                    operands,
                    destination,
                    duplicate_ps1,
                    ..
                } => {
                    let args: Vec<_> = operands
                        .iter()
                        .map(|operand| expression.value(operand))
                        .collect();
                    let name = format!("ppc_{}", op.mnemonic(*single));
                    match destination {
                        Some(Location::Memory { address, .. }) => {
                            let memory = expression.read(&Variable::Memory);
                            let addr = expression.address(address);
                            assignment(
                                binding,
                                format!("{name}({memory}, {addr}, {})", args.join(", ")),
                            )
                        }
                        _ => {
                            let rhs = format!("{name}({})", args.join(", "));
                            match binding.writes.as_slice() {
                                [single_write] => format!("d{single_write} = {rhs};"),
                                [ps0, ps1] if *duplicate_ps1 => {
                                    format!("(d{ps0}, d{ps1}) = {rhs};")
                                }
                                [lt, gt, eq, so] if op.is_comparison() => {
                                    format!("(d{lt}, d{gt}, d{eq}, d{so}) = {rhs};")
                                }
                                _ => {
                                    expression.missing_outputs = true;
                                    "unknown_effects();".to_owned()
                                }
                            }
                        }
                    }
                }
                Effect::Aarch64Bti { target } => match target {
                    Aarch64BtiTarget::None => "a64_bti();",
                    Aarch64BtiTarget::Call => "a64_bti_c();",
                    Aarch64BtiTarget::Jump => "a64_bti_j();",
                    Aarch64BtiTarget::CallOrJump => "a64_bti_jc();",
                }
                .to_owned(),
                Effect::Branch { target, condition } => {
                    if let Some(condition) = condition {
                        branch = match target {
                            ControlTarget::Direct { address } => Some(*address),
                            ControlTarget::Indirect { .. } => None,
                        };
                        let flags = expression.read(&Variable::Flags);
                        let predicate = format!("x86_condition({condition:?}, {flags})");
                        if last && let Some(text) = end.render_condition(&predicate) {
                            text
                        } else {
                            let edge =
                                transfer(target, &[], labels, &mut expression, instruction, output);
                            format!("if ({predicate}) {edge}")
                        }
                    } else if last
                        && end == BlockEnd::Inline
                        && matches!(target, ControlTarget::Direct { .. })
                    {
                        format!("/* continue to {} */", expression.target(target))
                    } else {
                        let successors = if last { &block.successors[..] } else { &[] };
                        transfer(
                            target,
                            successors,
                            labels,
                            &mut expression,
                            instruction,
                            output,
                        )
                    }
                }
                Effect::Aarch64Branch { target, condition } => {
                    branch = Some(*target);
                    let predicate = match condition {
                        Aarch64Condition::Nzcv { code } => format!(
                            "aarch64_condition({code}, {})",
                            expression.read(&Variable::Nzcv)
                        ),
                        Aarch64Condition::Zero { value, negate } => {
                            let comparison = if *negate { "!=" } else { "==" };
                            format!("{} {comparison} 0", expression.value(value))
                        }
                        Aarch64Condition::Bit { value, bit, set } => {
                            format!(
                                "bit({}, {bit}) == {}",
                                expression.value(value),
                                u8::from(*set)
                            )
                        }
                    };
                    if last && let Some(text) = end.render_condition(&predicate) {
                        text
                    } else {
                        let edge = direct_transfer(*target, labels, instruction, output);
                        format!("if ({predicate}) {edge}")
                    }
                }
                Effect::Arm32Branch { target, condition } => {
                    branch = Some(*target);
                    let predicate = match condition {
                        Arm32Condition::Nzcv { code } => format!(
                            "arm32_condition({code}, {})",
                            expression.read(&Variable::Nzcv)
                        ),
                        Arm32Condition::Zero { value, negate } => {
                            let comparison = if *negate { "!=" } else { "==" };
                            format!("{} {comparison} 0", expression.value(value))
                        }
                    };
                    if last && let Some(text) = end.render_condition(&predicate) {
                        text
                    } else {
                        let edge = direct_transfer(*target, labels, instruction, output);
                        format!("if ({predicate}) {edge}")
                    }
                }
                Effect::MipsDelaySlot { transfer_address } => {
                    format!("/* delay slot of transfer at 0x{transfer_address:x} */")
                }
                Effect::MipsBranch {
                    target,
                    predicate,
                    left,
                    right,
                }
                | Effect::RiscvBranch {
                    target,
                    predicate,
                    left,
                    right,
                } => {
                    branch = Some(*target);
                    let predicate = format!(
                        "{} {} {}",
                        expression.value(left),
                        predicate.spelling(),
                        expression.value(right)
                    );
                    if last && let Some(text) = end.render_condition(&predicate) {
                        text
                    } else {
                        let edge = direct_transfer(*target, labels, instruction, output);
                        format!("if ({predicate}) {edge}")
                    }
                }
                Effect::Call { target } => format!("call({});", expression.target(target)),
                Effect::AbiCall {
                    target,
                    convention,
                    link_address,
                    go_evidence,
                } => {
                    output.result.unknown(
                        Some(instruction.address),
                        "call signature, target effects, and return behavior remain unknown",
                    );
                    let target = expression.target(target);
                    let call = if *convention == CallConvention::GoUnresolved {
                        format!("call({target}); /* Go calling convention unresolved */")
                    } else if *convention == CallConvention::GoStackI386
                        && let Some(proof) = go_evidence
                            .as_ref()
                            .and_then(|evidence| evidence.stack_callee.as_ref())
                    {
                        format!(
                            "call({target}); /* inferred Go i386 stack ABI, {} argument/result bytes */",
                            proof.args_size
                        )
                    } else {
                        format!("call({target}); /* inferred {} ABI */", convention.name())
                    };
                    if *convention == CallConvention::GoInternalArm64
                        && let Some(link_address) = link_address
                    {
                        match binding.writes.as_slice() {
                            [link] => {
                                format!("{call} d{link} = u64(0x{link_address:x}); /* x30 link */")
                            }
                            _ => format!("{call} {}", expression.unknown_outputs()),
                        }
                    } else {
                        call
                    }
                }
                Effect::Return { stack_pop_bytes } => render_return(
                    format!("return_to_caller({stack_pop_bytes});"),
                    return_register,
                    None,
                    return_memory,
                ),
                Effect::RegisterReturn { target } => render_return(
                    format!("return_to_address({});", expression.value(target)),
                    return_register,
                    vector_return_register,
                    return_memory,
                ),
                Effect::MipsReturn { target } => render_return(
                    format!("mips_return_to_address({});", expression.value(target)),
                    return_register,
                    None,
                    return_memory,
                ),
                Effect::Arm32Return { target } => render_return(
                    format!("arm32_return_to_address({});", expression.value(target)),
                    return_register,
                    None,
                    return_memory,
                ),
                Effect::Nop => "/* nop */".to_owned(),
                Effect::Opaque { reason } => {
                    output.result.unknown(Some(instruction.address), reason);
                    format!("unknown_effects({reason:?});")
                }
                Effect::X86Lock => "/* lock: atomic read-modify-write */".to_owned(),
                Effect::X86FlagUpdate { flag, update } => {
                    let update = match update {
                        X86BitUpdate::Set => "set",
                        X86BitUpdate::Reset => "clear",
                        X86BitUpdate::Complement => "complement",
                    };
                    let (flag, variable) = match flag {
                        X86Flag::Carry => ("carry", Variable::Flags),
                        X86Flag::Direction => ("direction", Variable::DirectionFlag),
                    };
                    let prior = expression.read(&variable);
                    assignment(binding, format!("x86_{update}_{flag}({prior})"))
                }
                Effect::X86LoadAh => {
                    let rax = expression.read(&Variable::Register { root: "rax".into() });
                    let flags = expression.read(&Variable::Flags);
                    assignment(
                        binding,
                        format!("insert_bits({rax}, 8, 8, x86_lahf({flags}))"),
                    )
                }
                Effect::X86RotateCarry {
                    destination,
                    count,
                    left,
                    bits,
                } => {
                    let name = if *left { "rcl" } else { "rcr" };
                    let count = expression.value(count);
                    let flags = expression.read(&Variable::Flags);
                    let (kind, target) = expression.x86_target(destination);
                    expression.x86_outputs(
                        2,
                        format!("x86_{name}{kind}{bits}({target}, {count}, {flags})"),
                    )
                }
                Effect::X86DoubleShift {
                    destination,
                    source,
                    count,
                    left,
                    bits,
                } => {
                    let name = if *left { "shld" } else { "shrd" };
                    let source = expression.value(source);
                    let count = expression.value(count);
                    let flags = expression.read(&Variable::Flags);
                    let (kind, target) = expression.x86_target(destination);
                    expression.x86_outputs(
                        2,
                        format!("x86_{name}{kind}{bits}({target}, {source}, {count}, {flags})"),
                    )
                }
                Effect::X86CompareExchange {
                    destination,
                    source,
                    bits,
                } => {
                    // Outputs are the destination, RAX and the flags; a
                    // destination in RAX shares the accumulator's output.
                    let outputs = if matches!(destination, Location::Register { slice } if slice.root == "rax")
                    {
                        2
                    } else {
                        3
                    };
                    let source = expression.value(source);
                    let rax = expression.read(&Variable::Register { root: "rax".into() });
                    let (kind, target) = expression.x86_target(destination);
                    expression.x86_outputs(
                        outputs,
                        format!("x86_cmpxchg{kind}{bits}({target}, {rax}, {source})"),
                    )
                }
                Effect::X86CountBranch {
                    target,
                    counter,
                    decrement,
                    zero_flag,
                } => {
                    branch = Some(*target);
                    let value = expression.slice(counter);
                    let bits = counter.bits;
                    let mut predicate = if *decrement {
                        format!("u{bits}({value} - 1) != 0")
                    } else {
                        format!("{value} == 0")
                    };
                    if let Some(zero) = zero_flag {
                        let code = if *zero { "e" } else { "ne" };
                        let flags = expression.read(&Variable::Flags);
                        predicate = format!("{predicate} && x86_condition({code:?}, {flags})");
                    }
                    if last && let Some(text) = end.render_condition(&predicate) {
                        text
                    } else {
                        let edge = direct_transfer(*target, labels, instruction, output);
                        format!("if ({predicate}) {edge}")
                    }
                }
                Effect::X86String {
                    op,
                    element_bits,
                    repeat,
                } => expression.x86_string(*op, *element_bits, *repeat),
                Effect::X86System { op } => match op {
                    X86SystemOp::Syscall => {
                        output.result.unknown(
                            Some(instruction.address),
                            "system call effects are defined by the operating system",
                        );
                        let number = expression.read(&Variable::Register { root: "rax".into() });
                        format!("x86_syscall({number});")
                    }
                    X86SystemOp::Breakpoint => "x86_breakpoint_trap();".to_owned(),
                    X86SystemOp::UndefinedOpcode => "x86_undefined_opcode_trap();".to_owned(),
                    X86SystemOp::Halt => "x86_halt();".to_owned(),
                    X86SystemOp::Cpuid => {
                        let leaf = expression.read(&Variable::Register { root: "rax".into() });
                        let subleaf = expression.read(&Variable::Register { root: "rcx".into() });
                        expression.x86_outputs(
                            4,
                            format!(
                                "x86_cpuid(extract_bits({leaf}, 0, 32), extract_bits({subleaf}, 0, 32))"
                            ),
                        )
                    }
                    X86SystemOp::Rdtsc => expression.x86_outputs(2, "x86_rdtsc()".to_owned()),
                    // IR schema 33 only, which the legacy renderer never reads.
                    X86SystemOp::FastFail
                    | X86SystemOp::WindowsSystemCall
                    | X86SystemOp::LinuxSystemCall => {
                        output.result.unknown(
                            Some(instruction.address),
                            "IR schema 33 effect outside the legacy renderer",
                        );
                        "unknown_effects();".to_owned()
                    }
                },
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
                | Effect::Arm32Float { .. } => {
                    output.result.unknown(
                        Some(instruction.address),
                        "IR schema 33 effect outside the legacy renderer",
                    );
                    "unknown_effects();".to_owned()
                }
                Effect::BoundedOpaque {
                    reason,
                    registers,
                    segment_bases,
                    flags,
                    direction_flag,
                    memory,
                } => {
                    output.result.unknown(Some(instruction.address), reason);
                    let mut scope = registers.clone();
                    scope.extend(
                        segment_bases
                            .iter()
                            .map(|segment| format!("{segment}_base")),
                    );
                    if *flags {
                        scope.push("flags".to_owned());
                    }
                    if *direction_flag {
                        scope.push("direction flag".to_owned());
                    }
                    if *memory {
                        scope.push("memory".to_owned());
                    }
                    let scope = if scope.is_empty() {
                        "no tracked state".to_owned()
                    } else {
                        scope.join(", ")
                    };
                    format!("unknown_effects({reason:?}); /* may write: {scope} */")
                }
            };
            if let Some(import) = &instruction.pe_import
                && matches!(
                    effect,
                    Effect::Call { .. } | Effect::AbiCall { .. } | Effect::Branch { .. }
                )
            {
                text.push_str(&import_annotation(&import.target));
            }
            if expression.missing {
                output
                    .result
                    .unknown(Some(instruction.address), "missing SSA read definition");
            }
            if expression.missing_outputs {
                output
                    .result
                    .unknown(Some(instruction.address), "missing SSA output definitions");
            }
            let mut accesses = stack.accesses(effect, binding);
            // A flag effect can reuse the same memory operand as a write.
            accesses.retain(|access| {
                if observed_stack.contains(access) {
                    return false;
                }
                observed_stack.push(*access);
                true
            });
            let call_site = if output.call_site_evidence {
                match effect {
                    Effect::Call { target } | Effect::AbiCall { target, .. } => {
                        let transfer = if let Some(Effect::MipsDelaySlot { transfer_address }) =
                            instruction.effects.first()
                        {
                            index
                                .checked_sub(1)
                                .and_then(|previous| block.instructions.get(previous))
                                .filter(|previous| {
                                    previous.address == *transfer_address
                                        && transfer_address.checked_add(4)
                                            == Some(instruction.address)
                                })
                        } else {
                            Some(instruction)
                        };
                        transfer.map(|transfer| {
                            evidence_from_instruction(
                                transfer,
                                matches!(target, ControlTarget::Indirect { .. }),
                                false,
                            )
                        })
                    }
                    _ => None,
                }
            } else {
                None
            };
            lines.push((text, accesses, call_site));
        }
        for id in &binding.clobbers {
            let preserved_low64 =
                ssa.definitions
                    .get(*id as usize)
                    .and_then(|definition| match &definition.origin {
                        DefinitionOrigin::Unknown {
                            preserved_low64_from,
                            ..
                        } => *preserved_low64_from,
                        _ => None,
                    });
            let line = if let Some(previous) = preserved_low64 {
                format!(
                    "d{id} = insert_bits(unknown_value(), 0, 64, extract_bits(d{previous}, 0, 64));"
                )
            } else {
                format!("d{id} = unknown_value();")
            };
            lines.push((line, Vec::new(), None));
        }
        if lines.is_empty() {
            output.result.unknown(
                Some(instruction.address),
                "instruction has no recorded effects",
            );
            lines.push(("unknown_effects();".to_owned(), Vec::new(), None));
        }
        if last && end == BlockEnd::Original {
            let continuation = continuation(instruction, branch, &block.successors, labels, output);
            lines.extend(continuation.map(|text| (text, Vec::new(), None)));
        }
        for (line, accesses, call_site) in lines.drain(..) {
            if !output.push_with_stack(
                format!("{indent}{line}"),
                Some(instruction),
                accesses,
                call_site,
            ) {
                return false;
            }
        }
        let coverage = &mut output.result.coverage;
        coverage.rendered_instructions += 1;
        match instruction.status {
            LiftStatus::Exact => coverage.rendered_exact += 1,
            LiftStatus::Partial => coverage.rendered_partial += 1,
            LiftStatus::Opaque => coverage.rendered_opaque += 1,
        }
    }
    true
}

fn assignment(binding: &EffectBindings, rhs: String) -> String {
    match binding.writes.as_slice() {
        [id] => format!("d{id} = {rhs};"),
        _ => format!("observe_effect({rhs});"),
    }
}

fn import_annotation(target: &PeImportTarget) -> String {
    let table = match target.table {
        PeImportTable::Ordinary => "PE import",
        PeImportTable::DelayLoad => "PE delay import",
        PeImportTable::NeRelocation => {
            let symbol = match (&target.name, target.ordinal) {
                (Some(name), _) => name.text.clone(),
                (None, Some(ordinal)) => ordinal.to_string(),
                (None, None) => "?".to_owned(),
            };
            let separator = if target.name.is_some() { "!" } else { "." };
            let label = format!("{}{separator}{symbol}", target.library.text).replace("*/", "* /");
            return format!(
                " /* NE import {label:?} via relocated far pointer 0x{:x} */",
                target.slot_address
            );
        }
    };
    let symbol = match (&target.name, target.ordinal) {
        (Some(name), _) => name.text.clone(),
        (None, Some(ordinal)) => format!("#{ordinal}"),
        (None, None) => "?".to_owned(),
    };
    let label = format!("{}!{symbol}", target.library.text).replace("*/", "* /");
    format!(
        " /* {table} {label:?} via IAT 0x{:x} */",
        target.slot_address
    )
}

fn render_return(
    mut text: String,
    register: Option<&crate::ssa::Definition>,
    vector: Option<&crate::ssa::Definition>,
    memory: Option<crate::ssa::DefinitionId>,
) -> String {
    use std::fmt::Write as _;

    for definition in register.into_iter().chain(vector) {
        if let Variable::Register { root } = &definition.variable {
            let id = definition.id;
            let _ = write!(text, " /* {root} = d{id} at return */");
        }
    }
    if let Some(id) = memory {
        let _ = write!(text, " /* memory = d{id} at return */");
    }
    text
}

fn transfer(
    target: &ControlTarget,
    successors: &[u64],
    labels: &BTreeSet<u64>,
    expression: &mut Expression<'_>,
    instruction: &InstructionIr,
    output: &mut Output,
) -> String {
    match target {
        ControlTarget::Direct { address } => direct_transfer(*address, labels, instruction, output),
        ControlTarget::Indirect { value } => {
            let target = expression.value(value);
            if successors.is_empty() || !successors.iter().all(|target| labels.contains(target)) {
                output.result.unknown(
                    Some(instruction.address),
                    "indirect branch destination is unresolved",
                );
                return format!("jump_indirect({target});");
            }
            let targets = successors
                .iter()
                .map(|address| format!("L_{address:x}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("jump_indirect({target}); /* inferred destinations: {targets} */")
        }
    }
}

fn direct_transfer(
    target: u64,
    labels: &BTreeSet<u64>,
    instruction: &InstructionIr,
    output: &mut Output,
) -> String {
    if labels.contains(&target) {
        format!("goto L_{target:x};")
    } else {
        output.result.unknown(
            Some(instruction.address),
            format!("target 0x{target:x} lacks a recovered block"),
        );
        format!("jump_unrecovered(0x{target:x});")
    }
}

fn continuation(
    instruction: &InstructionIr,
    conditional_target: Option<u64>,
    successors: &[u64],
    labels: &BTreeSet<u64>,
    output: &mut Output,
) -> Option<String> {
    if instruction.effects.iter().any(|effect| {
        matches!(
            effect,
            Effect::Branch {
                condition: None,
                ..
            } | Effect::Return { .. }
                | Effect::RegisterReturn { .. }
                | Effect::Arm32Return { .. }
                | Effect::MipsReturn { .. }
                | Effect::X86System {
                    op: X86SystemOp::UndefinedOpcode
                }
        ) || (successors.is_empty()
            && matches!(
                effect,
                Effect::X86System {
                    op: X86SystemOp::Breakpoint | X86SystemOp::Halt
                }
            ))
    }) {
        // An invalid-opcode trap never continues. A breakpoint or halt
        // without a recorded successor ends the recovered path.
        return None;
    }
    let fallthrough = instruction.address.checked_add(u64::from(instruction.size));
    // A conditional branch can have identical taken and fallthrough targets.
    if let Some(next) = fallthrough.filter(|next| successors.contains(next))
        && successors
            .iter()
            .all(|edge| Some(*edge) == conditional_target || *edge == next)
    {
        if instruction.status == LiftStatus::Opaque {
            return Some(format!("observed_successor(0x{next:x});"));
        }
        return Some(direct_transfer(next, labels, instruction, output));
    }
    output.result.unknown(
        Some(instruction.address),
        "block continuation is unresolved",
    );
    Some(format!("unknown_continuation({successors:#x?});"))
}

struct Expression<'a> {
    ssa: &'a FunctionSsa,
    binding: &'a EffectBindings,
    missing: bool,
    missing_outputs: bool,
}

impl Expression<'_> {
    fn float_result(&mut self, binding: &EffectBindings, rhs: &str, updates_fpsr: bool) -> String {
        match (binding.writes.as_slice(), updates_fpsr) {
            ([result, fpsr], true) => format!("(d{result}, d{fpsr}) = {rhs};"),
            ([result], false) => format!("d{result} = {rhs};"),
            _ => {
                self.missing_outputs = true;
                "unknown_effects();".to_owned()
            }
        }
    }

    fn x86_bit_test(
        &mut self,
        target: &Location,
        index: &Value,
        update: Option<X86BitUpdate>,
        bits: u16,
    ) -> String {
        let name = match update {
            None => "bt",
            Some(X86BitUpdate::Set) => "bts",
            Some(X86BitUpdate::Reset) => "btr",
            Some(X86BitUpdate::Complement) => "btc",
        };
        let index = self.value(index);
        let prior_flags = self.read(&Variable::Flags);
        let rhs = match target {
            Location::Register { slice } => {
                let root = self.register(slice);
                format!("x86_{name}{bits}({root}, {index}, {prior_flags})")
            }
            Location::Memory { address, .. } => {
                let memory = self.read(&Variable::Memory);
                let address = self.address(address);
                if update.is_some() {
                    format!("x86_{name}_mem{bits}({memory}, {address}, {index}, {prior_flags})")
                } else {
                    format!(
                        "x86_{name}{bits}(load{bits}({memory}, {address}), {index}, {prior_flags})"
                    )
                }
            }
        };
        match (update, self.binding.writes.as_slice()) {
            (None, [flags]) => format!("d{flags} = {rhs};"),
            (Some(_), [target, flags]) => format!("(d{target}, d{flags}) = {rhs};"),
            _ => self.unknown_outputs(),
        }
    }

    fn x86_bit_count(
        &mut self,
        op: X86BitCountOp,
        destination: &RegisterSlice,
        source: &Value,
    ) -> String {
        let [target, flags] = self.binding.writes.as_slice() else {
            return self.unknown_outputs();
        };
        let name = match op {
            X86BitCountOp::ForwardScan => "bsf",
            X86BitCountOp::ReverseScan => "bsr",
            X86BitCountOp::Population => "popcnt",
            X86BitCountOp::LeadingZeros => "lzcnt",
            X86BitCountOp::TrailingZeros => "tzcnt",
        };
        let bits = destination.bits;
        let source = self.value(source);
        let args = if bits == 16 {
            format!("{source}, {}", self.register(destination))
        } else {
            source
        };
        let result = format!("(d{target}, d{flags}) = x86_{name}{bits}({args});");
        if matches!(op, X86BitCountOp::ForwardScan | X86BitCountOp::ReverseScan) {
            format!("{result} /* Destination is undefined for a zero source. */")
        } else {
            result
        }
    }

    fn x86_multiply(&mut self, multiplier: &Value, bits: u16, signed: bool) -> String {
        let results = match (bits, self.binding.writes.as_slice()) {
            (8, [rax, flags]) => format!("d{rax}, d{flags}"),
            (16 | 32 | 64, [rax, rdx, flags]) => format!("d{rax}, d{rdx}, d{flags}"),
            _ => return self.unknown_outputs(),
        };
        let rax = self.read(&Variable::Register { root: "rax".into() });
        let multiplier = self.value(multiplier);
        let args = if bits == 16 {
            let rdx = self.read(&Variable::Register { root: "rdx".into() });
            format!("{rax}, {rdx}, {multiplier}")
        } else {
            format!("{rax}, {multiplier}")
        };
        let sign = if signed { 'S' } else { 'U' };
        format!("({results}) = x86_multiply{sign}{bits}({args});")
    }

    /// A register root with its slice offset, or the memory state with an
    /// address, for an x86 effect that updates its destination in place.
    fn x86_target(&mut self, target: &Location) -> (&'static str, String) {
        match target {
            Location::Register { slice } => {
                ("", format!("{}, {}", self.register(slice), slice.low_bit))
            }
            Location::Memory { address, .. } => {
                let memory = self.read(&Variable::Memory);
                ("_mem", format!("{memory}, {}", self.address(address)))
            }
        }
    }

    /// Assign every written definition of the effect from one intrinsic.
    fn x86_outputs(&mut self, expected: usize, rhs: String) -> String {
        match self.binding.writes.as_slice() {
            writes if writes.len() != expected => self.unknown_outputs(),
            [] => format!("{rhs};"),
            [id] => format!("d{id} = {rhs};"),
            writes => {
                let outputs = writes
                    .iter()
                    .map(|id| format!("d{id}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("({outputs}) = {rhs};")
            }
        }
    }

    /// Arguments are memory, then RSI, RDI, RCX and RAX when used, then the
    /// direction flag and, for a compare, the incoming arithmetic flags.
    /// Outputs follow the same register order, then memory and flags.
    fn x86_string(&mut self, op: X86StringOp, bits: u16, repeat: X86Repeat) -> String {
        let register = |root: &str| Variable::Register { root: root.into() };
        let mut arguments = vec![self.read(&Variable::Memory)];
        let mut outputs = 0;
        if op.reads_source_index() {
            arguments.push(self.read(&register("rsi")));
            outputs += 1;
        }
        if op.reads_destination_index() {
            arguments.push(self.read(&register("rdi")));
            outputs += 1;
        }
        if repeat != X86Repeat::None {
            arguments.push(self.read(&register("rcx")));
            outputs += 1;
        }
        if op == X86StringOp::Load {
            arguments.push(self.read(&register("rax")));
            outputs += 1;
        } else if op.reads_accumulator() {
            arguments.push(self.read(&register("rax")));
        }
        arguments.push(self.read(&Variable::DirectionFlag));
        if op.compares() {
            arguments.push(self.read(&Variable::Flags));
        }
        outputs += usize::from(op.writes_memory()) + usize::from(op.compares());
        self.x86_outputs(
            outputs,
            format!(
                "x86_{}{}{bits}({})",
                repeat.prefix(),
                op.name(),
                arguments.join(", ")
            ),
        )
    }

    fn unknown_outputs(&mut self) -> String {
        self.missing_outputs = true;
        "unknown_effects();".to_owned()
    }

    fn x86_divide(&mut self, divisor: &Value, bits: u16, signed: bool) -> Option<String> {
        let (results, register_semantics) = match (bits, self.binding.writes.as_slice()) {
            (8, [rax, flags]) => (
                format!("d{rax}, d{flags}"),
                "AX dividend. Quotient in AL and remainder in AH, preserving upper RAX",
            ),
            (16 | 32 | 64, [rax, rdx, flags]) => {
                let semantics = match bits {
                    16 => {
                        "DX:AX dividend. Quotient in AX and remainder in DX, preserving upper RAX/RDX"
                    }
                    32 => {
                        "EDX:EAX dividend. Quotient and remainder zero-extend into RAX and RDX respectively"
                    }
                    _ => "RDX:RAX dividend. Quotient in RAX and remainder in RDX",
                };
                (format!("d{rax}, d{rdx}, d{flags}"), semantics)
            }
            _ => return None,
        };
        let rax = self.read(&Variable::Register { root: "rax".into() });
        let mut arguments = vec![rax];
        if bits != 8 {
            arguments.push(self.read(&Variable::Register { root: "rdx".into() }));
        }
        arguments.push(self.value(divisor));
        let (sign, rounding) = if signed {
            (
                "S",
                ". Quotient truncates toward zero and remainder follows the dividend sign",
            )
        } else {
            ("U", "")
        };
        Some(format!(
            "({results}) = x86_divide{sign}{bits}({}); /* {register_semantics}{rounding}. Zero divisor or quotient overflow raises #DE before any writes. CF, OF, SF, ZF, AF and PF are undefined on success. */",
            arguments.join(", ")
        ))
    }

    fn read(&mut self, variable: &Variable) -> String {
        for &id in &self.binding.reads {
            if self
                .ssa
                .definitions
                .get(id as usize)
                .is_some_and(|definition| definition.variable == *variable)
            {
                return format!("d{id}");
            }
        }
        self.missing = true;
        "unknown_value()".to_owned()
    }

    fn register(&mut self, slice: &RegisterSlice) -> String {
        self.read(&Variable::Register {
            root: slice.root.as_str().to_owned(),
        })
    }

    fn slice(&mut self, slice: &RegisterSlice) -> String {
        let root = self.register(slice);
        if slice.low_bit == 0 && slice.bits == slice.root_bits() {
            root
        } else {
            format!("extract_bits({root}, {}, {})", slice.low_bit, slice.bits)
        }
    }

    fn address(&mut self, address: &EffectiveAddress) -> String {
        let offset = if let Some(absolute) = address.absolute {
            format!("0x{absolute:x}")
        } else {
            let mut terms = Vec::new();
            if let Some(base) = &address.base {
                terms.push(self.slice(base));
            }
            if let Some(index) = &address.index {
                let index = self.slice(index);
                let index = if address.index_signed {
                    format!("sext{}({index})", address.address_bits)
                } else {
                    index
                };
                terms.push(format!("{index} * {}", address.scale));
            }
            terms.push(address.displacement.to_string());
            terms.join(" + ")
        };
        let offset = format!("wrap{}({offset})", address.address_bits);
        if let Some(segment) = &address.segment {
            let base = self.read(&Variable::SegmentBase {
                segment: segment.clone(),
            });
            if let Some(bits) = address.linear_bits {
                format!("wrap{bits}({base} + {offset})")
            } else {
                format!("{base} + {offset}")
            }
        } else {
            offset
        }
    }

    fn value(&mut self, value: &Value) -> String {
        match value {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => self.slice(slice),
                Location::Memory { address, bits } => {
                    let memory = self.read(&Variable::Memory);
                    format!("load{bits}({memory}, {})", self.address(address))
                }
            },
            Value::ReadMemoryLanes {
                address,
                bits,
                lane_bits,
            } => {
                let memory = self.read(&Variable::Memory);
                format!(
                    "load_lanes{bits}x{lane_bits}({memory}, {})",
                    self.address(address)
                )
            }
            Value::Constant { value, bits } => format!("u{bits}(0x{value:x})"),
            Value::Address { address, bits } => format!("u{bits}({})", self.address(address)),
            Value::Extend {
                value,
                bits,
                signed,
            } => {
                let extend = if *signed { "sext" } else { "zext" };
                format!("{extend}{bits}({})", self.value(value))
            }
            Value::ByteSwap {
                value,
                bits,
                lane_bits,
            } => format!("swap_bytes{bits}({lane_bits}, {})", self.value(value)),
            Value::CountLeadingZeros { value, bits } => {
                format!("clz{bits}({})", self.value(value))
            }
            Value::MultiplyHigh {
                left,
                right,
                signed,
            } => {
                let intrinsic = if *signed { "mulhi_i64" } else { "mulhi_u64" };
                format!("{intrinsic}({}, {})", self.value(left), self.value(right))
            }
            Value::MipsDivide {
                left,
                right,
                signed,
                remainder,
            } => {
                let operation = if *remainder { "rem" } else { "div" };
                let ty = if *signed { "i32" } else { "u32" };
                format!(
                    "mips_{operation}_{ty}({}, {})",
                    self.value(left),
                    self.value(right)
                )
            }
            Value::RepeatLane {
                value,
                bits,
                lane_bits,
            } => {
                format!("repeat_lane{bits}({lane_bits}, {})", self.value(value))
            }
            Value::PackedShiftLeft {
                value,
                bits,
                lane_bits,
                amount,
            } => {
                format!(
                    "packed_shl{bits}({lane_bits}, {amount}, {})",
                    self.value(value)
                )
            }
            Value::Arm32Add8Ge { left, right } => {
                format!("arm32_add8_ge({}, {})", self.value(left), self.value(right))
            }
            Value::Arm32Select8 { left, right, ge } => format!(
                "arm32_select8({}, {}, {})",
                self.value(left),
                self.value(right),
                self.value(ge)
            ),
            Value::Aarch64Intrinsic { op, operands } => {
                let operands: Vec<String> =
                    operands.iter().map(|operand| self.value(operand)).collect();
                format!("aarch64_{}({})", op.name(), operands.join(", "))
            }
            Value::PowerVector { op, operands } => {
                let mut arguments = Vec::new();
                if op.reads_memory() {
                    arguments.push(self.read(&Variable::Memory));
                }
                arguments.extend(operands.iter().map(|operand| self.value(operand)));
                arguments.extend(op.immediates().iter().map(ToString::to_string));
                format!("{}({})", op.name(), arguments.join(", "))
            }
            Value::Aarch64Aes {
                op,
                state,
                round_key,
            } => {
                if !op.valid_inputs(state, round_key.as_deref()) {
                    return "__invalid_aarch64_aes()".to_owned();
                }
                let name = op.mnemonic();
                let state = self.slice(state);
                if let Some(key) = round_key {
                    format!("aarch64_{name}({state}, {})", self.slice(key))
                } else {
                    format!("aarch64_{name}({state})")
                }
            }
            Value::PackedBinary {
                op,
                left,
                right,
                bits,
                lane_bits,
            } => {
                let name = match op {
                    PackedBinaryOp::Add => "packed_add",
                    PackedBinaryOp::Subtract => "packed_sub",
                    PackedBinaryOp::Multiply => "packed_mul",
                    PackedBinaryOp::UnsignedSaturatingAdd => "packed_usat_add",
                    PackedBinaryOp::UnsignedSaturatingSubtract => "packed_usat_sub",
                    PackedBinaryOp::CompareEqual => "packed_cmp_eq",
                    PackedBinaryOp::AddPairs => "packed_add_pairs",
                };
                let left = self.value(left);
                let right = self.value(right);
                format!("{name}{bits}({lane_bits}, {left}, {right})")
            }
            Value::Select {
                condition,
                when_true,
                when_false,
                bits,
            } => {
                let predicate = match condition {
                    SelectCondition::X86 { code } => {
                        format!("x86_condition({code:?}, {})", self.read(&Variable::Flags))
                    }
                    SelectCondition::Aarch64 { code } => {
                        format!("aarch64_condition({code}, {})", self.read(&Variable::Nzcv))
                    }
                    SelectCondition::Arm32 { code } => {
                        format!("arm32_condition({code}, {})", self.read(&Variable::Nzcv))
                    }
                    SelectCondition::R5900 { register, nonzero } => {
                        let operand = match register {
                            0 => "0".to_string(),
                            _ => self.slice(&crate::ir::r5900_gpr_slice(*register, 64)),
                        };
                        let comparison = if *nonzero { "!=" } else { "==" };
                        format!("{operand} {comparison} 0")
                    }
                    SelectCondition::Compare {
                        predicate,
                        operands,
                    } => format!(
                        "{} {} {}",
                        self.value(&operands[0]),
                        predicate.spelling(),
                        self.value(&operands[1])
                    ),
                };
                let when_true = self.value(when_true);
                let when_false = self.value(when_false);
                format!("u{bits}(select({predicate}, {when_true}, {when_false}))")
            }
            Value::Binary {
                op,
                left,
                right,
                bits,
            } => {
                let wide_shift_count = *op == BinaryOp::ShiftRight
                    && self.ssa.source_schema_version >= crate::ir::ARM32_WIDE_IR_SCHEMA_VERSION
                    && !matches!(right.as_ref(), Value::Constant { value, .. } if *value < u64::from(*bits));
                let left = self.value(left);
                let right = self.value(right);
                let operator = match op {
                    BinaryOp::Add => "+",
                    BinaryOp::Subtract => "-",
                    BinaryOp::Multiply => "*",
                    BinaryOp::Xor => "^",
                    BinaryOp::And => "&",
                    BinaryOp::Or => "|",
                    BinaryOp::X86ShiftLeft => return format!("x86_shl({bits}, {left}, {right})"),
                    BinaryOp::ShiftLeft => return format!("shl({bits}, {left}, {right})"),
                    BinaryOp::ShiftRight if wide_shift_count => {
                        return format!("shr({bits}, {left}, {right})");
                    }
                    BinaryOp::ShiftRight => ">>",
                    BinaryOp::ShiftArithmeticRight => {
                        return format!("asr({bits}, {left}, {right})");
                    }
                    BinaryOp::RotateRight => return format!("ror({bits}, {left}, {right})"),
                    BinaryOp::RotateLeft => return format!("rol({bits}, {left}, {right})"),
                    BinaryOp::X86BitFieldExtract => {
                        return format!("x86_bextr({bits}, {left}, {right})");
                    }
                    BinaryOp::X86ZeroHighBits => {
                        return format!("x86_bzhi({bits}, {left}, {right})");
                    }
                    BinaryOp::BitDeposit => return format!("pdep({bits}, {left}, {right})"),
                    BinaryOp::BitExtract => return format!("pext({bits}, {left}, {right})"),
                    BinaryOp::X86ShiftRight => return format!("x86_shr({bits}, {left}, {right})"),
                    BinaryOp::X86ShiftArithmeticRight => {
                        return format!("x86_sar({bits}, {left}, {right})");
                    }
                };
                format!("u{bits}({left} {operator} {right})")
            }
        }
    }

    fn target(&mut self, target: &ControlTarget) -> String {
        match target {
            ControlTarget::Direct { address } => format!("0x{address:x}"),
            ControlTarget::Indirect { value } => self.value(value),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{Block, FunctionGraph, InstructionRecord, Limits};
    use crate::ir::lift_function;
    use crate::ssa::build_ssa;

    fn block(start: u64, bytes: &[&[u8]], successors: Vec<u64>) -> Block {
        let mut address = start;
        let instructions = bytes
            .iter()
            .map(|bytes| {
                let record = InstructionRecord {
                    address,
                    size: bytes.len() as u32,
                    bytes: crate::analysis::RecordBytes::new(&bytes),
                    text: String::new(),
                    flow: Default::default(),
                    successors: smallvec::SmallVec::new(),
                    jump_table: None,
                    go_call: None,
                    thumb_it: None,
                    pe_import: None,
                    xbe_kernel_import: None,
                };
                address += u64::from(record.size);
                record
            })
            .collect();
        Block {
            start,
            instructions,
            successors: successors.into(),
        }
    }

    fn decompile(blocks: Vec<Block>) -> Decompilation {
        decompile_arch("x86_64", blocks)
    }

    fn decompile_arch(architecture: &str, blocks: Vec<Block>) -> Decompilation {
        let ir = lift_function(&FunctionGraph {
            schema_version: 1,
            exception_cleanup: None,
            stage: "test".to_owned(),
            format: "test".to_owned(),
            architecture: architecture.to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 100,
                max_blocks: 10,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: blocks.iter().map(|block| block.instructions.len()).sum(),
            blocks,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        });
        render(&ir, &build_ssa(&ir))
    }

    #[test]
    fn divide_renders_one_stack_read_with_byte_provenance() {
        let result = decompile(vec![block(
            0x1000,
            &[
                &[0x48, 0xf7, 0x7c, 0x24, 0x08], // idiv qword ptr [rsp+8]
                &[0xc3],                         // ret
            ],
            vec![],
        )]);
        assert_eq!(result.status, DecompilationStatus::Complete);
        let divide = result
            .lines
            .iter()
            .find(|line| line.text.contains("x86_divideS64("))
            .unwrap();
        let source = divide.source.as_ref().unwrap();
        assert_eq!((source.address, source.size), (0x1000, 5));
        assert_eq!(source.bytes, "48f77c2408");
        assert_eq!(divide.text.matches("load64(").count(), 1);
        let [access] = divide.stack_accesses.as_slice() else {
            panic!("stack divisor must contribute one read");
        };
        assert_eq!(access.kind, StackAccessKind::Read);
        assert_eq!(access.entry_register, StackRegister::Rsp);
        assert_eq!((access.displacement, access.width_bits), (8, 64));
    }

    #[test]
    fn renders_aarch64_fp_state_and_float_branch_with_source_evidence() {
        let result = decompile_arch(
            "aarch64",
            vec![
                block(
                    0x1000,
                    &[
                        &[0x5f, 0x24, 0x03, 0xd5], // bti c
                        &[0x20, 0x28, 0x22, 0x1e], // fadd s0,s1,s2
                        &[0x08, 0x20, 0x20, 0x1e], // fcmp s0,#0.0
                        &[0x48, 0x00, 0x00, 0x54], // b.hi 0x1014
                    ],
                    vec![0x1014, 0x1010],
                ),
                block(0x1010, &[&[0xc0, 0x03, 0x5f, 0xd6]], vec![]),
                block(0x1014, &[&[0xc0, 0x03, 0x5f, 0xd6]], vec![]),
            ],
        );
        assert_eq!(result.status, DecompilationStatus::Complete);
        let line = |fragment: &str| {
            result
                .lines
                .iter()
                .find(|line| line.text.contains(fragment))
                .unwrap()
        };
        assert_eq!(
            line("a64_bti_c()").source.as_ref().unwrap().bytes,
            "5f2403d5"
        );
        let add = line("a64_fadd_f32");
        assert_eq!(add.source.as_ref().unwrap().bytes, "2028221e");
        assert!(
            add.text.contains("fpcr=") && add.text.contains("fpsr=") && add.text.contains("merge=")
        );
        let comparison = line("a64_fcmp_f32");
        assert_eq!(comparison.source.as_ref().unwrap().bytes, "0820201e");
        let result_ids = |text: &str| {
            text.trim()
                .split(" = ")
                .next()
                .unwrap()
                .trim_matches(['(', ')'])
                .split(", ")
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        let add_ids = result_ids(&add.text);
        assert!(comparison.text.contains(&format!("fpsr={}", add_ids[1])));
        let comparison_ids = result_ids(&comparison.text);
        assert!(line("aarch64_condition").text.contains(&comparison_ids[0]));
    }

    #[test]
    fn renders_fcvtn2_with_source_bytes_and_explicit_lower_half_input() {
        let result = decompile_arch(
            "aarch64",
            vec![block(
                0x1000,
                &[
                    &[0x20, 0x68, 0x61, 0x4e], // fcvtn2 v0.4s, v1.2d
                    &[0xc0, 0x03, 0x5f, 0xd6], // ret
                ],
                vec![],
            )],
        );
        assert_eq!(result.status, DecompilationStatus::Complete);
        let line = result
            .lines
            .iter()
            .find(|line| line.text.contains("a64_fcvtn2"))
            .unwrap();
        assert_eq!(line.source.as_ref().unwrap().bytes, "2068614e");
        assert!(line.text.contains("preserve_low=extract_bits("));
        assert!(line.text.contains("fpcr=") && line.text.contains("fpsr="));
    }

    #[test]
    fn renders_aarch64_scaled_conversion_and_sticky_rounding_effects() {
        let result = decompile_arch(
            "aarch64",
            vec![block(
                0x1000,
                &[
                    &[0x80, 0x0c, 0x43, 0x9e], // ucvtf d0, x4, #61
                    &[0x01, 0x40, 0x67, 0x1e], // frintx d1, d0
                    &[0x25, 0x00, 0x78, 0x1e], // fcvtzs w5, d1
                    &[0x3f, 0x00, 0x78, 0x1e], // fcvtzs wzr, d1
                    &[0xc0, 0x03, 0x5f, 0xd6], // ret
                ],
                vec![],
            )],
        );
        assert_eq!(result.status, DecompilationStatus::Complete);
        let instruction = |address| {
            result
                .lines
                .iter()
                .find(|line| {
                    line.source
                        .as_ref()
                        .is_some_and(|source| source.address == address)
                })
                .unwrap()
        };
        let convert = instruction(0x1000);
        assert_eq!(convert.source.as_ref().unwrap().bytes, "800c439e");
        assert!(convert.text.contains("a64_u64_to_f64("));
        assert!(convert.text.contains("frac=61, round=fpcr"));
        assert!(convert.text.contains("merge="));
        let round = &instruction(0x1004).text;
        let fpsr = convert
            .text
            .split_once(", ")
            .unwrap()
            .1
            .split_once(')')
            .unwrap()
            .0;
        assert!(round.contains("a64_frintx_f64("));
        assert!(round.contains(&format!("fpsr={fpsr}")));
        let integer = &instruction(0x1008).text;
        assert!(integer.contains("a64_f64_to_i32_xreg("));
        assert!(integer.contains("frac=0, round=toward_zero"));
        assert!(instruction(0x100c).text.trim_start().starts_with("(_, d"));
    }

    #[test]
    fn renders_aarch64_nzcv_register_branch_and_return_bindings() {
        let result = decompile_arch(
            "aarch64",
            vec![
                block(
                    0x1000,
                    &[
                        &[0x20, 0x00, 0x80, 0x52], // movz w0,#1
                        &[0x1f, 0x04, 0x00, 0x71], // cmp w0,#1
                        &[0x40, 0x00, 0x00, 0x54], // b.eq 0x1010
                    ],
                    vec![0x100c, 0x1010],
                ),
                block(
                    0x100c,
                    &[&[0x20, 0x00, 0x00, 0x35]], // cbnz w0,0x1010
                    vec![0x1010],
                ),
                block(0x1010, &[&[0x60, 0x00, 0x5f, 0xd6]], vec![]), // ret x3
            ],
        );
        assert_eq!(result.status, DecompilationStatus::Complete);
        assert_eq!(result.coverage.rendered_exact, 5);
        let text = result.text();
        assert!(text.contains("zext64(u32(0x1))"));
        let nzcv = text
            .lines()
            .find(|line| line.contains("aarch64_sub_nzcv"))
            .unwrap()
            .trim()
            .split_once(" = ")
            .unwrap()
            .0;
        assert!(text.contains(&format!("if (aarch64_condition(0, {nzcv})) goto L_1010;")));
        assert!(text.contains(" != 0) goto L_1010;"));
        assert!(text.contains("return_to_address("));
        assert!(text.contains("/* x0 = d"));
    }

    #[test]
    fn aarch64_pair_transfers_share_pre_instruction_memory_and_stack_state() {
        let result = decompile_arch(
            "aarch64",
            vec![block(
                0x1000,
                &[
                    &[0xfd, 0x7b, 0xbe, 0xa9], // stp x29,x30,[sp,#-32]!
                    &[0xe7, 0x7f, 0x43, 0x29], // ldp w7,wzr,[sp,#24]
                    &[0xfd, 0x7b, 0xc2, 0xa8], // ldp x29,x30,[sp],#32
                    &[0xc0, 0x03, 0x5f, 0xd6], // ret
                ],
                vec![],
            )],
        );
        assert_eq!(result.status, DecompilationStatus::Complete);
        assert_eq!(result.coverage.rendered_exact, 4);
        let text = result.text();
        let (memory, store) = text
            .lines()
            .find(|line| line.contains("store_pair64"))
            .unwrap()
            .trim()
            .split_once(" = ")
            .unwrap();
        let (stack, writeback) = text
            .lines()
            .find(|line| line.contains("u64(wrap64(") && line.contains(" + -32"))
            .unwrap()
            .trim()
            .split_once(" = ")
            .unwrap();
        assert!(
            store.contains(
                writeback
                    .strip_prefix("u64(")
                    .unwrap()
                    .strip_suffix(");")
                    .unwrap()
            )
        );
        assert!(text.contains(&format!("zext64(load32({memory}, wrap64({stack} + 24)))")));
        assert!(text.contains(&format!("discard(load32({memory}, wrap64({stack} + 28)))")));
        assert!(text.contains(&format!("load64({memory}, wrap64({stack} + 0))")));
        assert!(text.contains(&format!("load64({memory}, wrap64({stack} + 8))")));
        assert!(text.contains(&format!("u64(wrap64({stack} + 32))")));
        assert!(text.contains(&format!("/* memory = {memory} at return */")));
        let accesses: Vec<_> = result
            .lines
            .iter()
            .flat_map(|line| &line.stack_accesses)
            .collect();
        assert_eq!(result.coverage.stack_accesses, 6);
        assert!(
            accesses
                .iter()
                .all(|access| access.entry_register == StackRegister::Sp)
        );
        assert_eq!(
            accesses
                .iter()
                .map(|access| (access.kind, access.displacement, access.width_bits))
                .collect::<Vec<_>>(),
            [
                (StackAccessKind::Write, -32, 64),
                (StackAccessKind::Write, -24, 64),
                (StackAccessKind::Read, -8, 32),
                (StackAccessKind::Read, -4, 32),
                (StackAccessKind::Read, -32, 64),
                (StackAccessKind::Read, -24, 64),
            ]
        );
    }

    #[test]
    fn renders_ssa_and_preserves_instruction_bytes() {
        let result = decompile(vec![block(
            0x1000,
            &[&[0xb8, 42, 0, 0, 0], &[0xc3]],
            vec![],
        )]);
        assert_eq!(result.status, DecompilationStatus::Complete);
        assert_eq!(result.coverage.rendered_exact, 2);
        let assignment = result
            .lines
            .iter()
            .find(|line| line.text.contains("zext64"))
            .unwrap();
        assert!(assignment.text.contains("zext64(u32(0x2a))"));
        let source = assignment.source.as_ref().unwrap();
        assert_eq!(
            (source.address, source.size, source.bytes.as_str()),
            (0x1000, 5, "b82a000000")
        );
        let destination = assignment.text.trim().split_once(" = ").unwrap().0;
        let returned = result.lines.last().unwrap();
        assert_eq!(returned.text, "}");
        let returned = &result.lines[result.lines.len() - 2];
        assert_eq!(
            returned.text.trim(),
            format!("return_to_caller(0); /* rax = {destination} at return */")
        );
        assert_eq!(returned.source.as_ref().unwrap().bytes, "c3");
    }

    #[test]
    fn renders_xmm_whole_roots_and_scalar_lanes() {
        let result = decompile(vec![block(
            0x1000,
            &[
                &[0xf3, 0x0f, 0x10, 0xc1], // movss xmm0, xmm1
                &[0x0f, 0x28, 0xd0],       // movaps xmm2, xmm0
                &[0xf3, 0x0f, 0x10, 0x18], // movss xmm3, [rax]
                &[0x0f, 0x11, 0x10],       // movups [rax], xmm2
                &[0xc3],
            ],
            vec![],
        )]);
        assert_eq!(result.status, DecompilationStatus::Complete);
        let statement = |address| {
            result
                .lines
                .iter()
                .find(|line| {
                    line.source
                        .as_ref()
                        .is_some_and(|source| source.address == address)
                })
                .unwrap()
                .text
                .as_str()
        };
        let scalar = statement(0x1000);
        assert!(scalar.contains("insert_bits(") && scalar.contains("extract_bits("));
        assert!(scalar.contains(", 0, 32,") && scalar.contains(", 0, 32)"));
        let assigned = scalar.trim().split_once(" = ").unwrap().0;
        assert!(statement(0x1004).contains(&format!(" = {assigned};")));
        assert!(statement(0x1007).contains("zext128(load32("));
        assert!(statement(0x100b).contains("store128("));
    }

    #[test]
    fn renders_bit_tests_counts_and_wide_multiply_with_original_bytes() {
        let cases: &[(&[u8], &str, usize)] = &[
            (&[0x66, 0x0f, 0xba, 0xe8, 0x1f], "x86_bts16(", 2),
            (&[0x0f, 0xba, 0x20, 9], "x86_bt32(load32(", 1),
            (&[0x48, 0x0f, 0xba, 0x38, 0x3f], "x86_btc_mem64(", 2),
            (&[0x66, 0x0f, 0xbc, 0xc1], "x86_bsf16(extract_bits(", 2),
            (&[0xf3, 0x48, 0x0f, 0xb8, 0xc2], "x86_popcnt64(", 2),
            (&[0xf6, 0xe0], "x86_multiplyU8(", 2),
            (&[0x66, 0xf7, 0xea], "x86_multiplyS16(", 3),
            (&[0xf7, 0xe2], "x86_multiplyU32(", 3),
        ];
        let mut bytes: Vec<_> = cases.iter().map(|&(bytes, _, _)| bytes).collect();
        bytes.push(&[0xc3]);
        let result = decompile(vec![block(0x1000, &bytes, vec![])]);
        assert_eq!(
            result.status,
            DecompilationStatus::Complete,
            "{}",
            result.text()
        );
        let mut address = 0x1000;
        for &(bytes, intrinsic, outputs) in cases {
            let line = result
                .lines
                .iter()
                .find(|line| {
                    line.source.as_ref().is_some_and(|source| {
                        source.address == address && line.text.contains(intrinsic)
                    })
                })
                .unwrap();
            let source = line.source.as_ref().unwrap();
            assert_eq!(
                source.bytes,
                bytes
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            );
            let (lhs, _) = line.text.trim().split_once(" = ").unwrap();
            assert_eq!(lhs.split(", ").count(), outputs);
            if intrinsic.starts_with("x86_bsf") {
                assert!(
                    line.text
                        .contains("Destination is undefined for a zero source.")
                );
                let (_, prior) = line.text.split_once(", 0, 16), ").unwrap();
                assert!(prior.strip_prefix('d').is_some_and(|text| {
                    text.split_once(')')
                        .is_some_and(|(id, _)| id.parse::<u32>().is_ok())
                }));
            } else if intrinsic.starts_with("x86_bts") {
                let (_, arguments) = line.text.split_once("x86_bts16(").unwrap();
                assert!(arguments.strip_prefix('d').is_some_and(|text| {
                    text.split_once(", ")
                        .is_some_and(|(id, _)| id.parse::<u32>().is_ok())
                }));
            }
            address += bytes.len() as u64;
        }
    }

    #[test]
    fn rendered_go_arm64_call_carries_the_exact_link_into_the_return() {
        let link = RegisterSlice {
            root: "x30".into(),
            low_bit: 0,
            bits: 64,
        };
        let ir = FunctionIr {
            schema_version: crate::ir::IR_SCHEMA_VERSION,
            source_schema_version: 1,
            entry: 0x1000,
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            blocks: vec![IrBlock {
                start: 0x1000,
                successors: Vec::new(),
                instructions: vec![
                    InstructionIr {
                        address: 0x1000,
                        size: 4,
                        bytes: "40000094".into(),
                        status: LiftStatus::Partial,
                        effects: vec![Effect::AbiCall {
                            target: ControlTarget::Direct { address: 0x1100 },
                            convention: CallConvention::GoInternalArm64,
                            link_address: Some(0x1004),
                            go_evidence: None,
                        }],
                        pe_import: None,
                    },
                    InstructionIr {
                        address: 0x1004,
                        size: 4,
                        bytes: "c0035fd6".into(),
                        status: LiftStatus::Exact,
                        effects: vec![Effect::RegisterReturn {
                            target: Value::Read {
                                location: Box::new(Location::Register { slice: link }),
                            },
                        }],
                        pe_import: None,
                    },
                ],
            }],
            exact_count: 1,
            partial_count: 1,
            opaque_count: 0,
            lift_coverage: Vec::new(),
        };
        let ssa = build_ssa(&ir);
        let link = ssa.blocks[0].instructions[0].effects[0].writes[0];
        let result = render(&ir, &ssa);
        assert_eq!(result.status, DecompilationStatus::Partial);
        assert!(result.lines.iter().any(|line| {
            line.text.contains("call(0x1100);")
                && line.text.contains(&format!("d{link} = u64(0x1004);"))
                && line
                    .source
                    .as_ref()
                    .is_some_and(|source| source.bytes == "40000094")
        }));
        assert!(
            result
                .text()
                .contains(&format!("return_to_address(d{link});"))
        );
        assert!(
            !result
                .text()
                .contains(&format!("d{link} = unknown_value();"))
        );
    }

    #[test]
    fn structures_a_diamond_with_a_direct_join_edge() {
        let result = decompile(vec![
            block(0x1000, &[&[0x74, 0x02]], vec![0x1004, 0x1002]),
            block(0x1002, &[&[0x31, 0xc0]], vec![0x1004]),
            block(0x1004, &[&[0xc3]], vec![]),
        ]);
        assert_eq!(result.status, DecompilationStatus::Complete);
        assert_eq!(result.coverage.structured_diamonds, 1);
        let text = result.text();
        let (taken, fallthrough) = text.split_once("} else {").unwrap();
        let assigned = |line: &str| line.trim().split_once(" = ").unwrap().0.to_owned();
        let original = assigned(
            taken
                .lines()
                .find(|line| line.contains("root: \"rax\""))
                .unwrap(),
        );
        let replacement = assigned(
            fallthrough
                .lines()
                .find(|line| line.contains(" ^ "))
                .unwrap(),
        );
        let joined = text
            .split_once("/* rax = ")
            .unwrap()
            .1
            .split_once(" at return")
            .unwrap()
            .0;
        assert!(taken.contains(&format!("{joined} = {original};")));
        assert!(fallthrough.contains(&format!("{joined} = {replacement};")));
        assert!(!text.contains("phi("));
        assert!(!text.contains("L_1002:"));
    }

    #[test]
    fn folds_closed_diamond_and_keeps_the_path_specific_assignments() {
        let result = decompile(vec![
            block(0x1000, &[&[0x75, 7]], vec![0x1009, 0x1002]),
            block(0x1002, &[&[0xb8, 11, 0, 0, 0], &[0xeb, 5]], vec![0x100e]),
            block(0x1009, &[&[0xb8, 17, 0, 0, 0]], vec![0x100e]),
            block(0x100e, &[&[0xc3]], vec![]),
        ]);
        assert_eq!(result.status, DecompilationStatus::Complete);
        assert_eq!(result.coverage.structured_diamonds, 1);
        assert_eq!(result.coverage.rendered_exact, 5);
        let text = result.text();
        let (taken, fallthrough) = text.split_once("} else {").unwrap();
        assert!(taken.contains("0x11"));
        assert!(!taken.contains("0xb"));
        assert!(fallthrough.contains("0xb"));
        assert!(!fallthrough.contains("phi("));
        assert!(text.contains("goto L_100e;"));
        let branch_sources: BTreeSet<_> = result
            .lines
            .iter()
            .filter_map(|line| {
                line.source
                    .as_ref()
                    .map(|source| (source.address, source.bytes.as_str()))
            })
            .collect();
        assert!(branch_sources.contains(&(0x1000, "7507")));
        assert!(branch_sources.contains(&(0x1007, "eb05")));
    }

    #[test]
    fn structures_entry_self_loop_with_live_in_and_repeat_copies() {
        let result = decompile(vec![
            block(
                0x1000,
                &[&[0xff, 0xcf], &[0x75, 0xfc]], // dec edi; jnz 0x1000
                vec![0x1000, 0x1004],
            ),
            block(0x1004, &[&[0xc3]], vec![]),
        ]);
        assert_eq!(result.status, DecompilationStatus::Complete);
        assert_eq!(result.coverage.structured_loops, 1);
        assert_eq!(result.coverage.rendered_exact, 3);
        let text = result.text();
        let (initialize, body) = text.split_once("while (true) {").unwrap();
        assert!(initialize.contains(" = live_in("));
        assert!(initialize.contains(" = d"));
        let (execute, repeat) = body.split_once("break;").unwrap();
        assert!(execute.contains("x86_dec_flags("));
        assert!(execute.contains("if (!(x86_condition("));
        assert!(repeat.contains(" = d"));
        assert!(repeat.contains("goto L_1004;"));
        assert!(!text.contains("phi("));
        assert!(result.lines.iter().any(|line| {
            line.text.ends_with("break;")
                && line
                    .source
                    .as_ref()
                    .is_some_and(|source| source.bytes == "75fc")
        }));
    }

    #[test]
    fn displays_opaque_instruction_as_unknown_effect() {
        // xsetbv switches processor state that the decoder does not bound.
        let result = decompile(vec![block(0x1000, &[&[0x0f, 0x01, 0xd1], &[0xc3]], vec![])]);
        assert_eq!(result.status, DecompilationStatus::Partial);
        assert_eq!(result.coverage.rendered_opaque, 1);
        assert!(
            result
                .unknowns
                .iter()
                .any(|unknown| unknown.address == Some(0x1000))
        );
        let line = result
            .lines
            .iter()
            .find(|line| line.text.contains("unknown_effects("))
            .unwrap();
        assert_eq!(line.source.as_ref().unwrap().bytes, "0f01d1");
    }

    #[test]
    fn increment_and_variable_shift_chain_previous_flags_through_ssa() {
        let result = decompile(vec![
            block(
                0x1000,
                &[
                    &[0x39, 0xd0], // cmp eax,edx
                    &[0xff, 0xc0], // inc eax
                    &[0xd3, 0xe8], // shr eax,cl
                    &[0x72, 0x01], // jc 0x1009
                ],
                vec![0x1009, 0x1008],
            ),
            block(0x1008, &[&[0xc3]], vec![]),
            block(0x1009, &[&[0xc3]], vec![]),
        ]);
        assert_eq!(result.status, DecompilationStatus::Complete);
        let lines = &result.lines;
        let find_line = |needle: &str| {
            lines
                .iter()
                .find(|line| line.text.contains(needle))
                .unwrap()
                .text
                .trim()
        };
        let prior = find_line("x86_sub_flags").split_once(" = ").unwrap().0;
        let increment = find_line("x86_inc_flags");
        assert!(increment.ends_with(&format!(", {prior});")));
        let increment_id = increment.split_once(" = ").unwrap().0;
        let shift = find_line("x86_shift_flags");
        assert!(shift.contains("x86_shift_flags(32, X86ShiftRight,"));
        assert!(shift.ends_with(&format!(", {increment_id});")));
        let shift_id = shift.split_once(" = ").unwrap().0;
        assert!(find_line("x86_condition").contains(&format!(", {shift_id}))")));
        assert!(find_line("x86_shr").contains("zext64(x86_shr(32,"));
    }

    #[test]
    fn reports_unrecovered_edge_without_an_undefined_label() {
        let result = decompile(vec![block(0x1000, &[&[0xeb, 0x10]], vec![0x1012])]);
        assert_eq!(result.status, DecompilationStatus::Partial);
        assert!(result.text().contains("jump_unrecovered(0x1012);"));
        assert!(!result.text().contains("goto L_1012;"));
    }

    #[test]
    fn renders_core_x86_effects_with_every_output_bound() {
        let result = decompile(vec![block(
            0x1000,
            &[
                &[0xf0, 0x0f, 0xb1, 0x0f],       // lock cmpxchg [rdi], ecx
                &[0xf3, 0xa4],                   // rep movsb
                &[0xf3, 0xa6],                   // repe cmpsb
                &[0x0f, 0xa2],                   // cpuid
                &[0xc1, 0xc0, 0x04],             // rol eax, 4
                &[0xd0, 0xd0],                   // rcl al, 1
                &[0x0f, 0xa4, 0xd8, 0x04],       // shld eax, ebx, 4
                &[0xc4, 0xe2, 0x60, 0xf7, 0xc1], // bextr eax, ecx, ebx
                &[0x11, 0xd8],                   // adc eax, ebx
                &[0xf9],                         // stc
                &[0x9f],                         // lahf
                &[0x9e],                         // sahf
                &[0x0f, 0x31],                   // rdtsc
                &[0xc9],                         // leave
                &[0xf3, 0xc3],                   // rep ret
            ],
            vec![],
        )]);
        assert_eq!(result.status, DecompilationStatus::Complete);
        assert_eq!(result.coverage.rendered_exact, 15);
        let text = result.text();
        for expected in [
            "/* lock: atomic read-modify-write */",
            ") = x86_cmpxchg_mem32(",
            ") = x86_rep_movs8(",
            ") = x86_repe_cmps8(",
            ") = x86_cpuid(extract_bits(",
            "zext64(rol(32, ",
            " = x86_rotate_flags(32, RotateLeft, ",
            ") = x86_rcl8(",
            ") = x86_shld32(",
            "zext64(x86_bextr(32, ",
            " = x86_bextr_flags(32, X86BitFieldExtract, ",
            " = x86_adc_flags(32, Add, ",
            " = x86_set_carry(d",
            ", 8, 8, x86_lahf(d",
            " = x86_sahf_flags(8, Or, extract_bits(",
            ") = x86_rdtsc();",
            "return_to_caller(0);",
        ] {
            assert!(text.contains(expected), "missing {expected:?} in:\n{text}");
        }
        assert!(!text.contains("unknown"), "{text}");
        // Three outputs for a memory compare-exchange: memory, RAX, flags.
        let outputs = |needle: &str| {
            let line = text.lines().find(|line| line.contains(needle)).unwrap();
            line.trim()
                .split_once(" = ")
                .unwrap()
                .0
                .matches('d')
                .count()
        };
        assert_eq!(outputs("x86_cmpxchg_mem32("), 3);
        assert_eq!(outputs("x86_rep_movs8("), 4);
        assert_eq!(outputs("x86_repe_cmps8("), 4);
        assert_eq!(outputs("x86_cpuid("), 4);
        assert_eq!(outputs("x86_rdtsc("), 2);
    }

    #[test]
    fn bounded_opaque_instruction_keeps_unlisted_state_defined() {
        let result = decompile(vec![block(
            0x1000,
            &[
                &[0x48, 0x89, 0xe3], // mov rbx, rsp
                &[0x39, 0xd0],       // cmp eax, edx
                &[0xd9, 0xe8],       // fld1
                &[0x9c],             // pushfq
                &[0x0f, 0x94, 0xc1], // sete cl
                &[0x48, 0x89, 0xd8], // mov rax, rbx
                &[0xc3],             // ret
            ],
            vec![],
        )]);
        assert_eq!(result.status, DecompilationStatus::Partial);
        assert_eq!(result.coverage.rendered_opaque, 2);
        let text = result.text();
        assert!(text.contains(
            "unknown_effects(\"instruction semantics are not implemented\"); /* may write: no tracked state */"
        ));
        assert!(text.contains("/* may write: rsp, memory */"), "{text}");
        // Only RSP becomes unknown: nothing in the block tracks memory.
        assert_eq!(text.matches(" = unknown_value();").count(), 1, "{text}");
        // SETE still reads the flags that CMP defined two instructions ago.
        let flags = text
            .lines()
            .find(|line| line.contains("x86_sub_flags("))
            .unwrap()
            .trim()
            .split_once(" = ")
            .unwrap()
            .0
            .to_owned();
        let sete = text
            .lines()
            .find(|line| line.contains("x86_condition(\"e\""))
            .unwrap();
        assert!(
            sete.contains(&format!("x86_condition(\"e\", {flags})")),
            "{text}"
        );
        for unknown in &result.unknowns {
            // Function-level notes carry no address; every located
            // unknown belongs to one of the two unmodeled instructions.
            assert!(
                matches!(unknown.address, None | Some(0x1005 | 0x1007)),
                "{unknown:?}"
            );
        }
    }

    #[test]
    fn counted_branch_and_trap_render_without_unknown_continuations() {
        let result = decompile(vec![
            block(0x1000, &[&[0xe2, 0xfe]], vec![0x1000, 0x1002]), // loop 0x1000
            block(0x1002, &[&[0xe3, 0x02]], vec![0x1004, 0x1006]), // jrcxz 0x1006
            block(0x1004, &[&[0x0f, 0x0b]], vec![]),               // ud2
            block(0x1006, &[&[0xcc]], vec![]),                     // int3
        ]);
        let text = result.text();
        assert!(text.contains(" - 1) != 0) goto L_1000;"), "{text}");
        assert!(text.contains(" == 0) goto L_1006;"), "{text}");
        assert!(text.contains("x86_undefined_opcode_trap();"));
        assert!(text.contains("x86_breakpoint_trap();"));
        assert!(!text.contains("unknown_continuation"), "{text}");
        assert_eq!(result.status, DecompilationStatus::Complete, "{text}");
    }

    #[test]
    fn system_call_renders_bounded_unknown_results() {
        let result = decompile(vec![block(
            0x1000,
            &[
                &[0x48, 0x89, 0xe3], // mov rbx, rsp
                &[0x0f, 0x05],       // syscall
                &[0x48, 0x89, 0xd8], // mov rax, rbx
                &[0xc3],             // ret
            ],
            vec![],
        )]);
        assert_eq!(result.status, DecompilationStatus::Partial);
        assert_eq!(result.coverage.rendered_partial, 1);
        let text = result.text();
        assert!(text.contains("x86_syscall(d"));
        assert!(text.contains("/* may write: r10, r11, r8, r9, rax, rcx, rdx, xmm0"));
        // RBX and RSP survive the call; the final RAX is the saved pointer.
        let assigned = |suffix: &str| {
            text.lines()
                .find(|line| line.trim_end().ends_with(suffix))
                .unwrap_or_else(|| panic!("no line ends with {suffix:?} in:\n{text}"))
                .trim()
                .split_once(" = ")
                .unwrap()
                .0
                .to_owned()
        };
        let rsp = assigned("live_in(Register { root: \"rsp\" });");
        let rbx = assigned(&format!(" = {rsp};"));
        let rax = assigned(&format!(" = {rbx};"));
        assert!(
            text.contains(&format!("/* rax = {rax} at return */")),
            "{text}"
        );
    }

    const PRE_CORE_DIGESTS: [&str; 3] = [
        "45bb550f613ab22325f2e112dd9086bf8c2b6480202a8fe55c786e2787e9f206",
        "dba9412b36d7014d800e8ddca6dae8ed62be2f821c14a5a706c1a606217342c4",
        "cc53a228eb09a2bf6c4b2c40e9d97cf570ca5d50e46871e9d12b62c1cc91aa57",
    ];

    /// SHA-256 over the IR, SSA and pseudocode JSON of one block lifted at
    /// the IR schema that sweep profile v44 pins.
    fn pre_core_digest(architecture: &str, format: &str, instructions: &[&[u8]]) -> String {
        use sha2::{Digest, Sha256};

        let graph = FunctionGraph {
            schema_version: 1,
            exception_cleanup: None,
            stage: "test".to_owned(),
            format: format.to_owned(),
            architecture: architecture.to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 100,
                max_blocks: 10,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: instructions.len(),
            blocks: vec![block(0x1000, instructions, vec![])],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let ir = crate::ir::lift_function_for_schema(
            &graph,
            crate::ir::AARCH64_PACKED_FP_IR_SCHEMA_VERSION,
        );
        let ssa = build_ssa(&ir);
        let rendered = render(&ir, &ssa);
        let mut hasher = Sha256::new();
        hasher.update(serde_json::to_vec(&ir).unwrap());
        hasher.update(serde_json::to_vec(&ssa).unwrap());
        hasher.update(serde_json::to_vec(&rendered).unwrap());
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn sweep_v44_schema_output_is_byte_identical_to_the_recorded_baseline() {
        // The digests were recorded by running this fixture on commit
        // e2c7ac3, before the x86-64 core schema existed. The fixtures cover
        // every instruction family the core schema changes, the lifter code
        // now shared with 32-bit x86, and instructions that stay opaque.
        let x86_64: &[&[u8]] = &[
            &[0x55],                         // push rbp
            &[0x48, 0x89, 0xe5],             // mov rbp, rsp
            &[0xf0, 0x48, 0xff, 0x08],       // lock dec qword [rax]
            &[0xf3, 0xa4],                   // rep movsb
            &[0x11, 0xd8],                   // adc eax, ebx
            &[0x19, 0xd8],                   // sbb eax, ebx
            &[0x48, 0x93],                   // xchg rax, rbx
            &[0x0f, 0xa2],                   // cpuid
            &[0x0f, 0x31],                   // rdtsc
            &[0xc1, 0xc0, 0x04],             // rol eax, 4
            &[0xd0, 0xd0],                   // rcl al, 1
            &[0x0f, 0xa4, 0xd8, 0x04],       // shld eax, ebx, 4
            &[0x0f, 0xb1, 0x0f],             // cmpxchg [rdi], ecx
            &[0x0f, 0xc1, 0xd8],             // xadd eax, ebx
            &[0xc4, 0xe2, 0x60, 0xf2, 0xc1], // andn eax, ebx, ecx
            &[0xf8],                         // clc
            &[0x9f],                         // lahf
            &[0x98],                         // cwde
            &[0x0f, 0xa0],                   // push fs
            &[0x39, 0xd0],                   // cmp eax, edx
            &[0x0f, 0x94, 0xc1],             // sete cl
            &[0x48, 0x0f, 0xaf, 0xc3],       // imul rax, rbx
            &[0x0f, 0xc8],                   // bswap eax
            &[0x66, 0x0f, 0xef, 0xc0],       // pxor xmm0, xmm0
            &[0x0f, 0xba, 0xe0, 0x03],       // bt eax, 3
            &[0xd3, 0xe0],                   // shl eax, cl
            &[0xe3, 0x00],                   // jrcxz +0
            &[0x0f, 0x05],                   // syscall
            &[0xcc],                         // int3
            &[0xe8, 0x00, 0x01, 0x00, 0x00], // call +0x100
            &[0xc9],                         // leave
            &[0xf3, 0xc3],                   // rep ret
        ];
        let i386: &[&[u8]] = &[
            &[0x55],             // push ebp
            &[0x89, 0xe5],       // mov ebp, esp
            &[0x11, 0xd8],       // adc eax, ebx
            &[0x19, 0xd8],       // sbb eax, ebx
            &[0x80, 0xd4, 0xff], // adc ah, 0xff
            &[0x93],             // xchg eax, ebx
            &[0x86, 0xe0],       // xchg al, ah
            &[0x87, 0xc9],       // xchg ecx, ecx
            &[0x98],             // cwde
            &[0x66, 0x98],       // cbw
            &[0x99],             // cdq
            &[0x66, 0x99],       // cwd
            &[0xf0, 0xff, 0x08], // lock dec dword [eax]
            &[0xf3, 0xa4],       // rep movsb
            &[0xc9],             // leave
            &[0xc3],             // ret
        ];
        let actual = [
            pre_core_digest("x86_64", "pe", x86_64),
            pre_core_digest("x86_64", "elf", x86_64),
            pre_core_digest("i386", "elf", i386),
        ];
        eprintln!("pre-core digests: {actual:#?}");
        assert_eq!(actual, PRE_CORE_DIGESTS);
    }

    /// Deterministic x86 instruction encodings: random bytes behind a biased
    /// choice of legacy prefixes, REX and the two-byte escape, cut to the
    /// length the decoder reports. Every 64th entry may be an undecodable
    /// four-byte record.
    fn instruction_corpus(bitness: u32, count: usize) -> Vec<Vec<u8>> {
        use iced_x86::{Decoder, DecoderOptions};

        let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ u64::from(bitness);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let prefixes = [0xf0, 0xf2, 0xf3, 0x66, 0x67, 0x64, 0x65, 0x2e];
        let mut corpus = Vec::with_capacity(count);
        while corpus.len() < count {
            let choice = next();
            let mut bytes = Vec::with_capacity(15);
            for shift in [0, 8] {
                if (choice >> shift) & 3 == 0 {
                    bytes.push(prefixes[((choice >> (shift + 2)) & 7) as usize]);
                }
            }
            if bitness == 64 && (choice >> 20) & 3 == 0 {
                bytes.push(0x40 | ((choice >> 22) & 15) as u8);
            }
            if (choice >> 28) & 3 == 0 {
                bytes.push(0x0f);
            }
            while bytes.len() < 15 {
                bytes.push((next() >> 32) as u8);
            }
            let instruction =
                Decoder::with_ip(bitness, &bytes, 0x1000, DecoderOptions::NONE).decode();
            if instruction.is_invalid() {
                if corpus.len() % 64 != 0 {
                    continue;
                }
                bytes.truncate(4);
            } else {
                bytes.truncate(instruction.len());
            }
            corpus.push(bytes);
        }
        corpus
    }

    /// One straight-line function per 32 corpus instructions.
    fn corpus_graphs<'a>(
        architecture: &'a str,
        format: &'a str,
        corpus: &'a [Vec<u8>],
    ) -> impl Iterator<Item = FunctionGraph> + 'a {
        corpus.chunks(32).map(move |chunk| {
            let instructions: Vec<&[u8]> = chunk.iter().map(Vec::as_slice).collect();
            FunctionGraph {
                schema_version: 1,
                exception_cleanup: None,
                stage: "test".to_owned(),
                format: format.to_owned(),
                architecture: architecture.to_owned(),
                arm_mode: None,
                entry: 0x1000,
                limits: Limits {
                    max_instructions: 100,
                    max_blocks: 10,
                },
                status: AnalysisStatus::Complete,
                boundary_confidence: BoundaryConfidence::Unknown,
                instruction_count: instructions.len(),
                blocks: vec![block(0x1000, &instructions, vec![])],
                call_targets: Vec::new(),
                warnings: Vec::new(),
            }
        })
    }

    /// SHA-256 over the IR, SSA and pseudocode JSON of the corpus at every
    /// supported IR schema up to and including `last_schema`.
    fn corpus_digest(
        architecture: &str,
        format: &str,
        corpus: &[Vec<u8>],
        last_schema: u32,
    ) -> String {
        use sha2::{Digest, Sha256};

        let mut hasher = Sha256::new();
        for schema in (1..=last_schema).filter(|schema| crate::ir::supports_schema(*schema)) {
            for graph in corpus_graphs(architecture, format, corpus) {
                let ir = crate::ir::lift_function_for_schema(&graph, schema);
                let ssa = build_ssa(&ir);
                let rendered = render(&ir, &ssa);
                hasher.update(serde_json::to_vec(&ir).unwrap());
                hasher.update(serde_json::to_vec(&ssa).unwrap());
                hasher.update(serde_json::to_vec(&rendered).unwrap());
            }
        }
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    /// Recorded by running `corpus_digest` with these arguments on commit
    /// e2c7ac3, the last tree before IR schema 32 and sweep profile v45.
    const LEGACY_CORPUS_DIGESTS: [&str; 3] = [
        "17e30ddf6b3bb3b61964f2a6edb147ac46886576442bb85a71246c7b9fb38f98",
        "085a874d05baa25835fc17a76fceeacf1fe25957d48df8da19233ce6f476cbd7",
        "4582bd025d94d8da3d960f3438a6717ca396cc3eef54a5ee3d54daa5c62dfa44",
    ];

    #[test]
    fn legacy_schemas_reproduce_the_recorded_output_for_an_instruction_corpus() {
        // Schema 31 is what sweep profile v44 pins; the loop also covers
        // every older schema. A changed digest means a stored legacy
        // artifact would be regenerated with different bytes and IDs.
        let last_legacy = crate::ir::AARCH64_PACKED_FP_IR_SCHEMA_VERSION;
        assert_eq!(last_legacy, 31);
        let x86_64 = instruction_corpus(64, 2048);
        let i386 = instruction_corpus(32, 2048);
        let actual = [
            corpus_digest("x86_64", "pe", &x86_64, last_legacy),
            corpus_digest("x86_64", "elf", &x86_64, last_legacy),
            corpus_digest("i386", "elf", &i386, last_legacy),
        ];
        assert_eq!(actual, LEGACY_CORPUS_DIGESTS, "{actual:#?}");
    }

    /// Recorded by running the three legacy calls over the same corpus at
    /// IR schema 32 on commit eb1c2e4, the last tree before the pipeline
    /// driver and semantic profile 36.
    const SCHEMA_32_CORPUS_DIGESTS: [&str; 3] = [
        "f015606591fd3e796a2ed79d24a60b3e3fdeeb2a73a7e7bbff727646689d16c7",
        "995d7249b11d5521deb803fa813fd14fc41f88c36ea4326599043150eb314d86",
        "a28e9f8325a69ca77fd9818c91a47854b3345b0d75f2ed37d893b137568e33e7",
    ];

    /// `corpus_digest` computed through the pipeline driver for the legacy
    /// profiles of the given IR schemas.
    fn pipeline_corpus_digest(
        architecture: &str,
        format: &str,
        corpus: &[Vec<u8>],
        schemas: std::ops::RangeInclusive<u32>,
        owned: bool,
    ) -> String {
        use sha2::{Digest, Sha256};

        let mut hasher = Sha256::new();
        for schema in schemas.filter(|schema| crate::ir::supports_schema(*schema)) {
            let context = pipeline::Context::legacy_for_ir(schema);
            assert_eq!(context.profile.ir_schema, schema);
            assert_eq!(context.profile.id, u128::from(schema) + 3);
            for graph in corpus_graphs(architecture, format, corpus) {
                let output = if owned {
                    pipeline::run_owned(graph, &context)
                } else {
                    pipeline::run(&graph, &context)
                };
                let ssa = output.ssa.legacy().expect("a legacy profile keeps its SSA");
                assert!(output.hir.is_none() && output.side.is_none());
                assert!(output.fallback.is_none() && output.stats.is_none());
                hasher.update(serde_json::to_vec(&output.ir).unwrap());
                hasher.update(serde_json::to_vec(ssa).unwrap());
                hasher.update(serde_json::to_vec(&output.decompilation).unwrap());
            }
        }
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn a_terminal_call_never_uses_its_bytes_as_trap_evidence() {
        let make_graph = |bytes: &str, text: &str, flow: &str| crate::analysis::FunctionGraph {
            schema_version: 1,
            stage: "analyzed".to_owned(),
            format: "macho".to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: crate::analysis::Limits {
                max_instructions: 16,
                max_blocks: 4,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 1,
            blocks: vec![crate::analysis::Block {
                start: 0x1000,
                instructions: vec![crate::analysis::InstructionRecord {
                    address: 0x1000,
                    size: 4,
                    bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
                    text: text.to_owned(),
                    flow: flow.to_owned().into(),
                    successors: smallvec::SmallVec::new(),
                    thumb_it: None,
                    jump_table: None,
                    go_call: None,
                    pe_import: None,
                    xbe_kernel_import: None,
                }],
                successors: smallvec::SmallVec::new(),
            }],
            exception_cleanup: None,
            call_targets: Vec::new(),
            // No warning is needed to distinguish the original instruction.
            warnings: Vec::new(),
        };
        let context = pipeline::Context::current();
        for (bytes, disassembly, flow) in [
            ("40000094", "bl 0x1100", "call"),
            ("00013fd6", "blr x8", "indirect_call"),
        ] {
            let graph = make_graph(bytes, disassembly, flow);
            let result = pipeline::run(&graph, &context);
            assert!(result.profile.has_precise_noreturn());
            let lines = &result.decompilation.lines;
            let synthetic = lines
                .iter()
                .find(|line| line.text.contains("__no_fallthrough"))
                .expect("terminal call has an explicit synthetic continuation");
            assert!(synthetic.text.contains("inferred after call"));
            assert!(synthetic.source.is_none() && synthetic.call_sites.is_empty());
            assert!(lines.iter().all(|line| !line.text.contains("__trap()")));
            let calls: Vec<_> = lines.iter().flat_map(|line| &line.call_sites).collect();
            let [call] = calls.as_slice() else {
                panic!("expected the original call to be cited once: {calls:?}");
            };
            assert_eq!(
                (call.source.address, call.source.bytes.as_str()),
                (0x1000, bytes)
            );
            assert_eq!(call.indirect, flow == "indirect_call");
        }

        let trap = make_graph("200020d4", "brk #0x1", "trap");
        let result = pipeline::run(&trap, &context);
        assert!(!result.profile.has_precise_noreturn());
        let observed = result
            .decompilation
            .lines
            .iter()
            .find(|line| line.text.contains("__trap()"))
            .expect("the real trap still has a trap statement");
        assert_eq!(
            observed
                .source
                .as_ref()
                .map(|source| (source.address, source.bytes.as_str())),
            Some((0x1000, "200020d4"))
        );
    }

    /// The callee-types layer reads a function's own signature by
    /// decompiling it again under the profile of its callee reads
    /// (`profile::callee_reader`, `callee_reads::body_signature`). A run
    /// that answers the read from its own recovered function
    /// (`pipeline::SignatureFork`) gives the read's answer and leaves its
    /// own output as it was. That holds for a function the explicit-returns
    /// layer is selected for as well: the reader's profile is without that
    /// layer, and the fork is matched on it.
    #[test]
    fn a_run_answers_the_signature_read_of_its_own_function() {
        use crate::decompile::calls::NoCallees;
        let corpus = instruction_corpus(64, 2048);
        let current = pipeline::Context::current();
        assert!(current.profile.has_callee_types());
        let mut answered = 0;
        let mut explicit = (0, 0);
        // The functions of the explicit-returns fixtures: compiler output
        // with more than one return instruction, which the one-block
        // graphs of the instruction corpus do not have.
        let fixture = |bytes: &'static [u8]| {
            let image =
                crate::image::Image::open_snapshot_bytes("returns.elf".as_ref(), bytes.into())
                    .unwrap();
            let symbols = image.function_symbols(1 << 16).unwrap().entries;
            symbols
                .into_values()
                .filter(|symbol| symbol.name.is_some())
                .map(|symbol| {
                    crate::analysis::analyze_function_with_profile(
                        &image,
                        symbol.address,
                        Limits {
                            max_instructions: 4096,
                            max_blocks: 512,
                        },
                        crate::analysis::AnalysisProfile::Current,
                        None,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>()
        };
        let fixtures = [
            &include_bytes!("../tests/fixtures/explicit_returns/returns-gcc-O2.x64")[..],
            &include_bytes!("../tests/fixtures/explicit_returns/returns-clang-O2.a64")[..],
        ];
        for format in ["elf", "pe", "fixtures"] {
            let graphs: Vec<FunctionGraph> = match format {
                "fixtures" => fixtures.into_iter().flat_map(fixture).collect(),
                _ => corpus_graphs("x86_64", format, &corpus).collect(),
            };
            for graph in graphs {
                let plain = pipeline::run_owned_with(graph.clone(), &current, &NoCallees);
                let selected = profile::for_graph_with_callees(current.profile, &graph, &NoCallees);
                let shadow = profile::callee_reader(selected);
                assert!(!shadow.has_callee_types() && !shadow.has_explicit_returns());
                let read = pipeline::run_owned_with(
                    graph.clone(),
                    &pipeline::Context::for_profile(shadow),
                    &NoCallees,
                );
                let expected = callee_reads::signature_of_output(
                    &read,
                    graph.entry,
                    &graph.format,
                    &graph.architecture,
                );
                let mut fork = pipeline::SignatureFork::new(shadow, &NoCallees);
                let forked = pipeline::run_owned_with_signature(
                    graph.clone(),
                    &current,
                    &NoCallees,
                    Some(&mut fork),
                );
                assert_eq!(format!("{forked:?}"), format!("{plain:?}"));
                // No answer where the run cannot give the read's (PE x64
                // rows annotate resource calls after the text) or does not
                // reach the typed text.
                let answer = fork.answer();
                if let Some(answer) = &answer {
                    answered += 1;
                    assert_eq!(*answer, expected, "0x{:x} ({format})", graph.entry);
                }
                // A graph with two returns runs under the explicit-returns
                // layer, which the reader's profile is without: its read is
                // answered wherever the read of the same graph without the
                // layer is.
                if selected.has_explicit_returns() {
                    assert!(explicit_returns::candidate(&graph));
                    let before = profile::without_explicit_returns(selected);
                    assert_eq!(profile::callee_reader(before).id, shadow.id);
                    let mut fork = pipeline::SignatureFork::new(shadow, &NoCallees);
                    pipeline::run_owned_with_signature(
                        graph.clone(),
                        &pipeline::Context::for_profile(before),
                        &NoCallees,
                        Some(&mut fork),
                    );
                    assert_eq!(answer, fork.answer(), "0x{:x} ({format})", graph.entry);
                    explicit.0 += 1;
                    explicit.1 += usize::from(answer.is_some());
                }
            }
        }
        assert!(answered > 0);
        // Some graph took the layer, and each of those was answered.
        assert!(explicit.0 > 0);
        assert_eq!(explicit.0, explicit.1);
    }

    #[test]
    fn pipeline_reproduces_every_legacy_profile_byte_for_byte() {
        let x86_64 = instruction_corpus(64, 2048);
        let i386 = instruction_corpus(32, 2048);
        let through = |schemas: std::ops::RangeInclusive<u32>, owned: bool| {
            [
                pipeline_corpus_digest("x86_64", "pe", &x86_64, schemas.clone(), owned),
                pipeline_corpus_digest("x86_64", "elf", &x86_64, schemas.clone(), owned),
                pipeline_corpus_digest("i386", "elf", &i386, schemas, owned),
            ]
        };
        // Semantic profiles 10 through 34: sweep profiles up to v44.
        assert_eq!(through(1..=31, false), LEGACY_CORPUS_DIGESTS);
        // Semantic profile 35: sweep profile v45, the default before the
        // native pipeline. `legacy_for_ir` still selects it.
        assert_eq!(through(32..=32, false), SCHEMA_32_CORPUS_DIGESTS);
        assert_eq!(through(32..=32, true), SCHEMA_32_CORPUS_DIGESTS);
        assert_eq!(pipeline::Context::legacy_for_ir(32).profile.id, 35);
        assert_eq!(
            profile::base_profile_id(pipeline::Context::current().profile.id),
            profile::ARM32_INDIRECT_PROFILE
        );
        let previous = profile::profile(profile::MACHO_VECTOR_COMPARE_ADD_PROFILE).unwrap();
        assert_eq!(previous.id, 59);
        assert_eq!(previous.ir_schema, 44);
    }

    #[test]
    fn native_profile_builds_validated_hir_for_an_instruction_corpus() {
        use crate::decompile::eval::{self, HirError};
        use crate::decompile::hir::Op;
        use crate::decompile::ssa_build::{self, BuildOptions};

        let corpus = instruction_corpus(64, 4096);
        let context = pipeline::Context::for_profile(profile::native());
        let (mut compared, mut functions, mut lowered, mut recorded) = (0, 0, 0, 0);
        let (mut values_built, mut values_stored) = (0, 0);
        let mut skipped = BTreeMap::<String, usize>::new();
        for graph in corpus_graphs("x86_64", "pe", &corpus) {
            let output = pipeline::run(&graph, &context);
            assert_eq!(output.profile.id, 39);
            assert_eq!(output.fallback, None);
            let function = output
                .ssa
                .hir()
                .expect("a native profile stores pruned SSA");
            function.validate().unwrap();
            // The stored function is the simplified one. The function as
            // built is what the IR is compared with exactly; the stored
            // one is then compared with the function as built. Profile 36
            // names call results and turns jumps through import slots
            // into tail calls before it simplifies.
            let options = BuildOptions {
                call_results: true,
                ..BuildOptions::default()
            };
            let mut built = ssa_build::build(&output.ir, &options)
                .expect("the pipeline built it")
                .function;
            crate::decompile::calls::prepare(
                &mut built,
                output.side.as_ref(),
                output.ir.schema_version,
            );
            crate::decompile::structure_tail::indirect_tail_calls(
                &mut built,
                output.side.as_ref(),
                false,
                false,
                output.ir.schema_version,
            );
            built.validate().unwrap();
            let simplify = output.simplify.as_ref().expect("profile 36 simplifies");
            assert_eq!(simplify.limit, None);
            assert_eq!(simplify.values_before, built.values.len());
            assert_eq!(simplify.values_after, function.values.len());
            values_built += built.values.len();
            values_stored += function.values.len();
            assert_eq!(output.ssa.schema_version(), 9);
            assert_eq!(output.decompilation.schema_version, 11);
            assert_eq!(output.decompilation.ssa_schema_version, 9);
            assert_eq!(output.side.as_ref().unwrap().architecture, "x86_64");
            for (id, value) in function.values.iter().enumerate() {
                if matches!(value.op, Op::Unknown { .. }) {
                    assert!(
                        value.uses > 0,
                        "v{id} {:?}\n{}",
                        value.op,
                        output.decompilation.text()
                    );
                }
            }
            // Every line with a source cites the bytes the graph recorded
            // at that address: the lowest address its tokens cite through
            // the stored provenance document. Every instruction is cited
            // by some token or has a recorded fate.
            let records: BTreeMap<u64, &InstructionRecord> = graph.blocks[0]
                .instructions
                .iter()
                .map(|record| (record.address, record))
                .collect();
            let provenance = output.provenance.as_ref().expect("profile 36 stores one");
            assert_eq!(provenance.instructions.len(), function.insns.len());
            for line in &output.decompilation.lines {
                let Some(span) = &line.source else { continue };
                let record = records[&span.address];
                assert_eq!(
                    (span.size, &span.bytes),
                    (record.size, &record.bytes.to_hex())
                );
                let lowest = line
                    .tokens
                    .iter()
                    .flat_map(|token| provenance.members(token.origin))
                    .map(|&instruction| provenance.instructions[instruction as usize].0)
                    .min();
                assert_eq!(lowest, Some(span.address), "{}", line.text);
            }
            assert_eq!(
                provenance.uncited(&output.decompilation.lines),
                None,
                "{}",
                output.decompilation.text()
            );
            functions += 1;
            lowered += function.insns.len();
            recorded += graph.instruction_count;
            // Instructions after an unconditional transfer in the middle
            // of a corpus block are reported, not silently dropped.
            if function.insns.len() < graph.instruction_count {
                assert!(function.has_issue(crate::decompile::hir::IssueKind::UnreachableBlock));
            }
            for seed in 1..4 {
                let expected = match eval::run_ir(&output.ir, seed, 16) {
                    Ok(trace) => trace,
                    Err(eval::Unmodeled(what)) => {
                        *skipped.entry(what).or_default() += 1;
                        continue;
                    }
                };
                let actual = match eval::run_hir(&built, seed, 16) {
                    Ok(trace) => trace,
                    Err(HirError::Unmodeled(eval::Unmodeled(what))) => {
                        *skipped.entry(what).or_default() += 1;
                        continue;
                    }
                    Err(HirError::Invalid(what)) => {
                        panic!("{what}\n{}", output.decompilation.text())
                    }
                };
                eval::check_refines(&expected, &actual).unwrap_or_else(|error| {
                    panic!("seed {seed}: {error}\n{}", output.decompilation.text())
                });
                // Simplification only adds knowledge: wherever the trace
                // of the function as built is defined, the stored
                // function's trace is equal.
                let stored = eval::run_hir(function, seed, 16).unwrap_or_else(|error| {
                    panic!("seed {seed}: {error:?}\n{}", output.decompilation.text())
                });
                eval::check_refines_hir(&actual, &stored).unwrap_or_else(|error| {
                    panic!(
                        "seed {seed}: {error}\nas built:\n{}\nstored:\n{}",
                        crate::decompile::listing::render(&output.ir, &built, output.profile)
                            .text(),
                        output.decompilation.text()
                    )
                });
                // The emitted statements, run as they are printed, say
                // nothing the IR contradicts.
                let emitted = output.emitted.as_ref().expect("profile 36 emits");
                let tree = eval::run_tree(function, &emitted.tree, &emitted.calls, seed, 100_000)
                    .unwrap_or_else(|error| {
                        panic!("seed {seed}: {error:?}\n{}", output.decompilation.text())
                    });
                eval::check_refines_tree(&expected, &tree).unwrap_or_else(|error| {
                    panic!("seed {seed}: {error}\n{}", output.decompilation.text())
                });
                compared += 1;
            }
        }
        eprintln!(
            "{functions} functions, {lowered} of {recorded} instructions lowered, \
             {compared} traces compared, skipped {skipped:?}, \
             values {values_built} as built and {values_stored} stored"
        );
        assert_eq!(functions, 128);
        assert!(compared >= 60, "{compared}");
        assert!(values_stored < values_built);
    }

    #[test]
    fn native_profile_falls_back_to_the_legacy_output_at_a_resource_limit() {
        use crate::decompile::pipeline::Fallback;
        use crate::decompile::ssa_build::BuildOptions;

        let corpus = instruction_corpus(64, 64);
        let graph = corpus_graphs("x86_64", "pe", &corpus).next().unwrap();
        let ir = lift_function(&graph);
        let options = BuildOptions {
            work_budget: 3,
            ..BuildOptions::default()
        };
        let output = pipeline::native(
            ir.clone(),
            None,
            profile::native(),
            &options,
            &crate::decompile::calls::NoCallees,
        );
        assert!(matches!(
            output.fallback,
            Some(Fallback::ResourceLimit { .. })
        ));
        assert_eq!(output.profile.id, 39);
        // The previous stage's output: the legacy SSA and its rendering,
        // with one more unknown that names the stage that ran out.
        let ssa = build_ssa(&ir);
        let legacy = render(&ir, &ssa);
        assert_eq!(
            serde_json::to_vec(output.ssa.legacy().unwrap()).unwrap(),
            serde_json::to_vec(&ssa).unwrap()
        );
        assert_eq!(output.decompilation.text(), legacy.text());
        assert_eq!(
            output.decompilation.unknowns.len(),
            legacy.unknowns.len() + 1
        );
        let reason = &output.decompilation.unknowns.last().unwrap().reason;
        assert!(reason.starts_with("resource limit in "), "{reason}");
        assert_ne!(output.decompilation.status, DecompilationStatus::Complete);
    }

    #[test]
    fn native_profile_keeps_a_partially_simplified_function_at_a_simplify_limit() {
        use crate::decompile::hir::IssueKind;
        use crate::decompile::ssa_build::{self, BuildOptions};

        let corpus = instruction_corpus(64, 64);
        let graph = corpus_graphs("x86_64", "pe", &corpus).next().unwrap();
        let ir = lift_function(&graph);
        let build = ssa_build::build(&ir, &BuildOptions::default()).unwrap();
        // Enough to build the function and ten steps more: construction
        // succeeds and simplification runs out at once.
        let options = BuildOptions {
            work_budget: build.stats.work + 10,
            ..BuildOptions::default()
        };
        let output = pipeline::native(
            ir.clone(),
            None,
            profile::native(),
            &options,
            &crate::decompile::calls::NoCallees,
        );
        // The function stands, partially simplified, and says which stage
        // stopped. Nothing of the budget is left for the emitter, so the
        // text is that of the stage before it: the flat listing.
        assert_eq!(
            output.fallback,
            Some(pipeline::Fallback::Emitter {
                error: crate::decompile::emit::EmitError::Limit(
                    crate::decompile::limits::LimitHit {
                        stage: crate::decompile::limits::Stage::Emit
                    }
                )
            })
        );
        assert!(output.decompilation.unknowns.iter().any(|unknown| {
            unknown
                .reason
                .starts_with("resource limit in the emitter (emit)")
        }));
        assert!(output.emitted.is_none());
        assert_eq!(output.profile.id, 39);
        let stats = output.simplify.as_ref().expect("profile 36 simplifies");
        assert!(stats.limit.is_some());
        let function = output.ssa.hir().expect("pruned SSA");
        function.validate().unwrap();
        assert!(function.has_issue(IssueKind::SimplifyLimit));
        assert!(output.decompilation.unknowns.iter().any(|unknown| {
            unknown
                .reason
                .starts_with("simplification stopped at a resource limit")
        }));
        assert_ne!(output.decompilation.status, DecompilationStatus::Complete);
        // The whole budget is enough, and then nothing is reported.
        let full = pipeline::native(
            ir,
            None,
            profile::native(),
            &BuildOptions::default(),
            &crate::decompile::calls::NoCallees,
        );
        assert_eq!(full.fallback, None);
        assert!(full.emitted.is_some());
        assert_eq!(full.simplify.as_ref().unwrap().limit, None);
        let simplified = full.ssa.hir().unwrap();
        assert!(!simplified.has_issue(IssueKind::SimplifyLimit));
        assert!(simplified.values.len() <= function.values.len());
    }

    /// The flat-listing fallback of a function whose result every caller
    /// ignores keeps the dropped-return evidence the typed text shows.
    #[test]
    fn an_emitter_fallback_keeps_a_dropped_return_visible() {
        use crate::decompile::calls::CalleeSource;
        use crate::decompile::ssa_build::{self, BuildOptions};
        use std::sync::Arc;

        // `mov eax, 7; ret`: the function shows an integer result.
        let ir = lift_function(&FunctionGraph {
            schema_version: 1,
            stage: "test".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 16,
                max_blocks: 4,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 2,
            blocks: vec![block(0x1000, &[&[0xb8, 7, 0, 0, 0], &[0xc3]], Vec::new())],
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        });
        let build = ssa_build::build(&ir, &BuildOptions::default()).unwrap();
        struct UnreadCallers;
        impl CalleeSource for UnreadCallers {
            fn unread_result(
                &self,
                _: u64,
            ) -> Option<Arc<crate::decompile::return_uses::UnreadResult>> {
                Some(Arc::new(crate::decompile::return_uses::UnreadResult {
                    calls: vec![0x1000],
                    jumps: Vec::new(),
                    float_handed_on: false,
                    reached_calls: Default::default(),
                    vector: None,
                    handed_on: Vec::new(),
                    leftover: None,
                }))
            }
        }
        // Enough to build the function and ten steps more.
        let options = BuildOptions {
            work_budget: build.stats.work + 10,
            ..BuildOptions::default()
        };
        let output = pipeline::native(ir, None, profile::current(), &options, &UnreadCallers);
        assert!(
            matches!(output.fallback, Some(pipeline::Fallback::Emitter { .. })),
            "{:?}",
            output.fallback
        );
        let returns = output
            .decompilation
            .library_types
            .as_ref()
            .and_then(|types| types.returns.as_ref())
            .expect("the dropped return is kept in the fallback");
        assert_eq!(returns.ty, "void");
        assert_eq!(returns.source, "callers");
        assert_eq!(returns.via, ["0x1000"]);
        assert!(
            output.decompilation.unknowns.iter().any(|unknown| {
                unknown.reason.contains("the return value is not shown")
                    && unknown.reason.contains("(1 site)")
                    && unknown.reason.contains("flat listing")
            }),
            "{:?}",
            output.decompilation.unknowns
        );
    }

    #[test]
    fn core_schema_binds_every_effect_of_an_instruction_corpus() {
        use crate::ssa::SsaIssue;

        let corpus = instruction_corpus(64, 4096);
        let mut statuses = [0usize; 3];
        for graph in corpus_graphs("x86_64", "pe", &corpus) {
            let ir = lift_function(&graph);
            let ssa = build_ssa(&ir);
            for issue in [
                SsaIssue::SourceSchema,
                SsaIssue::ConflictingWrites,
                SsaIssue::ResourceLimit,
            ] {
                assert!(!ssa.issues.contains(&issue), "{issue:?}: {ir:?}");
            }
            let rendered = render(&ir, &ssa);
            let text = rendered.text();
            // Neither fallback appears when every effect has its outputs.
            assert!(!text.contains("observe_effect("), "{text}");
            assert!(!text.contains("unknown_effects();"), "{text}");
            assert!(
                !rendered
                    .unknowns
                    .iter()
                    .any(|unknown| unknown.reason.starts_with("missing SSA")),
                "{text}"
            );
            let covered = |count: fn(&crate::ir::MnemonicLiftCoverage) -> usize| -> usize {
                ir.lift_coverage.iter().map(count).sum()
            };
            assert_eq!(
                (
                    covered(|row| row.exact),
                    covered(|row| row.partial),
                    covered(|row| row.opaque)
                ),
                (ir.exact_count, ir.partial_count, ir.opaque_count)
            );
            for instruction in &ir.blocks[0].instructions {
                let unmodeled = instruction.effects.iter().any(|effect| {
                    matches!(
                        effect,
                        Effect::Opaque { .. }
                            | Effect::BoundedOpaque { .. }
                            | Effect::Call { .. }
                            | Effect::AbiCall { .. }
                    )
                });
                // An exact instruction never carries an unmodeled effect,
                // and every other instruction names one.
                assert_eq!(
                    instruction.status != LiftStatus::Exact,
                    unmodeled,
                    "{instruction:?}"
                );
                statuses[match instruction.status {
                    LiftStatus::Exact => 0,
                    LiftStatus::Partial => 1,
                    LiftStatus::Opaque => 2,
                }] += 1;
            }
        }
        // The corpus exercises all three outcomes.
        assert!(statuses.iter().all(|count| *count > 10), "{statuses:?}");
    }

    #[test]
    fn counted_branch_outside_a_two_way_block_end_is_not_folded_into_an_arm() {
        // je 0x1004; loop <target>; ret. The loop block records a single
        // successor, either because its target equals the fallthrough or
        // because the taken edge was pruned from the recovered graph.
        for (loop_bytes, taken) in [
            (&[0xe2, 0x00][..], "goto L_1004;"),
            (&[0xe2, 0x10], "jump_unrecovered(0x1014);"),
            (&[0xe3, 0x00], "goto L_1004;"),
        ] {
            let result = decompile(vec![
                block(0x1000, &[&[0x74, 0x02]], vec![0x1004, 0x1002]),
                block(0x1002, &[loop_bytes], vec![0x1004]),
                block(0x1004, &[&[0xc3]], vec![]),
            ]);
            let text = result.text();
            // A structured arm would place the branch before the arm's phi
            // copies, so the taken path would skip them.
            assert!(!text.contains("} else {"), "{text}");
            assert!(text.contains("L_1002:"), "{text}");
            let lines: Vec<_> = text.lines().map(str::trim).collect();
            let label = lines.iter().position(|line| *line == "L_1002:").unwrap();
            let branch = label
                + lines[label..]
                    .iter()
                    .position(|line| line.starts_with("if ("))
                    .unwrap_or_else(|| panic!("no counted branch in:\n{text}"));
            assert!(lines[branch].ends_with(taken), "{text}");
            // Nothing but the fallthrough edge follows it inside the block,
            // and the join keeps its phi definitions.
            assert_eq!(lines[branch + 1], "goto L_1004;", "{text}");
            assert_eq!(lines[branch + 2], "L_1004:", "{text}");
            assert!(lines[branch + 3].contains(" = phi("), "{text}");
        }
        // The same diamond without a counted branch is still structured.
        let structured = decompile(vec![
            block(0x1000, &[&[0x74, 0x02]], vec![0x1004, 0x1002]),
            block(0x1002, &[&[0xff, 0xc9]], vec![0x1004]), // dec ecx
            block(0x1004, &[&[0xc3]], vec![]),
        ]);
        assert!(
            structured.text().contains("} else {"),
            "{}",
            structured.text()
        );
        // A counted branch with both edges recorded keeps its labelled form
        // and leaves an unrelated diamond in the same function structured.
        let mixed = decompile(vec![
            block(0x1000, &[&[0x74, 0x02]], vec![0x1004, 0x1002]),
            block(0x1002, &[&[0xff, 0xc9]], vec![0x1004]),
            block(0x1004, &[&[0x90]], vec![0x1005]),
            block(0x1005, &[&[0xe2, 0xfe]], vec![0x1005, 0x1007]), // loop 0x1005
            block(0x1007, &[&[0xc3]], vec![]),
        ]);
        let text = mixed.text();
        assert!(text.contains("} else {"), "{text}");
        assert!(text.contains(" - 1) != 0) goto L_1005;"), "{text}");
    }

    #[test]
    fn system_call_bound_covers_the_segment_bases() {
        let graph = corpus_graphs(
            "x86_64",
            "elf",
            &[
                vec![0x64, 0x48, 0x8b, 0x03], // mov rax, fs:[rbx]
                vec![0x0f, 0x05],             // syscall
                vec![0x64, 0x48, 0x8b, 0x0b], // mov rcx, fs:[rbx]
                vec![0x65, 0x48, 0x8b, 0x13], // mov rdx, gs:[rbx]
                vec![0xc3],                   // ret
            ],
        )
        .next()
        .unwrap();
        let ir = lift_function(&graph);
        let ssa = build_ssa(&ir);
        let base = |index: usize, segment: &str| {
            let variable = Variable::SegmentBase {
                segment: segment.to_owned(),
            };
            ssa.blocks[0].instructions[index].effects[0]
                .reads
                .iter()
                .copied()
                .find(|id| ssa.definitions[*id as usize].variable == variable)
                .unwrap_or_else(|| panic!("instruction {index} reads no {segment} base"))
        };
        // arch_prctl and set_thread_area install new bases, so the base a
        // load uses after the call is not the one in use before it.
        let before = base(0, "fs");
        let after = base(2, "fs");
        assert_ne!(before, after);
        assert_eq!(
            ssa.definitions[before as usize].origin,
            DefinitionOrigin::LiveIn
        );
        for id in [after, base(3, "gs")] {
            assert!(matches!(
                ssa.definitions[id as usize].origin,
                DefinitionOrigin::Unknown {
                    instruction: 0x1004,
                    ..
                }
            ));
        }
        // RBX is outside the bound and still addresses both loads.
        let rbx = |index: usize| {
            ssa.blocks[0].instructions[index].effects[0]
                .reads
                .iter()
                .copied()
                .find(|id| {
                    ssa.definitions[*id as usize].variable
                        == Variable::Register { root: "rbx".into() }
                })
                .unwrap()
        };
        assert_eq!(rbx(0), rbx(2));
        let text = render(&ir, &ssa).text();
        assert!(text.contains("fs_base, gs_base, flags"), "{text}");
        assert!(
            text.contains("assumes a Linux, BSD or Windows x86-64 kernel"),
            "{text}"
        );
    }
}
