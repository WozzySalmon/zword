//! Versioned semantic effects for the decompiler pipeline.
//!
//! Every expression reads the machine state immediately before its instruction.
//! Effects from one instruction commit together. Unsupported effects are explicit;
//! consumers must never treat an opaque instruction as a no-op.

use std::sync::Arc;

use iced_x86::{ConditionCode, FlowControl, Instruction, Mnemonic, OpKind, Register};
use serde::{Deserialize, Serialize};

use crate::analysis::{
    AnalysisStatus, BoundaryConfidence, FunctionGraph, GoCallEvidence, InstructionRecord,
};
use crate::pe_import_calls::PeImportTransfer;

#[path = "r5900_ir.rs"]
mod r5900_ir;
pub(crate) use r5900_ir::r5900_defined_domain_partial;

#[path = "aarch64_intrinsic.rs"]
pub(crate) mod aarch64_intrinsic;
#[path = "aarch64_ir.rs"]
mod aarch64_ir;
#[path = "aarch64_system_ir.rs"]
mod aarch64_system_ir;
pub use aarch64_intrinsic::{
    Aarch64IntrinsicOp, Aarch64Permute, Aarch64Reduction, Aarch64VectorCompare,
};
pub(crate) use aarch64_system_ir::TINDEX;
#[path = "power_vector.rs"]
pub(crate) mod power_vector;
pub use power_vector::{PowerVectorKind, PowerVectorOp};
#[path = "arm32_ir.rs"]
mod arm32_ir;
mod mips_delay;
#[path = "x86_16_ir.rs"]
mod x86_16_ir;
#[path = "x86_32_ir.rs"]
mod x86_32_ir;
#[path = "x86_byte_order.rs"]
mod x86_byte_order;
#[path = "x86_core.rs"]
mod x86_core;
#[cfg(test)]
#[path = "x86_eval.rs"]
mod x86_eval;
#[path = "x86_integer_bits.rs"]
mod x86_integer_bits;
#[path = "x86_simd.rs"]
mod x86_simd;
#[path = "x86_simd_shuffle.rs"]
mod x86_simd_shuffle;

pub(crate) const LEGACY_IR_SCHEMA_VERSION: u32 = 7;
pub(crate) const PREVIOUS_IR_SCHEMA_VERSION: u32 = 8;
pub(crate) const BITFIELD_IR_SCHEMA_VERSION: u32 = 9;
pub(crate) const RETURN_IR_SCHEMA_VERSION: u32 = 10;
pub(crate) const VECTOR_IR_SCHEMA_VERSION: u32 = 11;
pub(crate) const WIDE_INTEGER_IR_SCHEMA_VERSION: u32 = 12;
pub(crate) const GO_CALL_IR_SCHEMA_VERSION: u32 = 13;
pub(crate) const PE_IMPORT_IR_SCHEMA_VERSION: u32 = 14;
pub(crate) const AARCH64_VECTOR_IR_SCHEMA_VERSION: u32 = 15;
pub(crate) const AARCH64_MULTI_VECTOR_IR_SCHEMA_VERSION: u32 = 16;
pub(crate) const PACKED_INTEGER_IR_SCHEMA_VERSION: u32 = 17;
pub(crate) const I386_IR_SCHEMA_VERSION: u32 = 18;
pub(crate) const I386_INTEGER_IR_SCHEMA_VERSION: u32 = 19;
pub(crate) const I386_GO_CALL_IR_SCHEMA_VERSION: u32 = 20;
pub(crate) const I386_SEGMENT_IR_SCHEMA_VERSION: u32 = 21;
pub(crate) const ARM32_IR_SCHEMA_VERSION: u32 = 22;
pub(crate) const ARM32_CONTROL_IR_SCHEMA_VERSION: u32 = 23;
pub(crate) const THUMB_IT_IR_SCHEMA_VERSION: u32 = 24;
pub(crate) const ARM32_TRANSFERS_IR_SCHEMA_VERSION: u32 = 25;
pub(crate) const ARM32_WIDE_IR_SCHEMA_VERSION: u32 = 26;
pub(crate) const ARM32_PARALLEL_IR_SCHEMA_VERSION: u32 = 27;
pub(crate) const AARCH64_SCALAR_FP_IR_SCHEMA_VERSION: u32 = 28;
pub(crate) const AARCH64_ROUNDING_IR_SCHEMA_VERSION: u32 = 29;
pub(crate) const AARCH64_ARITHMETIC_IR_SCHEMA_VERSION: u32 = 30;
pub(crate) const AARCH64_PACKED_FP_IR_SCHEMA_VERSION: u32 = 31;
/// x86-64 carry, rotate, exchange, BMI, string, system and flag instructions,
/// atomic and repeat prefixes, and decoder-bounded opaque effects.
pub(crate) const X86_CORE_IR_SCHEMA_VERSION: u32 = 32;
/// The newest schema of the legacy pipeline (semantic profiles up to 35).
pub const IR_SCHEMA_VERSION: u32 = X86_CORE_IR_SCHEMA_VERSION;
/// Displacement-only x86-64 memory operands in every integer instruction,
/// Windows fail-fast, and A64 pointer authentication, traps, division,
/// conditional compares, multiply-long, register-offset stores,
/// acquire/release and LSE atomics, exclusive stores and bit reversal.
/// Only native semantic profiles lift with it.
pub(crate) const NATIVE_COVERAGE_IR_SCHEMA_VERSION: u32 = 33;
/// A64 instructions that explicitly use the FEAT_PAuth_LR second modifier.
pub(crate) const AARCH64_PAC_LR_IR_SCHEMA_VERSION: u32 = 34;
/// MIPS-I integer, control-flow and memory effects.
pub(crate) const MIPS_I_IR_SCHEMA_VERSION: u32 = 35;
/// Local MIPS-I calls with explicit O32 effects after the delay slot.
pub(crate) const MIPS_O32_IR_SCHEMA_VERSION: u32 = 36;
/// Successful AArch64 reads and writes of PSTATE.DIT.
pub(crate) const AARCH64_DIT_IR_SCHEMA_VERSION: u32 = 37;
pub(crate) const AARCH64_DIT_BIT_MASK: u64 = 1 << 24;
/// MIPS-I multiplication and the defined domain of division in HI and LO.
pub(crate) const MIPS_HI_LO_IR_SCHEMA_VERSION: u32 = 38;
pub const NATIVE_IR_SCHEMA_VERSION: u32 = MIPS_HI_LO_IR_SCHEMA_VERSION;
pub(crate) const PPU_CONDITION_IR_SCHEMA_VERSION: u32 = 39;
pub(crate) const SPU_LOCAL_STORE_IR_SCHEMA_VERSION: u32 = 40;
pub(crate) const R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION: u32 = 41;
pub(crate) const R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION: u32 = 42;
pub(crate) const R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION: u32 = 43;
/// A64 AdvSIMD integer lane equality, pairwise addition, and unsigned lane moves.
pub(crate) const AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION: u32 = 44;
/// A64 Advanced SIMD AES register transformations.
pub(crate) const AARCH64_AES_IR_SCHEMA_VERSION: u32 = 45;
/// VEX VMOVD and VMOVQ from the low XMM lane to a general register.
pub(crate) const X86_VEX_EXTRACT_IR_SCHEMA_VERSION: u32 = 46;
/// A64 system register reads and writes, PSTATE field writes, SYS and SYSL,
/// barriers, hints, SVC, HVC and SMC (`Effect::Aarch64System`).
pub(crate) const AARCH64_SYSTEM_IR_SCHEMA_VERSION: u32 = 47;
/// Legacy SSE2 packed conversions between doubleword integers, single and
/// double precision in XMM registers: CVTDQ2PD, CVTDQ2PS, CVTPS2PD, CVTPD2PS,
/// CVTPS2DQ, CVTPD2DQ, CVTTPS2DQ and CVTTPD2DQ (PE32+ x86-64 graphs).
pub(crate) const X86_PACKED_CONVERT_IR_SCHEMA_VERSION: u32 = 48;
/// A64 instructions of Windows ARM64 code that schema 47 leaves opaque
/// (`aarch64_pe_gaps_ir`), semantic row 80 and sweep profile v121. The
/// number leaves 49 to 59 to schemas of other landings.
pub(crate) const AARCH64_PE_GAPS_IR_SCHEMA_VERSION: u32 = 60;
/// 32-bit x86 Windows calls (PE i386 graphs): indirect calls, and calls
/// modeled under `__cdecl`, `__stdcall`, `__fastcall` or `__thiscall` from
/// the evidence `crate::x86_32_abi` reads (`CallConvention::I386`).
pub(crate) const I386_ABI_IR_SCHEMA_VERSION: u32 = 49;
/// ARM32 register calls (`BLX Rm`), register branches other than returns
/// (`BX Rm`), Thumb table branches (`TBB`, `TBH`), loads of PC from a jump
/// table (`LDR PC, [Rn, Rm, LSL #n]`, `LDR PC, [Rn, #imm]`) and 16-bit
/// Thumb `ADR`, which earlier schemas leave opaque (`arm32_indirect_ir`),
/// and 16-bit Thumb `LSLS`, `LSRS`, `ASRS` by an immediate, `NEGS`, `MULS`,
/// `BICS` and `MVNS` outside an IT block (`arm32_narrow_ir`), system
/// instructions as `Effect::Arm32System` (`arm32_system_ir`), and bitfields
/// and extends (`arm32_bitfield_ir`), and VFP loads, stores, register
/// transfers and arithmetic (`arm32_float_ir`); semantic row 85. Every
/// other architecture lifts as under schema 60.
pub(crate) const ARM32_INDIRECT_IR_SCHEMA_VERSION: u32 = 61;

/// The ARM32 pseudo-register holding FPSCR's control fields and reserved
/// bits (IR schema 61, `arm32_float_ir`).
pub(crate) const ARM32_FPSCR: &str = "arm_fpscr";
/// The ARM32 pseudo-register holding FPSCR.NZCV in bits 31:28.
pub(crate) const ARM32_FPSCR_NZCV: &str = "arm_fpscr_nzcv";
/// The ARM32 pseudo-register holding FPSCR's QC bit and cumulative
/// exception flags.
pub(crate) const ARM32_FPSCR_STATUS: &str = "arm_fpscr_status";
/// The ARM32 pseudo-register read for the word a store of the PC writes
/// (semantic profile bit 97, `arm32_apcs_ir`): the address of the
/// instruction plus 8 or plus 12, as the core defines. No instruction
/// writes it, and its value is not the function's to know: the HIR builder
/// reads it as an unknown of the reading instruction (`ssa_build`).
pub(crate) const ARM32_PC_STORE: &str = "arm_pc_store";
/// The reason of the bounded effect a profiling call of ARM32 code
/// compiled with `-pg` has besides its writes (semantic profile bit 97,
/// `arm32_apcs_ir`): the registers the entry may change are unknown after
/// it, and nothing else is. It names a rule, not a gap, so the HIR builder
/// leaves those registers unknown without an opaque statement.
pub(crate) const ARM32_PROFILING_CLOBBER: &str = "registers a profiling entry may change";

/// PowerPC scalar floating point (`Effect::PowerFloat`: arithmetic,
/// conversions, compares and single-precision loads and stores), `stmw` as
/// one `Effect::StoreWords32`, and Gekko/Broadway quantized paired-single
/// loads and stores with GQR0 (`I = 0`) as memory accesses: the PowerPC
/// profile layer (`profile::has_power_float`). Earlier schemas keep the
/// v0.2.0 PowerPC lift, so the artifacts of frozen profiles reproduce. This
/// fork numbers its schemas from 1000, clear of the ones zword adds.
pub(crate) const POWER_FLOAT_IR_SCHEMA_VERSION: u32 = 1061;

pub use crate::x86_32_abi::{I386Basis, I386Call, I386Kind};

pub(crate) const fn supports_schema(version: u32) -> bool {
    matches!(
        version,
        LEGACY_IR_SCHEMA_VERSION
            | PREVIOUS_IR_SCHEMA_VERSION
            | BITFIELD_IR_SCHEMA_VERSION
            | RETURN_IR_SCHEMA_VERSION
            | VECTOR_IR_SCHEMA_VERSION
            | WIDE_INTEGER_IR_SCHEMA_VERSION
            | GO_CALL_IR_SCHEMA_VERSION
            | PE_IMPORT_IR_SCHEMA_VERSION
            | AARCH64_VECTOR_IR_SCHEMA_VERSION
            | AARCH64_MULTI_VECTOR_IR_SCHEMA_VERSION
            | PACKED_INTEGER_IR_SCHEMA_VERSION
            | I386_IR_SCHEMA_VERSION
            | I386_INTEGER_IR_SCHEMA_VERSION
            | I386_GO_CALL_IR_SCHEMA_VERSION
            | I386_SEGMENT_IR_SCHEMA_VERSION
            | ARM32_IR_SCHEMA_VERSION
            | ARM32_CONTROL_IR_SCHEMA_VERSION
            | THUMB_IT_IR_SCHEMA_VERSION
            | ARM32_TRANSFERS_IR_SCHEMA_VERSION
            | ARM32_WIDE_IR_SCHEMA_VERSION
            | ARM32_PARALLEL_IR_SCHEMA_VERSION
            | AARCH64_SCALAR_FP_IR_SCHEMA_VERSION
            | AARCH64_ROUNDING_IR_SCHEMA_VERSION
            | AARCH64_ARITHMETIC_IR_SCHEMA_VERSION
            | AARCH64_PACKED_FP_IR_SCHEMA_VERSION
            | IR_SCHEMA_VERSION
            | NATIVE_COVERAGE_IR_SCHEMA_VERSION
            | AARCH64_PAC_LR_IR_SCHEMA_VERSION
            | MIPS_I_IR_SCHEMA_VERSION
            | MIPS_O32_IR_SCHEMA_VERSION
            | AARCH64_DIT_IR_SCHEMA_VERSION
            | MIPS_HI_LO_IR_SCHEMA_VERSION
            | PPU_CONDITION_IR_SCHEMA_VERSION
            | SPU_LOCAL_STORE_IR_SCHEMA_VERSION
            | R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION
            | R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION
            | R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION
            | AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION
            | AARCH64_AES_IR_SCHEMA_VERSION
            | X86_VEX_EXTRACT_IR_SCHEMA_VERSION
            | AARCH64_SYSTEM_IR_SCHEMA_VERSION
            | X86_PACKED_CONVERT_IR_SCHEMA_VERSION
            | I386_ABI_IR_SCHEMA_VERSION
            | AARCH64_PE_GAPS_IR_SCHEMA_VERSION
            | ARM32_INDIRECT_IR_SCHEMA_VERSION
            | POWER_FLOAT_IR_SCHEMA_VERSION
    )
}

/// Whether schema 60 lifts an A64 instruction of this graph that
/// `earlier_schema` leaves opaque.
pub(crate) fn graph_has_aarch64_pe_gaps(graph: &FunctionGraph, earlier_schema: u32) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::Aarch64PeGaps,
        earlier_schema,
        || read_graph_has_aarch64_pe_gaps(graph, earlier_schema),
    )
}

fn read_graph_has_aarch64_pe_gaps(graph: &FunctionGraph, earlier_schema: u32) -> bool {
    crate::aarch64::is_aarch64(&graph.architecture)
        && earlier_schema < AARCH64_PE_GAPS_IR_SCHEMA_VERSION
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|record| {
                aarch64_system_word(record).is_some_and(aarch64_ir::is_pe_gaps_candidate)
                    && lift_aarch64_record(graph, record, earlier_schema).status
                        == LiftStatus::Opaque
                    && lift_aarch64_record(graph, record, AARCH64_PE_GAPS_IR_SCHEMA_VERSION).status
                        != LiftStatus::Opaque
            })
}

/// Whether schema 47 lifts any instruction of this graph that the earlier
/// schema leaves opaque: the system instructions, integer gaps and SIMD
/// operations of schema 47, and (for an earlier schema before 45) AES and the
/// other A64 lifts added since.
pub(crate) fn graph_has_aarch64_system(graph: &FunctionGraph, earlier_schema: u32) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::Aarch64System,
        earlier_schema,
        || read_graph_has_aarch64_system(graph, earlier_schema),
    )
}

fn read_graph_has_aarch64_system(graph: &FunctionGraph, earlier_schema: u32) -> bool {
    crate::aarch64::is_aarch64(&graph.architecture)
        && earlier_schema < AARCH64_SYSTEM_IR_SCHEMA_VERSION
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|record| {
                // Only the classes schema 47 or a later A64 schema lifts can
                // differ: system and exception words, loads and stores,
                // data processing (register: CRC32, GMI), and Advanced SIMD,
                // crypto and floating point. Other words are not lifted twice.
                aarch64_system_word(record).is_some_and(|word| {
                    let op0 = (word >> 25) & 0xf;
                    matches!(op0, 0b1010 | 0b1011)
                        || op0 & 0b0101 == 0b0100
                        || op0 & 0b0111 == 0b0101
                        || op0 & 0b0111 == 0b0111
                }) && lift_aarch64_record(graph, record, earlier_schema).status
                    == LiftStatus::Opaque
                    && lift_aarch64_record(graph, record, AARCH64_SYSTEM_IR_SCHEMA_VERSION).status
                        != LiftStatus::Opaque
            })
}

/// One A64 record at a schema, as `lift_function_for_schema` lifts it.
pub(crate) fn lift_aarch64_record(
    graph: &FunctionGraph,
    record: &InstructionRecord,
    schema_version: u32,
) -> InstructionIr {
    lift_aarch64_record_with_x1(graph, record, schema_version, false)
}

/// As [`lift_aarch64_record`], with the arm64e.x1 words of semantic profile
/// bit 63 (`aarch64_ir::lift_arm64e_x1`) lifted where `arm64e_x1` is set.
pub(crate) fn lift_aarch64_record_with_x1(
    graph: &FunctionGraph,
    record: &InstructionRecord,
    schema_version: u32,
    arm64e_x1: bool,
) -> InstructionIr {
    lift_aarch64_record_with_layers(
        graph,
        record,
        schema_version,
        arm64e_x1,
        false,
        false,
        false,
    )
}

/// As [`lift_aarch64_record_with_x1`], with the TCHANGEF and TCHANGEB
/// records of semantic profile bit 65 ([`tindex_change_word`]) lifted
/// where `tindex_changes` is set, and the FCCMP and FCCMPE records of bit
/// 69 ([`aarch64_ir::lift_conditional_compare`]) where
/// `conditional_compares` is set, and the SIMD conversions and FABD of bit
/// 74 ([`aarch64_ir::lift_simd_conversion`]) where `simd_conversions` is
/// set.
fn lift_aarch64_record_with_layers(
    graph: &FunctionGraph,
    record: &InstructionRecord,
    schema_version: u32,
    arm64e_x1: bool,
    tindex_changes: bool,
    conditional_compares: bool,
    simd_conversions: bool,
) -> InstructionIr {
    let mut lifted = aarch64_ir::lift_record(
        record,
        graph.schema_version >= crate::analysis::AARCH64_REGISTER_OFFSET_SCHEMA,
        graph.schema_version >= crate::analysis::AARCH64_LITERAL_LOAD_SCHEMA,
        schema_version,
    );
    // Schema 47 lifts what earlier schemas leave opaque and changes nothing
    // else.
    if schema_version >= AARCH64_SYSTEM_IR_SCHEMA_VERSION
        && lifted.status == LiftStatus::Opaque
        && let Some(word) = aarch64_system_word(record)
        && let Some((status, effects)) = aarch64_system_ir::lift(word, &graph.format)
            .or_else(|| aarch64_ir::lift_gaps(word, record.address))
    {
        lifted.status = status;
        lifted.effects = effects;
    }
    // Schema 60 likewise, after schema 47.
    if schema_version >= AARCH64_PE_GAPS_IR_SCHEMA_VERSION
        && lifted.status == LiftStatus::Opaque
        && let Some(word) = aarch64_system_word(record)
        && let Some((status, effects)) = aarch64_ir::lift_pe_gaps(word)
    {
        lifted.status = status;
        lifted.effects = effects;
    }
    // Profile bit 63 likewise, after both.
    if arm64e_x1
        && lifted.status == LiftStatus::Opaque
        && let Some(word) = aarch64_system_word(record)
        && let Some((status, effects)) = aarch64_ir::lift_arm64e_x1(word, record.address)
    {
        lifted.status = status;
        lifted.effects = effects;
    }
    // Profile bit 65 likewise, after all three: the vendored decoder has no
    // encoding for these words, so every earlier lift leaves them opaque.
    if tindex_changes
        && schema_version >= AARCH64_SYSTEM_IR_SCHEMA_VERSION
        && lifted.status == LiftStatus::Opaque
        && let Some(word) = tindex_change_word(graph, record)
        && let Some((status, effects)) = aarch64_system_ir::tindex_change(word)
    {
        lifted.status = status;
        lifted.effects = effects;
    }
    // Profile bit 69 likewise, after all four: every earlier lift leaves
    // FCCMP and FCCMPE opaque.
    if conditional_compares
        && schema_version >= AARCH64_SCALAR_FP_IR_SCHEMA_VERSION
        && lifted.status == LiftStatus::Opaque
        && let Some(word) = conditional_compare_word(graph, record)
        && let Some((status, effects)) = aarch64_ir::lift_conditional_compare(word)
    {
        lifted.status = status;
        lifted.effects = effects;
    }
    // Profile bit 74 likewise, after all five: every earlier lift leaves
    // these words opaque.
    if simd_conversions
        && schema_version >= AARCH64_SCALAR_FP_IR_SCHEMA_VERSION
        && lifted.status == LiftStatus::Opaque
        && let Some(word) = simd_conversion_word(graph, record)
        && let Some((status, effects)) = aarch64_ir::lift_simd_conversion(word)
    {
        lifted.status = status;
        lifted.effects = effects;
    }
    lifted
}

/// The word of a Mach-O AArch64 record that semantic profile bit 74 lifts:
/// a single- or double-precision SIMD scalar or vector SCVTF, UCVTF,
/// FCVTZS or FCVTZU (vector, integer), or FABD (Arm DDI 0602).
fn simd_conversion_word(graph: &FunctionGraph, record: &InstructionRecord) -> Option<u32> {
    (graph.format == "macho" && crate::aarch64::is_aarch64(&graph.architecture))
        .then(|| aarch64_system_word(record))
        .flatten()
        .filter(|&word| aarch64_ir::lift_simd_conversion(word).is_some())
}

/// Whether semantic profile bit 74 may change the lift of `graph`: a
/// record [`simd_conversion_word`] accepts.
pub(crate) fn graph_has_aarch64_simd_conversions(
    graph: &FunctionGraph,
    schema_version: u32,
) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::Aarch64SimdConversions,
        schema_version,
        || read_graph_has_aarch64_simd_conversions(graph, schema_version),
    )
}

fn read_graph_has_aarch64_simd_conversions(graph: &FunctionGraph, schema_version: u32) -> bool {
    schema_version >= AARCH64_SCALAR_FP_IR_SCHEMA_VERSION
        && graph
            .blocks
            .iter()
            .chain(
                graph
                    .exception_cleanup
                    .iter()
                    .flat_map(|cleanup| &cleanup.blocks),
            )
            .flat_map(|block| &block.instructions)
            .any(|record| simd_conversion_word(graph, record).is_some())
}

/// The word of a single- or double-precision FCCMP or FCCMPE record of a
/// Mach-O AArch64 graph (Arm DDI 0602, "FCCMP", "FCCMPE").
fn conditional_compare_word(graph: &FunctionGraph, record: &InstructionRecord) -> Option<u32> {
    (graph.format == "macho" && crate::aarch64::is_aarch64(&graph.architecture))
        .then(|| aarch64_system_word(record))
        .flatten()
        .filter(|&word| aarch64_ir::is_conditional_compare(word))
}

/// Whether semantic profile bit 69 changes the lift of `graph`: a record
/// [`conditional_compare_word`] accepts, which every earlier lift leaves
/// opaque.
pub(crate) fn graph_has_aarch64_conditional_compares(
    graph: &FunctionGraph,
    schema_version: u32,
) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::Aarch64ConditionalCompares,
        schema_version,
        || read_graph_has_aarch64_conditional_compares(graph, schema_version),
    )
}

fn read_graph_has_aarch64_conditional_compares(graph: &FunctionGraph, schema_version: u32) -> bool {
    schema_version >= AARCH64_SCALAR_FP_IR_SCHEMA_VERSION
        && graph
            .blocks
            .iter()
            .chain(
                graph
                    .exception_cleanup
                    .iter()
                    .flat_map(|cleanup| &cleanup.blocks),
            )
            .flat_map(|block| &block.instructions)
            .any(|record| conditional_compare_word(graph, record).is_some())
}

/// Whether a Mach-O AArch64 graph has an indirect branch without a
/// recovered table: the jumps semantic profile bit 70 may judge as tail
/// calls (`structure_tail::IndexWalk`).
pub(crate) fn graph_has_aarch64_open_jumps(graph: &FunctionGraph) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::Aarch64OpenJumps,
        0,
        || read_graph_has_aarch64_open_jumps(graph),
    )
}

fn read_graph_has_aarch64_open_jumps(graph: &FunctionGraph) -> bool {
    graph.format == "macho"
        && crate::aarch64::is_aarch64(&graph.architecture)
        && graph
            .blocks
            .iter()
            .chain(
                graph
                    .exception_cleanup
                    .iter()
                    .flat_map(|cleanup| &cleanup.blocks),
            )
            .flat_map(|block| &block.instructions)
            .any(|record| record.flow == "indirect_branch" && record.jump_table.is_none())
}

/// The word of a TCHANGEF or TCHANGEB record (`aarch64_ext::
/// decode_tindex_change`) that a Mach-O AArch64 graph continues after, as
/// only the analyzer of sweeps v156 and v157 and one-function commands
/// decodes it. Every earlier analyzer ends its path there, the record's
/// flow `opaque`.
fn tindex_change_word(graph: &FunctionGraph, record: &InstructionRecord) -> Option<u32> {
    (graph.format == "macho"
        && crate::aarch64::is_aarch64(&graph.architecture)
        && record.flow == "next")
        .then(|| aarch64_system_word(record))
        .flatten()
        .filter(|&word| crate::aarch64_ext::decode_tindex_change(word).is_some())
}

/// Whether semantic profile bit 65 changes the lift of `graph`: a record
/// [`tindex_change_word`] accepts, which every earlier lift leaves opaque.
pub(crate) fn graph_has_tindex_changes(graph: &FunctionGraph, schema_version: u32) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::TindexChanges,
        schema_version,
        || read_graph_has_tindex_changes(graph, schema_version),
    )
}

fn read_graph_has_tindex_changes(graph: &FunctionGraph, schema_version: u32) -> bool {
    schema_version >= NATIVE_COVERAGE_IR_SCHEMA_VERSION
        && graph
            .blocks
            .iter()
            .chain(
                graph
                    .exception_cleanup
                    .iter()
                    .flat_map(|cleanup| &cleanup.blocks),
            )
            .flat_map(|block| &block.instructions)
            .any(|record| tindex_change_word(graph, record).is_some())
}

/// Whether semantic profile bit 66 can change the text of `graph`: a
/// Mach-O AArch64 graph with an A64 scalar floating-point instruction (the
/// encoding group with bit 30 clear and bits 28 to 25 set: conversions,
/// data processing, comparisons and selects, Arm ARM C4.1.96), whose
/// lift is an `Aarch64Float` or `Aarch64FloatFixed` effect where it is
/// modeled.
pub(crate) fn graph_has_aarch64_scalar_floats(graph: &FunctionGraph, schema_version: u32) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::Aarch64ScalarFloats,
        schema_version,
        || read_graph_has_aarch64_scalar_floats(graph, schema_version),
    )
}

fn read_graph_has_aarch64_scalar_floats(graph: &FunctionGraph, schema_version: u32) -> bool {
    graph.format == "macho"
        && crate::aarch64::is_aarch64(&graph.architecture)
        && schema_version >= NATIVE_COVERAGE_IR_SCHEMA_VERSION
        && graph
            .blocks
            .iter()
            .chain(
                graph
                    .exception_cleanup
                    .iter()
                    .flat_map(|cleanup| &cleanup.blocks),
            )
            .flat_map(|block| &block.instructions)
            .filter_map(aarch64_system_word)
            .any(|word| word & 0x5e00_0000 == 0x1e00_0000)
}

/// Whether semantic profile bit 67 may change the text of `graph`: a
/// Mach-O AArch64 graph with an instruction that may write X1 (or W1)
/// (`decompile::pair_results::may_write_x1`), as one whose value the
/// pair-results layer may show as the high half of a result does.
pub(crate) fn graph_may_write_aarch64_x1(graph: &FunctionGraph, schema_version: u32) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::MayWriteAarch64X1,
        schema_version,
        || read_graph_may_write_aarch64_x1(graph, schema_version),
    )
}

fn read_graph_may_write_aarch64_x1(graph: &FunctionGraph, schema_version: u32) -> bool {
    graph.format == "macho"
        && crate::aarch64::is_aarch64(&graph.architecture)
        && schema_version >= NATIVE_COVERAGE_IR_SCHEMA_VERSION
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(aarch64_system_word)
            .any(|word| {
                crate::aarch64::decode(&word.to_le_bytes()).is_ok_and(|instruction| {
                    crate::decompile::pair_results::may_write_x1(&instruction)
                })
            })
}

/// Whether semantic profile bit 63 changes the lift of `graph`: a Mach-O
/// AArch64 graph with a decoded instruction (not `invalid`) that
/// `aarch64_ir::lift_arm64e_x1` lifts and the lift without the layer leaves
/// opaque. Only arm64e.x1 traversal decodes the FEAT_CSSC, FEAT_CPA and
/// FEAT_CMPBR words (`crate::aarch64_ext`); other graphs record them as
/// invalid.
pub(crate) fn graph_has_arm64e_x1_words(graph: &FunctionGraph, schema_version: u32) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::Arm64eX1Words,
        schema_version,
        || read_graph_has_arm64e_x1_words(graph, schema_version),
    )
}

fn read_graph_has_arm64e_x1_words(graph: &FunctionGraph, schema_version: u32) -> bool {
    if graph.format != "macho"
        || !crate::aarch64::is_aarch64(&graph.architecture)
        || schema_version < NATIVE_COVERAGE_IR_SCHEMA_VERSION
    {
        return false;
    }
    let changes = |record: &InstructionRecord| {
        aarch64_system_word(record).is_some_and(|word| {
            aarch64_ir::lift_arm64e_x1(word, record.address).is_some()
                && lift_aarch64_record(graph, record, schema_version).status == LiftStatus::Opaque
        })
    };
    graph
        .blocks
        .iter()
        .chain(
            graph
                .exception_cleanup
                .iter()
                .flat_map(|cleanup| &cleanup.blocks),
        )
        .flat_map(|block| &block.instructions)
        .any(changes)
}

/// FEAT_MTE LDG reads an allocation tag from the addressed granule.
/// Only a decoded fall-through can authorize the additional lift.
fn aarch64_ldg_word(record: &InstructionRecord) -> Option<u32> {
    if record.pe_import.is_some()
        || record.flow != "next"
        || record.address & 3 != 0
        || record.successors.as_slice() != [record.address.checked_add(4)?]
    {
        return None;
    }
    aarch64_system_word(record).filter(|word| word & 0xffe0_0c00 == 0xd960_0000)
}

/// The previous profile must have left the lift opaque. This layer never
/// adds an edge, chooses an instruction set or revisits a graph stop.
pub(crate) fn graph_has_aarch64_ldg(graph: &FunctionGraph, schema_version: u32) -> bool {
    graph.format == "macho"
        && graph.architecture == "aarch64"
        && schema_version >= AARCH64_PE_GAPS_IR_SCHEMA_VERSION
        && graph
            .blocks
            .iter()
            .chain(graph.exception_cleanup.iter().flat_map(|part| &part.blocks))
            .flat_map(|block| &block.instructions)
            .any(|r| {
                aarch64_ldg_word(r).is_some()
                    && lift_aarch64_record(graph, r, schema_version).status == LiftStatus::Opaque
            })
}

/// Called only after the LDG predicate succeeds. A start inside the
/// graph can be left out only when every incoming edge is a direct,
/// unconditional jump with a single successor (tailcall::starts_in_graph).
/// Keep one path to a tag read independent of the callee names, so even
/// the first trim cannot remove all tag evidence from a published overlay.
pub(crate) fn fileset_ldg_survives_trim(
    graph: &FunctionGraph,
    prior: &crate::decompile::profile::SemanticProfile,
) -> bool {
    if let [only] = graph.blocks.as_slice() {
        return only.start == graph.entry;
    }
    // Bound the scratch space even for a caller-supplied graph. Use the
    // same block ceiling as tailcall and decline duplicate starts.
    if graph.blocks.len() > 1 << 16 {
        return false;
    }
    let mut unseen: std::collections::HashMap<_, _> =
        graph.blocks.iter().map(|b| (b.start, b)).collect();
    if unseen.len() != graph.blocks.len() {
        return false;
    }
    let Some(entry) = unseen.remove(&graph.entry) else {
        return false;
    };
    let lift = |record| {
        lift_aarch64_record_with_layers(
            graph,
            record,
            prior.ir_schema,
            prior.has_arm64e_x1(),
            prior.has_tindex_changes(),
            prior.has_a64_gaps(),
            prior.has_simd_conversions(),
        )
    };
    let mut work = vec![entry];
    while let Some(block) = work.pop() {
        if block.instructions.iter().any(|record| {
            aarch64_ldg_word(record).is_some() && lift(record).status == LiftStatus::Opaque
        }) {
            return true;
        }
        if let [target] = block.successors.as_slice()
            && let Some(last) = block.instructions.last()
            && crate::decompile::tailcall::jump_destination(&lift(last).effects) == Some(*target)
        {
            continue;
        }
        for target in &block.successors {
            if let Some(next) = unseen.remove(target) {
                work.push(next);
            }
        }
    }
    false
}

/// The signed imm9 counts 16-byte tag granules. Rn = 31 names SP and
/// Rt = 31 discards the result while retaining the tag access.
fn aarch64_ldg_effect(word: u32) -> Effect {
    let slice = |root| RegisterSlice {
        root,
        low_bit: 0,
        bits: 64,
    };
    let rn = (word >> 5) & 31;
    let rt = word & 31;
    let imm9 = ((word >> 12) & 0x1ff) as i16;
    Effect::Aarch64LoadTag {
        base: slice(if rn == 31 {
            RegisterName::new("sp")
        } else {
            aarch64_x(rn)
        }),
        offset: ((imm9 ^ 0x100) - 0x100) * 16,
        destination: (rt != 31).then(|| slice(aarch64_x(rt))),
    }
}

/// Keep the bounded effects only for a matching word and operand set.
pub(crate) fn aarch64_ldg_partial(instruction: &InstructionIr) -> bool {
    let [effect @ Effect::Aarch64LoadTag { .. }] = instruction.effects.as_slice() else {
        return false;
    };
    if instruction.status != LiftStatus::Partial
        || instruction.pe_import.is_some()
        || instruction.address & 3 != 0
        || instruction.size != 4
    {
        return false;
    }
    let mut bytes = [0; 4];
    if decode_hex_into(&instruction.bytes, &mut bytes) != Some(4) {
        return false;
    }
    let word = u32::from_le_bytes(bytes);
    word & 0xffe0_0c00 == 0xd960_0000 && *effect == aarch64_ldg_effect(word)
}

fn aarch64_system_word(record: &InstructionRecord) -> Option<u32> {
    let mut bytes = [0; 4];
    (record.size == 4
        && record.flow != "invalid"
        && decode_hex_into(&record.bytes, &mut bytes) == Some(4))
    .then(|| u32::from_le_bytes(bytes))
}

pub(crate) fn graph_has_mips_hi_lo(graph: &FunctionGraph) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::MipsHiLo,
        0,
        || read_graph_has_mips_hi_lo(graph),
    )
}

fn read_graph_has_mips_hi_lo(graph: &FunctionGraph) -> bool {
    graph.architecture == "mipsel"
        && matches!(graph.format.as_str(), "elf" | "ps-x-exe")
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|instruction| {
                let mut raw = [0; 4];
                instruction.size == 4
                    && matches!(
                        instruction.flow.as_str(),
                        "next" | crate::analysis::MIPS_SLOT_END
                    )
                    && decode_hex_into(&instruction.bytes, &mut raw) == Some(4)
                    && crate::mips::is_hi_lo_arithmetic(u32::from_le_bytes(raw))
            })
}

pub(crate) fn graph_has_modeled_dit(graph: &FunctionGraph) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::ModeledDit,
        0,
        || read_graph_has_modeled_dit(graph),
    )
}

fn read_graph_has_modeled_dit(graph: &FunctionGraph) -> bool {
    if !crate::aarch64::is_aarch64(&graph.architecture) {
        return false;
    }
    let go_recovery = graph
        .exception_cleanup
        .iter()
        .filter(|cleanup| cleanup.evidence.go_recovery.is_some());
    graph
        .blocks
        .iter()
        .chain(go_recovery.flat_map(|cleanup| &cleanup.blocks))
        .flat_map(|block| &block.instructions)
        .any(|instruction| {
            let mut bytes = [0; 4];
            instruction.size == 4
                && instruction.address.is_multiple_of(4)
                && instruction.flow != "invalid"
                && instruction
                    .bytes
                    .as_str()
                    .get(6..)
                    .is_some_and(|high| high.eq_ignore_ascii_case("d5"))
                && decode_hex_into(&instruction.bytes, &mut bytes) == Some(4)
                && aarch64_ir::is_dit_word(u32::from_le_bytes(bytes))
        })
}

/// Match exact AdvSIMD register encodings in the ordinary AArch64 body.
pub(crate) fn graph_has_aarch64_vector_compare_add(graph: &FunctionGraph) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::Aarch64VectorCompareAdd,
        0,
        || read_graph_has_aarch64_vector_compare_add(graph),
    )
}

fn read_graph_has_aarch64_vector_compare_add(graph: &FunctionGraph) -> bool {
    graph.architecture == "aarch64"
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|instruction| {
                let mut bytes = [0; 4];
                instruction.size == 4
                    && instruction.address.is_multiple_of(4)
                    && instruction.flow != "invalid"
                    && matches!(
                        instruction.bytes.as_str().as_bytes(),
                        [_, _, _, _, _, _, b'0' | b'2' | b'4' | b'6', b'e' | b'E']
                    )
                    && decode_hex_into(&instruction.bytes, &mut bytes) == Some(4)
                    && aarch64_ir::is_integer_compare_add_or_umov(u32::from_le_bytes(bytes))
            })
}

/// Exact, ordinary-body A64 Advanced SIMD AES records.
pub(crate) fn graph_has_aarch64_aes(graph: &FunctionGraph) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::Aarch64Aes,
        0,
        || read_graph_has_aarch64_aes(graph),
    )
}

fn read_graph_has_aarch64_aes(graph: &FunctionGraph) -> bool {
    graph.architecture == "aarch64"
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(aarch64_ir::is_aes_record)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LiftStatus {
    Exact,
    Partial,
    Opaque,
}

/// The canonical name of a register, shared by every slice that names it.
///
/// A lifted function names a register two or three times per instruction.
/// As a `String` each of those was an allocation of its own; a name is now
/// one shared, immutable string per thread, and copying a slice counts a
/// reference instead of copying text. It reads, compares, hashes, prints
/// and is stored as the `str` it holds.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegisterName(Arc<str>);

/// Names one thread keeps for sharing. An architecture has a few hundred
/// registers; a name past the bound is still valid, only not shared.
const MAX_SHARED_REGISTER_NAMES: usize = 4096;

/// FNV-1a over the name: the table is small and its keys are short.
#[derive(Clone, Copy)]
struct NameHasher(u64);

impl Default for NameHasher {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl std::hash::Hasher for NameHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

type SharedNames =
    std::collections::HashMap<Box<str>, RegisterName, std::hash::BuildHasherDefault<NameHasher>>;

thread_local! {
    static REGISTER_NAMES: std::cell::RefCell<SharedNames> =
        std::cell::RefCell::new(SharedNames::default());
}

impl RegisterName {
    /// The shared name equal to `name`.
    pub fn new(name: &str) -> Self {
        REGISTER_NAMES.with(|names| {
            let mut names = names.borrow_mut();
            if let Some(shared) = names.get(name) {
                return shared.clone();
            }
            let made = Self(Arc::from(name));
            if names.len() < MAX_SHARED_REGISTER_NAMES {
                names.insert(name.into(), made.clone());
            }
            made
        })
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The AArch64 general register name `x<number>`, shared without formatting
/// it: the lifters name a register for every operand they read or write.
pub(crate) fn aarch64_x(number: u32) -> RegisterName {
    numbered_name(&AARCH64_X_NAMES, 'x', number)
}

/// The AArch64 vector register name `v<number>`, as [`aarch64_x`].
pub(crate) fn aarch64_v(number: u32) -> RegisterName {
    numbered_name(&AARCH64_V_NAMES, 'v', number)
}

const AARCH64_X_NAMES: [&str; 32] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28", "x29", "x30", "x31",
];

const AARCH64_V_NAMES: [&str; 32] = [
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
    "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
    "v28", "v29", "v30", "v31",
];

/// The AArch64 stack pointer's name, `sp`, as [`aarch64_x`].
pub(crate) fn aarch64_sp() -> RegisterName {
    cached_name(0, 32, "sp")
}

fn numbered_name(names: &[&'static str; 32], prefix: char, number: u32) -> RegisterName {
    match names.get(number as usize) {
        Some(name) => cached_name(usize::from(prefix == 'v'), number as usize, name),
        None => RegisterName::new(&format!("{prefix}{number}")),
    }
}

thread_local! {
    /// The shared names of `x0` to `x31` and `sp`, and of `v0` to `v31`,
    /// once the thread has named each: the table's own, found without
    /// hashing the name again.
    static AARCH64_NAMES: std::cell::RefCell<[[Option<RegisterName>; 33]; 2]> =
        const { std::cell::RefCell::new([const { [const { None }; 33] }; 2]) };
}

fn cached_name(set: usize, slot: usize, name: &'static str) -> RegisterName {
    AARCH64_NAMES.with(|names| {
        names.borrow_mut()[set][slot]
            .get_or_insert_with(|| RegisterName::new(name))
            .clone()
    })
}

impl std::ops::Deref for RegisterName {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for RegisterName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl std::borrow::Borrow<str> for RegisterName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl From<&str> for RegisterName {
    fn from(name: &str) -> Self {
        Self::new(name)
    }
}

impl From<String> for RegisterName {
    fn from(name: String) -> Self {
        Self::new(&name)
    }
}

impl From<&String> for RegisterName {
    fn from(name: &String) -> Self {
        Self::new(name)
    }
}

impl From<RegisterName> for String {
    fn from(name: RegisterName) -> Self {
        name.as_str().to_owned()
    }
}

impl From<&RegisterName> for String {
    fn from(name: &RegisterName) -> Self {
        name.as_str().to_owned()
    }
}

impl PartialEq<str> for RegisterName {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for RegisterName {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for RegisterName {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<RegisterName> for str {
    fn eq(&self, other: &RegisterName) -> bool {
        self == other.as_str()
    }
}

impl PartialEq<RegisterName> for &str {
    fn eq(&self, other: &RegisterName) -> bool {
        *self == other.as_str()
    }
}

impl PartialEq<RegisterName> for String {
    fn eq(&self, other: &RegisterName) -> bool {
        self.as_str() == other.as_str()
    }
}

impl std::fmt::Debug for RegisterName {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), formatter)
    }
}

impl std::fmt::Display for RegisterName {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self.as_str(), formatter)
    }
}

impl Serialize for RegisterName {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for RegisterName {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct NameVisitor;

        impl serde::de::Visitor<'_> for NameVisitor {
            type Value = RegisterName;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a register name")
            }

            fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<RegisterName, E> {
                Ok(RegisterName::new(name))
            }
        }

        deserializer.deserialize_str(NameVisitor)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RegisterSlice {
    /// Canonical register name, such as `rax`, `x0`, `xmm0`, or `v0`.
    pub root: RegisterName,
    pub low_bit: u8,
    pub bits: u8,
}

pub(crate) fn r5900_gpr_slice(register: u8, bits: u8) -> RegisterSlice {
    RegisterSlice {
        root: format!("r5900_r{register}").into(),
        low_bit: 0,
        bits,
    }
}

fn r5900_register_index(root: &str, prefix: &str) -> Option<u8> {
    match *root.strip_prefix(prefix)?.as_bytes() {
        [ones @ b'0'..=b'9'] => Some(ones - b'0'),
        [tens @ b'1'..=b'3', ones @ b'0'..=b'9'] => Some((tens - b'0') * 10 + (ones - b'0')),
        _ => None,
    }
}

impl RegisterSlice {
    pub(crate) fn root_bits(&self) -> u8 {
        register_root_bits(&self.root)
    }
}

pub(crate) fn register_root_bits(root: &str) -> u8 {
    if crate::power_ir::is_bit_root(root)
        || crate::sparc_ir::is_bit_root(root)
        || crate::avr_ir::is_bit_root(root)
        || crate::m68k_ir::is_bit_root(root)
        || matches!(root, "r5900_fp_cc" | "r5900_latched_fp_cc")
    {
        return 1;
    }
    if crate::avr_ir::is_word_root(root) || root.starts_with("r5900_vi") {
        return 16;
    }
    if root.starts_with("xmm")
        || root.starts_with("r5900_r")
        || root.starts_with("r5900_vf")
        || root == "r5900_vu_acc"
        || crate::power_ir::is_vector_root(root)
        || aarch64_vector_index(root).is_some()
    {
        128
    } else if matches!(
        root,
        "eax" | "ebx" | "ecx" | "edx" | "esp" | "ebp" | "esi" | "edi"
    ) || root.starts_with("arm_r")
        || root == "arm_ge"
        // ARM32 FPSCR's fields (IR schema 61).
        || matches!(root, ARM32_FPSCR | ARM32_FPSCR_NZCV | ARM32_FPSCR_STATUS)
        || root == ARM32_PC_STORE
        || root.starts_with("mips_")
        || root.starts_with("r5900_f")
        || matches!(
            root,
            "r5900_acc" | "r5900_vu_q" | "r5900_vu_r" | "r5900_vu_i"
        )
        || root.starts_with("spu_r")
        || root == "spu_lslr"
        || root.starts_with("ppc32_")
        || root == crate::power_ir::XER
        || root.starts_with("sparc32_")
        || root == crate::sparc_ir::Y
        || root.starts_with("xt_")
        || root.starts_with("m68k_")
        || root.starts_with("mips32_")
    {
        32
    } else {
        64
    }
}

pub(crate) fn aarch64_vector_index(root: &str) -> Option<u8> {
    match *root.as_bytes() {
        [b'v', ones @ b'0'..=b'9'] => Some(ones - b'0'),
        [b'v', tens @ b'1'..=b'2', ones @ b'0'..=b'9'] => Some((tens - b'0') * 10 + ones - b'0'),
        [b'v', b'3', ones @ b'0'..=b'1'] => Some(30 + ones - b'0'),
        _ => None,
    }
}

/// The address of a memory operand, held out of line.
///
/// An address is 120 bytes of fields, and most locations, values and
/// effects name a register and no memory at all. Held inline it set the
/// size of every one of them: a location and a value were 128 bytes each
/// and an effect 424, so the lifted form of a large function was mostly
/// unused room. The fields are reached through `Deref`; an address is
/// built from its [`EffectiveAddressParts`]. The stored form is that of
/// the fields alone.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct EffectiveAddress(Box<EffectiveAddressParts>);

impl EffectiveAddress {
    /// The fields, by value.
    pub fn into_parts(self) -> EffectiveAddressParts {
        *self.0
    }
}

impl From<EffectiveAddressParts> for EffectiveAddress {
    fn from(parts: EffectiveAddressParts) -> Self {
        Self(Box::new(parts))
    }
}

impl std::ops::Deref for EffectiveAddress {
    type Target = EffectiveAddressParts;

    fn deref(&self) -> &EffectiveAddressParts {
        &self.0
    }
}

impl std::ops::DerefMut for EffectiveAddress {
    fn deref_mut(&mut self) -> &mut EffectiveAddressParts {
        &mut self.0
    }
}

impl std::fmt::Debug for EffectiveAddress {
    /// As the fields print, under the name of the address.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let EffectiveAddressParts {
            segment,
            linear_bits,
            base,
            index,
            index_signed,
            scale,
            displacement,
            address_bits,
            absolute,
        } = &*self.0;
        formatter
            .debug_struct("EffectiveAddress")
            .field("segment", segment)
            .field("linear_bits", linear_bits)
            .field("base", base)
            .field("index", index)
            .field("index_signed", index_signed)
            .field("scale", scale)
            .field("displacement", displacement)
            .field("address_bits", address_bits)
            .field("absolute", absolute)
            .finish()
    }
}

/// The fields of an [`EffectiveAddress`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename = "EffectiveAddress")]
pub struct EffectiveAddressParts {
    /// Explicit segment override whose base is supplied by the runtime.
    pub segment: Option<String>,
    /// When present, wrap the sum of the segment base and the effective
    /// offset to this linear address width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_bits: Option<u8>,
    pub base: Option<RegisterSlice>,
    pub index: Option<RegisterSlice>,
    /// Sign-extend the index to the address width before scaling it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub index_signed: bool,
    pub scale: u32,
    pub displacement: i64,
    /// Effective address arithmetic wraps to this width before segmentation.
    pub address_bits: u8,
    /// A fixed address before segmentation, such as a resolved RIP-relative address.
    pub absolute: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Location {
    Register {
        slice: RegisterSlice,
    },
    Memory {
        address: EffectiveAddress,
        bits: u16,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Value {
    Read {
        location: Box<Location>,
    },
    /// Load consecutive lanes in target data order, starting with register lane
    /// zero at the lowest address. The result contains `bits / lane_bits` lanes.
    ReadMemoryLanes {
        address: EffectiveAddress,
        bits: u16,
        lane_bits: u16,
    },
    Constant {
        value: u64,
        bits: u16,
    },
    Address {
        address: EffectiveAddress,
        bits: u16,
    },
    /// Extend the operand from its own width to `bits` using its sign bit
    /// when `signed` is set and zeroes otherwise.
    Extend {
        value: Box<Value>,
        bits: u16,
        signed: bool,
    },
    /// Reverse bytes within each `lane_bits`-wide lane of a `bits`-wide value.
    ByteSwap {
        value: Box<Value>,
        bits: u16,
        lane_bits: u16,
    },
    /// Count zero bits before the most significant set bit. Zero yields `bits`.
    CountLeadingZeros {
        value: Box<Value>,
        bits: u16,
    },
    /// Return bits 127:64 of the full product of two 64-bit operands.
    /// With signed inputs, the full product uses two's-complement arithmetic.
    MultiplyHigh {
        left: Box<Value>,
        right: Box<Value>,
        signed: bool,
    },
    /// The MIPS-I 32-bit quotient or remainder. The modeled domain excludes
    /// a zero divisor and signed division of INT_MIN by -1.
    MipsDivide {
        left: Box<Value>,
        right: Box<Value>,
        signed: bool,
        remainder: bool,
    },
    /// Replicate the low lane bits of the source across the result.
    RepeatLane {
        value: Box<Value>,
        bits: u16,
        lane_bits: u16,
    },
    /// Shift each lane left independently and discard bits outside that lane.
    PackedShiftLeft {
        value: Box<Value>,
        bits: u16,
        lane_bits: u16,
        amount: u8,
    },
    /// Return one unsigned carry bit per byte lane, packed into GE[3:0].
    Arm32Add8Ge {
        left: Box<Value>,
        right: Box<Value>,
    },
    /// Select the left byte in lanes whose GE bit is one, and the right byte elsewhere.
    Arm32Select8 {
        left: Box<Value>,
        right: Box<Value>,
        ge: Box<Value>,
    },
    /// Unsigned bit-vector arithmetic. Zero-extend narrower inputs to `bits`
    /// and keep the low `bits` of the result.
    Binary {
        op: BinaryOp,
        left: Box<Value>,
        right: Box<Value>,
        bits: u16,
    },
    /// Apply arithmetic or comparisons to lanes, except for pairwise addition
    /// which reduces adjacent pairs in each source. Lane zero starts at the
    /// least significant bit.
    PackedBinary {
        op: PackedBinaryOp,
        left: Box<Value>,
        right: Box<Value>,
        bits: u16,
        lane_bits: u16,
    },
    /// One fixed-width A64 Advanced SIMD AES operation. The operands are
    /// original full V-register slices, read before the destination is written.
    Aarch64Aes {
        op: Aarch64AesOp,
        state: RegisterSlice,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        round_key: Option<Box<RegisterSlice>>,
    },
    /// An exact A64 operation of IR schema 47 that has no first-class value
    /// (CRC32, FEAT_CSSC, Advanced SIMD lane operations; see
    /// `aarch64_intrinsic`). Each operand is reduced to the width the
    /// operation names for it, and the result has `op.result_bits()` bits.
    Aarch64Intrinsic {
        op: Aarch64IntrinsicOp,
        operands: Vec<Value>,
    },
    /// A vector operation of the Xbox 360 processor (see `power_vector`).
    /// The kinds that read memory do so at their last operand, an address.
    PowerVector {
        op: PowerVectorOp,
        operands: Vec<Value>,
    },
    /// Evaluate both inputs in the pre-instruction state, then return the
    /// chosen input. In particular, a CMOV's memory input is loaded even
    /// when its condition is false.
    Select {
        condition: SelectCondition,
        when_true: Box<Value>,
        when_false: Box<Value>,
        bits: u16,
    },
}

/// AES state bytes are ordered from the least significant register byte,
/// column by column. These are effects of successful FEAT_AES execution.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64AesOp {
    /// XOR the old destination with the round key, then ShiftRows and SubBytes.
    EncryptRound,
    /// XOR the old destination with the round key, then inverse ShiftRows
    /// and inverse SubBytes.
    DecryptRound,
    /// MixColumns of the sole source.
    MixColumns,
    /// Inverse MixColumns of the sole source.
    InverseMixColumns,
}

impl Aarch64AesOp {
    pub(crate) const fn keyed(self) -> bool {
        matches!(self, Self::EncryptRound | Self::DecryptRound)
    }

    pub(crate) const fn mnemonic(self) -> &'static str {
        match self {
            Self::EncryptRound => "aese",
            Self::DecryptRound => "aesd",
            Self::MixColumns => "aesmc",
            Self::InverseMixColumns => "aesimc",
        }
    }

    pub(crate) fn valid_inputs(
        self,
        state: &RegisterSlice,
        round_key: Option<&RegisterSlice>,
    ) -> bool {
        let whole_v = |slice: &RegisterSlice| {
            slice.low_bit == 0 && slice.bits == 128 && aarch64_vector_index(&slice.root).is_some()
        };
        whole_v(state) && self.keyed() == round_key.is_some() && round_key.is_none_or(whole_v)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SelectCondition {
    /// Same decoded condition-code names as x86 conditional branches.
    X86 { code: String },
    /// A64 ConditionHolds encoding, excluding the unconditional codes.
    Aarch64 { code: u8 },
    /// Arm ConditionPassed encoding for a predicated register operation.
    Arm32 { code: u8 },
    /// Test the low 64 bits of a pre-instruction Emotion Engine GPR.
    R5900 { register: u8, nonzero: bool },
    /// Compare two integer values of the same width, `operands[0]
    /// predicate operands[1]` (RISC-V SLT, SLTU and their immediate forms).
    /// One box keeps a value at its size.
    Compare {
        predicate: MipsPredicate,
        operands: Box<[Value; 2]>,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BinaryOp {
    Add,
    Subtract,
    Multiply,
    Xor,
    And,
    Or,
    /// Width-limited zero-filling left shift.
    ShiftLeft,
    /// Width-limited zero-filling right shift.
    ShiftRight,
    /// Width-limited sign-propagating right shift.
    ShiftArithmeticRight,
    /// Width-limited rotation by the count modulo operand width.
    RotateRight,
    /// Mask the count to 6 bits for a 64-bit operand and 5 bits otherwise.
    /// Fill with zero. Counts at or above operand width produce zero.
    X86ShiftLeft,
    /// Same count mask as a left shift, filling with zero from the left.
    X86ShiftRight,
    /// Same count mask as a left shift, propagating the original sign bit.
    X86ShiftArithmeticRight,
    /// Width-limited rotation toward the most significant bit by the count
    /// modulo operand width.
    RotateLeft,
    /// BEXTR: the right operand supplies START in bits 7:0 and LEN in bits
    /// 15:8. Return bits START+LEN-1:START of the zero-extended left operand.
    /// A start at or above the operand width, or a zero length, yields zero.
    X86BitFieldExtract,
    /// BZHI: N is bits 7:0 of the right operand. Clear bits at and above N
    /// in the left operand. N at or above the operand width keeps every bit.
    X86ZeroHighBits,
    /// PDEP: scatter successive low bits of the left operand to the set bit
    /// positions of the right operand (the mask), lowest position first.
    BitDeposit,
    /// PEXT: gather the left operand's bits at the set bit positions of the
    /// right operand (the mask) into contiguous low bits, lowest first.
    BitExtract,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PackedBinaryOp {
    Add,
    Subtract,
    Multiply,
    UnsignedSaturatingAdd,
    UnsignedSaturatingSubtract,
    /// For each pair of corresponding equal lanes, fill the result lane with ones.
    CompareEqual,
    /// Add adjacent pairs modulo their lane width. The reduced left source
    /// supplies the low output half, and the reduced right source the high half.
    AddPairs,
}

impl PackedBinaryOp {
    pub(crate) const fn supports_widths(self, bits: u16, lane_bits: u16) -> bool {
        let vector = matches!(bits, 64 | 128) && matches!(lane_bits, 8 | 16 | 32 | 64);
        match self {
            Self::UnsignedSaturatingAdd | Self::UnsignedSaturatingSubtract => {
                bits == 32 && matches!(lane_bits, 8 | 16)
            }
            Self::Add if bits == 32 => lane_bits == 8,
            Self::CompareEqual | Self::AddPairs => vector && lane_bits < bits,
            _ => vector,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FlagRule {
    /// Update NZCV from the operand-width sum and its carry and overflow.
    Aarch64Add,
    /// Update NZCV from the difference, with C set when no borrow occurs.
    Aarch64Subtract,
    /// Add the operands and the incoming C bit before deriving NZCV.
    Aarch64AddCarry,
    /// Add the first operand, the width-limited complement of the second,
    /// and the incoming C bit. C in the new NZCV indicates no borrow.
    Aarch64SubtractCarry,
    /// Derive N and Z from the result and clear C and V.
    Aarch64Logic,
    /// 32-bit addition and its unsigned carry and signed overflow.
    Arm32Add,
    /// 32-bit subtraction, with C set when no borrow occurs.
    Arm32Subtract,
    /// Update N/Z from the bit-vector result, preserving C/V.
    Arm32LogicKeepCv,
    /// Update N/Z, clear C from the operand shifter, and preserve V.
    Arm32LogicClearC,
    /// Update N/Z, set C from the operand shifter, and preserve V.
    Arm32LogicSetC,
    /// x86 addition rules for CF, OF, SF, ZF, AF, and PF.
    X86Add,
    /// x86 subtraction rules for CF, OF, SF, ZF, AF, and PF.
    X86Subtract,
    /// ADC adds the two operands and the incoming CF at full precision.
    /// CF and OF indicate unsigned and signed overflow, respectively.
    /// AF uses the carry from bit 3. SF, ZF, and PF use the truncated result.
    X86AddCarry,
    /// SBB subtracts the second operand and the incoming CF from the first.
    /// CF and AF indicate borrows at the operand width and low nibble.
    /// OF indicates signed overflow. SF, ZF, and PF use the truncated result.
    X86SubtractBorrow,
    /// x86 logic rules: CF and OF clear, SF/ZF/PF derive from the result,
    /// and AF becomes undefined.
    X86Logic,
    /// Addition updates OF, SF, ZF, AF, and PF. CF is preserved.
    X86Increment,
    /// Subtraction updates OF, SF, ZF, AF, and PF. CF is preserved.
    X86Decrement,
    /// Use the shift operator's masked count. At zero, preserve all flags.
    /// Otherwise SF/ZF/PF derive from the result and AF is undefined.
    /// CF is the last bit shifted out, undefined for SHL/SHR with count
    /// at least the operand width. OF is undefined for counts above one.
    /// At count one, OF is result MSB xor CF for SHL, original MSB for
    /// SHR, and zero for SAR.
    X86Shift,
    /// CF and OF are set if the signed full-width product does not fit in
    /// the signed operand width. SF, ZF, AF and PF become undefined.
    X86SignedMultiply,
    /// ROL or ROR of the left operand by the right (count) operand. The
    /// count is masked to 6 bits for a 64-bit operand and 5 bits otherwise.
    /// A masked count of zero preserves every flag. Otherwise CF is the
    /// result's least significant bit for ROL and most significant bit for
    /// ROR. With a masked count of one, OF is result MSB xor CF for ROL and
    /// the xor of the result's two most significant bits for ROR; at higher
    /// counts OF is undefined. SF, ZF, AF and PF are always preserved.
    X86Rotate,
    /// ANDN result `!left & right`: SF and ZF derive from the result, CF and
    /// OF clear, AF and PF become undefined.
    X86Andn,
    /// BLSI of the left operand (right is zero): CF is set when the source
    /// is nonzero. SF and ZF derive from the result, OF clears, AF and PF
    /// become undefined.
    X86Blsi,
    /// BLSR of the left operand (right is zero): CF is set when the source
    /// is zero. SF and ZF derive from the result, OF clears, AF and PF
    /// become undefined.
    X86Blsr,
    /// BLSMSK of the left operand (right is zero): CF is set when the source
    /// is zero. SF derives from the result, ZF and OF clear, AF and PF
    /// become undefined.
    X86Blsmsk,
    /// BEXTR of the left operand by the right control operand: ZF derives
    /// from the result, CF and OF clear, SF, AF and PF become undefined.
    X86Bextr,
    /// BZHI of the left operand by the right index operand: CF is set when
    /// index bits 7:0 exceed the operand width minus one. SF and ZF derive
    /// from the result, OF clears, AF and PF become undefined.
    X86Bzhi,
    /// SAHF: the 8-bit left operand is AH (right is zero). SF, ZF, AF, PF
    /// and CF load from its bits 7, 6, 4, 2 and 0. OF is preserved.
    X86StoreAh,
    /// A 32-bit ARM32 shift of the left operand by the right operand, as
    /// `op` (`ShiftLeft`, `ShiftRight` or `ShiftArithmeticRight`) gives
    /// it: N and Z from the result, V preserved, and C the last bit shifted
    /// out for a count of 1 to 32 (16-bit Thumb `LSLS`, `LSRS` and `ASRS`
    /// by an immediate, IR schema 61). A count of 0 keeps C; past 32, C is
    /// 0 for `LSL` and `LSR` and the sign bit for `ASR` (the same shifts by
    /// the low byte of a register, schema 61), as the Arm ARM's `Shift_C`.
    Arm32ShiftCarry,
}

impl FlagRule {
    pub(crate) fn is_arm32(self) -> bool {
        matches!(
            self,
            Self::Arm32Add
                | Self::Arm32Subtract
                | Self::Arm32LogicKeepCv
                | Self::Arm32LogicClearC
                | Self::Arm32LogicSetC
                | Self::Arm32ShiftCarry
        )
    }

    pub(crate) fn reads_previous(self) -> bool {
        matches!(
            self,
            Self::X86Increment
                | Self::X86Decrement
                | Self::X86Shift
                | Self::X86AddCarry
                | Self::X86SubtractBorrow
                | Self::X86Rotate
                | Self::X86StoreAh
                | Self::Aarch64AddCarry
                | Self::Aarch64SubtractCarry
                | Self::Arm32LogicKeepCv
                | Self::Arm32LogicClearC
                | Self::Arm32LogicSetC
                | Self::Arm32ShiftCarry
        )
    }

    /// Rules that first appear in the x86-64 core schema.
    pub(crate) fn is_x86_core(self) -> bool {
        matches!(
            self,
            Self::X86Rotate
                | Self::X86Andn
                | Self::X86Blsi
                | Self::X86Blsr
                | Self::X86Blsmsk
                | Self::X86Bextr
                | Self::X86Bzhi
                | Self::X86StoreAh
        )
    }

    pub(crate) fn uses_nzcv(self) -> bool {
        matches!(
            self,
            Self::Aarch64Add
                | Self::Aarch64Subtract
                | Self::Aarch64AddCarry
                | Self::Aarch64SubtractCarry
                | Self::Aarch64Logic
                | Self::Arm32Add
                | Self::Arm32Subtract
                | Self::Arm32LogicKeepCv
                | Self::Arm32LogicClearC
                | Self::Arm32LogicSetC
                | Self::Arm32ShiftCarry
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlTarget {
    Direct { address: u64 },
    Indirect { value: Value },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Aarch64Condition {
    /// A64 ConditionHolds encoding, excluding the two unconditional encodings.
    Nzcv {
        code: u8,
    },
    Zero {
        value: Value,
        negate: bool,
    },
    Bit {
        value: Value,
        bit: u8,
        set: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Arm32Condition {
    /// Arm ConditionPassed encoding, excluding the unconditional codes.
    Nzcv { code: u8 },
    /// Compare a 32-bit register with zero without changing flags.
    Zero { value: Value, negate: bool },
}

/// Integer comparison in a MIPS-I conditional delay transfer, a RISC-V
/// compare-and-branch, or a compare select. `Lt`, `Ge`, `Le` and `Gt` are
/// signed; `Ltu` and `Geu` (RISC-V only) unsigned.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MipsPredicate {
    Eq,
    Ne,
    Lt,
    Ge,
    Le,
    Gt,
    Ltu,
    Geu,
}

impl MipsPredicate {
    pub(crate) fn spelling(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Ge => ">=",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ltu => "<u",
            Self::Geu => ">=u",
        }
    }
}

/// Default convention inferred from the caller's loaded format and ISA.
/// The summary applies only if the target follows that convention and returns.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CallConvention {
    SysvAmd64,
    MicrosoftX64,
    Aapcs64,
    MipsO32,
    /// The RISC-V LP64D convention of the RISC-V ELF psABI.
    RiscvLp64,
    /// The 64-bit ELFv2 PowerPC ABI (OpenPOWER, little-endian Linux).
    Ppc64ElfV2,
    /// The 64-bit ELFv1 PowerPC ABI (big-endian Linux): ELFv2's registers
    /// with a 48-byte linkage area.
    Ppc64ElfV1,
    /// The System V 32-bit PowerPC ABI.
    Ppc32Sysv,
    /// The SPARC V8 (32-bit) System V ABI, integer subset.
    Sparc32,
    /// The SPARC V9 (64-bit) System V ABI, integer subset.
    Sparc64,
    /// The avr-gcc ABI (8-bit AVR): arguments in register pairs from
    /// r25:r24 down to r9:r8.
    AvrGcc,
    /// Xtensa call0 ABI: arguments and result in a2..a7, a12-a15 saved.
    XtensaCall0,
    /// Xtensa windowed ABI as a function sees itself: arguments in a2..a7.
    XtensaWindowed,
    /// Xtensa windowed calls as the caller sees them: `call4`, `call8`,
    /// `call12` rotate the window by 4, 8 or 12 registers, so the
    /// callee's a2..a7 are the caller's a(N+2).., the result comes back in
    /// a(N+2), and the caller's a0..a(N-1) survive.
    XtensaCall4,
    XtensaCall8,
    XtensaCall12,
    /// MIPS O32 (MIPS32/MIPS64 code, `mips32_*` roots), little-endian.
    Mips32O32,
    /// MIPS O32, big-endian memory.
    Mips32O32Be,
    /// MIPS N32 (64-bit registers, 32-bit pointers), little-endian.
    MipsN32,
    /// MIPS N32, big-endian memory.
    MipsN32Be,
    /// MIPS N64, little-endian.
    MipsN64,
    /// MIPS N64, big-endian memory.
    MipsN64Be,
    /// PlayStation 2 Emotion Engine (R5900) EABI64, little-endian.
    R5900Eabi64,
    /// Xbox 360: 64-bit registers, 32-bit pointers, big-endian memory.
    Xbox360,
    GoInternalAmd64,
    GoInternalArm64,
    GoStackI386,
    GoUnresolved,
    /// A Go prologue's call to `runtime.morestack` or
    /// `runtime.morestack_noctxt` on amd64 (see [`Self::GoMorestackArm64`]).
    GoMorestackAmd64,
    /// A Go prologue's call to `runtime.morestack` or
    /// `runtime.morestack_noctxt` on arm64. The runtime grows the stack and
    /// resumes after the call through `gogo`, which restores only the stack
    /// pointer (moved to the copied stack, whose frames it adjusts), the
    /// frame pointer, the link register (from the prologue's copy in R3),
    /// the closure context register and the goroutine register; every
    /// other register is undefined, which is why the prologue spills its
    /// argument registers before the call and reloads them after it.
    GoMorestackArm64,
    /// A call to `runtime.gcWriteBarrierN` (Go 1.21 and later) on amd64.
    /// The runtime's write barrier does not follow the Go ABI: it returns a
    /// pointer to its buffer space in R11, clobbers the flags and the
    /// vector registers, and preserves every other general register.
    GoWriteBarrierAmd64,
    /// A call to `runtime.gcWriteBarrierN` on arm64: it returns a pointer to
    /// its buffer space in R25, clobbers R27, the link register, the flags
    /// and the vector registers, and preserves every other general register.
    GoWriteBarrierArm64,
    /// A 32-bit x86 Windows call (PE i386, IR schema 49) with the evidence
    /// that fixed its convention (see `crate::x86_32_abi`).
    I386(I386Call),
    /// The 32-bit Arm procedure call standard (AAPCS32, Arm IHI 0042),
    /// integer subset, for ARM32 graphs from IR schema 61: arguments in
    /// r0-r3 then on the stack, a result in r0 (r0:r1 for 64 bits), r4-r11,
    /// SP and d8-d15 preserved; a call writes LR. Earlier schemas leave an
    /// ARM32 call unsummarized.
    Aapcs32,
    /// AAPCS32 with the hard-float variant's VFP registers (6.1.2, 6.5):
    /// arguments also in S0-S15 (D0-D7), a floating-point result in S0 or
    /// D0, preserving what `Aapcs32` preserves. The decompiler assumes it
    /// for the calls of an ARM32 ELF that declares the hard-float ABI
    /// (`Image::arm32_vfp_arguments`); the lift itself records `Aapcs32`.
    Aapcs32Vfp,
    /// The System V 68000-family convention GCC follows, for a raw image
    /// whose user chose it (`crate::m68k::Abi::Gcc`): arguments on the
    /// stack in 4-byte slots above the return address the call pushed, a
    /// result in D0 (D0:D1 for 64 bits; a pointer also in A0), D2-D7,
    /// A2-A6 and the stack pointer preserved, D0, D1, A0, A1 and the
    /// condition codes not.
    M68kGcc,
}

impl CallConvention {
    fn for_image(format: &str, architecture: &str) -> Option<Self> {
        match (format, architecture) {
            ("elf" | "macho", "x86_64") => Some(Self::SysvAmd64),
            ("pe", "x86_64") => Some(Self::MicrosoftX64),
            // raw_firmware: Apple boot images (iBoot, SEP) use the AArch64 procedure call standard.
            ("elf" | "pe" | "macho" | "raw_firmware", isa) if crate::aarch64::is_aarch64(isa) => {
                Some(Self::Aapcs64)
            }
            ("elf", crate::mips::R5900_ARCHITECTURE) => Some(Self::R5900Eabi64),
            ("pe", crate::power::XENON_ARCHITECTURE) => Some(Self::Xbox360),
            ("elf", crate::riscv::RV64_ARCHITECTURE) => Some(Self::RiscvLp64),
            (crate::dol::FORMAT, crate::power::PPC32_ARCHITECTURE) => Some(Self::Ppc32Sysv),
            ("elf", architecture) => crate::power::Variant::for_architecture(architecture)
                .map(crate::power_ir::convention)
                .or_else(|| {
                    crate::sparc::Variant::for_architecture(architecture)
                        .map(crate::sparc_ir::convention)
                })
                .or_else(|| (architecture == crate::avr::ARCHITECTURE).then_some(Self::AvrGcc))
                .or_else(|| {
                    crate::xtensa::is_xtensa(architecture)
                        .then(|| crate::xtensa_ir::convention(architecture))
                })
                .or_else(|| {
                    crate::mips64::Variant::for_architecture(architecture)
                        .map(crate::mips64_ir::convention)
                }),
            ("raw_firmware", architecture)
                if crate::m68k::Abi::for_architecture(architecture)
                    == Some(crate::m68k::Abi::Gcc) =>
            {
                Some(Self::M68kGcc)
            }
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::M68kGcc => "m68k_gcc",
            Self::SysvAmd64 => "sysv_amd64",
            Self::MicrosoftX64 => "microsoft_x64",
            Self::Aapcs64 => "aapcs64",
            Self::MipsO32 => "mips_o32",
            Self::RiscvLp64 => "riscv_lp64",
            Self::Ppc64ElfV2 => "ppc64_elfv2",
            Self::Ppc64ElfV1 => "ppc64_elfv1",
            Self::Ppc32Sysv => "ppc32_sysv",
            Self::Sparc32 => "sparc32",
            Self::Sparc64 => "sparc64",
            Self::AvrGcc => "avr_gcc",
            Self::XtensaCall0 => "xtensa_call0",
            Self::XtensaWindowed => "xtensa_windowed",
            Self::XtensaCall4 => "xtensa_call4",
            Self::XtensaCall8 => "xtensa_call8",
            Self::XtensaCall12 => "xtensa_call12",
            Self::Mips32O32 => "mips32_o32",
            Self::Mips32O32Be => "mips32_o32_be",
            Self::MipsN32 => "mips_n32",
            Self::MipsN32Be => "mips_n32_be",
            Self::MipsN64 => "mips_n64",
            Self::MipsN64Be => "mips_n64_be",
            Self::R5900Eabi64 => "r5900_eabi64",
            Self::Xbox360 => "xbox360",
            Self::GoInternalAmd64 => "go_internal_amd64",
            Self::GoInternalArm64 => "go_internal_arm64",
            Self::GoStackI386 => "go_stack_i386",
            Self::GoUnresolved => "go_unresolved",
            Self::GoMorestackAmd64 => "go_morestack_amd64",
            Self::GoMorestackArm64 => "go_morestack_arm64",
            Self::GoWriteBarrierAmd64 => "go_write_barrier_amd64",
            Self::GoWriteBarrierArm64 => "go_write_barrier_arm64",
            Self::I386(call) => call.kind.name(),
            Self::Aapcs32 => "aapcs32",
            Self::Aapcs32Vfp => "aapcs32_vfp",
        }
    }

    // Candidate GPR inputs, including the stack pointer and ABI-specific
    // extra inputs such as SysV AL and AAPCS64's indirect result address.
    pub(crate) fn input_registers(self) -> &'static [&'static str] {
        match self {
            // Every argument is on the stack.
            Self::M68kGcc => &["m68k_sp"],
            Self::SysvAmd64 => &["rsp", "rdi", "rsi", "rdx", "rcx", "r8", "r9", "rax", "r10"],
            Self::MicrosoftX64 => &["rsp", "rcx", "rdx", "r8", "r9"],
            // SPARC: %sp and %o0-%o5 (the callee's ins after its `save`).
            Self::Sparc32 => &[
                "sparc32_sp",
                "sparc32_o0",
                "sparc32_o1",
                "sparc32_o2",
                "sparc32_o3",
                "sparc32_o4",
                "sparc32_o5",
            ],
            Self::Sparc64 => &[
                "sparc_sp", "sparc_o0", "sparc_o1", "sparc_o2", "sparc_o3", "sparc_o4", "sparc_o5",
            ],
            Self::XtensaCall0 | Self::XtensaWindowed => &[
                "xt_a1", "xt_a2", "xt_a3", "xt_a4", "xt_a5", "xt_a6", "xt_a7",
            ],
            Self::XtensaCall4 => &[
                "xt_a1", "xt_a6", "xt_a7", "xt_a8", "xt_a9", "xt_a10", "xt_a11",
            ],
            Self::XtensaCall8 => &[
                "xt_a1", "xt_a10", "xt_a11", "xt_a12", "xt_a13", "xt_a14", "xt_a15",
            ],
            Self::XtensaCall12 => &["xt_a1", "xt_a14", "xt_a15"],
            // AVR: SP, then the argument pairs r25:r24 .. r9:r8.
            Self::AvrGcc => &[
                "avr_sp", "avr_w24", "avr_w22", "avr_w20", "avr_w18", "avr_w16", "avr_w14",
                "avr_w12", "avr_w10", "avr_w8",
            ],
            Self::MipsO32 => &["mips_r29", "mips_r4", "mips_r5", "mips_r6", "mips_r7"],
            Self::RiscvLp64 => &["sp", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"],
            // r12 holds the callee's address at an ELFv2 global entry.
            Self::Ppc64ElfV2 => &[
                "ppc_r1", "ppc_r3", "ppc_r4", "ppc_r5", "ppc_r6", "ppc_r7", "ppc_r8", "ppc_r9",
                "ppc_r10", "ppc_r12",
            ],
            Self::Ppc64ElfV1 | Self::Xbox360 => &[
                "ppc_r1", "ppc_r3", "ppc_r4", "ppc_r5", "ppc_r6", "ppc_r7", "ppc_r8", "ppc_r9",
                "ppc_r10",
            ],
            Self::Ppc32Sysv => &[
                "ppc32_r1",
                "ppc32_r3",
                "ppc32_r4",
                "ppc32_r5",
                "ppc32_r6",
                "ppc32_r7",
                "ppc32_r8",
                "ppc32_r9",
                "ppc32_r10",
            ],
            Self::Aapcs64 => &["sp", "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8"],
            // `$t9` holds the callee's own address at a PIC entry.
            Self::Mips32O32 | Self::Mips32O32Be => &[
                "mips32_r29",
                "mips32_r4",
                "mips32_r5",
                "mips32_r6",
                "mips32_r7",
                "mips32_r25",
            ],
            Self::MipsN32 | Self::MipsN32Be | Self::MipsN64 | Self::MipsN64Be => &[
                "mips64_r29",
                "mips64_r4",
                "mips64_r5",
                "mips64_r6",
                "mips64_r7",
                "mips64_r8",
                "mips64_r9",
                "mips64_r10",
                "mips64_r11",
                "mips64_r25",
            ],
            Self::R5900Eabi64 => &[
                "r5900_r29",
                "r5900_r4",
                "r5900_r5",
                "r5900_r6",
                "r5900_r7",
                "r5900_r8",
                "r5900_r9",
                "r5900_r10",
                "r5900_r11",
            ],
            Self::GoInternalAmd64 => &[
                "rsp", "rax", "rbx", "rcx", "rdi", "rsi", "r8", "r9", "r10", "r11", "rdx", "xmm0",
                "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",
                "xmm11", "xmm12", "xmm13", "xmm14",
            ],
            Self::GoInternalArm64 => &[
                "sp", "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11",
                "x12", "x13", "x14", "x15", "x26",
            ],
            Self::GoStackI386 => &["esp", "edx"],
            Self::GoUnresolved => &[],
            // The runtime reads the goroutine and, on arm64, the prologue's
            // link register copy and the closure context.
            Self::GoMorestackAmd64 => &["rsp", "rdx", "r14"],
            Self::GoMorestackArm64 => &["sp", "x3", "x26", "x28"],
            // The barrier reads the goroutine register.
            Self::GoWriteBarrierAmd64 => &["rsp", "r14"],
            Self::GoWriteBarrierArm64 => &["sp", "x28"],
            Self::I386(call) => call.kind.input_registers(),
            Self::Aapcs32 => &["arm_r13", "arm_r0", "arm_r1", "arm_r2", "arm_r3"],
            Self::Aapcs32Vfp => &[
                "arm_r13", "arm_r0", "arm_r1", "arm_r2", "arm_r3", "arm_d0", "arm_d1", "arm_d2",
                "arm_d3", "arm_d4", "arm_d5", "arm_d6", "arm_d7",
            ],
        }
    }

    pub(crate) fn preserves_register(self, root: &str) -> bool {
        // The Xbox 360 keeps v14 to v31 and v64 to v127.
        if self == Self::Xbox360 && crate::power_ir::is_vector_root(root) {
            return matches!(root["ppc_v".len()..].parse(), Ok(14..=31 | 64..=127_u8));
        }
        match self {
            Self::M68kGcc => matches!(
                root,
                "m68k_sp"
                    | "m68k_d2"
                    | "m68k_d3"
                    | "m68k_d4"
                    | "m68k_d5"
                    | "m68k_d6"
                    | "m68k_d7"
                    | "m68k_a2"
                    | "m68k_a3"
                    | "m68k_a4"
                    | "m68k_a5"
                    | "m68k_a6"
            ),
            // The MXCSR control fields (the pseudo-register `mxcsr`) are
            // callee-saved in the System V psABI (§3.2.1) and nonvolatile in
            // the Microsoft x64 convention; its status flags
            // (`mxcsr_status`) are neither.
            Self::SysvAmd64 => {
                matches!(
                    root,
                    "rsp" | "rbx" | "rbp" | "r12" | "r13" | "r14" | "r15" | "mxcsr"
                )
            }
            Self::MicrosoftX64 => matches!(
                root,
                "rsp"
                    | "mxcsr"
                    | "rbx"
                    | "rbp"
                    | "rdi"
                    | "rsi"
                    | "r12"
                    | "r13"
                    | "r14"
                    | "r15"
                    | "xmm6"
                    | "xmm7"
                    | "xmm8"
                    | "xmm9"
                    | "xmm10"
                    | "xmm11"
                    | "xmm12"
                    | "xmm13"
                    | "xmm14"
                    | "xmm15"
            ),
            // FPCR's control fields (rounding, flush-to-zero, default NaN,
            // trap enables) are preserved across a call by AAPCS64 §6.1.2
            // unless a routine is documented to change them (fesetround);
            // FPSR's cumulative exception flags are not.
            Self::Aapcs64 => matches!(
                root,
                "sp" | "fpcr"
                    | "x19"
                    | "x20"
                    | "x21"
                    | "x22"
                    | "x23"
                    | "x24"
                    | "x25"
                    | "x26"
                    | "x27"
                    | "x28"
                    | "x29"
            ),
            // RISC-V ELF psABI: sp, s0-s11 and fs0-fs11 are callee-saved;
            // gp and tp are not allocatable, so no callee changes them.
            Self::RiscvLp64 => matches!(
                root,
                "sp" | "gp"
                    | "tp"
                    | "s0"
                    | "s1"
                    | "s2"
                    | "s3"
                    | "s4"
                    | "s5"
                    | "s6"
                    | "s7"
                    | "s8"
                    | "s9"
                    | "s10"
                    | "s11"
                    | "fs0"
                    | "fs1"
                    | "fs2"
                    | "fs3"
                    | "fs4"
                    | "fs5"
                    | "fs6"
                    | "fs7"
                    | "fs8"
                    | "fs9"
                    | "fs10"
                    | "fs11"
            ),
            // 64-bit PowerPC ELF ABIs: r1, r2 (TOC), r13 (thread pointer),
            // r14-r31 and f14-f31 are nonvolatile.
            // Xbox 360: r13 is the thread's block.
            Self::Ppc64ElfV2 | Self::Ppc64ElfV1 | Self::Xbox360 => {
                root.strip_prefix("ppc_r").is_some_and(|number| {
                    number
                        .parse::<u8>()
                        .is_ok_and(|n| matches!(n, 1 | 2 | 13 | 14..=31))
                }) || root.strip_prefix("ppc_f").is_some_and(|number| {
                    number.parse::<u8>().is_ok_and(|n| (14..=31).contains(&n))
                })
            }
            // System V PowerPC: r1, r2 (thread pointer), r13 (small data),
            // r14-r31 and f14-f31 are nonvolatile (on Gekko/Broadway both
            // paired-single slots of f14-f31).
            Self::Ppc32Sysv => {
                root.strip_prefix("ppc32_r").is_some_and(|number| {
                    number
                        .parse::<u8>()
                        .is_ok_and(|n| matches!(n, 1 | 2 | 13 | 14..=31))
                }) || root
                    .strip_prefix("ppc_f")
                    .or_else(|| root.strip_prefix("ppc_ps1_f"))
                    .is_some_and(|number| {
                        number.parse::<u8>().is_ok_and(|n| (14..=31).contains(&n))
                    })
            }
            // SPARC: the window keeps the ins and locals; %sp and the
            // application and system globals are not changed by a callee.
            Self::Sparc32 => crate::sparc_ir::preserves(&crate::sparc_ir::NAMES32, root),
            Self::Sparc64 => crate::sparc_ir::preserves(&crate::sparc_ir::NAMES64, root),
            Self::XtensaCall0 => {
                matches!(root, "xt_a1" | "xt_a12" | "xt_a13" | "xt_a14" | "xt_a15")
            }
            Self::XtensaWindowed => root == "xt_a1",
            Self::XtensaCall4 | Self::XtensaCall8 | Self::XtensaCall12 => {
                let window: u8 = match self {
                    Self::XtensaCall4 => 4,
                    Self::XtensaCall8 => 8,
                    _ => 12,
                };
                root.strip_prefix("xt_a")
                    .and_then(|number| number.parse::<u8>().ok())
                    .is_some_and(|n| n < window)
            }
            // avr-gcc: r2-r17 and r28-r29 (Y) are call-saved; SP too.
            Self::AvrGcc => matches!(
                root,
                "avr_sp"
                    | "avr_w2"
                    | "avr_w4"
                    | "avr_w6"
                    | "avr_w8"
                    | "avr_w10"
                    | "avr_w12"
                    | "avr_w14"
                    | "avr_w16"
                    | "avr_w28"
            ),
            // MIPS O32: $s0-$s7, $gp, $sp, $fp and the even FPRs $f20-$f30.
            Self::Mips32O32 | Self::Mips32O32Be => {
                root.strip_prefix("mips32_r").is_some_and(|number| {
                    number
                        .parse::<u8>()
                        .is_ok_and(|n| matches!(n, 16..=23 | 28 | 29 | 30))
                }) || root.strip_prefix("mips32_f").is_some_and(|number| {
                    number.parse::<u8>().is_ok_and(|n| (20..=31).contains(&n))
                })
            }
            // MIPS N32: as N64, with the even FPRs $f20-$f30.
            Self::MipsN32 | Self::MipsN32Be => {
                root.strip_prefix("mips64_r").is_some_and(|number| {
                    number
                        .parse::<u8>()
                        .is_ok_and(|n| matches!(n, 16..=23 | 28 | 29 | 30))
                }) || root.strip_prefix("mips64_f").is_some_and(|number| {
                    number
                        .parse::<u8>()
                        .is_ok_and(|n| (20..=30).contains(&n) && n % 2 == 0)
                })
            }
            // MIPS N64: $s0-$s7, $gp, $sp, $fp and $f24-$f31.
            Self::MipsN64 | Self::MipsN64Be => {
                root.strip_prefix("mips64_r").is_some_and(|number| {
                    number
                        .parse::<u8>()
                        .is_ok_and(|n| matches!(n, 16..=23 | 28 | 29 | 30))
                }) || root.strip_prefix("mips64_f").is_some_and(|number| {
                    number.parse::<u8>().is_ok_and(|n| (24..=31).contains(&n))
                })
            }
            // PS2 R5900 EABI64: $s0-$s7, $gp, $sp, $fp and $f20-$f31.
            Self::R5900Eabi64 => {
                root.strip_prefix("r5900_r").is_some_and(|number| {
                    number
                        .parse::<u8>()
                        .is_ok_and(|n| matches!(n, 16..=23 | 28 | 29 | 30))
                }) || root.strip_prefix("r5900_f").is_some_and(|number| {
                    number.parse::<u8>().is_ok_and(|n| (20..=31).contains(&n))
                })
            }
            Self::MipsO32 => matches!(
                root,
                "mips_r16"
                    | "mips_r17"
                    | "mips_r18"
                    | "mips_r19"
                    | "mips_r20"
                    | "mips_r21"
                    | "mips_r22"
                    | "mips_r23"
                    | "mips_r29"
                    | "mips_r30"
            ),
            // Go code never writes MXCSR; the runtime keeps the default.
            Self::GoInternalAmd64 => matches!(root, "rsp" | "rbp" | "r14" | "mxcsr"),
            // Go code never writes FPCR; the runtime keeps the default.
            Self::GoInternalArm64 => matches!(root, "sp" | "fpcr" | "x18" | "x28" | "x29"),
            Self::GoStackI386 => root == "esp",
            Self::GoUnresolved => false,
            // `gogo` restores SP, BP, the closure context (DX) and g (R14).
            // The floating-point control state is the thread's, which Go
            // code never writes (also below).
            Self::GoMorestackAmd64 => matches!(root, "rsp" | "rbp" | "rdx" | "r14" | "mxcsr"),
            // `gogo` restores SP, FP (R29), LR (R30, set from the R3 copy
            // the prologue made of it), the closure context (R26) and g
            // (R28). R18 is the platform register no Go code writes.
            Self::GoMorestackArm64 => {
                matches!(root, "sp" | "fpcr" | "x18" | "x26" | "x28" | "x29" | "x30")
            }
            Self::GoWriteBarrierAmd64 => matches!(
                root,
                "rsp"
                    | "rbp"
                    | "rax"
                    | "rbx"
                    | "rcx"
                    | "rdx"
                    | "rsi"
                    | "rdi"
                    | "r8"
                    | "r9"
                    | "r10"
                    | "r12"
                    | "r13"
                    | "r14"
                    | "r15"
            ),
            Self::GoWriteBarrierArm64 => {
                root == "sp"
                    || root.strip_prefix('x').is_some_and(|number| {
                        number
                            .parse::<u8>()
                            .is_ok_and(|number| number <= 29 && number != 25 && number != 27)
                    })
            }
            // Every 32-bit Windows convention: EBX, ESI, EDI, EBP and ESP
            // are callee-saved ("Argument passing and naming conventions",
            // Microsoft Learn). ESP is preserved up to the bytes a callee
            // pops, which the call instruction writes explicitly.
            Self::I386(_) => matches!(root, "esp" | "ebx" | "esi" | "edi" | "ebp"),
            // AAPCS32 6.1.1: r4-r8, r10, r11 and SP are callee-saved, and r9
            // too unless the platform reserves it (then no callee changes
            // it either); 6.1.2.1: d8-d15 (s16-s31) are callee-saved.
            // 6.1.2.3: FPSCR's control fields (rounding, flush-to-zero, the
            // trap enables, Len and Stride) are preserved unless a routine
            // is documented to change them, as AAPCS64's FPCR; its NZCV and
            // cumulative flags are not.
            Self::Aapcs32 | Self::Aapcs32Vfp => {
                root == ARM32_FPSCR
                    || root.strip_prefix("arm_r").is_some_and(|number| {
                        number.parse::<u8>().is_ok_and(|n| matches!(n, 4..=11 | 13))
                    })
                    || root.strip_prefix("arm_d").is_some_and(|number| {
                        number.parse::<u8>().is_ok_and(|n| (8..=15).contains(&n))
                    })
            }
        }
    }

    /// Whether a callee under this convention leaves the FS or GS base as
    /// it found it. Both x86-64 conventions reserve them for the system:
    /// the System V ABI keeps the thread pointer in FS, and Windows x64
    /// keeps the thread environment block in GS; ordinary code does not
    /// reload either. This is part of the assumed convention, like the
    /// callee-saved registers.
    pub(crate) fn preserves_segment_base(self, segment: &str) -> bool {
        // 32-bit Windows keeps the thread environment block in FS.
        matches!(self, Self::SysvAmd64 | Self::MicrosoftX64) && matches!(segment, "fs" | "gs")
            || matches!(self, Self::I386(_)) && segment == "fs"
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86BitUpdate {
    Set,
    Reset,
    Complement,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86BitCountOp {
    ForwardScan,
    ReverseScan,
    Population,
    LeadingZeros,
    TrailingZeros,
}

/// An x86 SSE scalar floating-point operation ([`Effect::X86Float`]), as
/// the Intel SDM defines its legacy-encoded instruction.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86FloatOp {
    /// ADDSS/ADDSD.
    Add,
    /// SUBSS/SUBSD.
    Subtract,
    /// MULSS/MULSD.
    Multiply,
    /// DIVSS/DIVSD.
    Divide,
    /// MINSS/MINSD: the source when either operand is a NaN or both are
    /// zeros, otherwise the smaller.
    Minimum,
    /// MAXSS/MAXSD, with MINSS's operand rule.
    Maximum,
    /// SQRTSS/SQRTSD of the source.
    SquareRoot,
    /// COMISS/COMISD: ZF, PF and CF from the comparison (all three set when
    /// unordered), OF, SF and AF cleared; invalid for any NaN.
    CompareOrdered,
    /// UCOMISS/UCOMISD: as COMISS, invalid only for a signaling NaN.
    CompareUnordered,
    /// CVTSI2SS/CVTSI2SD of a signed integer of `integer_bits`.
    FromSigned,
    /// CVTSS2SI/CVTSD2SI: rounded by MXCSR.RC; the integer indefinite value
    /// (the sign bit alone) when the result does not fit or the input is NaN.
    ToSigned,
    /// CVTTSS2SI/CVTTSD2SI: as `ToSigned`, truncated toward zero.
    ToSignedTruncate,
    /// CVTSS2SD: the single-precision source widened to `bits` = 64.
    Widen,
    /// CVTSD2SS: the double-precision source rounded to `bits` = 32.
    Narrow,
    /// CVTDQ2PD (`bits` = 64) and CVTDQ2PS (`bits` = 32), IR schema 48:
    /// every signed doubleword lane of the source converted to a lane of
    /// `bits`. CVTDQ2PD reads the low two doublewords and is exact;
    /// CVTDQ2PS reads four and rounds by MXCSR.RC.
    PackedFromSigned,
    /// CVTPS2PD, IR schema 48: the low two single-precision lanes of the
    /// source widened to two lanes of `bits` = 64. A signaling NaN becomes
    /// quiet.
    PackedWiden,
    /// CVTPD2PS, IR schema 48: the two double-precision lanes of the
    /// source rounded by MXCSR.RC to two lanes of `bits` = 32 in the low
    /// half of the register; the high half is zero.
    PackedNarrow,
    /// CVTPS2DQ (`bits` = 32) and CVTPD2DQ (`bits` = 64), IR schema 48:
    /// every lane of `bits` of the source converted to a signed
    /// doubleword, rounded by MXCSR.RC; the integer indefinite value
    /// (0x80000000) when the result does not fit or the lane is a NaN.
    /// CVTPD2DQ writes two doublewords and zeroes the high half.
    PackedToSigned,
    /// CVTTPS2DQ and CVTTPD2DQ, IR schema 48: as `PackedToSigned`,
    /// truncated toward zero.
    PackedToSignedTruncate,
}

impl X86FloatOp {
    pub(crate) fn is_comparison(self) -> bool {
        matches!(self, Self::CompareOrdered | Self::CompareUnordered)
    }

    pub(crate) fn to_integer(self) -> bool {
        matches!(self, Self::ToSigned | Self::ToSignedTruncate)
    }

    /// A packed conversion (IR schema 48): it writes all 128 bits of its
    /// XMM register and does not read the register's earlier value.
    pub(crate) fn is_packed(self) -> bool {
        matches!(
            self,
            Self::PackedFromSigned
                | Self::PackedWiden
                | Self::PackedNarrow
                | Self::PackedToSigned
                | Self::PackedToSignedTruncate
        )
    }

    /// Whether a packed conversion converts from or to doubleword
    /// integers, so that `integer_bits` is 32.
    pub(crate) fn is_packed_integer(self) -> bool {
        matches!(
            self,
            Self::PackedFromSigned | Self::PackedToSigned | Self::PackedToSignedTruncate
        )
    }

    /// The width of the floating-point or integer value `source` holds.
    pub(crate) fn source_bits(self, bits: u16, integer_bits: Option<u16>) -> Option<u16> {
        match self {
            Self::FromSigned => integer_bits,
            Self::Widen => Some(32),
            Self::Narrow => Some(64),
            // Two doublewords become two doubles; four become four singles.
            Self::PackedFromSigned => Some(if bits == 64 { 64 } else { 128 }),
            Self::PackedWiden => Some(64),
            Self::PackedNarrow | Self::PackedToSigned | Self::PackedToSignedTruncate => Some(128),
            _ => Some(bits),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86Flag {
    Carry,
    Direction,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86StringOp {
    /// Copy an element from [RSI] to [RDI].
    Move,
    /// Store the low element of RAX to [RDI].
    Store,
    /// Load an element from [RSI] into the low element of RAX.
    Load,
    /// Compare the element at [RSI] with the element at [RDI].
    Compare,
    /// Compare the low element of RAX with the element at [RDI].
    Scan,
}

impl X86StringOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Move => "movs",
            Self::Store => "stos",
            Self::Load => "lods",
            Self::Compare => "cmps",
            Self::Scan => "scas",
        }
    }

    pub(crate) fn reads_source_index(self) -> bool {
        matches!(self, Self::Move | Self::Load | Self::Compare)
    }

    pub(crate) fn reads_destination_index(self) -> bool {
        !matches!(self, Self::Load)
    }

    pub(crate) fn reads_accumulator(self) -> bool {
        matches!(self, Self::Store | Self::Scan)
    }

    pub(crate) fn writes_memory(self) -> bool {
        matches!(self, Self::Move | Self::Store)
    }

    pub(crate) fn compares(self) -> bool {
        matches!(self, Self::Compare | Self::Scan)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86Repeat {
    /// Exactly one iteration. RCX is neither read nor written.
    None,
    /// REP: iterate while RCX is nonzero, decrementing it each iteration.
    Count,
    /// REPE: as `Count`, and also stop after an iteration that clears ZF.
    WhileEqual,
    /// REPNE: as `Count`, and also stop after an iteration that sets ZF.
    WhileNotEqual,
}

impl X86Repeat {
    pub(crate) fn valid_for(self, op: X86StringOp) -> bool {
        match self {
            Self::None => true,
            Self::Count => !op.compares(),
            Self::WhileEqual | Self::WhileNotEqual => op.compares(),
        }
    }

    pub(crate) fn prefix(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Count => "rep_",
            Self::WhileEqual => "repe_",
            Self::WhileNotEqual => "repne_",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86SystemOp {
    /// SYSCALL. The processor loads RCX with the next instruction address
    /// and R11 with RFLAGS and enters the operating system. The state at
    /// the continuation is defined by the operating system, so a bounded
    /// opaque effect in the same instruction lists what may change. That
    /// list is inferred from the Linux, BSD and Windows x86-64 conventions,
    /// includes the FS and GS bases, and assumes the thread continues on
    /// the same stack; it is not derived from the image.
    Syscall,
    /// INT3 raises a breakpoint trap (#BP) without changing registers or
    /// memory. Execution continues only if a handler resumes it.
    Breakpoint,
    /// UD2 raises an invalid-opcode exception (#UD). There is no
    /// architectural fallthrough.
    UndefinedOpcode,
    /// CPUID reads EAX and ECX and replaces EAX, EBX, ECX and EDX, clearing
    /// the upper half of each root, with processor identification data. It
    /// changes no flags or memory.
    Cpuid,
    /// RDTSC loads the time-stamp counter into EDX:EAX, clearing the upper
    /// half of both roots. It changes no flags or memory.
    Rdtsc,
    /// HLT stops instruction execution until an interrupt. It is privileged
    /// and raises #GP outside ring 0.
    Halt,
    /// `INT 29h` in a PE image, from IR schema 33: the Windows `__fastfail`
    /// service, which terminates the process with the code in ECX. There
    /// is no fallthrough. This is the documented Windows convention for
    /// vector 0x29 (from Windows 8), not a property of the processor.
    FastFail,
    /// `SYSCALL` or `INT 2Eh` in a PE image, from IR schema 33: a call into
    /// the Windows kernel under the Windows x64 system service convention
    /// (ntdll's `Nt*` stubs: `mov r10, rcx; mov eax, <number>; syscall`).
    /// It reads the service number in EAX, the arguments in R10, RDX, R8,
    /// R9 and on the stack, and memory. The kernel's NTSTATUS result is
    /// left in RAX. RCX, RDX, R8 to R11, XMM0 to XMM5, the arithmetic
    /// flags and memory receive values the kernel defines (the registers
    /// the Microsoft x64 convention does not preserve); everything else is
    /// preserved and execution continues at the next instruction. The
    /// convention is Windows', not a property of the processor, and is an
    /// assumption about the kernel the image runs on.
    WindowsSystemCall,
    /// `SYSCALL` in an ELF image, from IR schema 33: a Linux x86-64 system
    /// call (System V ABI AMD64, A.2.1). It reads the number in RAX, the
    /// arguments in RDI, RSI, RDX, R10, R8 and R9, and memory. The result
    /// is left in RAX; RCX and R11 are overwritten (the return address and
    /// RFLAGS), memory may change, and the FS and GS bases may change
    /// (`arch_prctl`). The arithmetic flags are treated as kernel-defined:
    /// Linux restores them, but an ELF image does not name its kernel, and
    /// the BSD and Solaris kernels report failure in CF, so no value is
    /// assumed for them. Every other register is preserved and execution
    /// continues at the next instruction. This is the Linux kernel's
    /// documented convention, an assumption about the kernel (on FreeBSD
    /// RDX may also hold a second result).
    LinuxSystemCall,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64RoundingMode {
    NearestEven,
    NearestAway,
    PositiveInfinity,
    NegativeInfinity,
    TowardZero,
    Fpcr,
}

impl Aarch64RoundingMode {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::NearestEven => "nearest_even",
            Self::NearestAway => "nearest_away",
            Self::PositiveInfinity => "positive_infinity",
            Self::NegativeInfinity => "negative_infinity",
            Self::TowardZero => "toward_zero",
            Self::Fpcr => "fpcr",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64FloatFixedOp {
    FromSigned,
    FromUnsigned,
    ToSigned { round: Aarch64RoundingMode },
    ToUnsigned { round: Aarch64RoundingMode },
}

impl Aarch64FloatFixedOp {
    pub(crate) fn to_integer_rounding(self) -> Option<Aarch64RoundingMode> {
        match self {
            Self::FromSigned | Self::FromUnsigned => None,
            Self::ToSigned { round } | Self::ToUnsigned { round } => Some(round),
        }
    }

    pub(crate) fn is_signed(self) -> bool {
        matches!(self, Self::FromSigned | Self::ToSigned { .. })
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64FloatOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    FusedMultiplyAdd,
    FusedMultiplySubtract,
    NegatedFusedMultiplyAdd,
    NegatedFusedMultiplySubtract,
    Abs,
    Negate,
    SquareRoot,
    Compare,
    CompareSignaling,
    Convert,
    Maximum,
    Minimum,
    MaximumNumber,
    MinimumNumber,
    /// Round in the source floating-point format. Only FRINTX requests an
    /// inexact exception for rounding a nonintegral value after input handling.
    RoundToIntegral {
        round: Aarch64RoundingMode,
        exact: bool,
    },
    /// FCCMP (`signaling` false) or FCCMPE, from semantic profile bit 69:
    /// when the pre-instruction NZCV satisfies `code` (Arm's
    /// ConditionHolds, true for AL and NV), NZCV receives the flags of the
    /// comparison as FCMP (FCMPE) sets them and FPSR the exceptions that
    /// comparison raises; otherwise NZCV receives `fallback` (bit 3 N, bit
    /// 2 Z, bit 1 C, bit 0 V) and FPSR keeps its value.
    ConditionalCompare {
        code: u8,
        fallback: u8,
        signaling: bool,
    },
    /// FABD (scalar), from semantic profile bit 74: Arm's
    /// `FPAbs(FPSub(n, m, FPCR), FPCR)`. The subtraction rounds under
    /// FPCR and raises its exceptions in FPSR; FPAbs clears the sign bit
    /// of the difference, except that with FEAT_AFP and FPCR.AH set a NaN
    /// difference is returned unchanged. The destination merges its upper
    /// bits from Rn (not Rd) when Arm's IsMerging(FPCR) holds.
    AbsoluteDifference,
}

impl Aarch64FloatOp {
    pub(crate) fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "fadd",
            Self::Subtract => "fsub",
            Self::Multiply => "fmul",
            Self::Divide => "fdiv",
            Self::FusedMultiplyAdd => "fmadd",
            Self::FusedMultiplySubtract => "fmsub",
            Self::NegatedFusedMultiplyAdd => "fnmadd",
            Self::NegatedFusedMultiplySubtract => "fnmsub",
            Self::Abs => "fabs",
            Self::Negate => "fneg",
            Self::SquareRoot => "fsqrt",
            Self::Compare => "fcmp",
            Self::CompareSignaling => "fcmpe",
            Self::ConditionalCompare {
                signaling: false, ..
            } => "fccmp",
            Self::ConditionalCompare {
                signaling: true, ..
            } => "fccmpe",
            Self::Convert => "fcvt",
            Self::Maximum => "fmax",
            Self::Minimum => "fmin",
            Self::MaximumNumber => "fmaxnm",
            Self::MinimumNumber => "fminnm",
            Self::AbsoluteDifference => "fabd",
            Self::RoundToIntegral { round, exact } => match round {
                Aarch64RoundingMode::NearestEven => "frintn",
                Aarch64RoundingMode::NearestAway => "frinta",
                Aarch64RoundingMode::PositiveInfinity => "frintp",
                Aarch64RoundingMode::NegativeInfinity => "frintm",
                Aarch64RoundingMode::TowardZero => "frintz",
                Aarch64RoundingMode::Fpcr if exact => "frintx",
                Aarch64RoundingMode::Fpcr => "frinti",
            },
        }
    }

    pub(crate) fn operand_count(self) -> usize {
        match self {
            Self::Abs
            | Self::Negate
            | Self::SquareRoot
            | Self::Convert
            | Self::RoundToIntegral { .. } => 1,
            Self::FusedMultiplyAdd
            | Self::FusedMultiplySubtract
            | Self::NegatedFusedMultiplyAdd
            | Self::NegatedFusedMultiplySubtract => 3,
            _ => 2,
        }
    }

    /// Whether the operation writes NZCV and no register.
    pub(crate) fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Compare | Self::CompareSignaling | Self::ConditionalCompare { .. }
        )
    }

    /// Whether NZCV is the comparison's flags whatever it held before: FCMP
    /// and FCMPE, not FCCMP.
    pub(crate) fn is_unconditional_comparison(self) -> bool {
        matches!(self, Self::Compare | Self::CompareSignaling)
    }

    /// Whether the operation reads the pre-instruction NZCV (FCCMP's
    /// condition).
    pub(crate) fn reads_nzcv(self) -> bool {
        matches!(self, Self::ConditionalCompare { .. })
    }

    pub(crate) fn updates_fpsr(self) -> bool {
        !matches!(self, Self::Abs | Self::Negate)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64VectorFloatOp {
    Add,
    Multiply,
    FusedMultiplyAdd,
    Negate,
    NarrowConvert {
        upper: bool,
    },
    ConvertToSignedNearestEven,
    /// SCVTF (vector, integer), from semantic profile bit 74: each lane's
    /// signed integer converted by Arm's FixedToFP with no fraction bits,
    /// rounded by FPCR.RMode (FPRoundingMode(FPCR)); zero gives +0.
    ConvertFromSigned,
    /// UCVTF (vector, integer), bit 74: as `ConvertFromSigned` for an
    /// unsigned lane.
    ConvertFromUnsigned,
    /// FCVTZS (vector, integer), bit 74: each lane by Arm's FPToFixed
    /// rounding toward zero, saturating to the signed lane range (SatQ);
    /// a NaN gives 0. FPCR's other controls (flush to zero, FEAT_AFP's AH)
    /// still apply to the input.
    ConvertToSignedTowardZero,
    /// FCVTZU (vector, integer), bit 74: as `ConvertToSignedTowardZero`,
    /// saturating to the unsigned lane range.
    ConvertToUnsignedTowardZero,
    /// FABD (vector), bit 74: each lane is Arm's `FPAbs(FPSub(n, m,
    /// FPCR), FPCR)`; with FEAT_AFP and FPCR.AH set a NaN difference keeps
    /// its sign, otherwise the sign bit is cleared.
    AbsoluteDifference,
}

impl Aarch64VectorFloatOp {
    pub(crate) fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "fadd",
            Self::Multiply => "fmul",
            Self::FusedMultiplyAdd => "fmla",
            Self::Negate => "fneg",
            Self::NarrowConvert { upper: false } => "fcvtn",
            Self::NarrowConvert { upper: true } => "fcvtn2",
            Self::ConvertToSignedNearestEven => "fcvtns",
            Self::ConvertFromSigned => "scvtf",
            Self::ConvertFromUnsigned => "ucvtf",
            Self::ConvertToSignedTowardZero => "fcvtzs",
            Self::ConvertToUnsignedTowardZero => "fcvtzu",
            Self::AbsoluteDifference => "fabd",
        }
    }

    pub(crate) fn operand_count(self) -> usize {
        match self {
            Self::Add | Self::Multiply | Self::AbsoluteDifference => 2,
            Self::FusedMultiplyAdd => 3,
            _ => 1,
        }
    }

    pub(crate) fn updates_fpsr(self) -> bool {
        self != Self::Negate
    }
}

/// The 64-bit double an FPR holds after `lfs` loads the single `word`: the
/// Power ISA widens without rounding and keeps a signalling NaN signalling.
pub(crate) fn power_widen_single(word: u32) -> u64 {
    let exponent = (word >> 23) & 0xff;
    let fraction = word & 0x7f_ffff;
    if exponent == 0xff {
        (u64::from(word & 0x8000_0000) << 32) | (0x7ff_u64 << 52) | (u64::from(fraction) << 29)
    } else {
        f64::from(f32::from_bits(word)).to_bits()
    }
}

/// The single `stfs` stores for the FPR double `bits`: the Power ISA copies
/// bits (no rounding, signalling NaN payloads kept) when the exponent is
/// above 896 (or the value is zero), denormalizes for exponents 874 to 896,
/// and leaves a signed zero below.
pub(crate) fn power_narrow_single(bits: u64) -> u32 {
    let sign = ((bits >> 32) as u32) & 0x8000_0000;
    let exponent = ((bits >> 52) & 0x7ff) as u32;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    if exponent > 896 || (bits & 0x7fff_ffff_ffff_ffff) == 0 {
        let bit62 = ((exponent >> 10) & 1) << 30;
        let low_exponent = (exponent & 0x7f) << 23;
        sign | bit62 | low_exponent | (fraction >> 29) as u32
    } else if exponent >= 874 {
        let shift = 897 - exponent;
        let significand = 0x0080_0000_u32 | ((fraction >> 29) as u32);
        sign | (significand >> shift)
    } else {
        sign
    }
}

/// A PowerPC scalar floating-point operation ([`Effect::PowerFloat`]), from
/// the Power ISA Book I. Every FPR holds a 64-bit IEEE-754 double; when
/// `single` is set, the operation rounds to single precision and widens back
/// to double (or stores 32 bits for `stfs*`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PowerFloatOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    /// `operands[0] * operands[1] + operands[2]` (`fmadd[s]`: `fa * fc + fb`).
    FusedMultiplyAdd,
    /// `operands[0] * operands[1] - operands[2]` (`fmsub[s]`: `fa * fc - fb`).
    FusedMultiplySubtract,
    /// `-(operands[0] * operands[1] + operands[2])` (`fnmadd[s]`).
    NegatedFusedMultiplyAdd,
    /// `-(operands[0] * operands[1] - operands[2])` (`fnmsub[s]`).
    NegatedFusedMultiplySubtract,
    SquareRoot,
    ReciprocalEstimate,
    ReciprocalSqrtEstimate,
    /// `operands[0] >= 0.0 ? operands[1] : operands[2]` (`fsel`: `fa >= 0 ? fc : fb`).
    Select,
    Negate,
    Abs,
    NegateAbs,
    /// Copy magnitude of `operands[1]` with sign of `operands[0]` (`fcpsgn`).
    CopySign,
    /// Round double to single precision and widen back (`frsp`).
    RoundSingle,
    /// Convert a 32-bit single-precision load to f64 (`lfs*`).
    WidenSingle,
    /// Convert f64 to a 32-bit single-precision value and store to memory (`stfs*`).
    NarrowSingleStore {
        big_endian: bool,
    },
    /// Gekko/Broadway `psq_st` with GQR0 (`I = 0`, no quantization) and
    /// `W = 0`: both paired-single halves (`operands[0]` = ps0, the FPR, and
    /// `operands[1]` = ps1) narrowed like `stfs` to two consecutive 32-bit
    /// words (`Location::Memory` of 64 bits).
    PairedSingleStore {
        big_endian: bool,
    },
    RoundNearest,
    RoundZero,
    RoundPlusInf,
    RoundMinusInf,
    ToInt32 {
        signed: bool,
        trunc: bool,
    },
    ToInt64 {
        signed: bool,
        trunc: bool,
    },
    FromInt64 {
        signed: bool,
    },
    CompareUnordered,
    CompareOrdered,
}

impl PowerFloatOp {
    pub(crate) fn operand_count(self) -> usize {
        match self {
            Self::FusedMultiplyAdd
            | Self::FusedMultiplySubtract
            | Self::NegatedFusedMultiplyAdd
            | Self::NegatedFusedMultiplySubtract
            | Self::Select => 3,
            Self::Add
            | Self::Subtract
            | Self::Multiply
            | Self::Divide
            | Self::CopySign
            | Self::PairedSingleStore { .. }
            | Self::CompareUnordered
            | Self::CompareOrdered => 2,
            Self::SquareRoot
            | Self::ReciprocalEstimate
            | Self::ReciprocalSqrtEstimate
            | Self::Negate
            | Self::Abs
            | Self::NegateAbs
            | Self::RoundSingle
            | Self::WidenSingle
            | Self::NarrowSingleStore { .. }
            | Self::RoundNearest
            | Self::RoundZero
            | Self::RoundPlusInf
            | Self::RoundMinusInf
            | Self::ToInt32 { .. }
            | Self::ToInt64 { .. }
            | Self::FromInt64 { .. } => 1,
        }
    }

    pub(crate) fn is_comparison(self) -> bool {
        matches!(self, Self::CompareUnordered | Self::CompareOrdered)
    }

    pub(crate) fn is_store(self) -> bool {
        matches!(
            self,
            Self::NarrowSingleStore { .. } | Self::PairedSingleStore { .. }
        )
    }

    /// The bits of the store's memory destination.
    pub(crate) fn store_bits(self) -> Option<u16> {
        match self {
            Self::NarrowSingleStore { .. } => Some(32),
            Self::PairedSingleStore { .. } => Some(64),
            _ => None,
        }
    }

    pub(crate) fn mnemonic(self, single: bool) -> &'static str {
        match (self, single) {
            (Self::Add, false) => "fadd",
            (Self::Add, true) => "fadds",
            (Self::Subtract, false) => "fsub",
            (Self::Subtract, true) => "fsubs",
            (Self::Multiply, false) => "fmul",
            (Self::Multiply, true) => "fmuls",
            (Self::Divide, false) => "fdiv",
            (Self::Divide, true) => "fdivs",
            (Self::FusedMultiplyAdd, false) => "fmadd",
            (Self::FusedMultiplyAdd, true) => "fmadds",
            (Self::FusedMultiplySubtract, false) => "fmsub",
            (Self::FusedMultiplySubtract, true) => "fmsubs",
            (Self::NegatedFusedMultiplyAdd, false) => "fnmadd",
            (Self::NegatedFusedMultiplyAdd, true) => "fnmadds",
            (Self::NegatedFusedMultiplySubtract, false) => "fnmsub",
            (Self::NegatedFusedMultiplySubtract, true) => "fnmsubs",
            (Self::SquareRoot, false) => "fsqrt",
            (Self::SquareRoot, true) => "fsqrts",
            (Self::ReciprocalEstimate, false) => "fre",
            (Self::ReciprocalEstimate, true) => "fres",
            (Self::ReciprocalSqrtEstimate, false) => "frsqrte",
            (Self::ReciprocalSqrtEstimate, true) => "frsqrtes",
            (Self::Select, _) => "fsel",
            (Self::Negate, _) => "fneg",
            (Self::Abs, _) => "fabs",
            (Self::NegateAbs, _) => "fnabs",
            (Self::CopySign, _) => "fcpsgn",
            (Self::RoundSingle, _) => "frsp",
            (Self::WidenSingle, _) => "lfs",
            (Self::NarrowSingleStore { .. }, _) => "stfs",
            (Self::PairedSingleStore { .. }, _) => "psq_st",
            (Self::RoundNearest, _) => "frin",
            (Self::RoundZero, _) => "friz",
            (Self::RoundPlusInf, _) => "frip",
            (Self::RoundMinusInf, _) => "frim",
            (
                Self::ToInt32 {
                    signed: true,
                    trunc: false,
                },
                _,
            ) => "fctiw",
            (
                Self::ToInt32 {
                    signed: true,
                    trunc: true,
                },
                _,
            ) => "fctiwz",
            (
                Self::ToInt32 {
                    signed: false,
                    trunc: false,
                },
                _,
            ) => "fctiwu",
            (
                Self::ToInt32 {
                    signed: false,
                    trunc: true,
                },
                _,
            ) => "fctiwuz",
            (
                Self::ToInt64 {
                    signed: true,
                    trunc: false,
                },
                _,
            ) => "fctid",
            (
                Self::ToInt64 {
                    signed: true,
                    trunc: true,
                },
                _,
            ) => "fctidz",
            (
                Self::ToInt64 {
                    signed: false,
                    trunc: false,
                },
                _,
            ) => "fctidu",
            (
                Self::ToInt64 {
                    signed: false,
                    trunc: true,
                },
                _,
            ) => "fctiduz",
            (Self::FromInt64 { signed: true }, false) => "fcfid",
            (Self::FromInt64 { signed: true }, true) => "fcfids",
            (Self::FromInt64 { signed: false }, false) => "fcfidu",
            (Self::FromInt64 { signed: false }, true) => "fcfidus",
            (Self::CompareUnordered, _) => "fcmpu",
            (Self::CompareOrdered, _) => "fcmpo",
        }
    }
}

/// A VFP scalar floating-point operation ([`Effect::Arm32Float`]), as the
/// Arm ARM (Armv7-A/R and Armv7-M) defines its instruction. `d`, `n` and
/// `m` are the instruction's Vd, Vn and Vm operands; FPMul, FPAdd, FPMulAdd
/// and the rest are the Arm ARM's pseudocode functions, each rounding once
/// under FPSCR's rounding mode, flush-to-zero and default-NaN controls.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Arm32FloatOp {
    /// VADD: FPAdd(n, m).
    Add,
    /// VSUB: FPSub(n, m).
    Subtract,
    /// VMUL: FPMul(n, m).
    Multiply,
    /// VDIV: FPDiv(n, m).
    Divide,
    /// VNMUL: FPNeg(FPMul(n, m)).
    NegatedMultiply,
    /// VMLA: FPAdd(d, FPMul(n, m)), the product rounded first.
    MultiplyAccumulate,
    /// VMLS: FPAdd(d, FPNeg(FPMul(n, m))).
    MultiplySubtract,
    /// VNMLA: FPAdd(FPNeg(d), FPNeg(FPMul(n, m))).
    NegatedMultiplyAccumulate,
    /// VNMLS: FPAdd(FPNeg(d), FPMul(n, m)).
    NegatedMultiplySubtract,
    /// VFMA (VFPv4): FPMulAdd(d, n, m), rounded once.
    FusedMultiplyAdd,
    /// VFMS: FPMulAdd(d, FPNeg(n), m).
    FusedMultiplySubtract,
    /// VFNMA: FPMulAdd(FPNeg(d), FPNeg(n), m).
    FusedNegatedMultiplyAdd,
    /// VFNMS: FPMulAdd(FPNeg(d), n, m).
    FusedNegatedMultiplySubtract,
    /// VSQRT: FPSqrt(m).
    SquareRoot,
    /// VCMP: FPCompare(d, m) (or of d and +0.0) into FPSCR.NZCV: 0110
    /// equal, 1000 less, 0010 greater, 0011 unordered; Invalid Operation
    /// for a signaling NaN.
    Compare,
    /// VCMPE: as `Compare`, and Invalid Operation for any NaN.
    CompareSignaling,
    /// VCVT.F64.F32 (`bits` 64) or VCVT.F32.F64 (`bits` 32):
    /// FPSingleToDouble or FPDoubleToSingle of m.
    Convert,
    /// VCVT.F32.S32 or VCVT.F64.S32: FixedToFP of the signed 32-bit
    /// integer m, rounded under FPSCR.
    FromSigned,
    /// VCVT.F32.U32 or VCVT.F64.U32: as `FromSigned`, unsigned.
    FromUnsigned,
    /// VCVT.S32.F32 or VCVT.S32.F64: FPToFixed of m to a signed 32-bit
    /// integer, rounded toward zero; the saturated value for a NaN (zero)
    /// or an out-of-range input, with Invalid Operation.
    ToSigned,
    /// VCVT.U32.F32 or VCVT.U32.F64: as `ToSigned`, unsigned.
    ToUnsigned,
    /// VCVTR.S32.F32 or VCVTR.S32.F64: as `ToSigned`, rounded under
    /// FPSCR.RMode.
    ToSignedRounded,
    /// VCVTR.U32.F32 or VCVTR.U32.F64: as `ToUnsigned`, rounded under
    /// FPSCR.RMode.
    ToUnsignedRounded,
    /// VCVT.F32.S16/S32 or VCVT.F64.S16/S32 with `#fbits`: FixedToFP of
    /// the low `fixed_bits` of d as a signed fixed-point number with
    /// `fraction_bits` fraction bits, rounded under FPSCR, into d.
    FromSignedFixed,
    /// As `FromSignedFixed`, unsigned.
    FromUnsignedFixed,
    /// VCVT.S16/S32.F32 or .F64 with `#fbits`: FPToFixed of d to a signed
    /// `fixed_bits` number with `fraction_bits` fraction bits, rounded
    /// toward zero and saturated, sign-extended into all of d.
    ToSignedFixed,
    /// As `ToSignedFixed`, unsigned and zero-extended.
    ToUnsignedFixed,
    /// VMRS APSR_nzcv, FPSCR: APSR.NZCV becomes FPSCR.NZCV. No floating-
    /// point arithmetic, FPSCR control or exception.
    TransferFlags,
}

impl Arm32FloatOp {
    /// The number of operands: n and m in that order for the two-operand
    /// operations, d, n and m for the accumulating ones, m alone for the
    /// one-operand ones and the conversions to and from integers, d alone
    /// for the fixed-point conversions (they convert in place), and none
    /// for `TransferFlags`.
    pub(crate) fn operand_count(self) -> usize {
        match self {
            Self::MultiplyAccumulate
            | Self::MultiplySubtract
            | Self::NegatedMultiplyAccumulate
            | Self::NegatedMultiplySubtract
            | Self::FusedMultiplyAdd
            | Self::FusedMultiplySubtract
            | Self::FusedNegatedMultiplyAdd
            | Self::FusedNegatedMultiplySubtract => 3,
            Self::Add
            | Self::Subtract
            | Self::Multiply
            | Self::Divide
            | Self::NegatedMultiply
            | Self::Compare
            | Self::CompareSignaling => 2,
            Self::TransferFlags => 0,
            _ => 1,
        }
    }

    pub(crate) fn is_comparison(self) -> bool {
        matches!(self, Self::Compare | Self::CompareSignaling)
    }

    pub(crate) fn is_fixed(self) -> bool {
        matches!(
            self,
            Self::FromSignedFixed
                | Self::FromUnsignedFixed
                | Self::ToSignedFixed
                | Self::ToUnsignedFixed
        )
    }

    /// The width of each operand for an operation of floating-point width
    /// `bits`; the destination has `bits` bits except for a conversion to
    /// a 32-bit integer.
    pub(crate) fn operand_bits(self, bits: u16) -> u16 {
        match (self, bits) {
            (Self::Convert, 64) => 32,
            (Self::Convert, _) => 64,
            (Self::FromSigned | Self::FromUnsigned, _) => 32,
            _ => bits,
        }
    }

    /// The width of the destination for floating-point width `bits`.
    pub(crate) fn destination_bits(self, bits: u16) -> u16 {
        match self {
            Self::ToSigned | Self::ToUnsigned | Self::ToSignedRounded | Self::ToUnsignedRounded => {
                32
            }
            _ => bits,
        }
    }
}

/// Whether an [`Effect::Arm32Float`] has a shape its documentation
/// allows: a width of 32 or 64 bits; the operation's operand count, each
/// operand a read of an extension register of its width (`arm_dN`, the
/// low or high word for 32 bits, the whole root for 64), except a +0.0
/// constant as a comparison's second operand; an extension register
/// destination of its width for every operation but a comparison and
/// `TransferFlags`; and for the fixed-point conversions, a fixed-point
/// size of 16 or 32 bits with at most that many fraction bits, the operand
/// being the destination.
pub(crate) fn arm32_float_valid(
    op: Arm32FloatOp,
    bits: u16,
    fixed_bits: Option<u8>,
    fraction_bits: Option<u8>,
    operands: &[Value],
    destination: Option<&RegisterSlice>,
) -> bool {
    let extension = |slice: &RegisterSlice, width: u16| {
        let number = slice
            .root
            .strip_prefix("arm_d")
            .and_then(|number| number.parse::<u8>().ok());
        number.is_some_and(|number| number < 32 && slice.root.as_str() == format!("arm_d{number}"))
            && u16::from(slice.bits) == width
            && (slice.low_bit == 0 || width == 32 && slice.low_bit == 32)
    };
    if op == Arm32FloatOp::TransferFlags {
        return bits == 32
            && fixed_bits.is_none()
            && fraction_bits.is_none()
            && operands.is_empty()
            && destination.is_none();
    }
    if !matches!(bits, 32 | 64) || operands.len() != op.operand_count() {
        return false;
    }
    let fixed_valid = match (fixed_bits, fraction_bits) {
        (Some(size), Some(fraction)) => {
            op.is_fixed() && matches!(size, 16 | 32) && fraction <= size
        }
        (None, None) => !op.is_fixed(),
        _ => false,
    };
    let input = op.operand_bits(bits);
    let operands_valid = operands
        .iter()
        .enumerate()
        .all(|(index, operand)| match operand {
            Value::Read { location } => matches!(
                location.as_ref(),
                Location::Register { slice } if extension(slice, input)
            ),
            Value::Constant { value: 0, bits } => {
                index == 1 && op.is_comparison() && *bits == input
            }
            _ => false,
        });
    let destination_valid = match destination {
        None => op.is_comparison(),
        Some(slice) => !op.is_comparison() && extension(slice, op.destination_bits(bits)),
    };
    let in_place = !op.is_fixed()
        || matches!((operands, destination), ([Value::Read { location }], Some(slice))
            if matches!(location.as_ref(), Location::Register { slice: read } if read == slice));
    fixed_valid && operands_valid && destination_valid && in_place
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64BtiTarget {
    None,
    Call,
    Jump,
    CallOrJump,
}

/// R5900 COP1 single-precision floating-point operations.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum R5900FloatOp {
    Add,
    Sub,
    Mul,
    Div,
    Sqrt,
    Rsqrt,
    Abs,
    Neg,
    Max,
    Min,
    AddA,
    SubA,
    MulA,
    Madd,
    Msub,
    MaddA,
    MsubA,
    CvtSW,
    TruncWS,
    CmpFalse,
    CmpEq,
    CmpLt,
    CmpLe,
    /// The source unchanged (VU0 `vmove`).
    Move,
}

impl R5900FloatOp {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Add => "adds",
            Self::Sub => "subs",
            Self::Mul => "muls",
            Self::Div => "divs",
            Self::Sqrt => "sqrts",
            Self::Rsqrt => "rsqrts",
            Self::Abs => "abss",
            Self::Neg => "negs",
            Self::Max => "maxs",
            Self::Min => "mins",
            Self::AddA => "addas",
            Self::SubA => "subas",
            Self::MulA => "mulas",
            Self::Madd => "madds",
            Self::Msub => "msubs",
            Self::MaddA => "maddas",
            Self::MsubA => "msubas",
            Self::CvtSW => "cvtsw",
            Self::TruncWS => "truncws",
            Self::CmpFalse => "cfs",
            Self::CmpEq => "ceqs",
            Self::CmpLt => "clts",
            Self::CmpLe => "cles",
            Self::Move => "movs",
        }
    }

    pub(crate) const fn arity(self) -> usize {
        match self {
            Self::Sqrt | Self::Abs | Self::Neg | Self::CvtSW | Self::TruncWS | Self::Move => 1,
            Self::Madd | Self::Msub | Self::MaddA | Self::MsubA => 3,
            _ => 2,
        }
    }

    pub(crate) const fn is_compare(self) -> bool {
        matches!(
            self,
            Self::CmpFalse | Self::CmpEq | Self::CmpLt | Self::CmpLe
        )
    }

    /// Evaluate an R5900 single-precision COP1/VU0 operation on raw 32-bit words
    /// using Emotion Engine FPU semantics: flush denormals to zero, no Inf/NaN
    /// (exponent 255 is finite; overflow and divide-by-zero clamp to `±0x7f7fffff`),
    /// round toward zero, and `sqrt`/`rsqrt` operate on `|x|`.
    pub(crate) fn eval(self, sources: &[u32]) -> Option<u32> {
        if sources.len() != self.arity() {
            return None;
        }
        // Decode an EE 32-bit float exactly into finite f64 (flushing denormals
        // to signed zero and treating exponent 255 as an ordinary finite value).
        let ee_decode = |bits: u32| -> f64 {
            let exp = (bits >> 23) & 0xff;
            if exp == 0 {
                return if bits & 0x8000_0000 != 0 { -0.0 } else { 0.0 };
            }
            let sign64 = u64::from(bits & 0x8000_0000) << 32;
            let exp64 = (u64::from(exp) + 896) << 52;
            let frac64 = u64::from(bits & 0x7f_ffff) << 29;
            f64::from_bits(sign64 | exp64 | frac64)
        };
        // Encode a finite f64 into an EE 32-bit float, rounding toward zero,
        // flushing underflow to signed zero and clamping overflow to ±FMAX.
        let ee_encode_rz = |val: f64| -> u32 {
            let b = val.to_bits();
            let sign = ((b >> 63) as u32) << 31;
            let exp64 = ((b >> 52) & 0x7ff) as i32;
            let frac64 = b & 0x000f_ffff_ffff_ffff;
            if exp64 == 0 {
                return sign;
            }
            let exp_unbiased = exp64 - 1023;
            if exp_unbiased < -126 {
                return sign;
            }
            if exp_unbiased > 127 {
                return sign | 0x7f7f_ffff;
            }
            sign | (((exp_unbiased + 127) as u32) << 23) | ((frac64 >> 29) as u32)
        };
        let f = |i: usize| ee_decode(sources[i]);
        let bits = match self {
            Self::Add | Self::AddA => ee_encode_rz(f(0) + f(1)),
            Self::Sub | Self::SubA => ee_encode_rz(f(0) - f(1)),
            Self::Mul | Self::MulA => ee_encode_rz(f(0) * f(1)),
            Self::Div => {
                let den = f(1);
                if den == 0.0 {
                    ((sources[0] ^ sources[1]) & 0x8000_0000) | 0x7f7f_ffff
                } else {
                    ee_encode_rz(f(0) / den)
                }
            }
            Self::Sqrt => ee_encode_rz(ee_decode(sources[0] & 0x7fff_ffff).sqrt()),
            Self::Rsqrt => {
                let den = ee_decode(sources[1] & 0x7fff_ffff);
                if den == 0.0 {
                    (sources[0] & 0x8000_0000) | 0x7f7f_ffff
                } else {
                    ee_encode_rz(f(0) / den.sqrt())
                }
            }
            Self::Abs => sources[0] & 0x7fff_ffff,
            Self::Neg => sources[0] ^ 0x8000_0000,
            Self::Max => {
                if f(0) >= f(1) {
                    sources[0]
                } else {
                    sources[1]
                }
            }
            Self::Min => {
                if f(0) <= f(1) {
                    sources[0]
                } else {
                    sources[1]
                }
            }
            Self::Madd | Self::MaddA => {
                let prod = ee_decode(ee_encode_rz(f(1) * f(2)));
                ee_encode_rz(f(0) + prod)
            }
            Self::Msub | Self::MsubA => {
                let prod = ee_decode(ee_encode_rz(f(1) * f(2)));
                ee_encode_rz(f(0) - prod)
            }
            Self::CvtSW => ee_encode_rz(f64::from(sources[0] as i32)),
            Self::TruncWS => {
                let x = f(0);
                if x >= 2147483648.0_f64 {
                    i32::MAX as u32
                } else if x <= -2147483648.0_f64 {
                    i32::MIN as u32
                } else {
                    (x.trunc() as i32) as u32
                }
            }
            Self::CmpFalse => 0,
            Self::CmpEq => u32::from(f(0) == f(1)),
            Self::CmpLt => u32::from(f(0) < f(1)),
            Self::CmpLe => u32::from(f(0) <= f(1)),
            Self::Move => sources[0],
        };
        Some(bits)
    }
}

/// R5900 system effects: side effects the pseudocode keeps, which write no
/// register the IR tracks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum R5900SystemOp {
    /// `ctc2 rt, $vi{immediate}` to a VU0 control register other than R, I
    /// and Q (status, MAC and clip flags, FBRST, VPU-STAT, CMSAR0/1, ...):
    /// the register receives the low 32 bits of `source`. What the hardware
    /// does with it (a VU reset, starting a microprogram) is outside this
    /// effect; the instruction lists those changes in a `BoundedOpaque`.
    Vu0ControlWrite,
    /// `syscall` with `$v1 = immediate`, a PS2 kernel call that does not
    /// return (`Exit`, `LoadExecPS2`, `ExecPS2`, `ExecOSD`, `ExitThread`,
    /// `ExitDeleteThread`). It reads its arguments from `$a0` upward; the
    /// instruction's trap effect ends the path.
    ExitSyscall,
}

/// The PS2 kernel calls that never return to their caller: name and the
/// number of `$a0`.. arguments, by `$v1` syscall number (ps2sdk `syscallnr.h`).
pub(crate) const R5900_EXIT_SYSCALLS: [(u16, &str, u8); 6] = [
    (4, "Exit", 1),
    (6, "LoadExecPS2", 3),
    (7, "ExecPS2", 4),
    (35, "ExitThread", 0),
    (36, "ExitDeleteThread", 0),
    (0x7b, "ExecOSD", 2),
];

pub(crate) fn r5900_exit_syscall(number: u16) -> Option<(&'static str, u8)> {
    R5900_EXIT_SYSCALLS
        .iter()
        .find(|(code, ..)| *code == number)
        .map(|&(_, name, arguments)| (name, arguments))
}

impl R5900SystemOp {
    /// Whether `immediate` and `source` fit the operation.
    pub(crate) fn valid(self, immediate: u16, source: Option<&Value>) -> bool {
        match self {
            Self::Vu0ControlWrite => {
                (16..32).contains(&immediate) && !matches!(immediate, 20..=22) && source.is_some()
            }
            Self::ExitSyscall => r5900_exit_syscall(immediate).is_some() && source.is_none(),
        }
    }

    /// GPR roots the operation reads besides `source`.
    pub(crate) fn argument_registers(self, immediate: u16) -> &'static [&'static str] {
        const ARGUMENTS: [&str; 4] = ["r5900_r4", "r5900_r5", "r5900_r6", "r5900_r7"];
        match self {
            Self::Vu0ControlWrite => &[],
            Self::ExitSyscall => r5900_exit_syscall(immediate)
                .map_or(&[], |(_, count)| &ARGUMENTS[..usize::from(count)]),
        }
    }

    /// The name the pseudocode calls it by.
    pub(crate) fn intrinsic(self, immediate: u16) -> String {
        match self {
            Self::Vu0ControlWrite => format!("__r5900_ctc2_vi{immediate}"),
            Self::ExitSyscall => format!(
                "__ps2_{}",
                r5900_exit_syscall(immediate).map_or("syscall", |(name, _)| name)
            ),
        }
    }
}

/// The VU0 mnemonic of an `Effect::R5900Vector` operation, without `v`.
pub(crate) const fn r5900_vector_name(op: R5900FloatOp) -> &'static str {
    match op {
        R5900FloatOp::Add => "add",
        R5900FloatOp::Sub => "sub",
        R5900FloatOp::Mul => "mul",
        R5900FloatOp::Div => "div",
        R5900FloatOp::Sqrt => "sqrt",
        R5900FloatOp::Rsqrt => "rsqrt",
        R5900FloatOp::Abs => "abs",
        R5900FloatOp::Neg => "neg",
        R5900FloatOp::Max => "max",
        R5900FloatOp::Min => "mini",
        R5900FloatOp::AddA => "adda",
        R5900FloatOp::SubA => "suba",
        R5900FloatOp::MulA => "mula",
        R5900FloatOp::Madd => "madd",
        R5900FloatOp::Msub => "msub",
        R5900FloatOp::MaddA => "madda",
        R5900FloatOp::MsubA => "msuba",
        R5900FloatOp::CvtSW => "itof0",
        R5900FloatOp::TruncWS => "ftoi0",
        R5900FloatOp::Move => "move",
        R5900FloatOp::CmpFalse
        | R5900FloatOp::CmpEq
        | R5900FloatOp::CmpLt
        | R5900FloatOp::CmpLe => "invalid",
    }
}

/// The `.xyzw` lane mask as text (`xyz`, `w`, ...).
pub(crate) fn r5900_lane_mask_name(mask: u8) -> String {
    ['x', 'y', 'z', 'w']
        .iter()
        .enumerate()
        .filter(|&(lane, _)| mask & (8 >> lane) != 0)
        .map(|(_, &name)| name)
        .collect()
}

/// Width of an `Effect::R5900Vector` source: a 128-bit vector, or a 32-bit
/// scalar that every lane uses.
pub(crate) fn r5900_vector_source_bits(value: &Value) -> Option<u16> {
    let bits = match value {
        Value::Read { location } => match location.as_ref() {
            Location::Register { slice } => u16::from(slice.bits),
            Location::Memory { .. } => return None,
        },
        Value::Constant { bits, .. } | Value::Binary { bits, .. } => *bits,
        _ => return None,
    };
    matches!(bits, 32 | 128).then_some(bits)
}

/// Whether an `Effect::R5900Vector` has a vector destination root, a lane
/// mask, and sources of the operation's arity and supported widths.
pub(crate) fn r5900_vector_valid(
    op: R5900FloatOp,
    mask: u8,
    destination: &RegisterSlice,
    sources: &[Value],
) -> bool {
    !op.is_compare()
        && (1..=15).contains(&mask)
        && destination.low_bit == 0
        && destination.bits == 128
        && (destination.root == "r5900_vu_acc"
            || matches!(
                r5900_register_index(&destination.root, "r5900_vf"),
                Some(1..=31)
            ))
        && sources.len() == op.arity()
        && sources
            .iter()
            .all(|source| r5900_vector_source_bits(source).is_some())
}

/// Evaluate an `Effect::R5900Vector` on known values: the destination's
/// new 128 bits from its old bits and the sources (with their widths).
pub(crate) fn r5900_vector_eval(
    op: R5900FloatOp,
    mask: u8,
    old: u128,
    sources: &[(u128, u16)],
) -> Option<u128> {
    let mut result = old;
    for lane in 0..4_u32 {
        if mask & (8 >> lane) == 0 {
            continue;
        }
        let lane_sources: Vec<u32> = sources
            .iter()
            .map(|&(value, bits)| {
                if bits == 128 {
                    (value >> (32 * lane)) as u32
                } else {
                    value as u32
                }
            })
            .collect();
        let bits = op.eval(&lane_sources)?;
        let field = u128::from(u32::MAX) << (32 * lane);
        result = (result & !field) | (u128::from(bits) << (32 * lane));
    }
    Some(result)
}

/// R5900 little-endian unaligned partial-word / partial-doubleword transfers.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum R5900UnalignedOp {
    Lwl,
    Lwr,
    Swl,
    Swr,
    Ldl,
    Ldr,
    Sdl,
    Sdr,
}

impl R5900UnalignedOp {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Lwl => "lwl",
            Self::Lwr => "lwr",
            Self::Swl => "swl",
            Self::Swr => "swr",
            Self::Ldl => "ldl",
            Self::Ldr => "ldr",
            Self::Sdl => "sdl",
            Self::Sdr => "sdr",
        }
    }

    pub(crate) const fn is_store(self) -> bool {
        matches!(self, Self::Swl | Self::Swr | Self::Sdl | Self::Sdr)
    }

    pub(crate) const fn is_64(self) -> bool {
        matches!(self, Self::Ldl | Self::Ldr | Self::Sdl | Self::Sdr)
    }

    pub(crate) const fn is_left(self) -> bool {
        matches!(self, Self::Lwl | Self::Swl | Self::Ldl | Self::Sdl)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Effect {
    Write {
        destination: Location,
        value: Value,
        /// The write clears the high half of the 64-bit register root.
        zero_extend_upper: bool,
    },
    /// Transfer two consecutive elements into one resulting memory state.
    /// The second address is the first plus `element_bits / 8`, wrapped to
    /// the effective address width.
    /// Both values and the address use the pre-instruction state. This does
    /// not imply inter-thread atomicity or model faults between the accesses.
    StorePair {
        address: EffectiveAddress,
        element_bits: u16,
        first: Value,
        second: Box<Value>,
    },
    /// Store one to four consecutive vectors, each in ascending lane order.
    /// Each lane uses the target data order. Values and the base address come
    /// from the pre-instruction state. This effect models a successful store.
    StoreMemoryLanes {
        address: EffectiveAddress,
        register_bits: u16,
        lane_bits: u16,
        values: Vec<Value>,
    },
    /// A successful aligned 16-byte transfer in the SPU local-store address
    /// space. Address and source lanes use the state before the instruction.
    /// Lane zero is stored at the lowest address, and each lane is big-endian.
    /// The address expression includes the active local-store limit mask.
    SpuLocalStoreQuadword {
        address: Arc<Value>,
        lanes: Arc<[RegisterSlice; 4]>,
        store: bool,
    },
    /// A successful little-endian transfer of all 128 register bits. The
    /// address expression masks the low four bits after 32-bit addition.
    /// Register zero reads as zero, and a load to it discards the result.
    R5900Quadword {
        address: Box<Value>,
        register: u8,
        store: bool,
    },
    /// R5900 COP1 single-precision floating-point arithmetic, conversion, or
    /// comparison. Every operation writes a single scalar destination register
    /// (`r5900_f*`, `r5900_acc`, or 1-bit `r5900_fp_cc`) from its explicit
    /// source operands.
    R5900Float {
        op: R5900FloatOp,
        destination: RegisterSlice,
        sources: Vec<Value>,
    },
    /// R5900 VU0 macro-mode floating-point arithmetic on the four 32-bit
    /// lanes (x = bits 0..32, y, z, w = bits 96..128) of a 128-bit
    /// destination (`r5900_vf1`..`r5900_vf31` or `r5900_vu_acc`). Each lane
    /// whose bit is set in `mask` (x = 8, y = 4, z = 2, w = 1, as the
    /// instruction's `.xyzw` field) receives `op` of the sources' same lane;
    /// a 32-bit source (a broadcast lane, Q or I) gives every lane the same
    /// value. Other lanes keep their value. Sources use the pre-instruction
    /// state. MAC, status and clip flags are outside this IR.
    R5900Vector {
        op: R5900FloatOp,
        mask: u8,
        destination: RegisterSlice,
        sources: Vec<Value>,
    },
    /// R5900 system effects that the pseudocode keeps (see `R5900SystemOp`).
    R5900System {
        op: R5900SystemOp,
        immediate: u16,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<Value>,
    },
    /// Little-endian R5900 unaligned partial-word or partial-doubleword load
    /// or store (`lwl`, `lwr`, `swl`, `swr`, `ldl`, `ldr`, `sdl`, `sdr`).
    R5900Unaligned {
        op: R5900UnalignedOp,
        address: EffectiveAddress,
        register: u8,
    },
    /// A little-endian store of the low `bits` bits of `value` to the address
    /// rounded down to a multiple of their size: a PowerPC vector access.
    StoreAligned {
        address: EffectiveAddress,
        bits: u16,
        value: Value,
    },
    /// Store consecutive little-endian 32-bit words from pre-instruction
    /// values, adding four to the 32-bit address after each word. Models a
    /// successful store sequence without implying inter-thread atomicity.
    StoreWords32 {
        address: EffectiveAddress,
        values: Vec<Value>,
    },
    /// Evaluate a memory load whose result is architecturally discarded.
    DiscardLoad {
        address: EffectiveAddress,
        bits: u16,
    },
    /// Divide AX (8-bit divisor) or DX:AX, EDX:EAX, or RDX:RAX by the
    /// pre-instruction divisor. Write quotient to AL and remainder to AH
    /// for 8-bit division, or to the low and high halves respectively.
    /// Signed division truncates toward zero, with a nonzero remainder
    /// having the sign of the dividend.
    /// A 32-bit result clears the upper half of each destination root.
    /// Zero divisor or quotient overflow raises #DE before any writes.
    /// On success CF, OF, SF, ZF, AF, and PF become undefined.
    X86Divide {
        divisor: Value,
        bits: u16,
        signed: bool,
    },
    /// Select a bit with the index reduced modulo the operand width. CF
    /// receives the original bit and ZF is preserved. OF/SF/AF/PF are undefined.
    /// Memory targets use an immediate index within the selected operand.
    X86BitTest {
        target: Location,
        index: Value,
        update: Option<X86BitUpdate>,
        bits: u16,
    },
    /// BSF/BSR set ZF if and only if the source is zero and leave all other
    /// arithmetic flags undefined. The destination is undefined for zero.
    /// POPCNT sets ZF for a zero source and clears the other arithmetic flags.
    /// LZCNT/TZCNT set CF when the source is zero and ZF when the count is zero.
    /// Their remaining arithmetic flags are undefined.
    X86BitCount {
        op: X86BitCountOp,
        destination: RegisterSlice,
        source: Value,
    },
    /// Multiply the pre-instruction AL, AX, EAX, or RAX by the source.
    /// Write both halves to AX, DX:AX, EDX:EAX, or RDX:RAX. CF and OF
    /// indicate that the full product does not fit in the operand width,
    /// interpreted as signed for IMUL. SF/ZF/AF/PF are undefined.
    X86WideMultiply {
        multiplier: Value,
        bits: u16,
        signed: bool,
    },
    /// An x86 SSE scalar floating-point operation on the successful path
    /// (IR schema 33). `bits` is the width of the floating-point value the
    /// operation produces, or for a comparison or a conversion to an
    /// integer the one it reads; `integer_bits` the integer width of a
    /// conversion from or to an integer.
    ///
    /// `register` is an XMM register root (128 bits) except for a
    /// conversion to an integer, where it is the general register slice
    /// written (32 or 64 bits; a 32-bit write clears bits 63:32). For a
    /// comparison it is the left operand, read and not written. Otherwise
    /// the result replaces its low `bits` and its other bits are kept; a
    /// two-operand operation reads its low `bits` as the left operand.
    /// `source` is the right (or only) operand: the low lane of an XMM
    /// register, a general register for `FromSigned`, or a memory read.
    ///
    /// A packed conversion (IR schema 48, [`X86FloatOp::is_packed`])
    /// replaces all 128 bits of `register` and does not read its earlier
    /// value; `bits` is its floating-point lane width, `integer_bits` is 32
    /// for a conversion from or to doublewords, and `source` is the 64 or
    /// 128 bits [`X86FloatOp::source_bits`] gives.
    ///
    /// Every form reads the MXCSR control fields (rounding, DAZ, FTZ,
    /// masks), the pseudo-register `mxcsr`, and adds the exceptions it
    /// raises to the MXCSR flags, the pseudo-register `mxcsr_status`. A
    /// comparison writes the arithmetic flags. An unmasked exception
    /// (a fault) is outside the successful path modeled here.
    X86Float {
        op: X86FloatOp,
        bits: u16,
        integer_bits: Option<u16>,
        register: RegisterSlice,
        source: Value,
    },
    /// Canonical ENDBR64 CET marker, with no ordinary register, memory,
    /// or arithmetic flag effects.
    X86Endbranch,
    /// A64 scalar f32 or f64 operation on the successful execution path.
    /// Operands follow encoding order Rn, Rm, Ra. For a conversion, `bits`
    /// describes the result and the operand's slice describes the input.
    /// Read FPCR and, for operations that set cumulative exception flags,
    /// read and update FPSR. A comparison writes PSTATE.NZCV. Other
    /// operations write a full SIMD register, inheriting high bits from
    /// `merge_from` only when Arm's IsMerging(FPCR) holds.
    Aarch64Float {
        op: Aarch64FloatOp,
        bits: u16,
        operands: Vec<Value>,
        destination: Option<RegisterSlice>,
        merge_from: Option<RegisterSlice>,
    },
    /// Apply a floating-point operation to each lane. FMLA operands are
    /// the incoming destination, Rn, and Rm. Narrowing reads two f64 lanes
    /// and writes f32 lanes. The upper form preserves the prior low 64 bits.
    /// Other 64-bit results clear the upper half. FNEG only reads FPCR.
    /// All other forms also read and accumulate exceptions in FPSR.
    Aarch64VectorFloat {
        op: Aarch64VectorFloatOp,
        bits: u16,
        lane_bits: u16,
        operands: Vec<RegisterSlice>,
        destination: RegisterSlice,
    },
    /// Convert between a scalar floating-point value and a signed or
    /// unsigned fixed-point integer. The integer's low `fractional_bits`
    /// are fractional digits, with zero for the unscaled forms.
    /// FloatToFixed saturates to the integer range and converts NaN to zero.
    /// Both directions consume FPCR and accumulate exceptions in FPSR.
    /// A W destination clears the high half of its register root. An absent
    /// integer destination discards the result while still updating FPSR.
    /// A floating-point destination merges its upper bits only when
    /// Arm's IsMerging(FPCR) holds.
    Aarch64FloatFixed {
        op: Aarch64FloatFixedOp,
        source: Box<Value>,
        destination: Option<RegisterSlice>,
        merge_from: Option<RegisterSlice>,
        floating_bits: u16,
        integer_bits: u16,
        fractional_bits: u8,
    },
    /// A VFP scalar f32 or f64 operation on the successful path (IR schema
    /// 61, `arm32_float_ir`): `op` of `operands` (see [`Arm32FloatOp`] for
    /// their order) in `bits`-bit floating point, its shape checked by
    /// [`arm32_float_valid`]. Operands and the destination are S registers
    /// (a 32-bit word of an `arm_dN` root) or D registers (the 64-bit
    /// root); a write of an S register keeps the other word of its root.
    ///
    /// Every operation but `TransferFlags` reads FPSCR's controls (the
    /// pseudo-register `arm_fpscr`: rounding mode, flush to zero, default
    /// NaN) and ORs the exceptions it raises into FPSCR's cumulative flags
    /// (`arm_fpscr_status`); a comparison writes FPSCR.NZCV
    /// (`arm_fpscr_nzcv`) instead of a register. `TransferFlags` copies
    /// FPSCR.NZCV to APSR.NZCV. The operation is the scalar one: FPSCR.Len
    /// and Stride zero (short vectors, an Armv7-A VFPv2/VFPv3 feature, are
    /// outside it), and an enabled exception trap is outside the
    /// successful path.
    Arm32Float {
        op: Arm32FloatOp,
        bits: u16,
        /// The fixed-point size (16 or 32) of a fixed-point conversion.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fixed_bits: Option<u8>,
        /// The fraction bits of a fixed-point conversion.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fraction_bits: Option<u8>,
        operands: Vec<Value>,
        destination: Option<RegisterSlice>,
    },
    /// PowerPC scalar IEEE-754 floating-point operation on the successful
    /// execution path. Register destinations write a 64-bit FPR (`ppc_f0..31`),
    /// `NarrowSingleStore` writes 4 bytes to memory (`Location::Memory`), and
    /// comparisons write the four condition-register bits of `cr_field`.
    PowerFloat {
        op: PowerFloatOp,
        single: bool,
        operands: Vec<Value>,
        destination: Option<Location>,
        cr_field: Option<u8>,
        /// On Gekko/Broadway (`HID2[PSE]=1`), `lfs*` and single-precision
        /// arithmetic fill both ps0 (`ppc_f{n}`) and ps1 (`ppc_ps1_f{n}`).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        duplicate_ps1: bool,
    },
    /// A branch target identification marker. Its guarded-page check is
    /// outside the successful register and memory state modeled by the IR.
    Aarch64Bti {
        target: Aarch64BtiTarget,
    },
    Flags {
        op: BinaryOp,
        rule: FlagRule,
        left: Value,
        right: Value,
        bits: u16,
    },
    /// Compute ARM32 NZCV when the incoming NZCV satisfies the condition.
    /// Otherwise keep the incoming flags. Operands are pure register values.
    Arm32GuardedFlags {
        condition: u8,
        op: BinaryOp,
        rule: FlagRule,
        left: Value,
        right: Value,
        bits: u16,
    },
    Branch {
        target: ControlTarget,
        /// x86 condition code; `None` means unconditional.
        condition: Option<String>,
    },
    Aarch64Branch {
        target: u64,
        condition: Aarch64Condition,
    },
    Arm32Branch {
        target: u64,
        condition: Arm32Condition,
    },
    /// The preceding word selects the transfer committed after this slot's effects.
    MipsDelaySlot {
        transfer_address: u64,
    },
    MipsBranch {
        target: u64,
        predicate: MipsPredicate,
        left: Value,
        right: Box<Value>,
    },
    MipsReturn {
        target: Value,
    },
    /// A RISC-V B-type compare-and-branch: transfer to `target` when
    /// `left predicate right` holds on the two register values.
    RiscvBranch {
        target: u64,
        predicate: MipsPredicate,
        left: Value,
        right: Box<Value>,
    },
    Call {
        target: ControlTarget,
    },
    /// ABI-scoped state at the continuation of a normal returning call.
    AbiCall {
        target: ControlTarget,
        convention: CallConvention,
        /// Architectural link value at callee entry. The link register's
        /// value after a return is still unknown.
        /// For O32 this effect follows the architectural writes in the
        /// tagged delay slot of the preceding transfer.
        #[serde(skip_serializing_if = "Option::is_none")]
        link_address: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        go_evidence: Option<Box<GoCallEvidence>>,
    },
    Return {
        stack_pop_bytes: u16,
    },
    RegisterReturn {
        target: Value,
    },
    /// Return via an Armv7 interworking pointer. Bit 0 selects Thumb (1)
    /// or Arm (0). Thumb clears bit 0 in the resumed PC. An Arm target must
    /// be word-aligned. This represents architecturally valid returns.
    Arm32Return {
        target: Value,
    },
    Nop,
    Opaque {
        reason: String,
    },
    /// The LOCK prefix was observed on this instruction. The other effects
    /// of the instruction describe its successful execution. Their memory
    /// read-modify-write is atomic with respect to other processors, which
    /// the single-thread state model does not otherwise represent.
    X86Lock,
    /// CLC, STC, CMC, CLD or STD: update one flag and preserve the others.
    X86FlagUpdate {
        flag: X86Flag,
        update: X86BitUpdate,
    },
    /// LAHF: AH receives SF:ZF:0:AF:0:PF:1:CF. Other RAX bits and all
    /// flags are preserved.
    X86LoadAh,
    /// RCL (`left`) or RCR: rotate the destination through CF. The count
    /// is masked to 6 bits for a 64-bit operand and 5 bits otherwise, then
    /// reduced modulo 9 or 17 for 8- and 16-bit operands. The value and CF
    /// form one bits+1 wide ring with CF above the most significant bit.
    /// A masked count of zero preserves the flags. With a masked count of
    /// one, OF is result MSB xor new CF for RCL and original MSB xor
    /// original CF for RCR; at other nonzero masked counts OF is undefined.
    /// SF, ZF, AF and PF are preserved. A 32-bit register destination
    /// clears the upper half of its root.
    X86RotateCarry {
        destination: Location,
        count: Value,
        left: bool,
        bits: u16,
    },
    /// SHLD (`left`) or SHRD: shift the destination, filling vacated bits
    /// from the source. The count is taken modulo 64 for 64-bit operands
    /// and modulo 32 otherwise. A zero count preserves the flags. A count
    /// above the operand width (16-bit operands only) leaves the
    /// destination and CF, OF, SF, ZF, AF and PF undefined. Otherwise CF is
    /// the last bit shifted out, SF, ZF and PF derive from the result, AF
    /// is undefined, and OF is set by a sign change at count one and
    /// undefined at higher counts. A 32-bit register destination clears
    /// the upper half of its root.
    X86DoubleShift {
        destination: Location,
        source: Value,
        count: Box<Value>,
        left: bool,
        bits: u16,
    },
    /// CMPXCHG: compare the accumulator (AL, AX, EAX or RAX) with the
    /// destination and set CF, OF, SF, ZF, AF and PF as CMP does. When they
    /// are equal the destination receives the source and the accumulator
    /// is unchanged. Otherwise the accumulator receives the destination,
    /// with a 32-bit load clearing the upper half of RAX, and a memory
    /// destination is rewritten with its old value. All inputs come from
    /// the pre-instruction state.
    X86CompareExchange {
        destination: Location,
        source: Value,
        bits: u16,
    },
    /// JRCXZ, JECXZ, LOOP, LOOPE or LOOPNE. Without `decrement` the branch
    /// is taken when the pre-instruction counter is zero. With `decrement`
    /// it is taken when the counter minus one is nonzero and, if
    /// `zero_flag` is present, ZF equals it. The decrement itself is a
    /// separate write in the same instruction. No flags change.
    X86CountBranch {
        target: u64,
        counter: RegisterSlice,
        decrement: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        zero_flag: Option<bool>,
    },
    /// A string instruction with 64-bit addressing, run to completion.
    /// Each iteration transfers or compares one element and then moves
    /// every index register it uses by the element size, upward when DF is
    /// clear and downward when DF is set. Repeat forms run zero iterations
    /// when RCX is zero. Compare and scan set CF, OF, SF, ZF, AF and PF as
    /// CMP of the first operand listed in `X86StringOp` with the second,
    /// from the last iteration; zero iterations preserve the flags. A
    /// 32-bit load clears the upper half of RAX. Faults and interruption
    /// between iterations are outside this successful-execution model.
    X86String {
        op: X86StringOp,
        element_bits: u16,
        repeat: X86Repeat,
    },
    X86System {
        op: X86SystemOp,
    },
    /// An instruction without modeled semantics whose possible writes are
    /// bounded by the decoder's operand and implicit-register information.
    /// Only the listed register roots and segment bases, the arithmetic
    /// flags (CF, OF, SF, ZF, AF, PF) when `flags` is set, DF when
    /// `direction_flag` is set, and memory when `memory` is set may differ
    /// afterwards. Everything else tracked by the IR is preserved. Untracked
    /// state such as x87, MXCSR and mask registers may also change.
    BoundedOpaque {
        reason: String,
        registers: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        segment_bases: Vec<String>,
        flags: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        direction_flag: bool,
        memory: bool,
    },
    /// A64 pointer authentication (FEAT_PAuth), from IR schema 33. `Sign`
    /// inserts a pointer authentication code computed from the pointer,
    /// the modifier and the key into the pointer's upper bits. On
    /// successful execution `Authenticate` yields the pointer with the code
    /// removed and `Strip` removes it without a check. The key and the
    /// virtual address size are system state outside this IR, so every
    /// result is a value the IR does not determine; a failed check faults
    /// or yields an invalid pointer, which is outside this successful
    /// execution model. Without a destination the effect is the check of
    /// an authenticated branch or return, whose transfer is a separate
    /// effect of the same instruction and continues to the authenticated
    /// pointer.
    Aarch64PointerAuth {
        op: Aarch64PacOp,
        key: Aarch64PacKey,
        pointer: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        modifier: Option<Box<Value>>,
        /// Explicit second modifier of FEAT_PAuth_LR instructions (schema 34).
        /// Zero is a value and does not stand for a missing modifier.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        modifier2: Option<Box<Value>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        destination: Option<RegisterSlice>,
    },
    /// BRK, UDF or HLT, from IR schema 33: a synchronous exception with no
    /// architectural fallthrough. `immediate` is the instruction's comment
    /// field, recorded for the handler.
    Aarch64Trap {
        trap: Aarch64TrapKind,
        immediate: u16,
    },
    /// UDIV or SDIV, from IR schema 33: the quotient rounded toward zero.
    /// A zero divisor yields zero, and the signed quotient of the most
    /// negative value by minus one is the most negative value. No flags
    /// change. A 32-bit destination clears the upper half of its root.
    Aarch64Divide {
        destination: RegisterSlice,
        dividend: Value,
        divisor: Box<Value>,
        bits: u16,
        signed: bool,
    },
    /// CCMP (`op` subtract) or CCMN (`op` add), from IR schema 33: when the
    /// pre-instruction NZCV satisfies `code`, NZCV receives the flags of
    /// the comparison as SUBS or ADDS sets them; otherwise NZCV receives
    /// `fallback` (bit 3 N, bit 2 Z, bit 1 C, bit 0 V).
    Aarch64ConditionalCompare {
        code: u8,
        op: BinaryOp,
        left: Value,
        right: Value,
        bits: u16,
        fallback: u8,
    },
    /// CAS, CASA, CASL or CASAL, from IR schema 33: compare the memory
    /// element with the pre-instruction `compare` register; when they are
    /// equal, store `value`. The `compare` register receives the old
    /// element in either case, zero-extended for 32-bit, 16-bit and 8-bit
    /// forms. A failed comparison may still write the old value back.
    /// Acquire and release ordering is not represented. No flags change.
    Aarch64CompareAndSwap {
        compare: RegisterSlice,
        value: Value,
        address: EffectiveAddress,
        bits: u16,
    },
    /// STXR, STLXR, STXRB/H or STLXRB/H, from IR schema 33. The store
    /// happens only while the exclusive monitor still holds the address
    /// marked by a preceding exclusive load; `status` receives 0 when it
    /// happened and 1 otherwise. The monitor is outside this IR, so whether
    /// the store happened and the status are not determined, and the
    /// architecture permits the store to fail at any time. Release
    /// ordering is not represented.
    Aarch64StoreExclusive {
        status: RegisterSlice,
        value: Value,
        address: EffectiveAddress,
        bits: u16,
    },
    /// RBIT, from IR schema 33: the source with its bit order reversed.
    /// A 32-bit destination clears the upper half of its root.
    Aarch64ReverseBits {
        destination: RegisterSlice,
        source: Value,
        bits: u16,
    },
    /// An A64 system instruction, from IR schema 47 (see `Aarch64SystemOp`).
    /// `name` is the lower-case architectural name of the register, field,
    /// operation, barrier or hint, or the generic name of its encoding.
    /// Every form is a side effect the pseudocode keeps, and an ordering
    /// point that no memory access moves across. Exact for successful
    /// execution; a trap at an exception level that may not use the
    /// instruction is outside this IR.
    Aarch64System {
        op: Aarch64SystemOp,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        immediate: Option<u16>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        destination: Option<RegisterSlice>,
    },
    /// An ARM32 system instruction, from IR schema 61 (see `Arm32SystemOp`).
    /// `name` is the lower-case name of the special register, interrupt
    /// mask change, hint or barrier. Every form is a side effect the
    /// pseudocode keeps, and an ordering point no memory access moves
    /// across. Exact for successful execution: what the instruction changes
    /// in the state the IR tracks is listed by the operation; the special
    /// registers themselves (PRIMASK, BASEPRI, FAULTMASK, CONTROL) are not
    /// tracked.
    Arm32System {
        op: Arm32SystemOp,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        immediate: Option<u16>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        destination: Option<RegisterSlice>,
    },
    /// LDG Xt, [Xn|SP, #offset] (FEAT_MTE). On successful tag access,
    /// use the 16-byte granule containing the base plus the signed byte
    /// offset. The destination is also an input. Only bits 59:56 of its
    /// previous value receive the tag. With XZR there is no destination.
    /// The base never writes back. Tag state, access permissions, alignment
    /// faults and the returned tag are outside the model, so the lift is partial.
    Aarch64LoadTag {
        base: RegisterSlice,
        offset: i16,
        destination: Option<RegisterSlice>,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Arm32SystemOp {
    /// SVC #`immediate`: a call into the supervisor (an RTOS kernel or the
    /// operating system). It reads R0-R3 and memory. R0-R3, R12, LR, NZCV
    /// and memory receive values the handler defines: on M-profile cores
    /// they are the registers exception return restores from the frame the
    /// handler may rewrite, and an A-profile kernel returns in R0. Every
    /// other register, SP included, is preserved and execution continues at
    /// the next instruction: the convention of the handler, an assumption.
    SupervisorCall,
    /// BKPT #`immediate`: a debug event. No register or memory changes;
    /// execution continues only if a debugger resumes it.
    Breakpoint,
    /// CPSID or CPSIE: sets or clears the interrupt masks `name` names
    /// (`disable_irq`, `enable_irq`, `disable_fault_irq`,
    /// `enable_fault_irq`, or `cpsid_` / `cpsie_` and the A, I, F letters).
    /// No tracked state changes.
    InterruptMask,
    /// WFI, WFE, SEV or YIELD (`name`): no tracked state changes.
    Hint,
    /// DMB, DSB or ISB (`name`) with its option in `immediate`.
    Barrier,
    /// MRS: `destination` receives the special register's value, an input
    /// of the function the IR does not otherwise know.
    ReadRegister,
    /// MSR: the special register receives `source`. Writing MSP, PSP or
    /// CONTROL may change the stack pointer in use, so SP receives a value
    /// the IR does not know; writing APSR replaces NZCV.
    WriteRegister,
    /// MCR: the coprocessor register `name` names
    /// (`p<coproc>_<opc1>_c<CRn>_c<CRm>_<opc2>`) receives `source`. A
    /// system control, cache or TLB operation may change what later loads
    /// read, so memory receives values the IR does not know.
    CoprocessorWrite,
    /// MRC: `destination` receives the value of the coprocessor register
    /// `name` names (as for `CoprocessorWrite`), an input of the function
    /// the IR does not otherwise know.
    CoprocessorRead,
    /// CDP: the coprocessor operation `name` names
    /// (`p<coproc>_<opc1>_c<CRd>_c<CRn>_c<CRm>_<opc2>`), on coprocessor
    /// state only; memory receives values the IR does not know, as for
    /// `CoprocessorWrite`.
    CoprocessorOperation,
}

impl Arm32SystemOp {
    /// The registers the instruction reads besides `source`.
    pub(crate) fn reads(self) -> &'static [&'static str] {
        match self {
            Self::SupervisorCall => &["arm_r0", "arm_r1", "arm_r2", "arm_r3"],
            _ => &[],
        }
    }

    /// The registers a supervisor call may read besides [`Self::reads`],
    /// under semantic profile bit 86: R4 to R7 and R12. Linux takes the
    /// call number in R7 and up to seven arguments in R0 to R6 (EABI; the
    /// OABI number is the instruction's immediate), Darwin the number in
    /// R12 with the arguments in R0 to R6, and an M-profile handler finds
    /// R0 to R3 and R12 in the frame the exception stacked. A handler that
    /// reads R8 to R11, SP or LR is outside this set: the convention of
    /// the handler stays an assumption.
    pub(crate) fn more_reads(self) -> &'static [&'static str] {
        match self {
            Self::SupervisorCall => &["arm_r4", "arm_r5", "arm_r6", "arm_r7", "arm_r12"],
            _ => &[],
        }
    }

    /// The registers that receive values the IR does not determine.
    pub(crate) fn results(self, name: &str) -> &'static [&'static str] {
        match self {
            Self::SupervisorCall => &["arm_r0", "arm_r1", "arm_r2", "arm_r3", "arm_r12", "arm_r14"],
            Self::WriteRegister if matches!(name, "msp" | "psp" | "control") => &["arm_r13"],
            _ => &[],
        }
    }

    /// Whether NZCV receives a value the IR does not determine.
    pub(crate) fn writes_nzcv(self, name: &str) -> bool {
        match self {
            Self::SupervisorCall => true,
            Self::WriteRegister => matches!(name, "apsr" | "cpsr_f"),
            _ => false,
        }
    }

    /// Whether the effect may change memory.
    pub(crate) const fn writes_memory(self) -> bool {
        matches!(
            self,
            Self::SupervisorCall | Self::CoprocessorWrite | Self::CoprocessorOperation
        )
    }

    /// The ACLE intrinsic of a coprocessor operation, and the numbers its
    /// call passes before and after the value it writes, from `name`:
    /// `__arm_mcr(coproc, opc1, value, CRn, CRm, opc2)`,
    /// `__arm_mrc(coproc, opc1, CRn, CRm, opc2)` and
    /// `__arm_cdp(coproc, opc1, CRd, CRn, CRm, opc2)`.
    pub(crate) fn coprocessor_call(self, name: &str) -> Option<(&'static str, String, String)> {
        let fields = coprocessor_fields(name)?;
        let list = |fields: &[u8]| {
            fields
                .iter()
                .map(u8::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        match (self, fields.as_slice()) {
            (Self::CoprocessorWrite, [coproc, opc1, rest @ ..]) if rest.len() == 3 => Some((
                "__arm_mcr",
                format!("{coproc}, {opc1}, "),
                format!(", {}", list(rest)),
            )),
            (Self::CoprocessorRead, all) if all.len() == 5 => {
                Some(("__arm_mrc", list(all), String::new()))
            }
            (Self::CoprocessorOperation, all) if all.len() == 6 => {
                Some(("__arm_cdp", list(all), String::new()))
            }
            _ => None,
        }
    }

    /// The name the pseudocode gives the effect.
    pub(crate) fn intrinsic(self, name: &str, immediate: Option<u16>) -> String {
        match self {
            Self::SupervisorCall | Self::Breakpoint | Self::Barrier => {
                format!("__{name}_{:#x}", immediate.unwrap_or(0))
            }
            Self::InterruptMask | Self::Hint => format!("__{name}"),
            Self::ReadRegister => format!("__mrs_{name}"),
            Self::WriteRegister => format!("__msr_{name}"),
            Self::CoprocessorWrite => "__arm_mcr".to_owned(),
            Self::CoprocessorRead => "__arm_mrc".to_owned(),
            Self::CoprocessorOperation => "__arm_cdp".to_owned(),
        }
    }

    /// Whether the fields of an effect fit this operation.
    pub(crate) fn valid(
        self,
        name: &str,
        immediate: Option<u16>,
        source: Option<&Value>,
        destination: Option<&RegisterSlice>,
    ) -> bool {
        let named = !name.is_empty()
            && name.len() <= 32
            && name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_');
        let general = |slice: &RegisterSlice| {
            slice.low_bit == 0
                && slice.bits == 32
                && slice
                    .root
                    .strip_prefix("arm_r")
                    .and_then(|number| number.parse::<u8>().ok())
                    .is_some_and(|number| number < 13 || number == 14)
        };
        named
            && match self {
                Self::SupervisorCall | Self::Breakpoint | Self::Barrier => {
                    immediate.is_some() && source.is_none() && destination.is_none()
                }
                Self::InterruptMask | Self::Hint => {
                    immediate.is_none() && source.is_none() && destination.is_none()
                }
                Self::ReadRegister => {
                    immediate.is_none() && source.is_none() && destination.is_some_and(general)
                }
                Self::WriteRegister => {
                    immediate.is_none() && source.is_some() && destination.is_none()
                }
                Self::CoprocessorWrite => {
                    immediate.is_none()
                        && source.is_some()
                        && destination.is_none()
                        && self.coprocessor_call(name).is_some()
                }
                Self::CoprocessorRead => {
                    immediate.is_none()
                        && source.is_none()
                        && destination.is_some_and(general)
                        && self.coprocessor_call(name).is_some()
                }
                Self::CoprocessorOperation => {
                    immediate.is_none()
                        && source.is_none()
                        && destination.is_none()
                        && self.coprocessor_call(name).is_some()
                }
            }
    }
}

/// The numbers of a coprocessor operation's name: `p15_0_c1_c0_0` is
/// `[15, 0, 1, 0, 0]`. Coprocessor and register numbers are below 16, the
/// opcodes below 16 (CDP `opc1`) or 8.
fn coprocessor_fields(name: &str) -> Option<Vec<u8>> {
    let mut parts = name.split('_');
    let coproc = parts.next()?.strip_prefix('p')?.parse::<u8>().ok()?;
    let mut fields = vec![coproc];
    for part in parts {
        let number = part.strip_prefix('c').unwrap_or(part).parse::<u8>().ok()?;
        fields.push(number);
    }
    (fields.iter().all(|&field| field < 16) && (5..=6).contains(&fields.len())).then_some(fields)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64SystemOp {
    /// MRS: `destination` (an X register, or none for XZR) receives the
    /// register's value, an input of the function that the IR does not
    /// otherwise know.
    ReadRegister,
    /// MSR (register): the register receives `source`.
    WriteRegister,
    /// MSR (immediate): the PSTATE field `name` receives `immediate`
    /// (DAIFSet and DAIFClr set and clear the DAIF bits it names).
    WritePstate,
    /// SYS and its DC, IC, AT and TLBI aliases, with the address or operand
    /// in `source`. Memory may change (DC ZVA zeroes a block; invalidation
    /// may discard data).
    Instruction,
    /// SYSL: `destination` receives the result.
    InstructionResult,
    /// DMB, DSB, ISB, SB, SSBB, PSSBB or CLREX; `immediate` is CRm.
    Barrier,
    /// A hint (YIELD, WFE, WFI, SEV, SEVL, ...; unallocated hints execute
    /// as NOP); `immediate` is the hint number.
    Hint,
    /// SVC #`immediate`: a call into the operating system. It reads the
    /// registers `call_arguments` names and memory; X0, X1, NZCV and memory
    /// receive values the kernel
    /// defines (Darwin and the BSDs return in X0 and X1 and report failure
    /// in the carry flag; Linux changes only X0, so this is a superset).
    /// Every other register is preserved and execution continues at the
    /// next instruction. The convention is the kernel's, an assumption.
    SupervisorCall,
    /// HVC #`immediate`: X0-X17 and memory receive values the hypervisor
    /// defines (SMC Calling Convention 1.0).
    HypervisorCall,
    /// SMC #`immediate`: as HVC, for the secure monitor.
    SecureMonitorCall,
}

impl Aarch64SystemOp {
    /// The registers the operating system, hypervisor or monitor defines.
    pub(crate) fn call_results(self) -> &'static [&'static str] {
        match self {
            Self::SupervisorCall => &["x0", "x1"],
            Self::HypervisorCall | Self::SecureMonitorCall => &[
                "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12",
                "x13", "x14", "x15", "x16", "x17",
            ],
            _ => &[],
        }
    }

    /// The registers a call passes: Darwin's SVC (`darwin_svc`, from a
    /// Mach-O image) the number in X16 and arguments in X0-X7; any other
    /// SVC the Linux and BSD convention, the number in X8 and arguments in
    /// X0-X5; HVC and SMC the function identifier and arguments in X0-X7.
    pub(crate) fn call_arguments(self, name: &str) -> &'static [&'static str] {
        match self {
            Self::SupervisorCall if matches!(name, "darwin_svc" | "darwin_exit") => {
                &["x16", "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]
            }
            Self::SupervisorCall => &["x8", "x0", "x1", "x2", "x3", "x4", "x5"],
            Self::HypervisorCall | Self::SecureMonitorCall => {
                &["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]
            }
            _ => &[],
        }
    }

    pub(crate) const fn is_call(self) -> bool {
        matches!(
            self,
            Self::SupervisorCall | Self::HypervisorCall | Self::SecureMonitorCall
        )
    }

    /// Whether the effect may change memory.
    pub(crate) const fn writes_memory(self) -> bool {
        self.is_call() || matches!(self, Self::Instruction)
    }

    /// The name the pseudocode gives the effect.
    pub(crate) fn intrinsic(self, name: &str, immediate: Option<u16>) -> String {
        match self {
            Self::ReadRegister => format!("__mrs_{name}"),
            Self::WriteRegister => format!("__msr_{name}"),
            Self::WritePstate => format!("__msr_{name}_{}", immediate.unwrap_or(0)),
            Self::Instruction | Self::InstructionResult => format!("__{name}"),
            Self::Hint if name == "hint" => format!("__hint_{}", immediate.unwrap_or(0)),
            Self::Barrier | Self::Hint => format!("__{name}"),
            Self::SupervisorCall | Self::HypervisorCall | Self::SecureMonitorCall => {
                format!("__{name}_{:#x}", immediate.unwrap_or(0))
            }
        }
    }

    /// Whether the fields of an effect fit this operation.
    pub(crate) fn valid(
        self,
        name: &str,
        immediate: Option<u16>,
        source: Option<&Value>,
        destination: Option<&RegisterSlice>,
    ) -> bool {
        let x_register = |slice: &RegisterSlice| {
            slice.low_bit == 0
                && slice.bits == 64
                && slice
                    .root
                    .strip_prefix('x')
                    .and_then(|number| number.parse::<u8>().ok())
                    .is_some_and(|number| number < 31)
        };
        let named = !name.is_empty()
            && name.len() <= 64
            && name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_');
        named
            && destination.is_none_or(x_register)
            && match self {
                Self::ReadRegister | Self::InstructionResult => {
                    source.is_none() && immediate.is_none()
                }
                Self::WriteRegister => {
                    source.is_some() && immediate.is_none() && destination.is_none()
                }
                Self::Instruction => immediate.is_none() && destination.is_none(),
                Self::WritePstate | Self::Barrier => {
                    immediate.is_some_and(|value| value < 16)
                        && source.is_none()
                        && destination.is_none()
                }
                Self::Hint => {
                    immediate.is_some_and(|value| value < 128)
                        && source.is_none()
                        && destination.is_none()
                }
                Self::SupervisorCall | Self::HypervisorCall | Self::SecureMonitorCall => {
                    immediate.is_some() && source.is_none() && destination.is_none()
                }
            }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64PacOp {
    Sign,
    Authenticate,
    Strip,
}

/// The instruction-address keys A and B, the data-address keys A and B.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64PacKey {
    Ia,
    Ib,
    Da,
    Db,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64TrapKind {
    /// BRK: a breakpoint exception.
    Breakpoint,
    /// UDF: a permanently undefined encoding.
    Undefined,
    /// HLT: a halting debug event, or an undefined instruction when halting
    /// is disabled.
    Halt,
}

/// Characters of instruction text an `InstructionBytes` holds in place:
/// the hexadecimal text of an instruction of up to eleven bytes.
const INLINE_INSTRUCTION_TEXT: usize = 22;

/// The bytes of an instruction as the text the graph records, held in
/// place when short.
///
/// As a `String` this was an allocation per instruction for eight
/// characters on average. The text of all but the longest instructions now
/// lies in the instruction itself. It reads, compares and is stored as the
/// `str` it holds, whatever that text is.
#[derive(Clone, PartialEq, Eq)]
pub struct InstructionBytes(InstructionText);

#[derive(Clone, PartialEq, Eq)]
enum InstructionText {
    /// The first `len` bytes of `text` are the text, which is valid UTF-8.
    Inline {
        len: u8,
        text: [u8; INLINE_INSTRUCTION_TEXT],
    },
    Long(Box<str>),
}

impl InstructionBytes {
    pub fn as_str(&self) -> &str {
        match &self.0 {
            // The bytes were copied from a `str` and end where it ended.
            InstructionText::Inline { len, text } => {
                std::str::from_utf8(&text[..usize::from(*len)]).unwrap_or_default()
            }
            InstructionText::Long(text) => text,
        }
    }
}

impl Default for InstructionBytes {
    fn default() -> Self {
        Self::from("")
    }
}

impl From<&str> for InstructionBytes {
    fn from(text: &str) -> Self {
        if text.len() > INLINE_INSTRUCTION_TEXT {
            return Self(InstructionText::Long(text.into()));
        }
        let mut held = [0; INLINE_INSTRUCTION_TEXT];
        held[..text.len()].copy_from_slice(text.as_bytes());
        Self(InstructionText::Inline {
            len: text.len() as u8,
            text: held,
        })
    }
}

impl From<String> for InstructionBytes {
    fn from(text: String) -> Self {
        Self::from(text.as_str())
    }
}

impl From<&String> for InstructionBytes {
    fn from(text: &String) -> Self {
        Self::from(text.as_str())
    }
}

impl From<crate::analysis::HexText> for InstructionBytes {
    fn from(text: crate::analysis::HexText) -> Self {
        Self::from(&*text)
    }
}

impl crate::analysis::HexArg for &InstructionBytes {
    fn decode_into(self, buffer: &mut [u8]) -> Option<usize> {
        self.as_str().decode_into(buffer)
    }

    fn decode(self) -> Option<Vec<u8>> {
        self.as_str().decode()
    }
}

impl std::ops::Deref for InstructionBytes {
    type Target = str;

    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq<str> for InstructionBytes {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for InstructionBytes {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for InstructionBytes {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl std::fmt::Debug for InstructionBytes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), formatter)
    }
}

impl std::fmt::Display for InstructionBytes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self.as_str(), formatter)
    }
}

impl Serialize for InstructionBytes {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for InstructionBytes {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TextVisitor;

        impl serde::de::Visitor<'_> for TextVisitor {
            type Value = InstructionBytes;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("the bytes of an instruction as text")
            }

            fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<InstructionBytes, E> {
                Ok(InstructionBytes::from(text))
            }
        }

        deserializer.deserialize_str(TextVisitor)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstructionIr {
    pub address: u64,
    pub size: u32,
    /// Original bytes from the disassembly graph, lower-case hexadecimal.
    pub bytes: InstructionBytes,
    pub status: LiftStatus,
    pub effects: Vec<Effect>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pe_import: Option<Box<PeImportTransfer>>,
}

/// Validate the aligned 32-bit address form used by the quadword effect.
pub(crate) fn r5900_quadword_address_valid(value: &Value) -> bool {
    if let Value::Constant { value, bits: 32 } = value {
        return *value & !0xffff_fff0 == 0;
    }
    let Value::Binary {
        op: BinaryOp::And,
        left,
        right,
        bits: 32,
    } = value
    else {
        return false;
    };
    if !matches!(
        right.as_ref(),
        Value::Constant {
            value: 0xffff_fff0,
            bits: 32
        }
    ) {
        return false;
    }
    let Value::Address { address, bits: 32 } = left.as_ref() else {
        return false;
    };
    if address.address_bits != 32
        || address.linear_bits.is_some()
        || address.segment.is_some()
        || address.index.is_some()
        || address.index_signed
        || address.scale != 1
    {
        return false;
    }
    match (&address.base, address.absolute) {
        (None, Some(absolute)) => {
            address.displacement == 0
                && u32::try_from(absolute)
                    .is_ok_and(|address| i16::try_from(address as i32).is_ok())
        }
        (Some(slice), None) => {
            slice.bits == 32
                && slice.low_bit == 0
                && matches!(r5900_register_index(&slice.root, "r5900_r"), Some(1..=31))
                && i16::try_from(address.displacement).is_ok()
        }
        _ => false,
    }
}

/// A successful R5900 COP1 word access has only the recorded write.
/// The partial status keeps its unmodeled exception path visible.
pub(crate) fn r5900_float_memory_partial(instruction: &InstructionIr) -> bool {
    if instruction.status != LiftStatus::Partial || instruction.size != 4 {
        return false;
    }
    let transfer = match instruction.effects.as_slice() {
        [transfer]
        | [
            transfer,
            Effect::Branch {
                target: ControlTarget::Direct { .. },
                condition: None,
            },
        ] => transfer,
        [
            Effect::MipsDelaySlot { transfer_address },
            transfer,
            Effect::Branch {
                condition: None, ..
            }
            | Effect::MipsBranch { .. }
            | Effect::MipsReturn { .. },
        ] if transfer_address.checked_add(4) == Some(instruction.address) => transfer,
        _ => return false,
    };
    let Effect::Write {
        destination,
        value: Value::Read { location },
        zero_extend_upper: false,
    } = transfer
    else {
        return false;
    };
    let mut bytes = [0; 4];
    if decode_hex_into(&instruction.bytes, &mut bytes) != Some(4) {
        return false;
    }
    let word = u32::from_le_bytes(bytes);
    let (slice, address) = match (word >> 26, destination, location.as_ref()) {
        (0x31, Location::Register { slice }, Location::Memory { address, bits: 32 })
        | (0x39, Location::Memory { address, bits: 32 }, Location::Register { slice }) => {
            (slice, address)
        }
        _ => return false,
    };
    let matches_slice = |slice: &RegisterSlice, prefix: &str, register: u32| {
        slice.low_bit == 0
            && slice.bits == 32
            && r5900_register_index(&slice.root, prefix).map(u32::from) == Some(register)
    };
    if !matches_slice(slice, "r5900_f", (word >> 16) & 31)
        || address.address_bits != 32
        || address.linear_bits.is_some()
        || address.segment.is_some()
        || address.index.is_some()
        || address.index_signed
        || address.scale != 1
    {
        return false;
    }
    let base = (word >> 21) & 31;
    let offset = word as i16;
    match &address.base {
        None => {
            base == 0
                && offset % 4 == 0
                && address.displacement == 0
                && address.absolute == Some(u64::from(i32::from(offset) as u32))
        }
        Some(slice) => {
            base != 0
                && matches_slice(slice, "r5900_r", base)
                && address.displacement == i64::from(offset)
                && address.absolute.is_none()
        }
    }
}

/// A successful R5900 scalar memory access (`lh`, `lhu`, `lw`, `lwu`, `ld`,
/// `sh`, `sw`, `sd`) or `lwc1`/`swc1` in an indirect-call delay slot has only
/// the recorded memory transfer (and optional latched indirect-call target).
/// The partial status keeps its unmodeled alignment-fault path visible.
pub(crate) fn r5900_scalar_memory_partial(instruction: &InstructionIr) -> bool {
    if instruction.status != LiftStatus::Partial || instruction.size != 4 {
        return false;
    }
    let is_latched_target = |effect: &Effect| {
        matches!(
            effect,
            Effect::Write {
                destination: Location::Register { slice },
                zero_extend_upper: false,
                ..
            } if slice.root == "r5900_latched_target"
        )
    };
    let transfer = match instruction.effects.as_slice() {
        [transfer]
        | [
            transfer,
            Effect::Branch {
                target: ControlTarget::Direct { .. },
                condition: None,
            },
        ] => transfer,
        [latch, transfer] if is_latched_target(latch) => transfer,
        [
            Effect::MipsDelaySlot { transfer_address },
            transfer,
            Effect::Branch {
                condition: None, ..
            }
            | Effect::MipsBranch { .. }
            | Effect::MipsReturn { .. },
        ] if transfer_address.checked_add(4) == Some(instruction.address) => transfer,
        _ => return false,
    };
    let is_r5900_address = |address: &EffectiveAddress| {
        address.address_bits == 32
            && address.linear_bits.is_none()
            && address.segment.is_none()
            && address.index.is_none()
            && !address.index_signed
            && address.scale == 1
            && match (&address.base, address.absolute) {
                (None, Some(_)) => address.displacement == 0,
                (Some(slice), None) => {
                    slice.low_bit == 0
                        && slice.bits == 32
                        && matches!(r5900_register_index(&slice.root, "r5900_r"), Some(1..=31))
                }
                _ => false,
            }
    };
    match transfer {
        Effect::DiscardLoad { address, bits } => {
            matches!(*bits, 16 | 32 | 64 | 128) && is_r5900_address(address)
        }
        Effect::Write {
            destination: Location::Memory { address, bits },
            value,
            zero_extend_upper: false,
        } => {
            matches!(*bits, 16 | 32 | 64 | 128)
                && is_r5900_address(address)
                && match value {
                    Value::Constant { value: 0, .. } => true,
                    // `sqc2 $vf0` stores the constant vector (0, 0, 0, 1.0f).
                    Value::Binary {
                        op: BinaryOp::ShiftLeft,
                        bits: 128,
                        ..
                    } if *bits == 128 => true,
                    Value::Read { location } => matches!(
                        location.as_ref(),
                        Location::Register { slice }
                            if slice.low_bit == 0
                                && (r5900_register_index(&slice.root, "r5900_r").is_some()
                                    || r5900_register_index(&slice.root, "r5900_f").is_some()
                                    || r5900_register_index(&slice.root, "r5900_vf").is_some())
                    ),
                    _ => false,
                }
        }
        Effect::Write {
            destination: Location::Register { slice },
            value,
            zero_extend_upper: false,
        } => {
            let is_gpr = slice.low_bit == 0
                && slice.bits == 64
                && matches!(r5900_register_index(&slice.root, "r5900_r"), Some(1..=31));
            let is_fpr = slice.low_bit == 0
                && slice.bits == 32
                && r5900_register_index(&slice.root, "r5900_f").is_some();
            let is_vfr = slice.low_bit == 0
                && slice.bits == 128
                && matches!(r5900_register_index(&slice.root, "r5900_vf"), Some(1..=31));
            if !is_gpr && !is_fpr && !is_vfr {
                return false;
            }
            let inner = match value {
                Value::Extend {
                    value, bits: 64, ..
                } if is_gpr => value.as_ref(),
                other => other,
            };
            matches!(
                inner,
                Value::Read { location }
                    if matches!(
                        location.as_ref(),
                        Location::Memory { address, bits }
                            if matches!(*bits, 16 | 32 | 64 | 128) && is_r5900_address(address)
                    )
            ) || (is_gpr
                && matches!(
                    inner,
                    Value::Binary {
                        op: BinaryOp::Add | BinaryOp::Subtract,
                        bits: 32 | 64,
                        ..
                    }
                ))
        }
        _ => false,
    }
}

/// A Gekko/Broadway quantized load or store under GQR0 (IR schema 1061,
/// `power_ir`'s `paired_memory`): `partial` only for the assumption that
/// GQR0 holds 0 (single-precision floats, no scaling). Its effects are the
/// exact accesses and conversions of that case, so a consumer may use them.
pub(crate) fn power_paired_memory_partial(instruction: &InstructionIr) -> bool {
    instruction.status == LiftStatus::Partial
        && instruction.effects.iter().any(|effect| {
            matches!(
                effect,
                Effect::PowerFloat {
                    op: PowerFloatOp::WidenSingle
                        | PowerFloatOp::NarrowSingleStore { .. }
                        | PowerFloatOp::PairedSingleStore { .. },
                    ..
                }
            )
        })
        && instruction.effects.iter().all(|effect| match effect {
            Effect::PowerFloat {
                op:
                    PowerFloatOp::WidenSingle
                    | PowerFloatOp::NarrowSingleStore { .. }
                    | PowerFloatOp::PairedSingleStore { .. },
                ..
            } => true,
            // The slot-1 constant of `W = 1` and the update of `rA`.
            Effect::Write {
                destination: Location::Register { slice },
                ..
            } => {
                crate::power_ir::PS1_FPRS.contains(&slice.root.as_str())
                    || slice.root.starts_with("ppc32_r")
            }
            _ => false,
        })
}

/// A division models both destinations on the qualified arithmetic domain.
/// A partial lift here does not imply other registers become unknown.
/// A PowerPC instruction whose single register result is exact on the
/// defined domain and undefined outside it (`divw`, `divd` and their
/// unsigned forms with a zero divisor or the signed overflow pair, and the
/// undefined upper word of `mulhw`/`mulhwu` on 64-bit code). Its other
/// effects are none, so its partial state is that value's domain alone.
pub(crate) fn power_defined_domain_partial(instruction: &InstructionIr) -> bool {
    if instruction.status != LiftStatus::Partial {
        return false;
    }
    // SPARC's divisions (`udiv`/`sdiv` with a known %y, `udivx`/`sdivx`)
    // have the same shape and domain.
    let power_root = |root: &str| {
        root.starts_with("ppc_r")
            || root.starts_with("ppc32_r")
            || root.starts_with("sparc_")
            || root.starts_with("sparc32_")
    };
    // A conditional trap of the Xbox 360, on the path that goes on.
    if instruction.effects.as_slice() == [Effect::Nop] {
        return true;
    }
    match instruction.effects.as_slice() {
        [Effect::Aarch64Divide { destination, .. }] => power_root(&destination.root),
        [
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
        ] => power_root(&slice.root),
        [
            Effect::PowerFloat {
                op:
                    PowerFloatOp::ToInt32 { .. }
                    | PowerFloatOp::ReciprocalEstimate
                    | PowerFloatOp::ReciprocalSqrtEstimate,
                destination: Some(Location::Register { slice }),
                ..
            },
        ] => slice.root.starts_with("ppc_f"),
        _ => false,
    }
}

pub(crate) fn mips_divide_partial(instruction: &InstructionIr) -> bool {
    if instruction.status != LiftStatus::Partial {
        return false;
    }
    let is_latched_target = |effect: &Effect| {
        matches!(
            effect,
            Effect::Write {
                destination: Location::Register { slice },
                zero_extend_upper: false,
                ..
            } if slice.root == "r5900_latched_target"
        )
    };
    let [lo, hi] = match instruction.effects.as_slice() {
        [lo, hi]
        | [
            lo,
            hi,
            Effect::Branch {
                target: ControlTarget::Direct { .. },
                condition: None,
            },
        ] => [lo, hi],
        [latch, lo, hi] if is_latched_target(latch) => [lo, hi],
        [
            Effect::MipsDelaySlot { transfer_address },
            lo,
            hi,
            Effect::Branch { .. }
            | Effect::MipsBranch { .. }
            | Effect::MipsReturn { .. }
            | Effect::AbiCall {
                convention: CallConvention::MipsO32,
                ..
            },
        ] if transfer_address.checked_add(4) == Some(instruction.address) => [lo, hi],
        _ => return false,
    };
    let (Some(quotient), Some(remainder)) = (
        mips_divide_destination(lo, false),
        mips_divide_destination(hi, true),
    ) else {
        return false;
    };
    quotient == remainder
}

fn mips_divide_destination(effect: &Effect, high: bool) -> Option<(u8, &Value, &Value, bool)> {
    let Effect::Write {
        destination: Location::Register { slice },
        value,
        zero_extend_upper: false,
    } = effect
    else {
        return None;
    };
    if slice.low_bit != 0 {
        return None;
    }
    let (pipe, inner) = match (slice.root.as_str(), slice.bits, value) {
        ("mips_lo", 32, value) if !high => (0, value),
        ("mips_hi", 32, value) if high => (0, value),
        (
            "r5900_lo",
            64,
            Value::Extend {
                value,
                bits: 64,
                signed: true,
            },
        ) if !high => (1, value.as_ref()),
        (
            "r5900_hi",
            64,
            Value::Extend {
                value,
                bits: 64,
                signed: true,
            },
        ) if high => (1, value.as_ref()),
        (
            "r5900_lo1",
            64,
            Value::Extend {
                value,
                bits: 64,
                signed: true,
            },
        ) if !high => (2, value.as_ref()),
        (
            "r5900_hi1",
            64,
            Value::Extend {
                value,
                bits: 64,
                signed: true,
            },
        ) if high => (2, value.as_ref()),
        _ => return None,
    };
    match inner {
        Value::MipsDivide {
            left,
            right,
            signed,
            remainder,
        } if *remainder == high => Some((pipe, left, right, *signed)),
        _ => None,
    }
}

/// A modeled scalar delay slot followed by an assumed normal local O32 call.
pub(crate) fn mips_o32_delay_call(instruction: &InstructionIr) -> bool {
    (instruction.status == LiftStatus::Exact || mips_divide_partial(instruction))
        && matches!(
            instruction.effects.as_slice(),
            [
                Effect::MipsDelaySlot { transfer_address },
                scalar @ ..,
                Effect::AbiCall {
                    target: ControlTarget::Direct { .. },
                    convention: CallConvention::MipsO32,
                    link_address: Some(link),
                    go_evidence: None,
                },
            ] if transfer_address.checked_add(4) == Some(instruction.address)
                && *link == u64::from((*transfer_address as u32).wrapping_add(8))
                && scalar.iter().all(|effect| matches!(effect, Effect::Write { .. } | Effect::Nop))
        )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrBlock {
    pub start: u64,
    pub successors: Vec<u64>,
    pub instructions: Vec<InstructionIr>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionIr {
    pub schema_version: u32,
    pub source_schema_version: u32,
    pub entry: u64,
    /// This covers only the recorded reachable graph, not the whole function.
    pub status: AnalysisStatus,
    pub boundary_confidence: BoundaryConfidence,
    pub blocks: Vec<IrBlock>,
    pub exact_count: usize,
    pub partial_count: usize,
    pub opaque_count: usize,
    /// Lift status counts per decoded x86-64 mnemonic, sorted by mnemonic.
    /// Present from the x86-64 core schema onwards.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lift_coverage: Vec<MnemonicLiftCoverage>,
}

/// How many instructions with one mnemonic were lifted at each status.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MnemonicLiftCoverage {
    /// Lower-case decoder mnemonic, or `(undecoded)` when the recorded
    /// bytes did not decode to the recorded instruction.
    pub mnemonic: String,
    pub exact: usize,
    pub partial: usize,
    pub opaque: usize,
}

/// Sum per-mnemonic coverage rows into one list sorted by mnemonic.
pub fn merge_lift_coverage<'a>(
    rows: impl IntoIterator<Item = &'a MnemonicLiftCoverage>,
) -> Vec<MnemonicLiftCoverage> {
    let mut merged = std::collections::BTreeMap::<&str, [usize; 3]>::new();
    for row in rows {
        let counts = merged.entry(row.mnemonic.as_str()).or_default();
        counts[0] += row.exact;
        counts[1] += row.partial;
        counts[2] += row.opaque;
    }
    merged
        .into_iter()
        .map(
            |(mnemonic, [exact, partial, opaque])| MnemonicLiftCoverage {
                mnemonic: mnemonic.to_owned(),
                exact,
                partial,
                opaque,
            },
        )
        .collect()
}

/// An ARM32 graph whose calls schema `schema_version` summarizes under
/// AAPCS32: from schema 61, the graphs the ARM32 lifter accepts (ELF and raw
/// firmware with a verified mode, and the Thumb entry of an ARMv7 Mach-O).
pub(crate) fn aapcs32_graph(graph: &FunctionGraph, schema_version: u32) -> bool {
    schema_version >= ARM32_INDIRECT_IR_SCHEMA_VERSION
        && graph.architecture == "arm"
        && graph.arm_mode.is_some()
        && matches!(graph.format.as_str(), "elf" | "raw_firmware" | "macho")
}

pub fn lift_function(graph: &FunctionGraph) -> FunctionIr {
    lift_function_for_schema(graph, IR_SCHEMA_VERSION)
}

/// Whether IR schema 61 lifts the ARM32 VFP word `word` (the A32 word, or
/// a T32 one with its first halfword high) to exact effects: the words to
/// which `DecodeProfile::System` gives a fall-through flow.
pub(crate) fn arm32_vfp_modeled(mode: crate::arm32::ArmMode, word: u32) -> bool {
    arm32_ir::vfp_modeled(mode, word)
}

/// A record of one instruction alone, for the tests of other readers of the
/// same words.
#[cfg(test)]
fn lone_record(bytes: &[u8], address: u64) -> Option<crate::analysis::InstructionRecord> {
    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    Some(crate::analysis::InstructionRecord {
        address,
        size: bytes.len() as u32,
        bytes: crate::analysis::RecordBytes::from_hex(&hex)?,
        text: String::new(),
        flow: crate::analysis::Flow::from_static("next"),
        successors: smallvec::SmallVec::new(),
        thumb_it: None,
        jump_table: None,
        go_call: None,
        pe_import: None,
        xbe_kernel_import: None,
    })
}

/// One AArch64 instruction as the current schema lifts it.
#[cfg(test)]
pub(crate) fn aarch64_instruction(word: u32, address: u64) -> Option<InstructionIr> {
    let record = lone_record(&word.to_le_bytes(), address)?;
    let schema = crate::decompile::profile::current().ir_schema;
    Some(aarch64_ir::lift_record(&record, true, true, schema))
}

/// One ARM32 instruction as the current schema lifts it.
#[cfg(test)]
pub(crate) fn arm32_instruction(
    mode: crate::arm32::ArmMode,
    bytes: &[u8],
    address: u64,
) -> Option<InstructionIr> {
    let record = lone_record(bytes, address)?;
    Some(arm32_ir::lift_record_with(
        &record,
        mode,
        ARM32_INDIRECT_IR_SCHEMA_VERSION,
        true,
        false,
    ))
}

pub(crate) fn lift_function_for_schema(graph: &FunctionGraph, schema_version: u32) -> FunctionIr {
    lift_function_with_leavew(graph, schema_version, false)
}

/// [`lift_function_for_schema`], with the arm64e.x1 words of profile bit 63
/// lifted when `arm64e_x1` is set: the callee summaries of an arm64e.x1
/// image (`callee_effects`), which no earlier build made.
pub(crate) fn lift_function_for_schema_x1(
    graph: &FunctionGraph,
    schema_version: u32,
    arm64e_x1: bool,
) -> FunctionIr {
    lift_function_with_layers(
        graph,
        schema_version,
        false,
        arm64e_x1,
        false,
        false,
        false,
        false,
        false,
        None,
    )
}

/// [`lift_function_for_schema`] with the Thumb coprocessor layer (semantic
/// profile bit 85): the callee summaries of a Thumb body that holds a word
/// of the coprocessor space ([`has_thumb_coprocessor_words`]), for callers
/// decompiled under the layer (`callee_reads`).
pub(crate) fn lift_function_for_schema_thumb_coprocessors(
    graph: &FunctionGraph,
    schema_version: u32,
) -> FunctionIr {
    lift_function_with_layers(
        graph,
        schema_version,
        false,
        false,
        false,
        false,
        false,
        true,
        false,
        None,
    )
}

/// The profiling calls a graph names: the call sites of its
/// `analysis::PROFILING_CALL_WARNING_PREFIX` warnings whose record is a
/// direct call, each with the entry called. Only the APCS analyzer's ARM32
/// ELF graphs carry such a warning.
fn profiling_calls(graph: &FunctionGraph) -> Vec<(u64, crate::analysis::ProfilingEntry)> {
    if graph.format != "elf" || graph.architecture != "arm" {
        return Vec::new();
    }
    let named: Vec<_> = graph
        .warnings
        .iter()
        .filter_map(|warning| crate::analysis::parse_profiling_call(warning))
        .collect();
    if named.is_empty() {
        return named;
    }
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|record| record.flow == "call" && record.thumb_it.is_none())
        .filter_map(|record| {
            named
                .iter()
                .find(|(address, _)| *address == record.address)
                .copied()
        })
        .collect()
}

/// Whether the function of `graph` opens with the frame push of the ARM
/// Procedure Call Standard (`arm32::a32_apcs_push`, with or without the
/// PC) among the first instructions of its entry block. The frame restore
/// that continues is lifted only for such a function.
fn opens_arm32_apcs_frame(graph: &FunctionGraph) -> bool {
    graph.arm_mode == Some(crate::arm32::ArmMode::Arm)
        && graph
            .blocks
            .iter()
            .find(|block| block.start == graph.entry)
            .is_some_and(|block| {
                block
                    .instructions
                    .iter()
                    .take(crate::arm32::APCS_PROLOGUE_WORDS)
                    .any(|record| {
                        let mut bytes = [0; 4];
                        decode_hex_into(&record.bytes, &mut bytes) == Some(4)
                            && crate::arm32::a32_apcs_push(u32::from_le_bytes(bytes)).is_some()
                    })
            })
}

/// Whether profile bit 97 may change the lift of `graph`: an ARM32 ELF
/// graph of IR schema 61 that names a profiling call ([`profiling_calls`])
/// or, in A32 code, holds a word the layer lifts
/// (`arm32_ir::apcs_frame_word`). Those are the frame words of the ARM
/// Procedure Call Standard (a `PUSH` with the PC, a frame return, a frame
/// restore) and also two words no earlier lift models, wherever they
/// stand: an unconditional `MOVT` and the `NOP` hint. So a function
/// without a frame or a profiling call is rendered under the bit as well
/// when it holds one of those two, and takes the bit's profile identity.
pub(crate) fn graph_has_arm32_apcs_frames(graph: &FunctionGraph, schema_version: u32) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::Arm32ApcsFrames,
        schema_version,
        || read_graph_has_arm32_apcs_frames(graph, schema_version),
    )
}

fn read_graph_has_arm32_apcs_frames(graph: &FunctionGraph, schema_version: u32) -> bool {
    if schema_version < ARM32_INDIRECT_IR_SCHEMA_VERSION
        || graph.format != "elf"
        || graph.architecture != "arm"
    {
        return false;
    }
    if !profiling_calls(graph).is_empty() {
        return true;
    }
    graph.arm_mode == Some(crate::arm32::ArmMode::Arm)
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|record| {
                let mut bytes = [0; 4];
                decode_hex_into(&record.bytes, &mut bytes) == Some(4)
                    && arm32_ir::apcs_frame_word(u32::from_le_bytes(bytes))
            })
}

/// Whether the graph is ARM32 Thumb code that holds a 32-bit word of the
/// coprocessor, floating-point and Advanced SIMD space (first halfword
/// 0xEC00 to 0xEFFF): the words the Thumb coprocessor layer lifts
/// differently (`arm32_ir::lift_record_with`).
pub(crate) fn has_thumb_coprocessor_words(graph: &FunctionGraph) -> bool {
    graph.architecture == "arm"
        && graph.arm_mode == Some(crate::arm32::ArmMode::Thumb)
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|record| {
                let mut bytes = [0; 4];
                decode_hex_into(&record.bytes, &mut bytes) == Some(4) && bytes[1] & 0xfc == 0xec
            })
}

pub(crate) fn lift_function_for_profile(
    graph: &FunctionGraph,
    profile: &crate::decompile::profile::SemanticProfile,
) -> FunctionIr {
    let tag_schema = (profile.has_aarch64_ldg() && profile.valid_ldg_profile())
        .then(|| profile.document_ir_schema());
    // A forged document schema must not enable the tag or promote the
    // ordinary instructions of a registered historical row.
    let profile = if profile.has_aarch64_ldg()
        && tag_schema.is_none()
        && supports_schema(profile.ir_schema)
        && let Some(registered) = crate::decompile::profile::profile(profile.id)
    {
        registered
    } else {
        profile
    };
    let mut ir = lift_function_with_layers(
        graph,
        profile.ir_schema,
        profile.has_leavew(),
        profile.has_arm64e_x1(),
        profile.has_tindex_changes(),
        profile.has_a64_gaps(),
        profile.has_simd_conversions(),
        profile.has_thumb_coprocessors(),
        profile.has_arm32_apcs_frames(),
        tag_schema,
    );
    if profile.has_darwin_exit() {
        mark_darwin_exits(graph, &mut ir);
    }
    if profile.has_linux_exit() {
        mark_linux_exits(graph, &mut ir);
    }
    ir
}

/// The Linux system calls a graph ends its paths at, with the name of each:
/// a `svc #0` of an ELF AArch64 graph that the analysis records without a
/// successor, with the evidence `analysis::LINUX_EXIT_WARNING_PREFIX`.
fn linux_exit_calls(graph: &FunctionGraph) -> Vec<(u64, &'static str)> {
    if graph.format != "elf" || !crate::aarch64::is_aarch64(&graph.architecture) {
        return Vec::new();
    }
    let ended: Vec<(u64, &'static str)> = graph
        .warnings
        .iter()
        .filter_map(|warning| {
            let rest = warning
                .strip_prefix(crate::analysis::LINUX_EXIT_WARNING_PREFIX)?
                .strip_prefix("0x")?;
            let end = rest.find(|c: char| !c.is_ascii_hexdigit())?;
            let address = u64::from_str_radix(&rest[..end], 16).ok()?;
            let (_, name) = rest[end..]
                .strip_prefix(": X8 is ")?
                .strip_suffix(", which does not return")?
                .split_once(", ")?;
            let name = match name {
                "exit" => "linux_exit",
                "exit_group" => "linux_exit_group",
                "rt_sigreturn" => "linux_rt_sigreturn",
                _ => return None,
            };
            Some((address, name))
        })
        .collect();
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|record| {
            let (_, name) = ended
                .iter()
                .find(|(address, _)| *address == record.address)?;
            (record.bytes == "010000d4" && record.flow == "trap" && record.successors.is_empty())
                .then_some((record.address, *name))
        })
        .collect()
}

/// Whether profile bit 59 changes the lift of `graph`
/// ([`linux_exit_calls`]).
pub(crate) fn graph_has_linux_exit(graph: &FunctionGraph, schema_version: u32) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::LinuxExit,
        schema_version,
        || read_graph_has_linux_exit(graph, schema_version),
    )
}

fn read_graph_has_linux_exit(graph: &FunctionGraph, schema_version: u32) -> bool {
    schema_version >= AARCH64_SYSTEM_IR_SCHEMA_VERSION && !linux_exit_calls(graph).is_empty()
}

/// Whether `name` is the lifted name of a Linux system call that does not
/// return to the next instruction (profile bit 59, [`mark_linux_exits`]).
pub(crate) fn is_linux_exit_call(name: &str) -> bool {
    matches!(
        name,
        "linux_exit" | "linux_exit_group" | "linux_rt_sigreturn"
    )
}

/// Profile bit 59: each Linux system call the graph ends a path at is lifted
/// as `linux_exit`, `linux_exit_group` or `linux_rt_sigreturn`, which the
/// SSA build ends without a continuation.
fn mark_linux_exits(graph: &FunctionGraph, ir: &mut FunctionIr) {
    let exits = linux_exit_calls(graph);
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        let Some((_, exit)) = exits
            .iter()
            .find(|(address, _)| *address == instruction.address)
        else {
            continue;
        };
        for effect in &mut instruction.effects {
            if let Effect::Aarch64System {
                op: Aarch64SystemOp::SupervisorCall,
                name,
                ..
            } = effect
                && name == "svc"
            {
                (*exit).clone_into(name);
            }
        }
    }
}

/// The Darwin `exit` calls a graph ends its paths at: a `svc #0x80` the
/// analysis records without a successor, with the evidence
/// `analysis::DARWIN_EXIT_WARNING_PREFIX`.
fn darwin_exit_addresses(graph: &FunctionGraph) -> Vec<u64> {
    if graph.format != "macho" || !crate::aarch64::is_aarch64(&graph.architecture) {
        return Vec::new();
    }
    let ended: Vec<u64> = graph
        .warnings
        .iter()
        .filter_map(|warning| {
            let rest = warning
                .strip_prefix(crate::analysis::DARWIN_EXIT_WARNING_PREFIX)?
                .strip_prefix("0x")?;
            let end = rest.find(|c: char| !c.is_ascii_hexdigit())?;
            u64::from_str_radix(&rest[..end], 16).ok()
        })
        .collect();
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|record| {
            ended.contains(&record.address)
                && record.bytes == "011000d4"
                && record.flow == "trap"
                && record.successors.is_empty()
        })
        .map(|record| record.address)
        .collect()
}

/// Whether profile bit 64 changes the lift of `graph`
/// ([`darwin_exit_addresses`]).
pub(crate) fn graph_has_darwin_exit(graph: &FunctionGraph, schema_version: u32) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::DarwinExit,
        schema_version,
        || read_graph_has_darwin_exit(graph, schema_version),
    )
}

fn read_graph_has_darwin_exit(graph: &FunctionGraph, schema_version: u32) -> bool {
    schema_version >= NATIVE_COVERAGE_IR_SCHEMA_VERSION && !darwin_exit_addresses(graph).is_empty()
}

/// Profile bit 64: each Darwin `exit` call of the graph is lifted as
/// `darwin_exit`, which the SSA build ends without a continuation.
fn mark_darwin_exits(graph: &FunctionGraph, ir: &mut FunctionIr) {
    let exits = darwin_exit_addresses(graph);
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        if !exits.contains(&instruction.address) {
            continue;
        }
        for effect in &mut instruction.effects {
            if let Effect::Aarch64System {
                op: Aarch64SystemOp::SupervisorCall,
                name,
                ..
            } = effect
                && name == "darwin_svc"
            {
                "darwin_exit".clone_into(name);
            }
        }
    }
}

fn lift_function_with_leavew(
    graph: &FunctionGraph,
    schema_version: u32,
    leavew: bool,
) -> FunctionIr {
    lift_function_with_layers(
        graph,
        schema_version,
        leavew,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
    )
}

fn lift_function_with_layers(
    graph: &FunctionGraph,
    schema_version: u32,
    leavew: bool,
    arm64e_x1: bool,
    tindex_changes: bool,
    conditional_compares: bool,
    simd_conversions: bool,
    thumb_coprocessors: bool,
    apcs_frames: bool,
    ldg_schema: Option<u32>,
) -> FunctionIr {
    // Profile bit 97: the calls the graph names profiling calls.
    let profiling = if apcs_frames && schema_version >= ARM32_INDIRECT_IR_SCHEMA_VERSION {
        profiling_calls(graph)
    } else {
        Vec::new()
    };
    let apcs_prologue = apcs_frames && opens_arm32_apcs_frame(graph);
    // Keep every non-tag lift, call summary and coverage decision on the
    // original schema. Only publishing a verified LDG changes the document.
    let mut document_schema = schema_version;
    let convention = CallConvention::for_image(&graph.format, &graph.architecture)
        .or_else(|| aapcs32_graph(graph, schema_version).then_some(CallConvention::Aapcs32));
    let mut exact_count = 0;
    let mut partial_count = 0;
    let mut opaque_count = 0;
    let track_coverage = schema_version >= X86_CORE_IR_SCHEMA_VERSION
        && graph.architecture == "x86_64"
        || schema_version >= MIPS_I_IR_SCHEMA_VERSION
            && matches!(
                graph.architecture.as_str(),
                "mipsel"
                    | crate::mips::R5900_ARCHITECTURE
                    | "cell_ppu"
                    | "cell_spu"
                    | crate::power::PPC32_ARCHITECTURE
                    | crate::power::PPC64_ARCHITECTURE
                    | crate::power::PPC64LE_ARCHITECTURE
                    | crate::power::XENON_ARCHITECTURE
                    | crate::sparc::SPARC32_ARCHITECTURE
                    | crate::sparc::SPARC64_ARCHITECTURE
                    | crate::avr::ARCHITECTURE
                    | crate::xtensa::WINDOWED_ARCHITECTURE
                    | crate::xtensa::CALL0_ARCHITECTURE
                    | crate::m68k::M68000_ARCHITECTURE
                    | crate::m68k::M68020_ARCHITECTURE
                    | crate::m68k::M68000_GCC_ARCHITECTURE
                    | crate::m68k::M68020_GCC_ARCHITECTURE
                    | crate::mips64::MIPS32_ARCHITECTURE
                    | crate::mips64::MIPS32LE_ARCHITECTURE
                    | crate::mips64::MIPSN32_ARCHITECTURE
                    | crate::mips64::MIPSN32LE_ARCHITECTURE
                    | crate::mips64::MIPS64_ARCHITECTURE
                    | crate::mips64::MIPS64LE_ARCHITECTURE
            );
    let mut coverage = std::collections::BTreeMap::<&'static str, [usize; 3]>::new();
    let xenon_saves = if graph.architecture == crate::power::XENON_ARCHITECTURE {
        crate::analysis::xenon_saves(&graph.warnings)
    } else {
        Default::default()
    };
    // R5900: partial lifts that model their success path exactly (see
    // `r5900_ir::r5900_defined_domain_partial`) do not make the function's
    // IR coverage partial.
    let r5900_defined_domain = schema_version >= R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION
        && graph.architecture == crate::mips::R5900_ARCHITECTURE;
    let mut defined_domain_count = 0_usize;
    // MIPS32/64: the entry whose `$t9` is the function's address, unless
    // some edge re-enters the entry block (then `$t9` may hold anything).
    let mips64_entry = if graph
        .blocks
        .iter()
        .any(|block| block.successors.contains(&graph.entry))
    {
        u64::MAX
    } else {
        graph.entry
    };
    let mips_image = (schema_version >= MIPS_I_IR_SCHEMA_VERSION
        && graph.architecture == "mipsel"
        && matches!(graph.format.as_str(), "elf" | "ps-x-exe"))
    .then(|| mips_delay::decoded_graph(graph));
    let mut blocks: Vec<IrBlock> = graph
        .blocks
        .iter()
        .map(|block| {
            let mut mips = mips_image
                .as_ref()
                .map(|image| mips_delay::lift_block(image, block, schema_version).into_iter());
            let mut r5900 = (graph.architecture == crate::mips::R5900_ARCHITECTURE)
                .then(|| r5900_ir::lift_block(block, schema_version).into_iter());
            let mut riscv = crate::riscv::Xlen::for_architecture(&graph.architecture)
                .filter(|_| graph.format == "elf")
                .map(|xlen| crate::riscv_ir::lift_block(block, xlen).into_iter());
            let mut power = crate::power::Variant::for_architecture(&graph.architecture)
                .and_then(|variant| {
                    if graph.format == "elf" {
                        Some(variant)
                    } else if graph.format == "pe" && variant == crate::power::Variant::Xenon {
                        Some(variant)
                    } else if graph.format == crate::dol::FORMAT
                        && variant == crate::power::Variant::Ppc32
                    {
                        Some(crate::power::Variant::Ppc32Gekko)
                    } else {
                        None
                    }
                })
                .map(|variant| {
                    crate::power_ir::lift_block_with_saves(
                        block,
                        variant,
                        graph.entry,
                        schema_version,
                        &xenon_saves,
                    )
                    .into_iter()
                });
            let mut sparc = crate::sparc::Variant::for_architecture(&graph.architecture)
                .filter(|_| graph.format == "elf")
                .map(|variant| crate::sparc_ir::lift_block(block, variant).into_iter());
            let mut avr = (graph.architecture == crate::avr::ARCHITECTURE && graph.format == "elf")
                .then(|| crate::avr_ir::lift_block(block).into_iter());
            let mut xtensa = (crate::xtensa::is_xtensa(&graph.architecture)
                && graph.format == "elf")
                .then(|| {
                    crate::xtensa_ir::lift_block(
                        block,
                        crate::xtensa_ir::convention(&graph.architecture),
                    )
                    .into_iter()
                });
            let mut m68k = crate::m68k::Cpu::for_architecture(&graph.architecture)
                .filter(|_| graph.format == "raw_firmware")
                .map(|cpu| crate::m68k_ir::lift_block(block, cpu, convention).into_iter());
            let mut mips64 = crate::mips64::Variant::for_architecture(&graph.architecture)
                .filter(|_| graph.format == "elf")
                .map(|variant| {
                    crate::mips64_ir::lift_block(block, variant, mips64_entry).into_iter()
                });
            let instructions = block
                .instructions
                .iter()
                .map(|record| {
                    // The x86-64 lift decodes the record once and keeps its
                    // mnemonic for the coverage count.
                    let mut decoded_mnemonic = None;
                    let mut lifted = if let Some(instructions) = &mut mips {
                        instructions.next().expect("one lift per graph instruction")
                    } else if let Some(instructions) = &mut r5900 {
                        instructions
                            .next()
                            .expect("one lift per R5900 graph instruction")
                    } else if let Some(instructions) = &mut riscv {
                        instructions
                            .next()
                            .expect("one lift per RISC-V graph instruction")
                    } else if let Some(instructions) = &mut power {
                        instructions
                            .next()
                            .expect("one lift per PowerPC graph instruction")
                    } else if let Some(instructions) = &mut sparc {
                        instructions
                            .next()
                            .expect("one lift per SPARC graph instruction")
                    } else if let Some(instructions) = &mut avr {
                        instructions
                            .next()
                            .expect("one lift per AVR graph instruction")
                    } else if let Some(instructions) = &mut xtensa {
                        instructions
                            .next()
                            .expect("one lift per Xtensa graph instruction")
                    } else if let Some(instructions) = &mut m68k {
                        instructions
                            .next()
                            .expect("one lift per 68000-family graph instruction")
                    } else if let Some(instructions) = &mut mips64 {
                        instructions
                            .next()
                            .expect("one lift per MIPS32/64 graph instruction")
                    } else if graph.architecture == "cell_ppu" {
                        crate::cell_ppu::lift_record(
                            record,
                            schema_version >= PPU_CONDITION_IR_SCHEMA_VERSION,
                        )
                    } else if graph.architecture == "cell_spu" {
                        crate::cell_spu::lift_record(
                            record,
                            schema_version >= SPU_LOCAL_STORE_IR_SCHEMA_VERSION,
                        )
                    } else if crate::aarch64::is_aarch64(&graph.architecture) {
                        let mut arm = lift_aarch64_record_with_layers(
                            graph,
                            record,
                            schema_version,
                            arm64e_x1,
                            tindex_changes,
                            conditional_compares,
                            simd_conversions,
                        );
                        if let Some(tag_schema) = ldg_schema
                            && graph.format == "macho"
                            && graph.architecture == "aarch64"
                            && tag_schema >= AARCH64_PE_GAPS_IR_SCHEMA_VERSION
                            && arm.status == LiftStatus::Opaque
                            && let Some(word) = aarch64_ldg_word(record)
                        {
                            arm.effects = vec![aarch64_ldg_effect(word)];
                            arm.status = LiftStatus::Partial;
                            document_schema = tag_schema;
                        }
                        arm
                    } else if graph.architecture == "x86_64" {
                        let (mut lifted, mnemonic) =
                            lift_record_with_mnemonic(record, schema_version, leavew);
                        decoded_mnemonic = Some(mnemonic);
                        // INT 29h is a Windows service, so only a PE image
                        // gives it a meaning beyond a software interrupt.
                        if schema_version >= NATIVE_COVERAGE_IR_SCHEMA_VERSION
                            && graph.format == "pe"
                            && record.bytes == "cd29"
                        {
                            lifted.status = LiftStatus::Exact;
                            lifted.effects = vec![Effect::X86System {
                                op: X86SystemOp::FastFail,
                            }];
                        }
                        // A system call follows the kernel's convention,
                        // which the image format names.
                        let system_call = match (graph.format.as_str(), &*record.bytes.as_str()) {
                            ("pe", "0f05" | "cd2e") => Some(X86SystemOp::WindowsSystemCall),
                            ("elf", "0f05") => Some(X86SystemOp::LinuxSystemCall),
                            _ => None,
                        };
                        if schema_version >= NATIVE_COVERAGE_IR_SCHEMA_VERSION
                            && let Some(op) = system_call
                        {
                            lifted.status = LiftStatus::Exact;
                            lifted.effects = vec![Effect::X86System { op }];
                        }
                        lifted
                    } else if graph.architecture == crate::ne::ARCHITECTURE
                        && graph.format == crate::ne::FORMAT
                    {
                        // A 16-bit NE module: the real-addressed 16-bit
                        // decoder over the segment-linearized address
                        // space.
                        x86_16_ir::lift_record(record, schema_version)
                    } else if graph.architecture == "i386"
                        && matches!(graph.format.as_str(), "elf" | "pe" | crate::xbe::FORMAT)
                        && schema_version >= I386_IR_SCHEMA_VERSION
                    {
                        let mut lifted =
                            x86_32_ir::lift_record_with_leavew(record, schema_version, leavew);
                        // INT 29h is the Windows fast-fail service on i386
                        // too (IR schema 49).
                        // INT3 is a breakpoint, as on x86-64.
                        let op = match &*record.bytes.as_str() {
                            "cd29" => Some(X86SystemOp::FastFail),
                            "cc" => Some(X86SystemOp::Breakpoint),
                            _ => None,
                        };
                        if schema_version >= I386_ABI_IR_SCHEMA_VERSION
                            && graph.format == "pe"
                            && let Some(op) = op
                        {
                            lifted.status = LiftStatus::Exact;
                            lifted.effects = vec![Effect::X86System { op }];
                        }
                        lifted
                    } else if schema_version >= ARM32_IR_SCHEMA_VERSION
                        && graph.architecture == "arm"
                        && let Some(mode) = graph.arm_mode
                        && (matches!(graph.format.as_str(), "elf" | "raw_firmware")
                            || graph.format == "macho"
                                && graph.schema_version
                                    == crate::analysis::MACHO_ARMV7_THUMB_SCHEMA
                                && mode == crate::arm32::ArmMode::Thumb)
                    {
                        if let Some((_, entry)) = profiling
                            .iter()
                            .find(|(address, _)| *address == record.address)
                        {
                            let (status, effects) = arm32_ir::profiling_call(*entry);
                            InstructionIr {
                                address: record.address,
                                size: record.size,
                                bytes: record.bytes.as_str().into(),
                                status,
                                effects,
                                pe_import: None,
                            }
                        } else {
                            arm32_ir::lift_record_with(
                                record,
                                mode,
                                schema_version,
                                thumb_coprocessors,
                                apcs_frames
                                    && (apcs_prologue || !arm32_ir::apcs_frame_restore(record)),
                            )
                        }
                    } else {
                        opaque(record, "unsupported instruction architecture")
                    };
                    if lifted.status == LiftStatus::Partial {
                        let go = (schema_version >= GO_CALL_IR_SCHEMA_VERSION)
                            .then_some(record.go_call.as_deref())
                            .flatten();
                        let platform = convention.or_else(|| {
                            (schema_version >= I386_GO_CALL_IR_SCHEMA_VERSION
                                && graph.architecture == "i386"
                                && go.is_some_and(|go| go.stack_callee.is_some()))
                            .then_some(CallConvention::GoStackI386)
                        });
                        if let Some(platform) = platform {
                            summarize_call(&mut lifted, platform, go, schema_version);
                        }
                    }
                    if schema_version >= PE_IMPORT_IR_SCHEMA_VERSION {
                        lifted.pe_import = record.pe_import.clone();
                    }
                    // An NE relocation to a place inside the module is lifted
                    // as a direct transfer; it is no import.
                    if graph.format == crate::ne::FORMAT
                        && lifted
                            .pe_import
                            .as_ref()
                            .is_some_and(|transfer| transfer.target.library.text.is_empty())
                    {
                        lifted.pe_import = None;
                    }
                    match lifted.status {
                        LiftStatus::Exact => exact_count += 1,
                        LiftStatus::Partial => {
                            partial_count += 1;
                            if r5900_defined_domain
                                && r5900_ir::r5900_defined_domain_partial(&lifted)
                            {
                                defined_domain_count += 1;
                            }
                        }
                        LiftStatus::Opaque => opaque_count += 1,
                    }
                    if track_coverage {
                        let mnemonic = match decoded_mnemonic {
                            Some(mnemonic) => mnemonic.map_or(UNDECODED_MNEMONIC, mnemonic_name),
                            None => record_mnemonic(record),
                        };
                        let counts = coverage.entry(mnemonic).or_default();
                        counts[match lifted.status {
                            LiftStatus::Exact => 0,
                            LiftStatus::Partial => 1,
                            LiftStatus::Opaque => 2,
                        }] += 1;
                    }
                    lifted
                })
                .collect();
            IrBlock {
                start: block.start,
                successors: block.successors.to_vec(),
                instructions,
            }
        })
        .collect();
    if r5900_defined_domain {
        // Unaligned pairs merge across blocks that run straight through.
        r5900_ir::merge_unaligned_chains(&graph.blocks, graph.entry, &mut blocks);
    }
    if schema_version >= I386_ABI_IR_SCHEMA_VERSION && graph.architecture == "i386" {
        // Calls to frame helpers become exact composed effects.
        let exact = crate::x86_32_abi::model_calls(graph, &mut blocks, schema_version);
        exact_count += exact;
        partial_count -= exact;
    }
    FunctionIr {
        schema_version: document_schema,
        source_schema_version: graph.schema_version,
        entry: graph.entry,
        status: if (graph.status == AnalysisStatus::Complete
            || (r5900_defined_domain && r5900_ir::r5900_gaps_are_calls(graph)))
            && partial_count == defined_domain_count
            && opaque_count == 0
        {
            AnalysisStatus::Complete
        } else {
            AnalysisStatus::Partial
        },
        boundary_confidence: graph.boundary_confidence,
        blocks,
        exact_count,
        partial_count,
        opaque_count,
        lift_coverage: coverage
            .into_iter()
            .map(
                |(mnemonic, [exact, partial, opaque])| MnemonicLiftCoverage {
                    mnemonic: mnemonic.to_owned(),
                    exact,
                    partial,
                    opaque,
                },
            )
            .collect(),
    }
}

/// The decoder's mnemonic for a recorded x86-64 instruction.
fn record_mnemonic(record: &InstructionRecord) -> &'static str {
    let mut bytes = [0; 15];
    let decoded = decode_hex_into(&record.bytes, &mut bytes)
        .filter(|length| *length == record.size as usize && (1..=15).contains(length))
        .map(|length| crate::analysis::decode_x86(64, &bytes[..length], record.address))
        .filter(|instruction| {
            !instruction.is_invalid() && instruction.len() == record.size as usize
        });
    match decoded {
        Some(instruction) => mnemonic_name(instruction.mnemonic()),
        None => UNDECODED_MNEMONIC,
    }
}

/// The coverage mnemonic of a record whose bytes do not decode to it.
const UNDECODED_MNEMONIC: &str = "(undecoded)";

/// The lower-case `Debug` spelling of an iced mnemonic. Every spelling is
/// made once, into one string.
fn mnemonic_name(mnemonic: iced_x86::Mnemonic) -> &'static str {
    struct Names {
        text: String,
        ends: Vec<u32>,
    }
    static NAMES: std::sync::OnceLock<Names> = std::sync::OnceLock::new();
    let names = NAMES.get_or_init(|| {
        use std::fmt::Write as _;
        let mut names = Names {
            text: String::new(),
            ends: Vec::with_capacity(iced_x86::Mnemonic::values().len()),
        };
        for mnemonic in iced_x86::Mnemonic::values() {
            let start = names.text.len();
            let _ = write!(names.text, "{mnemonic:?}");
            names.text[start..].make_ascii_lowercase();
            names.ends.push(names.text.len() as u32);
        }
        names.text.shrink_to_fit();
        names
    });
    let index = mnemonic as usize;
    let start = index
        .checked_sub(1)
        .map_or(0, |previous| names.ends[previous] as usize);
    &names.text[start..names.ends[index] as usize]
}

fn summarize_call(
    instruction: &mut InstructionIr,
    platform: CallConvention,
    go: Option<&GoCallEvidence>,
    schema_version: u32,
) {
    // An authenticated call (BLRAA and its forms) checks its target first.
    // The check stays in front of the summarized call.
    let checks = instruction
        .effects
        .iter()
        .take_while(|effect| {
            matches!(
                effect,
                Effect::Aarch64PointerAuth {
                    destination: None,
                    ..
                }
            )
        })
        .count();
    let (target, link_address) = match &instruction.effects[checks..] {
        [
            Effect::Call { target },
            Effect::Write { .. },
            Effect::Opaque { .. },
        ] if platform == CallConvention::Aapcs64 => (
            target,
            Some(
                instruction
                    .address
                    .wrapping_add(u64::from(instruction.size)),
            ),
        ),
        [Effect::Call { target }, Effect::Opaque { .. }] if platform != CallConvention::Aapcs64 => {
            (target, None)
        }
        _ => return,
    };
    let next = instruction
        .address
        .wrapping_add(u64::from(instruction.size));
    if matches!(target, ControlTarget::Direct { address } if *address == next) {
        // A call to the next instruction may be used to acquire the PC.
        return;
    }
    let convention = match go {
        evidence if platform == CallConvention::GoStackI386 => {
            let stack_callee = evidence.and_then(|go| go.stack_callee.as_ref());
            if !matches!(target, ControlTarget::Direct { address }
            if stack_callee.is_some_and(|callee| {
                callee.address == *address
                    && callee.function_flags == 0
                    && callee.function_id == 0
            })) {
                return;
            }
            CallConvention::GoStackI386
        }
        None => platform,
        Some(evidence)
            if matches!(target, ControlTarget::Direct { address }
                if evidence.callee.as_ref().is_some_and(|callee| callee.address == *address)) =>
        {
            if platform == CallConvention::Aapcs64 {
                CallConvention::GoInternalArm64
            } else {
                CallConvention::GoInternalAmd64
            }
        }
        // From the native schema: runtime table rows decide the remaining
        // Go calls on amd64 and arm64 (see `GoAbiEvidence`).
        Some(GoCallEvidence { abi: Some(abi), .. })
            if schema_version >= NATIVE_COVERAGE_IR_SCHEMA_VERSION =>
        {
            let arm64 = platform == CallConvention::Aapcs64;
            let direct = |row: &Option<crate::analysis::GoFunctionRow>| {
                matches!(target, ControlTarget::Direct { address }
                    if row.as_ref().is_some_and(|row| row.address == *address))
            };
            if direct(&abi.morestack_callee) {
                if arm64 {
                    CallConvention::GoMorestackArm64
                } else {
                    CallConvention::GoMorestackAmd64
                }
            } else if direct(&abi.write_barrier_callee) {
                if arm64 {
                    CallConvention::GoWriteBarrierArm64
                } else {
                    CallConvention::GoWriteBarrierAmd64
                }
            } else if (direct(&abi.compiled_callee) && abi.compiled_caller.is_some())
                || direct(&abi.abi_internal_assembly_callee)
                || (matches!(target, ControlTarget::Indirect { .. })
                    && abi.compiled_caller.is_some())
            {
                if arm64 {
                    CallConvention::GoInternalArm64
                } else {
                    CallConvention::GoInternalAmd64
                }
            } else {
                CallConvention::GoUnresolved
            }
        }
        Some(_) => CallConvention::GoUnresolved,
    };
    let call = Effect::AbiCall {
        target: target.clone(),
        convention,
        link_address,
        go_evidence: go.cloned().map(Box::new),
    };
    instruction.effects.truncate(checks);
    instruction.effects.push(call);
}

pub fn lift_record(record: &InstructionRecord) -> InstructionIr {
    lift_record_for_schema(record, IR_SCHEMA_VERSION)
}

/// One 32-bit x86 instruction lifted on its own (`crate::x86_32_abi`).
pub(crate) fn lift_i386_record(record: &InstructionRecord, schema_version: u32) -> InstructionIr {
    x86_32_ir::lift_record(record, schema_version)
}

fn vex_extract_candidate(record: &InstructionRecord) -> bool {
    let hex = record.bytes.as_str();
    let bytes = hex.as_bytes();
    record.flow == "next"
        && matches!(
            (record.size, bytes),
            (4, [b'c' | b'C', b'5', ..]) | (5, [b'c' | b'C', b'4', ..])
        )
        && bytes.len() == record.size as usize * 2
        && bytes[bytes.len() - 4..bytes.len() - 2].eq_ignore_ascii_case(b"7e")
}

pub(crate) fn graph_has_x86_vex_extract(graph: &FunctionGraph) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::X86VexExtract,
        0,
        || read_graph_has_x86_vex_extract(graph),
    )
}

fn read_graph_has_x86_vex_extract(graph: &FunctionGraph) -> bool {
    graph.architecture == "x86_64"
        && graph.format == "pe"
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|record| {
                if !vex_extract_candidate(record) {
                    return false;
                }
                let mut bytes = [0; 5];
                let Some(length) = decode_hex_into(&record.bytes, &mut bytes) else {
                    return false;
                };
                let instruction = crate::analysis::decode_x86(64, &bytes[..length], record.address);
                !instruction.is_invalid()
                    && instruction.len() == length
                    && x86_simd::vex_extract_width(&instruction).is_some()
            })
}

pub(crate) fn graph_has_x86_leavew(graph: &FunctionGraph, schema_version: u32) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::X86Leavew,
        schema_version,
        || read_graph_has_x86_leavew(graph, schema_version),
    )
}

fn read_graph_has_x86_leavew(graph: &FunctionGraph, schema_version: u32) -> bool {
    let bitness = match graph.architecture.as_str() {
        "x86_64" if schema_version >= X86_CORE_IR_SCHEMA_VERSION => 64,
        "i386"
            if schema_version >= I386_IR_SCHEMA_VERSION
                && matches!(graph.format.as_str(), "elf" | "pe" | crate::xbe::FORMAT) =>
        {
            32
        }
        _ => return false,
    };
    let has_leavew = |block: &crate::analysis::Block| {
        block.instructions.iter().any(|record| {
            let bytes = record.bytes.as_slice();
            if record.flow != "next"
                || !(2..=15).contains(&bytes.len())
                || bytes.len() != record.size as usize
                || bytes.last() != Some(&0xc9)
                || (bitness == 32 && record.address > u64::from(u32::MAX))
            {
                return false;
            }
            let instruction = crate::analysis::decode_x86(bitness, bytes, record.address);
            instruction.len() == bytes.len() && is_x86_leavew(record, &instruction)
        })
    };
    graph.blocks.iter().any(has_leavew)
        || (crate::decompile::pe_catch::has_continuations(graph)
            && graph
                .exception_cleanup
                .iter()
                .flat_map(|cleanup| &cleanup.blocks)
                .any(has_leavew))
}

fn is_x86_leavew(record: &InstructionRecord, instruction: &Instruction) -> bool {
    record.flow == "next"
        && instruction.code() == iced_x86::Code::Leavew
        && !instruction.has_lock_prefix()
        && !instruction.has_rep_prefix()
        && !instruction.has_repne_prefix()
}

/// Whether the record's bytes hold, within their first six, the opcode pair
/// of a legacy packed conversion: `0F 5A`, `0F 5B` or `0F E6`.
fn packed_convert_candidate(record: &InstructionRecord) -> bool {
    let hex = record.bytes.as_str();
    let bytes = hex.as_bytes();
    if record.flow != "next" || bytes.len() != record.size as usize * 2 || bytes.len() < 6 {
        return false;
    }
    bytes
        .chunks_exact(2)
        .zip(bytes.chunks_exact(2).skip(1))
        .take(5)
        .any(|(first, second)| {
            first.eq_ignore_ascii_case(b"0f")
                && (second.eq_ignore_ascii_case(b"5a")
                    || second.eq_ignore_ascii_case(b"5b")
                    || second.eq_ignore_ascii_case(b"e6"))
        })
}

/// Whether IR schema 48 lifts a packed conversion of this graph that the
/// earlier x86-64 schemas leave opaque. As for the VEX extraction of schema
/// 46, only PE32+ x86-64 graphs select the schema.
pub(crate) fn graph_has_x86_packed_convert(graph: &FunctionGraph) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::X86PackedConvert,
        0,
        || read_graph_has_x86_packed_convert(graph),
    )
}

fn read_graph_has_x86_packed_convert(graph: &FunctionGraph) -> bool {
    graph.architecture == "x86_64"
        && graph.format == "pe"
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|record| {
                if !packed_convert_candidate(record) {
                    return false;
                }
                let mut bytes = [0; 15];
                let Some(length) = decode_hex_into(&record.bytes, &mut bytes) else {
                    return false;
                };
                // A record of a stored graph may claim more bytes than an
                // instruction has: such a record is no candidate, and must
                // not index past the buffer.
                if length != record.size as usize || length > bytes.len() {
                    return false;
                }
                let instruction = crate::analysis::decode_x86(64, &bytes[..length], record.address);
                !instruction.is_invalid()
                    && instruction.len() == length
                    && x86_simd::lift_packed_convert(&instruction).is_some()
            })
}

/// Whether an instruction of this PE32+ x86-64 graph names XMM0 to XMM3 (or
/// their YMM and ZMM forms) as its first operand, or writes XMM0 implicitly:
/// the registers that carry a floating-point return value and the first
/// four floating-point arguments under the Microsoft x64 convention. Such a
/// graph selects semantic row 74 (row 72 under sweep profile v113), which
/// renders a value left in one of them where it can and reports one
/// the pseudocode does not show. An instruction that only reads its
/// first operand selects the row as well: under row 72 that changes no
/// text, and under row 74 at most the signature, which lists a parameter
/// the body reads from an XMM register.
pub(crate) fn graph_has_x86_xmm_argument_write(graph: &FunctionGraph) -> bool {
    crate::decompile::graph_facts::once(
        graph,
        crate::decompile::graph_facts::Fact::X86XmmArgumentWrite,
        0,
        || read_graph_has_x86_xmm_argument_write(graph),
    )
}

fn read_graph_has_x86_xmm_argument_write(graph: &FunctionGraph) -> bool {
    use iced_x86::OpKind;
    graph.architecture == "x86_64"
        && graph.format == "pe"
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|record| {
                // No such instruction is shorter than three bytes.
                if record.size < 3
                    || record.flow == "invalid"
                    || record.bytes.byte_len() != record.size as usize
                {
                    return false;
                }
                let mut bytes = [0; 15];
                let Some(length) = decode_hex_into(&record.bytes, &mut bytes) else {
                    return false;
                };
                if length != record.size as usize || length > bytes.len() {
                    return false;
                }
                let instruction = crate::analysis::decode_x86(64, &bytes[..length], record.address);
                if instruction.is_invalid() || instruction.len() != length {
                    return false;
                }
                let first = instruction.op0_kind() == OpKind::Register && {
                    let register = instruction.op0_register();
                    register.is_vector_register() && register.number() < 4
                };
                first
                    || matches!(
                        instruction.mnemonic(),
                        Mnemonic::Pcmpistrm
                            | Mnemonic::Pcmpestrm
                            | Mnemonic::Vpcmpistrm
                            | Mnemonic::Vpcmpestrm
                    )
            })
}

fn lift_record_for_schema(record: &InstructionRecord, schema_version: u32) -> InstructionIr {
    lift_record_with_leavew(record, schema_version, false)
}

fn lift_record_with_leavew(
    record: &InstructionRecord,
    schema_version: u32,
    leavew: bool,
) -> InstructionIr {
    lift_record_with_mnemonic(record, schema_version, leavew).0
}

/// [`lift_record_with_leavew`], and the mnemonic [`record_mnemonic`] finds
/// for the record (`None` where it finds none), from the same decode.
fn lift_record_with_mnemonic(
    record: &InstructionRecord,
    schema_version: u32,
    leavew: bool,
) -> (InstructionIr, Option<Mnemonic>) {
    let mut bytes = [0; 15];
    let Some(length) = decode_hex_into(&record.bytes, &mut bytes) else {
        return (opaque(record, "invalid source byte encoding"), None);
    };
    if length != record.size as usize || length == 0 || length > bytes.len() {
        return (
            opaque(
                record,
                "source byte length does not match instruction record",
            ),
            None,
        );
    }
    let instruction = crate::analysis::decode_x86(64, &bytes[..length], record.address);
    let mnemonic =
        (!instruction.is_invalid() && instruction.len() == length).then(|| instruction.mnemonic());
    if instruction.is_invalid() || instruction.len() != length || instruction.ip() != record.address
    {
        return (
            opaque(
                record,
                "source bytes do not decode to the recorded instruction",
            ),
            mnemonic,
        );
    }
    let expanded_x86 = schema_version > LEGACY_IR_SCHEMA_VERSION;
    let (status, effects) = if leavew
        && schema_version >= X86_CORE_IR_SCHEMA_VERSION
        && is_x86_leavew(record, &instruction)
    {
        (
            LiftStatus::Exact,
            x86_core::leave_with_operand(
                register_slice(iced_x86::Register::RBP).expect("RBP is a general-purpose register"),
                register_slice(iced_x86::Register::RSP).expect("RSP is a general-purpose register"),
                register_slice(iced_x86::Register::BP).expect("BP is a general-purpose register"),
            ),
        )
    } else if expanded_x86
        && bytes[..length] == [0xf3, 0x0f, 0x1e, 0xfa]
        && instruction.mnemonic() == Mnemonic::Endbr64
    {
        (LiftStatus::Exact, vec![Effect::X86Endbranch])
    } else if schema_version >= X86_VEX_EXTRACT_IR_SCHEMA_VERSION
        && vex_extract_candidate(record)
        && let Some(effect) = x86_simd::lift_vex_extract(&instruction)
    {
        (LiftStatus::Exact, vec![effect])
    } else {
        lift_decoded(&instruction, schema_version)
    };
    (
        InstructionIr {
            address: record.address,
            size: record.size,
            bytes: record.bytes.as_str().into(),
            status,
            effects,
            pe_import: None,
        },
        mnemonic,
    )
}

fn lift_decoded(instruction: &Instruction, schema_version: u32) -> (LiftStatus, Vec<Effect>) {
    if schema_version >= NATIVE_COVERAGE_IR_SCHEMA_VERSION {
        // Earlier schemas leave an instruction whose memory operand is a
        // displacement alone (a SIB-encoded disp32, or a segment offset
        // such as FS:[28h]) opaque outside the move forms. The address is
        // the sign-extended displacement in 64-bit mode, plus the segment
        // base for an FS or GS override.
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                DISPLACEMENT_OPERANDS.with(|flag| flag.set(self.0));
            }
        }
        let _reset = Reset(DISPLACEMENT_OPERANDS.with(|flag| flag.replace(true)));
        return x86_core::lift(instruction, schema_version);
    }
    if schema_version >= X86_CORE_IR_SCHEMA_VERSION {
        return x86_core::lift(instruction, schema_version);
    }
    if instruction.has_lock_prefix()
        || instruction.has_rep_prefix()
        || instruction.has_repne_prefix()
    {
        return unsupported("atomic or repeat prefix semantics are not modeled");
    }
    if instruction.flow_control() != FlowControl::Next {
        return lift_control_flow(instruction, schema_version);
    }
    lift_sequential(instruction, schema_version)
}

/// Lift an instruction whose decoded flow is not plain fallthrough.
fn lift_control_flow(instruction: &Instruction, schema_version: u32) -> (LiftStatus, Vec<Effect>) {
    match instruction.flow_control() {
        FlowControl::ConditionalBranch => {
            if instruction.condition_code() == ConditionCode::None
                || !is_near_branch(instruction.op0_kind())
            {
                return unsupported("conditional control flow has implicit state changes");
            }
            return (
                LiftStatus::Exact,
                vec![Effect::Branch {
                    target: ControlTarget::Direct {
                        address: instruction.near_branch_target(),
                    },
                    condition: Some(format!("{:?}", instruction.condition_code())),
                }],
            );
        }
        FlowControl::UnconditionalBranch | FlowControl::IndirectBranch => {
            return match control_target(instruction) {
                Some(target) => (
                    LiftStatus::Exact,
                    vec![Effect::Branch {
                        target,
                        condition: None,
                    }],
                ),
                None => unsupported("branch target is not modeled"),
            };
        }
        FlowControl::Call | FlowControl::IndirectCall => {
            return match control_target(instruction) {
                Some(target) => (
                    LiftStatus::Partial,
                    vec![
                        Effect::Call { target },
                        Effect::Opaque {
                            reason: "ABI-dependent call side effects are not modeled".to_owned(),
                        },
                    ],
                ),
                None => unsupported("call target and side effects are not modeled"),
            };
        }
        FlowControl::Return => {
            if schema_version >= RETURN_IR_SCHEMA_VERSION && instruction.mnemonic() != Mnemonic::Ret
            {
                return unsupported("non-near x86 return semantics are not modeled");
            }
            let stack_pop_bytes = if instruction.op_count() == 0 {
                0
            } else if instruction.op_count() == 1 && instruction.op0_kind() == OpKind::Immediate16 {
                instruction.immediate16()
            } else {
                return unsupported("return operand is not modeled");
            };
            return (LiftStatus::Exact, vec![Effect::Return { stack_pop_bytes }]);
        }
        FlowControl::Interrupt | FlowControl::Exception | FlowControl::XbeginXabortXend => {
            return unsupported("trap or transactional control flow is not modeled");
        }
        FlowControl::Next => {}
    }
    unsupported("instruction semantics are not implemented")
}

/// Lift a fallthrough instruction with the pre-core mnemonic table.
fn lift_sequential(instruction: &Instruction, schema_version: u32) -> (LiftStatus, Vec<Effect>) {
    let expanded_x86 = schema_version >= PREVIOUS_IR_SCHEMA_VERSION;
    match instruction.mnemonic() {
        Mnemonic::Nop => (LiftStatus::Exact, vec![Effect::Nop]),
        Mnemonic::Paddb
        | Mnemonic::Paddw
        | Mnemonic::Paddd
        | Mnemonic::Paddq
        | Mnemonic::Psubb
        | Mnemonic::Psubw
        | Mnemonic::Psubd
        | Mnemonic::Psubq
        | Mnemonic::Pmullw
        | Mnemonic::Pmulld
            if schema_version >= PACKED_INTEGER_IR_SCHEMA_VERSION =>
        {
            x86_simd::lift_integer_arithmetic(instruction)
                .unwrap_or_else(|| unsupported("instruction semantics are not implemented"))
        }
        Mnemonic::Movups
        | Mnemonic::Movupd
        | Mnemonic::Movaps
        | Mnemonic::Movapd
        | Mnemonic::Movdqu
        | Mnemonic::Movdqa
        | Mnemonic::Xorps
        | Mnemonic::Xorpd
        | Mnemonic::Pxor
        | Mnemonic::Andps
        | Mnemonic::Andpd
        | Mnemonic::Pand
        | Mnemonic::Orps
        | Mnemonic::Orpd
        | Mnemonic::Por
        | Mnemonic::Movd
        | Mnemonic::Movq
        | Mnemonic::Movss
        | Mnemonic::Movsd
            if schema_version >= VECTOR_IR_SCHEMA_VERSION =>
        {
            x86_simd::lift(instruction)
                .unwrap_or_else(|| unsupported("instruction semantics are not implemented"))
        }
        Mnemonic::Bt
        | Mnemonic::Bts
        | Mnemonic::Btr
        | Mnemonic::Btc
        | Mnemonic::Bsf
        | Mnemonic::Bsr
        | Mnemonic::Popcnt
        | Mnemonic::Lzcnt
        | Mnemonic::Tzcnt
            if schema_version >= WIDE_INTEGER_IR_SCHEMA_VERSION =>
        {
            x86_integer_bits::lift(instruction)
                .unwrap_or_else(|| unsupported("instruction semantics are not implemented"))
        }
        Mnemonic::Bswap | Mnemonic::Movbe if schema_version >= BITFIELD_IR_SCHEMA_VERSION => {
            x86_byte_order::lift(instruction)
        }
        Mnemonic::Mov => lift_mov(instruction, schema_version >= VECTOR_IR_SCHEMA_VERSION),
        Mnemonic::Movzx => lift_extend(instruction, false),
        Mnemonic::Movsx | Mnemonic::Movsxd => lift_extend(instruction, true),
        Mnemonic::Push => lift_push(instruction),
        Mnemonic::Pop => lift_pop(instruction),
        Mnemonic::Inc => lift_inc_dec(instruction, BinaryOp::Add, FlagRule::X86Increment),
        Mnemonic::Dec => lift_inc_dec(instruction, BinaryOp::Subtract, FlagRule::X86Decrement),
        Mnemonic::Neg | Mnemonic::Not => lift_neg_not(instruction),
        Mnemonic::Mul | Mnemonic::Imul
            if schema_version >= WIDE_INTEGER_IR_SCHEMA_VERSION && instruction.op_count() == 1 =>
        {
            lift_wide_multiply(instruction)
        }
        Mnemonic::Imul => lift_imul(instruction),
        Mnemonic::Div | Mnemonic::Idiv if expanded_x86 => lift_divide(instruction),
        Mnemonic::Cwd if expanded_x86 => lift_dividend_high(Register::AX, Register::DX),
        Mnemonic::Cdq if expanded_x86 => lift_dividend_high(Register::EAX, Register::EDX),
        Mnemonic::Cqo if expanded_x86 => lift_dividend_high(Register::RAX, Register::RDX),
        Mnemonic::Seto
        | Mnemonic::Setno
        | Mnemonic::Setb
        | Mnemonic::Setae
        | Mnemonic::Sete
        | Mnemonic::Setne
        | Mnemonic::Setbe
        | Mnemonic::Seta
        | Mnemonic::Sets
        | Mnemonic::Setns
        | Mnemonic::Setp
        | Mnemonic::Setnp
        | Mnemonic::Setl
        | Mnemonic::Setge
        | Mnemonic::Setle
        | Mnemonic::Setg => lift_setcc(instruction),
        Mnemonic::Cmovo
        | Mnemonic::Cmovno
        | Mnemonic::Cmovb
        | Mnemonic::Cmovae
        | Mnemonic::Cmove
        | Mnemonic::Cmovne
        | Mnemonic::Cmovbe
        | Mnemonic::Cmova
        | Mnemonic::Cmovs
        | Mnemonic::Cmovns
        | Mnemonic::Cmovp
        | Mnemonic::Cmovnp
        | Mnemonic::Cmovl
        | Mnemonic::Cmovge
        | Mnemonic::Cmovle
        | Mnemonic::Cmovg => lift_cmov(instruction),
        Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shlx => {
            lift_shift(instruction, BinaryOp::X86ShiftLeft)
        }
        Mnemonic::Shr | Mnemonic::Shrx => lift_shift(instruction, BinaryOp::X86ShiftRight),
        Mnemonic::Sar | Mnemonic::Sarx => {
            lift_shift(instruction, BinaryOp::X86ShiftArithmeticRight)
        }
        Mnemonic::Lea => lift_lea(instruction),
        Mnemonic::Add => lift_binary(instruction, BinaryOp::Add, true),
        Mnemonic::Sub => lift_binary(instruction, BinaryOp::Subtract, true),
        Mnemonic::Xor => lift_binary(instruction, BinaryOp::Xor, true),
        Mnemonic::And => lift_binary(instruction, BinaryOp::And, true),
        Mnemonic::Or => lift_binary(instruction, BinaryOp::Or, true),
        Mnemonic::Cmp => lift_binary(instruction, BinaryOp::Subtract, false),
        Mnemonic::Test => lift_binary(instruction, BinaryOp::And, false),
        _ => unsupported("instruction semantics are not implemented"),
    }
}

fn lift_mov(instruction: &Instruction, absolute_addresses: bool) -> (LiftStatus, Vec<Effect>) {
    if instruction.op_count() != 2 {
        return unsupported("mov operand count is not modeled");
    }
    let address = if absolute_addresses {
        effective_address_with_absolute
    } else {
        effective_address
    };
    let location = |index| operand_location_with(instruction, index, address);
    let Some(destination) = location(0) else {
        return unsupported("mov destination is not modeled");
    };
    let bits = location_bits(&destination);
    let source = match location(1) {
        Some(source) => (location_bits(&source) == bits).then(|| read(source)),
        None => operand_immediate(instruction, 1, bits),
    };
    let Some(value) = source else {
        return unsupported("mov source is not modeled");
    };
    (
        LiftStatus::Exact,
        vec![Effect::Write {
            zero_extend_upper: zero_extends(&destination),
            destination,
            value,
        }],
    )
}

fn lift_extend(instruction: &Instruction, signed: bool) -> (LiftStatus, Vec<Effect>) {
    let Some(destination @ Location::Register { .. }) = operand_location(instruction, 0) else {
        return unsupported("extending move destination is not modeled");
    };
    let Some(source) = operand_location(instruction, 1) else {
        return unsupported("extending move source is not modeled");
    };
    let bits = location_bits(&destination);
    let source_bits = location_bits(&source);
    if source_bits > bits {
        return unsupported("extending move source is wider than the destination");
    }
    let source = read(source);
    let value = if source_bits == bits {
        source
    } else if signed {
        // Flip the sign bit to bias the input, then remove the bias at
        // destination width. This represents a signed extension with one read.
        let sign = 1 << (source_bits - 1);
        binary_constant(
            BinaryOp::Subtract,
            binary_constant(BinaryOp::Xor, source, sign, bits),
            sign,
            bits,
        )
    } else {
        binary_constant(BinaryOp::And, source, (1 << source_bits) - 1, bits)
    };
    (
        LiftStatus::Exact,
        vec![Effect::Write {
            zero_extend_upper: zero_extends(&destination),
            destination,
            value,
        }],
    )
}

fn lift_push(instruction: &Instruction) -> (LiftStatus, Vec<Effect>) {
    let bytes = -instruction.stack_pointer_increment();
    if !matches!(bytes, 2 | 8) {
        return unsupported("push stack width is not modeled");
    }
    let bits = (bytes * 8) as u16;
    let Some(value) = operand_value(instruction, 0, bits) else {
        return unsupported("push operand is not modeled");
    };
    (
        LiftStatus::Exact,
        vec![
            Effect::Write {
                destination: stack_memory(bits, -i64::from(bytes)),
                value,
                zero_extend_upper: false,
            },
            adjust_stack_pointer(BinaryOp::Subtract, bytes as u64),
        ],
    )
}

fn lift_pop(instruction: &Instruction) -> (LiftStatus, Vec<Effect>) {
    let bytes = instruction.stack_pointer_increment();
    if !matches!(bytes, 2 | 8) {
        return unsupported("pop stack width is not modeled");
    }
    let Some(mut destination) = operand_location(instruction, 0) else {
        return unsupported("pop operand is not modeled");
    };
    let bits = (bytes * 8) as u16;
    if location_bits(&destination) != bits {
        return unsupported("pop operand width is not modeled");
    }
    let mut effects = Vec::with_capacity(2);
    match &mut destination {
        Location::Register { slice } if slice.root == "rsp" => {
            if slice.bits != 64 {
                return unsupported("partial stack pointer pop is not modeled");
            }
            // The loaded value replaces the whole incremented stack pointer.
        }
        Location::Memory { address, .. } => {
            // A stack-pointer base uses the incremented pointer; the load
            // still reads the old top of the stack.
            if address.base.as_ref().is_some_and(|base| base.root == "rsp") {
                address.displacement = address.displacement.wrapping_add(i64::from(bytes));
            }
            effects.push(adjust_stack_pointer(BinaryOp::Add, bytes as u64));
        }
        Location::Register { .. } => {
            effects.push(adjust_stack_pointer(BinaryOp::Add, bytes as u64))
        }
    }
    effects.push(Effect::Write {
        destination,
        value: read(stack_memory(bits, 0)),
        zero_extend_upper: false,
    });
    (LiftStatus::Exact, effects)
}

fn stack_pointer() -> RegisterSlice {
    RegisterSlice {
        root: "rsp".into(),
        low_bit: 0,
        bits: 64,
    }
}

fn stack_memory(bits: u16, displacement: i64) -> Location {
    Location::Memory {
        address: EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            linear_bits: None,
            base: Some(stack_pointer()),
            index: None,
            index_signed: false,
            scale: 1,
            displacement,
            address_bits: 64,
            absolute: None,
        }),
        bits,
    }
}

fn adjust_stack_pointer(op: BinaryOp, bytes: u64) -> Effect {
    let destination = Location::Register {
        slice: stack_pointer(),
    };
    Effect::Write {
        value: binary_constant(op, read(destination.clone()), bytes, 64),
        destination,
        zero_extend_upper: false,
    }
}

fn read(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

fn binary_constant(op: BinaryOp, left: Value, right: u64, bits: u16) -> Value {
    binary(op, left, Value::Constant { value: right, bits }, bits)
}

fn binary(op: BinaryOp, left: Value, right: Value, bits: u16) -> Value {
    Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
    }
}

fn lift_inc_dec(
    instruction: &Instruction,
    op: BinaryOp,
    rule: FlagRule,
) -> (LiftStatus, Vec<Effect>) {
    let Some(destination) = operand_location(instruction, 0) else {
        return unsupported("increment or decrement destination is not modeled");
    };
    let bits = location_bits(&destination);
    let left = read(destination.clone());
    let right = Value::Constant { value: 1, bits };
    (
        LiftStatus::Exact,
        arithmetic_effects(destination, op, left, right, Some(rule)),
    )
}

fn lift_shift(instruction: &Instruction, op: BinaryOp) -> (LiftStatus, Vec<Effect>) {
    let Some(destination) = operand_location(instruction, 0) else {
        return unsupported("shift destination is not modeled");
    };
    let bits = location_bits(&destination);
    let (left, right, rule) = if instruction.op_count() == 3 {
        let Some(source) = operand_value(instruction, 1, bits) else {
            return unsupported("BMI2 shift source is not modeled");
        };
        let Some(count) = operand_value(instruction, 2, bits) else {
            return unsupported("BMI2 shift count is not modeled");
        };
        (source, count, None)
    } else {
        let Some(count) = operand_value(instruction, 1, 8) else {
            return unsupported("legacy shift count is not modeled");
        };
        let count_mask = if bits == 64 { 63 } else { 31 };
        let rule = match &count {
            Value::Constant { value, .. } if (value & count_mask) == 0 => None,
            _ => Some(FlagRule::X86Shift),
        };
        if matches!(destination, Location::Memory { .. })
            && !matches!(&count, Value::Constant { value, .. } if (value & count_mask) != 0)
        {
            return unsupported("a zero shift count may suppress a memory write");
        }
        (read(destination.clone()), count, rule)
    };
    (
        LiftStatus::Exact,
        arithmetic_effects(destination, op, left, right, rule),
    )
}

fn lift_neg_not(instruction: &Instruction) -> (LiftStatus, Vec<Effect>) {
    let Some(destination) = operand_location(instruction, 0) else {
        return unsupported("NEG or NOT destination is not modeled");
    };
    let bits = location_bits(&destination);
    let source = read(destination.clone());
    let effects = if instruction.mnemonic() == Mnemonic::Neg {
        // Subtraction borrows exactly when the original operand is nonzero.
        arithmetic_effects(
            destination,
            BinaryOp::Subtract,
            Value::Constant { value: 0, bits },
            source,
            Some(FlagRule::X86Subtract),
        )
    } else {
        arithmetic_effects(
            destination,
            BinaryOp::Xor,
            source,
            Value::Constant {
                value: u64::MAX >> (64 - bits),
                bits,
            },
            None,
        )
    };
    (LiftStatus::Exact, effects)
}

fn lift_divide(instruction: &Instruction) -> (LiftStatus, Vec<Effect>) {
    let Some(divisor) = operand_location(instruction, 0) else {
        return unsupported("divide operand is not modeled");
    };
    let bits = location_bits(&divisor);
    (
        LiftStatus::Exact,
        vec![Effect::X86Divide {
            divisor: read(divisor),
            bits,
            signed: instruction.mnemonic() == Mnemonic::Idiv,
        }],
    )
}

fn lift_wide_multiply(instruction: &Instruction) -> (LiftStatus, Vec<Effect>) {
    let Some(multiplier) = operand_location_with(instruction, 0, effective_address_with_absolute)
    else {
        return unsupported("multiply operand is not modeled");
    };
    let bits = location_bits(&multiplier);
    (
        LiftStatus::Exact,
        vec![Effect::X86WideMultiply {
            multiplier: read(multiplier),
            bits,
            signed: instruction.mnemonic() == Mnemonic::Imul,
        }],
    )
}

fn lift_dividend_high(low: Register, high: Register) -> (LiftStatus, Vec<Effect>) {
    let (Some(low), Some(high)) = (register_slice(low), register_slice(high)) else {
        return unsupported("dividend register is not modeled");
    };
    let bits = u16::from(low.bits);
    let destination = Location::Register { slice: high };
    (
        LiftStatus::Exact,
        vec![Effect::Write {
            zero_extend_upper: zero_extends(&destination),
            destination,
            value: binary_constant(
                BinaryOp::ShiftArithmeticRight,
                read(Location::Register { slice: low }),
                u64::from(bits - 1),
                bits,
            ),
        }],
    )
}

fn lift_imul(instruction: &Instruction) -> (LiftStatus, Vec<Effect>) {
    let operands = instruction.op_count();
    if !matches!(operands, 2 | 3) {
        return unsupported("implicit double-width IMUL is not modeled");
    }
    let Some(destination @ Location::Register { .. }) = operand_location(instruction, 0) else {
        return unsupported("IMUL destination is not modeled");
    };
    let bits = location_bits(&destination);
    let Some(left) = operand_value(instruction, operands - 2, bits) else {
        return unsupported("IMUL left operand is not modeled");
    };
    let Some(right) = operand_value(instruction, operands - 1, bits) else {
        return unsupported("IMUL right operand is not modeled");
    };
    (
        LiftStatus::Exact,
        arithmetic_effects(
            destination,
            BinaryOp::Multiply,
            left,
            right,
            Some(FlagRule::X86SignedMultiply),
        ),
    )
}

fn lift_cmov(instruction: &Instruction) -> (LiftStatus, Vec<Effect>) {
    let Some(destination @ Location::Register { .. }) = operand_location(instruction, 0) else {
        return unsupported("CMOV destination is not modeled");
    };
    let bits = location_bits(&destination);
    let Some(source) = operand_value(instruction, 1, bits) else {
        return unsupported("CMOV source is not modeled");
    };
    let value = Value::Select {
        condition: SelectCondition::X86 {
            code: format!("{:?}", instruction.condition_code()),
        },
        when_true: Box::new(source),
        when_false: Box::new(read(destination.clone())),
        bits,
    };
    (
        LiftStatus::Exact,
        vec![Effect::Write {
            zero_extend_upper: zero_extends(&destination),
            destination,
            value,
        }],
    )
}

fn lift_setcc(instruction: &Instruction) -> (LiftStatus, Vec<Effect>) {
    let Some(destination) = operand_location(instruction, 0) else {
        return unsupported("SETcc destination is not modeled");
    };
    let bits = location_bits(&destination);
    let condition = instruction.condition_code();
    if bits != 8 || condition == ConditionCode::None {
        return unsupported("SETcc width or condition is not modeled");
    }
    (
        LiftStatus::Exact,
        vec![Effect::Write {
            destination,
            value: Value::Select {
                condition: SelectCondition::X86 {
                    code: format!("{condition:?}"),
                },
                when_true: Box::new(Value::Constant { value: 1, bits }),
                when_false: Box::new(Value::Constant { value: 0, bits }),
                bits,
            },
            zero_extend_upper: false,
        }],
    )
}

fn arithmetic_effects(
    destination: Location,
    op: BinaryOp,
    left: Value,
    right: Value,
    rule: Option<FlagRule>,
) -> Vec<Effect> {
    let bits = location_bits(&destination);
    let Some(rule) = rule else {
        return vec![Effect::Write {
            zero_extend_upper: zero_extends(&destination),
            destination,
            value: binary(op, left, right, bits),
        }];
    };
    vec![
        Effect::Write {
            zero_extend_upper: zero_extends(&destination),
            destination,
            value: binary(op, left.clone(), right.clone(), bits),
        },
        Effect::Flags {
            op,
            rule,
            left,
            right,
            bits,
        },
    ]
}

fn lift_lea(instruction: &Instruction) -> (LiftStatus, Vec<Effect>) {
    if instruction.op_count() != 2 || instruction.op1_kind() != OpKind::Memory {
        return unsupported("lea operands are not modeled");
    }
    let Some(destination @ Location::Register { .. }) = operand_location(instruction, 0) else {
        return unsupported("lea destination is not a general-purpose register");
    };
    let Some(address) = effective_address(instruction, false) else {
        return unsupported("lea address is not modeled");
    };
    let bits = location_bits(&destination);
    (
        LiftStatus::Exact,
        vec![Effect::Write {
            zero_extend_upper: zero_extends(&destination),
            destination,
            value: Value::Address { address, bits },
        }],
    )
}

fn lift_binary(
    instruction: &Instruction,
    op: BinaryOp,
    writes_result: bool,
) -> (LiftStatus, Vec<Effect>) {
    if instruction.op_count() != 2 {
        return unsupported("arithmetic operand count is not modeled");
    }
    let Some(destination) = operand_location(instruction, 0) else {
        return unsupported("arithmetic destination is not modeled");
    };
    let bits = location_bits(&destination);
    let left = Value::Read {
        location: Box::new(destination.clone()),
    };
    let Some(right) = operand_value(instruction, 1, bits) else {
        return unsupported("arithmetic source is not modeled");
    };
    let rule = match op {
        BinaryOp::Add => FlagRule::X86Add,
        BinaryOp::Subtract => FlagRule::X86Subtract,
        BinaryOp::Xor | BinaryOp::And | BinaryOp::Or => FlagRule::X86Logic,
        _ => return unsupported("binary arithmetic flag rule is not modeled"),
    };
    let effects = if writes_result {
        arithmetic_effects(destination, op, left, right, Some(rule))
    } else {
        vec![Effect::Flags {
            op,
            rule,
            left,
            right,
            bits,
        }]
    };
    (LiftStatus::Exact, effects)
}

fn control_target(instruction: &Instruction) -> Option<ControlTarget> {
    if instruction.op_count() != 1 {
        return None;
    }
    if is_near_branch(instruction.op0_kind()) {
        return Some(ControlTarget::Direct {
            address: instruction.near_branch_target(),
        });
    }
    operand_value(instruction, 0, 64).map(|value| ControlTarget::Indirect { value })
}

fn is_near_branch(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
    )
}

fn operand_location(instruction: &Instruction, operand: u32) -> Option<Location> {
    operand_location_with(instruction, operand, effective_address)
}

fn operand_location_with(
    instruction: &Instruction,
    operand: u32,
    address: fn(&Instruction, bool) -> Option<EffectiveAddress>,
) -> Option<Location> {
    match instruction.op_kind(operand) {
        OpKind::Register => register_slice(instruction.op_register(operand))
            .map(|slice| Location::Register { slice }),
        OpKind::Memory => {
            let bits = instruction.memory_size().size().checked_mul(8)?;
            if !matches!(bits, 8 | 16 | 32 | 64) {
                return None;
            }
            Some(Location::Memory {
                address: address(instruction, true)?,
                bits: bits as u16,
            })
        }
        _ => None,
    }
}

fn operand_value(instruction: &Instruction, operand: u32, expected_bits: u16) -> Option<Value> {
    if let Some(location) = operand_location(instruction, operand) {
        return (location_bits(&location) == expected_bits).then(|| read(location));
    }
    operand_immediate(instruction, operand, expected_bits)
}

fn operand_immediate(instruction: &Instruction, operand: u32, expected_bits: u16) -> Option<Value> {
    let (value, bits) = match instruction.op_kind(operand) {
        OpKind::Immediate8 => (u64::from(instruction.immediate8()), 8),
        OpKind::Immediate16 => (u64::from(instruction.immediate16()), 16),
        OpKind::Immediate32 => (u64::from(instruction.immediate32()), 32),
        OpKind::Immediate64 => (instruction.immediate64(), 64),
        OpKind::Immediate8to16 => (instruction.immediate8to16() as u16 as u64, 16),
        OpKind::Immediate8to32 => (instruction.immediate8to32() as u32 as u64, 32),
        OpKind::Immediate8to64 => (instruction.immediate8to64() as u64, 64),
        OpKind::Immediate32to64 => (instruction.immediate32to64() as u64, 64),
        _ => return None,
    };
    if bits != expected_bits {
        return None;
    }
    Some(Value::Constant { value, bits })
}

thread_local! {
    /// Whether the instruction being lifted may address memory by a
    /// displacement alone outside the move forms (IR schema 33). Set only
    /// for the duration of one `lift_decoded` call.
    static DISPLACEMENT_OPERANDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn effective_address(instruction: &Instruction, include_segment: bool) -> Option<EffectiveAddress> {
    decode_address(
        instruction,
        include_segment,
        DISPLACEMENT_OPERANDS.with(std::cell::Cell::get),
    )
}

fn effective_address_with_absolute(
    instruction: &Instruction,
    include_segment: bool,
) -> Option<EffectiveAddress> {
    decode_address(instruction, include_segment, true)
}

fn decode_address(
    instruction: &Instruction,
    include_segment: bool,
    absolute_addresses: bool,
) -> Option<EffectiveAddress> {
    let segment = if include_segment {
        match instruction.segment_prefix() {
            Register::FS => Some("fs".to_owned()),
            Register::GS => Some("gs".to_owned()),
            _ => None,
        }
    } else {
        None
    };
    if instruction.is_ip_rel_memory_operand() {
        return Some(EffectiveAddress::from(EffectiveAddressParts {
            segment,
            linear_bits: None,
            base: None,
            index: None,
            index_signed: false,
            scale: 1,
            displacement: 0,
            address_bits: 64,
            absolute: Some(instruction.ip_rel_memory_address()),
        }));
    }
    let base = match instruction.memory_base() {
        Register::None => None,
        register => Some(register_slice(register)?),
    };
    let index = match instruction.memory_index() {
        Register::None => None,
        register => Some(register_slice(register)?),
    };
    if absolute_addresses && base.is_none() && index.is_none() {
        // iced-x86 reports the decoded address width for a displacement-only
        // operand. In 64-bit mode it has already sign-extended a SIB disp32.
        let (address_bits, absolute) = match instruction.memory_displ_size() {
            4 => (32, u64::from(instruction.memory_displacement32())),
            8 => (64, instruction.memory_displacement64()),
            _ => return None,
        };
        return Some(EffectiveAddress::from(EffectiveAddressParts {
            segment,
            linear_bits: None,
            base: None,
            index: None,
            index_signed: false,
            scale: 1,
            displacement: 0,
            address_bits,
            absolute: Some(absolute),
        }));
    }
    let address_bits = base.as_ref().or(index.as_ref())?.bits;
    Some(EffectiveAddress::from(EffectiveAddressParts {
        segment,
        linear_bits: None,
        base,
        index,
        index_signed: false,
        scale: instruction.memory_index_scale(),
        displacement: instruction.memory_displacement64() as i64,
        address_bits,
        absolute: None,
    }))
}

fn register_slice(register: Register) -> Option<RegisterSlice> {
    let root = match register.full_register() {
        Register::RAX => "rax",
        Register::RCX => "rcx",
        Register::RDX => "rdx",
        Register::RBX => "rbx",
        Register::RSP => "rsp",
        Register::RBP => "rbp",
        Register::RSI => "rsi",
        Register::RDI => "rdi",
        Register::R8 => "r8",
        Register::R9 => "r9",
        Register::R10 => "r10",
        Register::R11 => "r11",
        Register::R12 => "r12",
        Register::R13 => "r13",
        Register::R14 => "r14",
        Register::R15 => "r15",
        _ => return None,
    };
    let bits = register.size().checked_mul(8)? as u8;
    Some(RegisterSlice {
        root: root.into(),
        low_bit: if matches!(
            register,
            Register::AH | Register::CH | Register::DH | Register::BH
        ) {
            8
        } else {
            0
        },
        bits,
    })
}

fn location_bits(location: &Location) -> u16 {
    match location {
        Location::Register { slice } => u16::from(slice.bits),
        Location::Memory { bits, .. } => *bits,
    }
}

fn zero_extends(location: &Location) -> bool {
    matches!(location, Location::Register { slice }
        if slice.bits == 32 && slice.low_bit == 0 && slice.root_bits() == 64)
}

fn unsupported(reason: &str) -> (LiftStatus, Vec<Effect>) {
    (
        LiftStatus::Opaque,
        vec![Effect::Opaque {
            reason: reason.to_owned(),
        }],
    )
}

pub(crate) fn opaque(record: &InstructionRecord, reason: &str) -> InstructionIr {
    InstructionIr {
        address: record.address,
        size: record.size,
        bytes: record.bytes.as_str().into(),
        status: LiftStatus::Opaque,
        effects: vec![Effect::Opaque {
            reason: reason.to_owned(),
        }],
        pe_import: None,
    }
}

/// The bytes of hexadecimal text, or of an instruction record's bytes.
pub(crate) fn decode_hex(hex: impl crate::analysis::HexArg) -> Option<Vec<u8>> {
    hex.decode()
}

// Validate all input, even when only its prefix fits. The lifters can then
// distinguish invalid byte encoding from a valid but oversized instruction.
// An instruction record's bytes are always valid.
pub(crate) fn decode_hex_into(
    hex: impl crate::analysis::HexArg,
    buffer: &mut [u8],
) -> Option<usize> {
    hex.decode_into(buffer)
}

#[cfg(test)]
#[path = "aarch64_ldg_tests.rs"]
mod aarch64_ldg_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mnemonic_names_are_the_lower_case_debug_spellings() {
        for mnemonic in iced_x86::Mnemonic::values() {
            assert_eq!(
                mnemonic_name(mnemonic),
                format!("{mnemonic:?}").to_ascii_lowercase()
            );
        }
    }

    /// The last schema before the x86-64 core semantics.
    const PRE_CORE: u32 = AARCH64_PACKED_FP_IR_SCHEMA_VERSION;

    /// The two `bl` calls of the stripped Cortex-M3 fixture's Thumb entry
    /// (`tests/fixtures/arm32_modes`) are AAPCS32 calls from schema 61;
    /// schema 60 keeps them unsummarized, a call and an opaque effect.
    #[test]
    fn arm32_calls_follow_aapcs32_from_schema_61_only() {
        let image = crate::image::Image::open_snapshot_bytes(
            std::path::Path::new("cortex-m.elf"),
            std::sync::Arc::from(&include_bytes!("../tests/fixtures/arm32_modes/cortex-m.elf")[..]),
        )
        .unwrap();
        let graph = crate::analysis::analyze_function(
            &image,
            0x0800_0010,
            crate::analysis::Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
        )
        .unwrap();
        let calls = |schema| {
            lift_function_for_schema(&graph, schema)
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .filter(|instruction| matches!(instruction.address, 0x0800_001e | 0x0800_0028))
                .map(|instruction| instruction.effects.clone())
                .collect::<Vec<_>>()
        };
        let current = calls(ARM32_INDIRECT_IR_SCHEMA_VERSION);
        assert_eq!(current.len(), 2);
        for (effects, target) in current.iter().zip([0x0800_0038, 0x0800_0040]) {
            assert_eq!(
                effects,
                &[Effect::AbiCall {
                    target: ControlTarget::Direct { address: target },
                    convention: CallConvention::Aapcs32,
                    link_address: None,
                    go_evidence: None,
                }]
            );
        }
        for effects in calls(ARM32_INDIRECT_IR_SCHEMA_VERSION - 1) {
            assert!(
                matches!(
                    effects.as_slice(),
                    [Effect::Call { .. }, Effect::Opaque { .. }]
                ),
                "{effects:?}"
            );
        }
        let aapcs32 = CallConvention::Aapcs32;
        assert_eq!(aapcs32.name(), "aapcs32");
        assert_eq!(
            aapcs32.input_registers(),
            ["arm_r13", "arm_r0", "arm_r1", "arm_r2", "arm_r3"]
        );
        for root in [
            "arm_r4",
            "arm_r9",
            "arm_r11",
            "arm_r13",
            "arm_d8",
            "arm_d15",
            "arm_fpscr",
        ] {
            assert!(aapcs32.preserves_register(root), "{root}");
        }
        for root in [
            "arm_r0",
            "arm_r3",
            "arm_r12",
            "arm_r14",
            "arm_d7",
            "nzcv",
            "arm_fpscr_nzcv",
            "arm_fpscr_status",
        ] {
            assert!(!aapcs32.preserves_register(root), "{root}");
        }
    }

    /// A lifted function holds an effect list per instruction, and every
    /// effect, value and location is as large as its largest variant. A
    /// rarely used variant that grows past these bounds grows the lifted
    /// form of every function: hold its large field out of line instead.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn semantic_types_keep_their_sizes() {
        use std::mem::size_of;
        let sizes = [
            ("EffectiveAddress", size_of::<EffectiveAddress>(), 8),
            ("RegisterSlice", size_of::<RegisterSlice>(), 24),
            ("Location", size_of::<Location>(), 24),
            ("Value", size_of::<Value>(), 48),
            ("Effect", size_of::<Effect>(), 104),
            ("InstructionIr", size_of::<InstructionIr>(), 72),
        ];
        for (name, size, bound) in sizes {
            assert!(size <= bound, "{name} is {size} bytes, over {bound}");
        }
    }

    #[test]
    fn instruction_bytes_read_and_are_stored_as_their_text_whatever_its_length() {
        let longest_in_place = "0".repeat(INLINE_INSTRUCTION_TEXT);
        let fifteen_bytes = "66".repeat(15);
        for text in [
            "",
            "90",
            "488945f8",
            longest_in_place.as_str(),
            fifteen_bytes.as_str(),
            "not hexadecimal: \u{e9}\"",
        ] {
            let bytes = InstructionBytes::from(text);
            assert_eq!(bytes.as_str(), text);
            assert_eq!(bytes.len(), text.len());
            assert!(bytes == text && bytes == *text && bytes == text.to_owned());
            assert_eq!(bytes, InstructionBytes::from(text.to_owned()));
            assert_eq!(
                matches!(bytes.0, InstructionText::Inline { .. }),
                text.len() <= INLINE_INSTRUCTION_TEXT
            );
            assert_eq!(format!("{bytes}"), text);
            assert_eq!(format!("{bytes:?}"), format!("{text:?}"));
            let stored = serde_json::to_string(&bytes).unwrap();
            assert_eq!(stored, serde_json::to_string(text).unwrap());
            assert_eq!(
                serde_json::from_str::<InstructionBytes>(&stored).unwrap(),
                bytes
            );
        }
        assert_eq!(InstructionBytes::default().as_str(), "");
        assert_ne!(InstructionBytes::from("90"), InstructionBytes::from("9000"));
        // Text that ends inside the space held in place does not read the
        // rest of it.
        assert_ne!(InstructionBytes::from("90"), InstructionBytes::from("90\0"));
    }

    #[test]
    fn a_register_name_is_shared_and_reads_as_its_text() {
        let first = RegisterName::new("rax");
        let again = RegisterName::from("rax".to_owned());
        assert!(Arc::ptr_eq(&first.0, &again.0));
        assert_eq!(first, again);
        assert_ne!(first, RegisterName::new("rbx"));
        assert!(first == "rax" && first == *"rax" && first == "rax".to_owned());
        assert!("rax" == first && "rax".to_owned() == first);
        assert_eq!(first.as_str(), "rax");
        assert_eq!(first.len(), 3);
        assert!(RegisterName::new("r10") < RegisterName::new("r9"));
        assert_eq!(format!("{first}"), "rax");
        assert_eq!(format!("{first:?}"), format!("{:?}", "rax"));
        assert_eq!(String::from(&first), "rax");
        // Stored as the text alone, and equal after a round trip.
        let slice = RegisterSlice {
            root: "xmm0".into(),
            low_bit: 0,
            bits: 128,
        };
        let stored = serde_json::to_string(&slice).unwrap();
        assert_eq!(stored, r#"{"root":"xmm0","low_bit":0,"bits":128}"#);
        assert_eq!(
            serde_json::from_str::<RegisterSlice>(&stored).unwrap(),
            slice
        );
        let escaped: RegisterName = serde_json::from_str(r#""a\"b""#).unwrap();
        assert_eq!(escaped.as_str(), "a\"b");
        // A hash table of names answers a `str`.
        let mut seen = std::collections::HashSet::new();
        seen.insert(first.clone());
        assert!(seen.contains("rax") && !seen.contains("rbx"));
        // A name another thread made is equal, though not the same storage.
        let other = std::thread::spawn(|| RegisterName::new("rax"))
            .join()
            .unwrap();
        assert_eq!(other, first);
    }

    fn lift(bytes: &[u8]) -> InstructionIr {
        lift_for_schema(bytes, IR_SCHEMA_VERSION)
    }

    fn lift_for_schema(bytes: &[u8], schema_version: u32) -> InstructionIr {
        let record = InstructionRecord {
            address: 0x1000,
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
        lift_record_for_schema(&record, schema_version)
    }

    #[test]
    fn schema_33_lifts_displacement_only_operands_of_every_integer_instruction() {
        let absolute = |segment: Option<&str>, address: u64| {
            EffectiveAddress::from(EffectiveAddressParts {
                segment: segment.map(str::to_owned),
                linear_bits: None,
                base: None,
                index: None,
                index_signed: false,
                scale: 1,
                displacement: 0,
                address_bits: 64,
                absolute: Some(address),
            })
        };
        // sub rax, fs:[28h] (64 48 2b 04 25 28 00 00 00): the stack
        // protector's check reads FS base + 0x28.
        let check = [0x64, 0x48, 0x2b, 0x04, 0x25, 0x28, 0, 0, 0];
        let ir = lift_for_schema(&check, NATIVE_COVERAGE_IR_SCHEMA_VERSION);
        assert_eq!(ir.status, LiftStatus::Exact);
        let reads_canary = |value: &Value| {
            matches!(value, Value::Read { location } if matches!(location.as_ref(),
                Location::Memory { address, bits: 64 } if *address == absolute(Some("fs"), 0x28)))
        };
        assert!(ir.effects.iter().any(|effect| matches!(effect,
            Effect::Flags { right, .. } if reads_canary(right))));
        // test byte ptr [7FFE02F0h], 2 (f6 04 25 f0 02 fe 7f 02): Windows'
        // shared user data, a sign-extended disp32 address.
        let shared = [0xf6, 0x04, 0x25, 0xf0, 0x02, 0xfe, 0x7f, 0x02];
        let ir = lift_for_schema(&shared, NATIVE_COVERAGE_IR_SCHEMA_VERSION);
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(ir.effects.iter().any(|effect| matches!(effect,
            Effect::Flags { left: Value::Read { location }, .. }
                if matches!(location.as_ref(), Location::Memory { address, bits: 8 }
                    if *address == absolute(None, 0x7ffe_02f0)))));
        // Schema 32 keeps both opaque, as it shipped.
        for bytes in [&check[..], &shared[..]] {
            assert_ne!(
                lift_for_schema(bytes, IR_SCHEMA_VERSION).status,
                LiftStatus::Exact
            );
        }
    }

    #[test]
    fn int_29h_is_a_fast_fail_only_in_a_pe_image() {
        let record = InstructionRecord {
            address: 0x1000,
            size: 2,
            bytes: crate::analysis::RecordBytes::from_hex("cd29").unwrap(),
            text: "int 29h".to_owned(),
            flow: "trap".into(),
            successors: smallvec::SmallVec::new(),
            jump_table: None,
            go_call: None,
            thumb_it: None,
            pe_import: None,
            xbe_kernel_import: None,
        };
        let mut graph = FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: "pe".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: crate::analysis::Limits {
                max_instructions: 8,
                max_blocks: 8,
            },
            status: AnalysisStatus::Partial,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 1,
            blocks: vec![crate::analysis::Block {
                start: 0x1000,
                instructions: vec![record],
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let effects = |graph: &FunctionGraph, schema| {
            lift_function_for_schema(graph, schema).blocks[0].instructions[0]
                .effects
                .clone()
        };
        assert_eq!(
            effects(&graph, NATIVE_COVERAGE_IR_SCHEMA_VERSION),
            [Effect::X86System {
                op: X86SystemOp::FastFail
            }]
        );
        assert_ne!(
            effects(&graph, IR_SCHEMA_VERSION),
            [Effect::X86System {
                op: X86SystemOp::FastFail
            }]
        );
        graph.format = "elf".to_owned();
        assert_ne!(
            effects(&graph, NATIVE_COVERAGE_IR_SCHEMA_VERSION),
            [Effect::X86System {
                op: X86SystemOp::FastFail
            }]
        );
    }

    #[test]
    fn system_calls_follow_the_kernel_the_image_format_names() {
        let graph = |format: &str, bytes: &str| FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: format.to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: crate::analysis::Limits {
                max_instructions: 8,
                max_blocks: 8,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 1,
            blocks: vec![crate::analysis::Block {
                start: 0x1000,
                instructions: vec![InstructionRecord {
                    address: 0x1000,
                    size: 2,
                    bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
                    text: String::new(),
                    flow: "next".into(),
                    successors: smallvec::smallvec![0x1002],
                    jump_table: None,
                    go_call: None,
                    thumb_it: None,
                    pe_import: None,
                    xbe_kernel_import: None,
                }],
                successors: smallvec::smallvec![0x1002],
            }],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let lifted = |format: &str, bytes: &str, schema| {
            let ir = lift_function_for_schema(&graph(format, bytes), schema);
            let instruction = ir.blocks[0].instructions[0].clone();
            (instruction.status, instruction.effects)
        };
        let system = |op| (LiftStatus::Exact, vec![Effect::X86System { op }]);
        let native = NATIVE_COVERAGE_IR_SCHEMA_VERSION;
        assert_eq!(
            lifted("pe", "0f05", native),
            system(X86SystemOp::WindowsSystemCall)
        );
        assert_eq!(
            lifted("pe", "cd2e", native),
            system(X86SystemOp::WindowsSystemCall)
        );
        assert_eq!(
            lifted("elf", "0f05", native),
            system(X86SystemOp::LinuxSystemCall)
        );
        // INT 2Eh is no Linux service; Mach-O has its own kernel convention.
        for (format, bytes) in [("elf", "cd2e"), ("macho", "0f05"), ("macho", "cd2e")] {
            let (_, effects) = lifted(format, bytes, native);
            assert!(
                !effects.iter().any(|effect| matches!(
                    effect,
                    Effect::X86System {
                        op: X86SystemOp::WindowsSystemCall | X86SystemOp::LinuxSystemCall
                    }
                )),
                "{format} {bytes}: {effects:?}"
            );
        }
        // IR schema 32 (sweep v45) keeps its shipped lift.
        for format in ["pe", "elf"] {
            assert_eq!(
                lifted(format, "0f05", IR_SCHEMA_VERSION),
                lifted("macho", "0f05", IR_SCHEMA_VERSION)
            );
        }
    }

    #[test]
    fn implicit_multiply_preserves_width_and_old_schema() {
        for (bytes, bits, signed) in [
            (&[0xf6, 0xe4][..], 8, false),    // mul ah
            (&[0x66, 0xf7, 0xeb], 16, true),  // imul bx
            (&[0xf7, 0xe0], 32, false),       // mul eax
            (&[0x48, 0xf7, 0xea], 64, true),  // imul rdx
            (&[0x48, 0xf7, 0x26], 64, false), // mul [rsi]
        ] {
            let instruction = lift(bytes);
            assert_eq!(instruction.status, LiftStatus::Exact);
            let [
                Effect::X86WideMultiply {
                    multiplier: Value::Read { location },
                    bits: width,
                    signed: is_signed,
                },
            ] = instruction.effects.as_slice()
            else {
                panic!("unexpected effects: {:?}", instruction.effects);
            };
            assert_eq!(
                (*width, *is_signed, location_bits(location)),
                (bits, signed, bits)
            );
            if bits == 8 {
                assert!(matches!(&**location, Location::Register { slice }
                    if slice.root == "rax" && slice.low_bit == 8));
            }
            assert_eq!(
                lift_for_schema(bytes, VECTOR_IR_SCHEMA_VERSION).status,
                LiftStatus::Opaque
            );
        }
    }

    #[test]
    fn only_near_x86_returns_have_the_standard_return_effect() {
        for (bytes, stack_pop_bytes) in [(&[0xc3][..], 0), (&[0xc2, 0x20, 0x00][..], 32)] {
            let instruction = lift(bytes);
            assert_eq!(instruction.status, LiftStatus::Exact);
            assert_eq!(instruction.effects, [Effect::Return { stack_pop_bytes }]);
        }
        for bytes in [&[0xcf][..], &[0x48, 0xcf], &[0xcb], &[0x48, 0x0f, 0x07]] {
            let instruction = lift(bytes);
            assert_eq!(instruction.status, LiftStatus::Opaque, "{bytes:02x?}");
            assert!(matches!(
                instruction.effects.as_slice(),
                [Effect::Opaque { reason }] if reason == "non-near x86 return semantics are not modeled"
            ));
            assert_eq!(
                lift_for_schema(bytes, BITFIELD_IR_SCHEMA_VERSION).effects,
                [Effect::Return { stack_pop_bytes: 0 }],
                "legacy profile at {bytes:02x?}"
            );
        }
    }

    #[test]
    fn displacement_only_x86_mov_keeps_segment_and_address_width() {
        let cases: &[(&[u8], Option<&str>, u8, u64, bool)] = &[
            (
                &[0x64, 0x4c, 0x8b, 0x34, 0x25, 0xf8, 0xff, 0xff, 0xff],
                Some("fs"),
                64,
                u64::MAX - 7,
                false,
            ),
            (
                &[0x64, 0x67, 0x4c, 0x8b, 0x34, 0x25, 0xf8, 0xff, 0xff, 0xff],
                Some("fs"),
                32,
                0xffff_fff8,
                false,
            ),
            (
                &[0x65, 0x48, 0x89, 0x04, 0x25, 0xf0, 0xff, 0xff, 0xff],
                Some("gs"),
                64,
                u64::MAX - 15,
                true,
            ),
            (
                &[0x48, 0xa1, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11],
                None,
                64,
                0x1122_3344_5566_7788,
                false,
            ),
        ];
        for &(bytes, segment, width, absolute, store) in cases {
            let instruction = lift(bytes);
            assert_eq!(instruction.status, LiftStatus::Exact, "{bytes:02x?}");
            let [
                Effect::Write {
                    destination,
                    value: Value::Read { location },
                    ..
                },
            ] = instruction.effects.as_slice()
            else {
                panic!("expected a single transfer, got {:?}", instruction.effects);
            };
            let memory = if store {
                destination
            } else {
                location.as_ref()
            };
            let Location::Memory { address, bits: 64 } = memory else {
                panic!("expected a 64-bit memory operand, got {memory:?}");
            };
            assert_eq!(address.segment.as_deref(), segment);
            assert_eq!(address.address_bits, width);
            assert_eq!(address.absolute, Some(absolute));
            assert!(address.base.is_none() && address.index.is_none());
            assert_eq!(
                lift_for_schema(bytes, RETURN_IR_SCHEMA_VERSION).status,
                LiftStatus::Opaque
            );
        }
    }

    #[test]
    fn x86_divide_lifts_register_and_memory_operands_at_scalar_widths() {
        let cases: &[(&[u8], u16, bool, &str, u8)] = &[
            (&[0xf6, 0xf4], 8, false, "rax", 8),
            (&[0x40, 0xf6, 0xfc], 8, true, "rsp", 0),
            (&[0x66, 0xf7, 0xfa], 16, true, "rdx", 0),
            (&[0xf7, 0xf0], 32, false, "rax", 0),
            (&[0x49, 0xf7, 0xf8], 64, true, "r8", 0),
        ];
        for &(bytes, bits, signed, root, low_bit) in cases {
            let ir = lift(bytes);
            assert_eq!(ir.status, LiftStatus::Exact);
            assert_eq!(
                ir.effects,
                [Effect::X86Divide {
                    divisor: read(Location::Register {
                        slice: RegisterSlice {
                            root: root.into(),
                            low_bit,
                            bits: bits as u8,
                        },
                    }),
                    bits,
                    signed,
                }],
            );
            assert_eq!(
                lift_for_schema(bytes, LEGACY_IR_SCHEMA_VERSION).effects,
                unsupported("instruction semantics are not implemented").1,
            );
        }

        let ir = lift(&[0x64, 0x48, 0xf7, 0x7c, 0x48, 0x10]);
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            ir.effects.as_slice(),
            [Effect::X86Divide { divisor: Value::Read { location }, bits: 64, signed: true }]
                if matches!(location.as_ref(), Location::Memory { address, bits: 64 }
                    if address.segment.as_deref() == Some("fs")
                        && address.base.as_ref().is_some_and(|base| base.root == "rax")
                        && address.index.as_ref().is_some_and(|index| index.root == "rcx")
                        && address.scale == 2 && address.displacement == 16)
        ));
    }

    #[test]
    fn x86_dividend_sign_extension_writes_only_the_high_half() {
        for (bytes, bits) in [
            (&[0x66, 0x99][..], 16_u16),
            (&[0x99], 32),
            (&[0x48, 0x99], 64),
        ] {
            let ir = lift(bytes);
            assert_eq!(ir.status, LiftStatus::Exact);
            assert_eq!(
                ir.effects,
                [Effect::Write {
                    destination: Location::Register {
                        slice: RegisterSlice {
                            root: "rdx".into(),
                            low_bit: 0,
                            bits: bits as u8
                        },
                    },
                    zero_extend_upper: bits == 32,
                    value: binary_constant(
                        BinaryOp::ShiftArithmeticRight,
                        read(Location::Register {
                            slice: RegisterSlice {
                                root: "rax".into(),
                                low_bit: 0,
                                bits: bits as u8
                            },
                        }),
                        u64::from(bits - 1),
                        bits,
                    ),
                }],
            );
            assert_eq!(
                lift_for_schema(bytes, LEGACY_IR_SCHEMA_VERSION).effects,
                unsupported("instruction semantics are not implemented").1,
            );
        }
    }

    #[test]
    fn x86_endbranch_requires_canonical_endbr64_encoding() {
        let bytes = [0xf3, 0x0f, 0x1e, 0xfa];
        let ir = lift(&bytes);
        assert_eq!(ir.status, LiftStatus::Exact);
        assert_eq!(ir.effects, [Effect::X86Endbranch]);
        let legacy = lift_for_schema(&bytes, LEGACY_IR_SCHEMA_VERSION);
        assert_eq!(legacy.status, LiftStatus::Opaque);
        assert_eq!(
            legacy.effects,
            unsupported("instruction semantics are not implemented").1,
        );
        for bytes in [
            &[0x66, 0xf3, 0x0f, 0x1e, 0xfa][..],
            &[0xf3, 0x0f, 0x1e, 0xfb],
            &[0xf3, 0xa4],
        ] {
            let ir = lift_for_schema(bytes, PRE_CORE);
            assert_eq!(ir.status, LiftStatus::Opaque);
            assert_eq!(
                ir.effects,
                lift_for_schema(bytes, LEGACY_IR_SCHEMA_VERSION).effects
            );
        }
        // The core schema still refuses the non-canonical markers, with an
        // opaque effect bounded to no tracked state.
        for bytes in [
            &[0x66, 0xf3, 0x0f, 0x1e, 0xfa][..],
            &[0xf3, 0x0f, 0x1e, 0xfb],
        ] {
            let ir = lift(bytes);
            assert_eq!(ir.status, LiftStatus::Opaque);
            assert!(matches!(
                ir.effects.as_slice(),
                [Effect::BoundedOpaque { registers, segment_bases, flags: false, memory: false, .. }]
                    if registers.is_empty() && segment_bases.is_empty()
            ));
        }
    }

    #[test]
    fn oversized_x86_bytes_preserve_encoding_diagnostics() {
        for (suffix, expected) in [("90", "source byte length does not match instruction record")] {
            let record = InstructionRecord {
                address: 0x1000,
                size: 16,
                bytes: crate::analysis::RecordBytes::from_hex(&("90".repeat(15) + suffix)).unwrap(),
                text: String::new(),
                flow: Default::default(),
                successors: smallvec::SmallVec::new(),
                jump_table: None,
                go_call: None,
                thumb_it: None,
                pe_import: None,
                xbe_kernel_import: None,
            };
            let ir = lift_record(&record);
            assert!(matches!(
                ir.effects.as_slice(),
                [Effect::Opaque { reason }] if reason == expected
            ));
        }
    }

    #[test]
    fn mov_eax_immediate_zero_extends_rax() {
        let ir = lift(&[0xb8, 0x78, 0x56, 0x34, 0x12]);
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            &ir.effects[0],
            Effect::Write {
                destination: Location::Register { slice: RegisterSlice { root, bits: 32, .. } },
                value: Value::Constant { value: 0x12345678, bits: 32 },
                zero_extend_upper: true,
            } if root == "rax"
        ));
    }

    #[test]
    fn rip_relative_lea_keeps_absolute_target() {
        let ir = lift(&[0x48, 0x8d, 0x05, 0x10, 0x00, 0x00, 0x00]);
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            &ir.effects[0],
            Effect::Write {
                value: Value::Address { address, .. },
                ..
            } if address.absolute == Some(0x1017)
        ));
    }

    #[test]
    fn cmp_writes_flags_without_register_assignment() {
        let ir = lift(&[0x48, 0x83, 0xf8, 0x05]); // cmp rax,5
        assert_eq!(ir.status, LiftStatus::Exact);
        assert_eq!(ir.effects.len(), 1);
        assert!(matches!(
            &ir.effects[0],
            Effect::Flags {
                op: BinaryOp::Subtract,
                ..
            }
        ));
    }

    #[test]
    fn setcc_writes_exactly_one_register_or_memory_byte() {
        let cases = [
            (
                &[0x0f, 0x95, 0xc4][..], // setne ah
                "ne",
                Location::Register {
                    slice: RegisterSlice {
                        root: "rax".into(),
                        low_bit: 8,
                        bits: 8,
                    },
                },
            ),
            (
                &[0x41, 0x0f, 0x9c, 0xc1][..], // setl r9b
                "l",
                Location::Register {
                    slice: RegisterSlice {
                        root: "r9".into(),
                        low_bit: 0,
                        bits: 8,
                    },
                },
            ),
            (
                &[0x0f, 0x92, 0x05, 0x03, 0, 0, 0][..], // setb byte ptr [rip+3]
                "b",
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
                        absolute: Some(0x100a),
                    }),
                    bits: 8,
                },
            ),
        ];
        for (bytes, condition, destination) in cases {
            let ir = lift(bytes);
            assert_eq!(ir.status, LiftStatus::Exact);
            assert_eq!(
                ir.effects,
                vec![Effect::Write {
                    destination,
                    value: Value::Select {
                        condition: SelectCondition::X86 {
                            code: condition.into(),
                        },
                        when_true: Box::new(Value::Constant { value: 1, bits: 8 }),
                        when_false: Box::new(Value::Constant { value: 0, bits: 8 }),
                        bits: 8,
                    },
                    zero_extend_upper: false,
                }]
            );
        }
    }

    #[test]
    fn neg_uses_operand_width_and_borrows_only_for_a_nonzero_source() {
        for (bytes, width, extend) in [
            (&[0xf6, 0xdc][..], 8, false),        // neg ah
            (&[0x66, 0xf7, 0x1f][..], 16, false), // neg word ptr [rdi]
            (&[0xf7, 0xd8][..], 32, true),        // neg eax
            (&[0x48, 0xf7, 0xd8][..], 64, false), // neg rax
        ] {
            let ir = lift(bytes);
            assert_eq!(ir.status, LiftStatus::Exact);
            assert!(matches!(
                ir.effects.as_slice(),
                [
                    Effect::Write {
                        destination,
                        value: Value::Binary { op: BinaryOp::Subtract, left, right, bits },
                        zero_extend_upper,
                    },
                    Effect::Flags {
                        op: BinaryOp::Subtract,
                        rule: FlagRule::X86Subtract,
                        left: flag_left,
                        right: flag_right,
                        bits: flag_bits,
                    },
                ] if *bits == width && *flag_bits == width && *zero_extend_upper == extend
                    && location_bits(destination) == width
                    && **left == (Value::Constant { value: 0, bits: width })
                    && **right == read(destination.clone())
                    && left.as_ref() == flag_left && right.as_ref() == flag_right
            ));
        }
    }

    #[test]
    fn not_uses_a_width_limited_mask_and_preserves_flags() {
        for (bytes, width, mask, extend) in [
            (&[0xf6, 0x17][..], 8, 0xff, false),        // not byte ptr [rdi]
            (&[0xf7, 0xd0][..], 32, 0xffff_ffff, true), // not eax
            (&[0x48, 0xf7, 0xd0][..], 64, u64::MAX, false), // not rax
        ] {
            let ir = lift(bytes);
            assert_eq!(ir.status, LiftStatus::Exact);
            assert!(matches!(
                ir.effects.as_slice(),
                [Effect::Write {
                    destination,
                    value: Value::Binary { op: BinaryOp::Xor, left, right, bits },
                    zero_extend_upper,
                }] if *bits == width && *zero_extend_upper == extend
                    && location_bits(destination) == width
                    && **left == read(destination.clone())
                    && **right == (Value::Constant { value: mask, bits: width })
            ));
        }
        for bytes in [
            &[0xf0, 0xf6, 0x17][..], // lock not [rdi]
            &[0xf0, 0xf6, 0x1f],     // lock neg [rdi]
        ] {
            assert_eq!(lift_for_schema(bytes, PRE_CORE).status, LiftStatus::Opaque);
            // The core schema records the prefix and the unlocked semantics.
            let locked = lift(bytes);
            assert_eq!(locked.status, LiftStatus::Exact);
            assert_eq!(locked.effects[0], Effect::X86Lock);
            assert_eq!(locked.effects[1..], lift(&bytes[1..]).effects);
        }
    }

    #[test]
    fn imul_preserves_source_width_and_sets_signed_product_flags() {
        let corpus = lift(&[0x69, 0xc7, 0x07, 0x08, 0x00, 0x00]); // imul eax,edi,2055
        assert_eq!(corpus.status, LiftStatus::Exact);
        assert!(matches!(
            corpus.effects.as_slice(),
            [
                Effect::Write {
                    value: Value::Binary { op: BinaryOp::Multiply, left, right, bits: 32 },
                    zero_extend_upper: true,
                    ..
                },
                Effect::Flags {
                    op: BinaryOp::Multiply,
                    rule: FlagRule::X86SignedMultiply,
                    left: flag_left,
                    right: flag_right,
                    bits: 32,
                },
            ] if **left == *flag_left && **right == *flag_right
                && matches!(left.as_ref(), Value::Read { location }
                    if matches!(location.as_ref(), Location::Register { slice } if slice.root == "rdi"))
                && **right == (Value::Constant { value: 2055, bits: 32 })
        ));
        let negative = lift(&[0x48, 0x6b, 0xc7, 0xff]); // imul rax,rdi,-1
        assert!(matches!(
            negative.effects.as_slice(),
            [
                Effect::Write {
                    zero_extend_upper: false,
                    ..
                },
                Effect::Flags {
                    right: Value::Constant {
                        value: u64::MAX,
                        bits: 64
                    },
                    bits: 64,
                    ..
                },
            ]
        ));
        // IR v11 kept the implicit RDX:RAX result opaque.
        let implicit = lift_for_schema(&[0x48, 0xf7, 0xef], VECTOR_IR_SCHEMA_VERSION);
        assert_eq!(implicit.status, LiftStatus::Opaque);
    }

    #[test]
    fn cmov_selects_pre_instruction_inputs_and_zero_extends_even_when_false() {
        let corpus = lift(&[0x0f, 0x43, 0xc7]); // cmovae eax,edi
        assert_eq!(corpus.status, LiftStatus::Exact);
        assert!(matches!(
            corpus.effects.as_slice(),
            [Effect::Write {
                destination,
                value: Value::Select {
                    condition: SelectCondition::X86 { code },
                    when_true,
                    when_false,
                    bits: 32,
                },
                zero_extend_upper: true,
            }] if code == "ae" && **when_false == read(destination.clone())
                && matches!(when_true.as_ref(), Value::Read { location }
                    if matches!(location.as_ref(), Location::Register { slice } if slice.root == "rdi"))
        ));
        let memory = lift(&[0x66, 0x0f, 0x44, 0x07]); // cmove ax,word [rdi]
        assert!(matches!(
            memory.effects.as_slice(),
            [Effect::Write {
                value: Value::Select { when_true, bits: 16, .. },
                zero_extend_upper: false,
                ..
            }] if matches!(when_true.as_ref(), Value::Read { location }
                if matches!(location.as_ref(), Location::Memory { bits: 16, .. }))
        ));
        let ordinary = lift(&[0x0f, 0x44, 0x07]);
        let ds_override = lift(&[0x3e, 0x0f, 0x44, 0x07]);
        assert_eq!(ordinary.effects, ds_override.effects);
        let fs_override = lift(&[0x64, 0x0f, 0x44, 0x07]);
        assert!(matches!(
            fs_override.effects.as_slice(),
            [Effect::Write { value: Value::Select { when_true, .. }, .. }]
                if matches!(when_true.as_ref(), Value::Read { location }
                    if matches!(location.as_ref(), Location::Memory { address, .. }
                        if address.segment.as_deref() == Some("fs")))
        ));
    }

    #[test]
    fn wide_immediate_count_preserves_flags_at_masked_zero() {
        let ir = lift(&[0xc1, 0xe0, 0x20]); // shl eax,32
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            ir.effects.as_slice(),
            [Effect::Write {
                value: Value::Binary { op: BinaryOp::X86ShiftLeft, right, bits: 32, .. },
                zero_extend_upper: true,
                ..
            }] if matches!(right.as_ref(), Value::Constant { value: 32, bits: 8 })
        ));
        let ir = lift(&[0x48, 0xc1, 0xe0, 0x20]); // shl rax,32
        assert!(matches!(
            ir.effects.as_slice(),
            [
                Effect::Write { .. },
                Effect::Flags {
                    rule: FlagRule::X86Shift,
                    bits: 64,
                    ..
                }
            ]
        ));
    }

    #[test]
    fn bmi2_shift_reads_memory_and_full_width_count_without_writing_flags() {
        let ir = lift(&[0xc4, 0xe2, 0xf9, 0xf7, 0x0e]); // shlx rcx,[rsi],rax
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            ir.effects.as_slice(),
            [Effect::Write {
                destination: Location::Register { slice: RegisterSlice { root, bits: 64, .. } },
                value: Value::Binary { op: BinaryOp::X86ShiftLeft, left, right, bits: 64 },
                zero_extend_upper: false,
            }] if root == "rcx"
                && matches!(left.as_ref(), Value::Read { location }
                    if matches!(location.as_ref(), Location::Memory { bits: 64, .. }))
                && matches!(right.as_ref(), Value::Read { location }
                    if matches!(location.as_ref(), Location::Register { slice } if slice.root == "rax" && slice.bits == 64))
        ));
    }

    #[test]
    fn decrement_preserves_carry_and_rejects_locked_memory_forms() {
        let ir = lift(&[0xfe, 0xcc]); // dec ah
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            ir.effects.as_slice(),
            [
                Effect::Write {
                    destination: Location::Register { slice: RegisterSlice { root, low_bit: 8, bits: 8 } },
                    zero_extend_upper: false,
                    ..
                },
                Effect::Flags { op: BinaryOp::Subtract, rule: FlagRule::X86Decrement, bits: 8, .. },
            ] if root == "rax"
        ));
        let locked = [0xf0, 0x48, 0xff, 0x08]; // lock dec qword [rax]
        assert_eq!(
            lift_for_schema(&locked, PRE_CORE).status,
            LiftStatus::Opaque
        );
        let ir = lift(&locked);
        assert_eq!(ir.status, LiftStatus::Exact);
        assert_eq!(ir.effects[0], Effect::X86Lock);
        assert_eq!(ir.effects[1..], lift(&locked[1..]).effects);
    }

    #[test]
    fn variable_count_memory_shift_remains_opaque() {
        assert_eq!(lift(&[0xd3, 0x20]).status, LiftStatus::Opaque); // shl dword [rax],cl
    }

    #[test]
    fn segment_push_is_opaque() {
        let ir = lift_for_schema(&[0x0f, 0xa0], PRE_CORE); // push fs
        assert_eq!(ir.status, LiftStatus::Opaque);
        assert!(matches!(&ir.effects[0], Effect::Opaque { .. }));
        // The core schema keeps it opaque but bounds what it can write.
        let ir = lift(&[0x0f, 0xa0]);
        assert_eq!(ir.status, LiftStatus::Opaque);
        assert!(matches!(
            ir.effects.as_slice(),
            [Effect::BoundedOpaque { registers, segment_bases, flags: false, memory: true, .. }]
                if registers.as_slice() == ["rsp"] && segment_bases.is_empty()
        ));
    }

    #[test]
    fn push_rsp_stores_the_original_pointer_below_the_stack_top() {
        let ir = lift(&[0x54]);
        assert_eq!(ir.status, LiftStatus::Exact);
        assert_eq!(ir.effects.len(), 2);
        let rsp = Location::Register {
            slice: stack_pointer(),
        };
        assert!(matches!(
            &ir.effects[0],
            Effect::Write { destination, value, zero_extend_upper: false }
                if destination == &stack_memory(64, -8) && value == &read(rsp.clone())
        ));
        assert!(matches!(
            &ir.effects[1],
            Effect::Write { destination, value, zero_extend_upper: false }
                if destination == &rsp && value == &binary_constant(BinaryOp::Subtract, read(rsp.clone()), 8, 64)
        ));
    }

    #[test]
    fn push_imm8_sign_extends_to_the_stack_operand_width() {
        for (bytes, bits, value) in [
            (&[0x6a, 0xff][..], 64, u64::MAX),
            (&[0x66, 0x6a, 0xff][..], 16, u64::from(u16::MAX)),
        ] {
            let ir = lift(bytes);
            assert_eq!(ir.status, LiftStatus::Exact);
            assert!(matches!(
                &ir.effects[0],
                Effect::Write { destination, value: literal, .. }
                    if destination == &stack_memory(bits, -i64::from(bits / 8))
                        && literal == &Value::Constant { value, bits }
            ));
        }
    }

    #[test]
    fn pop_memory_uses_post_increment_base_and_old_stack_value() {
        let ir = lift(&[0x67, 0x8f, 0x44, 0x24, 0x10]); // pop qword [esp+0x10]
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            &ir.effects[1],
            Effect::Write {
                destination: Location::Memory { address, bits: 64 },
                value,
                ..
            } if matches!(
                &**address,
                EffectiveAddressParts {
                    base: Some(RegisterSlice { root, bits: 32, .. }),
                    displacement: 0x18,
                    address_bits: 32,
                    ..
                } if root == "rsp"
            ) && value == &read(stack_memory(64, 0))
        ));
    }

    #[test]
    fn pop_rsp_replaces_the_entire_stack_pointer() {
        let ir = lift(&[0x5c]);
        assert_eq!(ir.status, LiftStatus::Exact);
        assert_eq!(ir.effects.len(), 1);
        assert!(matches!(
            &ir.effects[0],
            Effect::Write { destination: Location::Register { slice }, value, .. }
                if slice == &stack_pointer() && value == &read(stack_memory(64, 0))
        ));
        assert_eq!(lift(&[0x66, 0x5c]).status, LiftStatus::Opaque); // pop sp
    }

    #[test]
    fn movzx_keeps_the_high_byte_source_and_clears_the_destination_upper_half() {
        let ir = lift(&[0x0f, 0xb6, 0xcc]); // movzx ecx,ah
        assert_eq!(ir.status, LiftStatus::Exact);
        let source = Location::Register {
            slice: RegisterSlice {
                root: "rax".into(),
                low_bit: 8,
                bits: 8,
            },
        };
        assert!(matches!(
            &ir.effects[0],
            Effect::Write {
                destination: Location::Register { slice: RegisterSlice { root, bits: 32, .. } },
                value,
                zero_extend_upper: true,
            } if root == "rcx" && value == &binary_constant(BinaryOp::And, read(source), 0xff, 32)
        ));
    }

    #[test]
    fn movsxd_reads_a_dword_and_extends_its_sign_at_destination_width() {
        let ir = lift(&[0x48, 0x63, 0x00]); // movsxd rax,dword [rax]
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            &ir.effects[0],
            Effect::Write {
                destination: Location::Register { slice: RegisterSlice { root, bits: 64, .. } },
                value: Value::Binary { op: BinaryOp::Subtract, left, right, bits: 64 },
                zero_extend_upper: false,
            } if root == "rax"
                && matches!(right.as_ref(), Value::Constant { value: 0x80000000, bits: 64 })
                && matches!(left.as_ref(), Value::Binary { op: BinaryOp::Xor, left, right, bits: 64 }
                    if matches!(right.as_ref(), Value::Constant { value: 0x80000000, bits: 64 })
                        && matches!(left.as_ref(), Value::Read { location }
                            if matches!(location.as_ref(), Location::Memory { bits: 32, .. })))
        ));
    }

    #[test]
    fn high_byte_register_write_preserves_other_bits() {
        let ir = lift(&[0xb4, 0x12]); // mov ah,0x12
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            &ir.effects[0],
            Effect::Write {
                destination: Location::Register { slice: RegisterSlice { root, low_bit: 8, bits: 8 } },
                zero_extend_upper: false,
                ..
            } if root == "rax"
        ));
    }

    #[test]
    fn memory_store_keeps_address_and_source_register() {
        let ir = lift(&[0x48, 0x89, 0x58, 0x08]); // mov [rax+8],rbx
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            &ir.effects[0],
            Effect::Write {
                destination: Location::Memory { address, bits: 64 },
                value: Value::Read { location },
                ..
            } if matches!(
                &**address,
                EffectiveAddressParts { base: Some(RegisterSlice { root, .. }), displacement: 8, address_bits: 64, .. }
                    if root == "rax"
            ) && matches!(location.as_ref(), Location::Register { slice: RegisterSlice { root, .. } } if root == "rbx")
        ));
    }

    #[test]
    fn sign_extended_immediate_is_preserved() {
        let ir = lift(&[0x48, 0x83, 0xc0, 0xff]); // add rax,-1
        assert_eq!(ir.status, LiftStatus::Exact);
        assert!(matches!(
            &ir.effects[0],
            Effect::Write { value: Value::Binary { right, .. }, .. }
                if matches!(right.as_ref(), Value::Constant { value: u64::MAX, bits: 64 })
        ));
    }

    #[test]
    fn direct_call_retains_target_and_unknown_side_effects() {
        let ir = lift(&[0xe8, 0, 0, 0, 0]);
        assert_eq!(ir.status, LiftStatus::Partial);
        assert!(matches!(
            &ir.effects[0],
            Effect::Call {
                target: ControlTarget::Direct { address: 0x1005 }
            }
        ));
        assert!(matches!(&ir.effects[1], Effect::Opaque { .. }));
    }

    #[test]
    fn inferred_abi_leaves_call_to_next_instruction_unmodeled() {
        let mut get_pc = lift(&[0xe8, 0, 0, 0, 0]);
        summarize_call(
            &mut get_pc,
            CallConvention::SysvAmd64,
            None,
            IR_SCHEMA_VERSION,
        );
        assert!(matches!(
            get_pc.effects.as_slice(),
            [Effect::Call { .. }, Effect::Opaque { .. }]
        ));

        let mut call = lift(&[0xe8, 5, 0, 0, 0]);
        summarize_call(
            &mut call,
            CallConvention::MicrosoftX64,
            None,
            IR_SCHEMA_VERSION,
        );
        assert_eq!(call.status, LiftStatus::Partial);
        assert_eq!(
            call.effects,
            [Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x100a },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            }]
        );
    }

    /// From the native schema, runtime table rows decide a Go call's
    /// convention; the legacy schemas keep `go_unresolved`.
    #[test]
    fn go_abi_evidence_decides_conventions_in_the_native_schema() {
        use crate::analysis::{GoAbiEvidence, GoFunctionRow};
        use crate::go_pclntab::GoPclnLayout;
        let row = |address: u64| GoFunctionRow {
            address,
            table_entry_file_offset: 0,
            function_id: 0,
            function_id_file_offset: 0,
            function_flags: 0,
            function_flags_file_offset: 0,
            name: None,
        };
        let evidence = |abi: GoAbiEvidence| GoCallEvidence {
            layout: GoPclnLayout::Go120,
            caller_entry: 0x1000,
            caller_table_entry_file_offset: 0,
            callee: None,
            stack_callee: None,
            abi: Some(Box::new(abi)),
        };
        // call 0x100a (e8 05 00 00 00 at 0x1000).
        let target = Some(row(0x100a));
        let cases = [
            (
                GoAbiEvidence {
                    morestack_callee: target.clone(),
                    ..GoAbiEvidence::default()
                },
                CallConvention::GoMorestackAmd64,
            ),
            (
                GoAbiEvidence {
                    write_barrier_callee: target.clone(),
                    ..GoAbiEvidence::default()
                },
                CallConvention::GoWriteBarrierAmd64,
            ),
            (
                GoAbiEvidence {
                    compiled_callee: target.clone(),
                    compiled_caller: Some(row(0x1000)),
                    ..GoAbiEvidence::default()
                },
                CallConvention::GoInternalAmd64,
            ),
            (
                // A compiled callee row without the compiled caller row
                // that makes the call `ABIInternal` decides nothing.
                GoAbiEvidence {
                    compiled_callee: target.clone(),
                    ..GoAbiEvidence::default()
                },
                CallConvention::GoUnresolved,
            ),
            (
                GoAbiEvidence {
                    abi_internal_assembly_callee: target.clone(),
                    ..GoAbiEvidence::default()
                },
                CallConvention::GoInternalAmd64,
            ),
            (
                // A row for another address decides nothing.
                GoAbiEvidence {
                    compiled_callee: Some(row(0x2000)),
                    ..GoAbiEvidence::default()
                },
                CallConvention::GoUnresolved,
            ),
            (
                // A compiled caller decides indirect calls only.
                GoAbiEvidence {
                    compiled_caller: Some(row(0x1000)),
                    ..GoAbiEvidence::default()
                },
                CallConvention::GoUnresolved,
            ),
        ];
        let convention = |bytes: &[u8], go: &GoCallEvidence, schema: u32| {
            let mut call = lift(bytes);
            summarize_call(&mut call, CallConvention::SysvAmd64, Some(go), schema);
            match call.effects.as_slice() {
                [Effect::AbiCall { convention, .. }] => *convention,
                other => panic!("not summarized: {other:?}"),
            }
        };
        for (abi, expected) in cases {
            let go = evidence(abi);
            let direct = [0xe8, 5, 0, 0, 0];
            assert_eq!(
                convention(&direct, &go, NATIVE_COVERAGE_IR_SCHEMA_VERSION),
                expected
            );
            assert_eq!(
                convention(&direct, &go, X86_CORE_IR_SCHEMA_VERSION),
                CallConvention::GoUnresolved
            );
        }
        // call rax from a compiled Go caller.
        let go = evidence(GoAbiEvidence {
            compiled_caller: Some(row(0x1000)),
            ..GoAbiEvidence::default()
        });
        assert_eq!(
            convention(&[0xff, 0xd0], &go, NATIVE_COVERAGE_IR_SCHEMA_VERSION),
            CallConvention::GoInternalAmd64
        );
    }

    /// The register contracts the Go runtime documents for its stack growth
    /// entry (`gogo` restores SP, BP/R29, LR on arm64 from the R3 copy, the
    /// closure context and g) and for `gcWriteBarrier` (result in R11 on
    /// amd64, in R25 on arm64 with R27 clobbered; no other general register
    /// changes).
    #[test]
    fn go_runtime_call_contracts_preserve_their_documented_registers() {
        let arm_barrier = CallConvention::GoWriteBarrierArm64;
        for number in 0..=29 {
            let root = format!("x{number}");
            assert_eq!(
                arm_barrier.preserves_register(&root),
                number != 25 && number != 27,
                "{root}"
            );
        }
        for root in ["x30", "v0", "nzcv", "x31", "x255"] {
            assert!(!arm_barrier.preserves_register(root), "{root}");
        }
        assert!(arm_barrier.preserves_register("sp"));
        let amd_barrier = CallConvention::GoWriteBarrierAmd64;
        for root in [
            "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r15",
        ] {
            assert!(amd_barrier.preserves_register(root), "{root}");
        }
        for root in ["r11", "xmm0", "flags"] {
            assert!(!amd_barrier.preserves_register(root), "{root}");
        }
        let arm_grow = CallConvention::GoMorestackArm64;
        for root in ["sp", "x26", "x28", "x29", "x30"] {
            assert!(arm_grow.preserves_register(root), "{root}");
        }
        for root in ["x0", "x3", "x16", "x25", "v0"] {
            assert!(!arm_grow.preserves_register(root), "{root}");
        }
        let amd_grow = CallConvention::GoMorestackAmd64;
        for root in ["rsp", "rbp", "rdx", "r14"] {
            assert!(amd_grow.preserves_register(root), "{root}");
        }
        for root in ["rax", "rbx", "rcx", "r11"] {
            assert!(!amd_grow.preserves_register(root), "{root}");
        }
    }

    #[test]
    fn x86_64_lift_coverage_counts_each_mnemonic_by_status() {
        use crate::analysis::{Block, Limits};

        let record = |address: u64, bytes: &[u8]| InstructionRecord {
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
        let graph = |architecture: &str| FunctionGraph {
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
            instruction_count: 8,
            blocks: vec![Block {
                start: 0x1000,
                instructions: vec![
                    record(0x1000, &[0x11, 0xd8]),       // adc eax, ebx
                    record(0x1002, &[0x11, 0xd8]),       // adc eax, ebx
                    record(0x1004, &[0xd9, 0xe8]),       // fld1
                    record(0x1006, &[0xe8, 0, 1, 0, 0]), // call
                    record(0x100b, &[0x66, 0xc9]),       // leave with a 16-bit operand
                    record(0x100d, &[0xc9]),             // leave
                    record(0x100e, &[0xc3, 0x90]),       // two instructions in one record
                    record(0x1010, &[0xc3]),             // ret
                ],
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let row = |mnemonic: &str, exact, partial, opaque| MnemonicLiftCoverage {
            mnemonic: mnemonic.to_owned(),
            exact,
            partial,
            opaque,
        };
        let ir = lift_function(&graph("x86_64"));
        assert_eq!(
            ir.lift_coverage,
            [
                row("(undecoded)", 0, 0, 1),
                row("adc", 2, 0, 0),
                row("call", 0, 1, 0),
                row("fld1", 0, 0, 1),
                row("leave", 1, 0, 1),
                row("ret", 1, 0, 0),
            ]
        );
        let total = |count: fn(&MnemonicLiftCoverage) -> usize| -> usize {
            ir.lift_coverage.iter().map(count).sum()
        };
        assert_eq!(
            (
                total(|row| row.exact),
                total(|row| row.partial),
                total(|row| row.opaque)
            ),
            (ir.exact_count, ir.partial_count, ir.opaque_count)
        );
        assert_eq!(
            (ir.exact_count, ir.partial_count, ir.opaque_count),
            (4, 1, 3)
        );
        let merged = merge_lift_coverage(ir.lift_coverage.iter().chain(&ir.lift_coverage));
        assert_eq!(merged[4], row("leave", 2, 0, 2));
        assert_eq!(merged.len(), 6);
        // The counts survive serialization and are absent from older schemas,
        // whose stored bytes must not change.
        let json = serde_json::to_string(&ir).unwrap();
        let restored: FunctionIr = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.lift_coverage, ir.lift_coverage);
        let older = lift_function_for_schema(&graph("x86_64"), PRE_CORE);
        assert!(older.lift_coverage.is_empty());
        assert!(
            !serde_json::to_string(&older)
                .unwrap()
                .contains("lift_coverage")
        );
        assert!(lift_function(&graph("i386")).lift_coverage.is_empty());
    }
    /// P2-L1: a record whose hexadecimal text holds more bytes than an
    /// instruction can have is refused, so no caller slices past its buffer.
    #[test]
    fn hex_longer_than_the_buffer_is_refused() {
        // decode_hex_into reports the full length so the lifters can tell
        // an oversized instruction from bad hex; the scans must check it.
        let mut bytes = [0; 15];
        assert_eq!(decode_hex_into(&"90".repeat(16), &mut bytes), Some(16));
        let mut record = InstructionRecord {
            address: 0x1000,
            size: 16,
            bytes: crate::analysis::RecordBytes::from_hex(&format!("660f5ac1{}", "90".repeat(12)))
                .unwrap(),
            text: String::new(),
            flow: "next".into(),
            successors: smallvec::smallvec![0x1010],
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        };
        let graph = |record: &InstructionRecord| FunctionGraph {
            schema_version: 1,
            stage: String::new(),
            format: "pe".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: crate::analysis::Limits {
                max_instructions: 16,
                max_blocks: 4,
            },
            status: crate::analysis::AnalysisStatus::Partial,
            boundary_confidence: crate::analysis::BoundaryConfidence::Verified,
            instruction_count: 1,
            blocks: vec![crate::analysis::Block {
                start: 0x1000,
                instructions: vec![record.clone()],
                successors: record.successors.clone(),
            }],
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        // Neither scan indexes its 15-byte buffer with the stated length.
        assert!(!graph_has_x86_packed_convert(&graph(&record)));
        assert!(!graph_has_x86_xmm_argument_write(&graph(&record)));
        record.bytes =
            crate::analysis::RecordBytes::from_hex(&format!("c4e37916c0{}", "90".repeat(11)))
                .unwrap();
        assert!(!graph_has_x86_vex_extract(&graph(&record)));
    }
}

#[cfg(test)]
pub(crate) mod linux_exit_tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, Limits};
    use crate::decompile::pipeline::{Context, run};
    use crate::decompile::profile;

    const ENTRY: u64 = 0x1000;
    const SVC: u64 = 0x1004;

    /// `mov w8, #94; svc #0`, bionic's `_exit`, in an ELF AArch64 graph
    /// that ends at the `svc`: with the evidence of the analyzer of sweep
    /// v180 (`marked`), or as every earlier analyzer ended it, a trap with an
    /// unknown continuation.
    pub(crate) fn graph(marked: bool) -> FunctionGraph {
        let record =
            |address: u64, word: u32, flow: &'static str, next: &[u64]| InstructionRecord {
                address,
                size: 4,
                bytes: crate::analysis::RecordBytes::new(&word.to_le_bytes()),
                text: String::new(),
                flow: flow.into(),
                successors: next.iter().copied().collect(),
                jump_table: None,
                go_call: None,
                thumb_it: None,
                pe_import: None,
                xbe_kernel_import: None,
            };
        FunctionGraph {
            schema_version: crate::analysis::AARCH64_LITERAL_LOAD_SCHEMA,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: ENTRY,
            limits: Limits {
                max_instructions: 8,
                max_blocks: 8,
            },
            status: if marked {
                AnalysisStatus::Complete
            } else {
                AnalysisStatus::Partial
            },
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 2,
            blocks: vec![Block {
                start: ENTRY,
                instructions: vec![
                    record(ENTRY, 0x5280_0bc8, "next", &[SVC]),
                    record(SVC, 0xd400_0001, "trap", &[]),
                ],
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: vec![if marked {
                format!(
                    "{}0x{SVC:x}: X8 is 94, exit_group, which does not return",
                    crate::analysis::LINUX_EXIT_WARNING_PREFIX
                )
            } else {
                format!("interrupt or exception at 0x{SVC:x}")
            }],
        }
    }

    fn svc_name(ir: &FunctionIr) -> String {
        ir.blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|instruction| instruction.address == SVC)
            .flat_map(|instruction| &instruction.effects)
            .find_map(|effect| match effect {
                Effect::Aarch64System { name, .. } => Some(name.clone()),
                _ => None,
            })
            .expect("the svc lifts to a system call")
    }

    #[test]
    fn only_the_exit_layer_lifts_a_marked_exit_call_by_its_name() {
        let now = profile::current();
        let before = profile::before_linux_exit();
        let marked = graph(true);
        let unmarked = graph(false);
        assert_eq!(
            svc_name(&lift_function_for_profile(&marked, now)),
            "linux_exit_group"
        );
        assert_eq!(svc_name(&lift_function_for_profile(&marked, before)), "svc");
        // A graph of an earlier analyzer keeps its lift under the layer.
        assert_eq!(svc_name(&lift_function_for_profile(&unmarked, now)), "svc");
        assert!(!graph_has_linux_exit(&unmarked, now.ir_schema));
        assert!(graph_has_linux_exit(&marked, now.ir_schema));
        // So does a marked call that is not `svc #0`, or has a successor,
        // or is not in an ELF image.
        let mut other = graph(true);
        other.blocks[0].instructions[1].bytes =
            crate::analysis::RecordBytes::new(&0xd400_0021_u32.to_le_bytes());
        assert!(!graph_has_linux_exit(&other, now.ir_schema));
        let mut continues = graph(true);
        continues.blocks[0].instructions[1].successors.push(SVC + 4);
        assert!(!graph_has_linux_exit(&continues, now.ir_schema));
        let mut macho = graph(true);
        macho.format = "macho".to_owned();
        assert!(!graph_has_linux_exit(&macho, now.ir_schema));
        // Each name of the evidence lifts as its own call.
        for (number, name) in [(93, "exit"), (139, "rt_sigreturn")] {
            let mut renamed = graph(true);
            renamed.warnings = vec![format!(
                "{}0x{SVC:x}: X8 is {number}, {name}, which does not return",
                crate::analysis::LINUX_EXIT_WARNING_PREFIX
            )];
            assert_eq!(
                svc_name(&lift_function_for_profile(&renamed, now)),
                format!("linux_{name}")
            );
        }
        // The call still passes the number in X8 and its arguments.
        for name in ["linux_exit", "linux_exit_group", "linux_rt_sigreturn"] {
            assert!(is_linux_exit_call(name));
            assert_eq!(
                Aarch64SystemOp::SupervisorCall.call_arguments(name),
                Aarch64SystemOp::SupervisorCall.call_arguments("svc")
            );
        }
        assert!(!is_linux_exit_call("svc"));
    }

    /// Under the layer the `exit_group` call ends the function as a call
    /// that does not return; before it, the end is an unknown continuation.
    #[test]
    fn a_linux_exit_call_prints_as_a_call_that_does_not_return() {
        let marked = graph(true);
        let before = run(&marked, &Context::for_profile(profile::before_linux_exit()));
        let after = run(&marked, &Context::current());
        assert!(after.profile.has_linux_exit());
        assert!(!before.profile.has_linux_exit());
        let (before, after) = (before.decompilation.text(), after.decompilation.text());
        assert!(before.contains("__unknown_continuation()"), "{before}");
        assert!(after.contains("__linux_exit_group_0x0("), "{after}");
        assert!(after.contains("__trap();"), "{after}");
        assert!(!after.contains("__unknown_continuation"), "{after}");
        // An earlier analyzer's graph prints as it did.
        let unmarked = graph(false);
        assert_eq!(
            run(&unmarked, &Context::current()).decompilation.text(),
            run(
                &unmarked,
                &Context::for_profile(profile::before_linux_exit())
            )
            .decompilation
            .text()
        );
    }
}

#[cfg(test)]
mod oversized_record_tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, Limits};

    /// A PE32+ x86-64 graph of one record with `bytes` (hex).
    fn graph(bytes: &str) -> FunctionGraph {
        FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: "pe".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 8,
                max_blocks: 8,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 1,
            blocks: vec![Block {
                start: 0x1000,
                instructions: vec![InstructionRecord {
                    address: 0x1000,
                    size: (bytes.len() / 2) as u32,
                    bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
                    text: String::new(),
                    flow: "next".into(),
                    successors: smallvec::smallvec![0x1000 + bytes.len() as u64 / 2],
                    jump_table: None,
                    go_call: None,
                    thumb_it: None,
                    pe_import: None,
                    xbe_kernel_import: None,
                }],
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn a_stored_record_longer_than_an_instruction_selects_nothing() {
        // Finding 2-L1: sixteen bytes in a record of a stored or tampered
        // graph indexed a fifteen-byte buffer by sixteen and panicked.
        // `cvtps2pd xmm0, xmm1` (0f 5a c1) padded to sixteen bytes.
        let long = format!("0f5ac1{}", "90".repeat(13));
        assert_eq!(long.len(), 32);
        assert!(!graph_has_x86_packed_convert(&graph(&long)));
        assert!(!graph_has_x86_xmm_argument_write(&graph(&long)));
        // The instruction itself still selects both.
        assert!(graph_has_x86_packed_convert(&graph("0f5ac1")));
        assert!(graph_has_x86_xmm_argument_write(&graph("0f5ac1")));
    }
}

#[cfg(test)]
pub(crate) mod darwin_exit_tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, Limits};
    use crate::decompile::pipeline::{Context, run};
    use crate::decompile::profile;

    const ENTRY: u64 = 0x1000;
    const SVC: u64 = 0x1004;

    /// `mov x16, #1; svc #0x80`, Libsyscall's `__exit`, in a Mach-O arm64
    /// graph that ends at the `svc`: with the evidence of the analyzer of
    /// sweep v150 (`marked`), or as every earlier analyzer ended it, a
    /// trap with an unknown continuation.
    pub(crate) fn graph(marked: bool) -> FunctionGraph {
        let record =
            |address: u64, word: u32, flow: &'static str, next: &[u64]| InstructionRecord {
                address,
                size: 4,
                bytes: crate::analysis::RecordBytes::new(&word.to_le_bytes()),
                text: String::new(),
                flow: flow.into(),
                successors: next.iter().copied().collect(),
                jump_table: None,
                go_call: None,
                thumb_it: None,
                pe_import: None,
                xbe_kernel_import: None,
            };
        FunctionGraph {
            schema_version: crate::analysis::AARCH64_LITERAL_LOAD_SCHEMA,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: "macho".to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: ENTRY,
            limits: Limits {
                max_instructions: 8,
                max_blocks: 8,
            },
            status: if marked {
                AnalysisStatus::Complete
            } else {
                AnalysisStatus::Partial
            },
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 2,
            blocks: vec![Block {
                start: ENTRY,
                instructions: vec![
                    record(ENTRY, 0xd280_0030, "next", &[SVC]),
                    record(SVC, 0xd400_1001, "trap", &[]),
                ],
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: vec![if marked {
                format!(
                    "{}0x{SVC:x}: X16 is 1, exit, which does not return",
                    crate::analysis::DARWIN_EXIT_WARNING_PREFIX
                )
            } else {
                format!("interrupt or exception at 0x{SVC:x}")
            }],
        }
    }

    fn svc_name(ir: &FunctionIr) -> String {
        ir.blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|instruction| instruction.address == SVC)
            .flat_map(|instruction| &instruction.effects)
            .find_map(|effect| match effect {
                Effect::Aarch64System { name, .. } => Some(name.clone()),
                _ => None,
            })
            .expect("the svc lifts to a system call")
    }

    #[test]
    fn only_the_exit_layer_lifts_a_marked_exit_call_as_darwin_exit() {
        let now = profile::current();
        let before = profile::before_darwin_exit();
        let marked = graph(true);
        let unmarked = graph(false);
        assert_eq!(
            svc_name(&lift_function_for_profile(&marked, now)),
            "darwin_exit"
        );
        assert_eq!(
            svc_name(&lift_function_for_profile(&marked, before)),
            "darwin_svc"
        );
        // A graph of an earlier analyzer keeps its lift under the layer.
        assert_eq!(
            svc_name(&lift_function_for_profile(&unmarked, now)),
            "darwin_svc"
        );
        assert!(!graph_has_darwin_exit(&unmarked, now.ir_schema));
        // So does a marked call that is not `svc #0x80`, or has a successor.
        let mut other = graph(true);
        other.blocks[0].instructions[1].bytes =
            crate::analysis::RecordBytes::new(&0xd400_0001_u32.to_le_bytes());
        assert!(!graph_has_darwin_exit(&other, now.ir_schema));
        let mut continues = graph(true);
        continues.blocks[0].instructions[1].successors.push(SVC + 4);
        assert!(!graph_has_darwin_exit(&continues, now.ir_schema));
        // The call still passes the number in X16 and its arguments.
        assert_eq!(
            Aarch64SystemOp::SupervisorCall.call_arguments("darwin_exit"),
            Aarch64SystemOp::SupervisorCall.call_arguments("darwin_svc")
        );
    }

    /// Under the layer the `exit` call ends the function as a call that
    /// does not return; before it, the end is an unknown continuation.
    #[test]
    fn an_exit_call_prints_as_a_call_that_does_not_return() {
        let marked = graph(true);
        let before = run(
            &marked,
            &Context::for_profile(profile::before_darwin_exit()),
        );
        let after = run(&marked, &Context::current());
        assert!(after.profile.has_darwin_exit());
        assert!(!before.profile.has_darwin_exit());
        let (before, after) = (before.decompilation.text(), after.decompilation.text());
        assert!(before.contains("__unknown_continuation()"), "{before}");
        assert!(after.contains("__darwin_exit_0x80("), "{after}");
        assert!(after.contains("__trap();"), "{after}");
        assert!(!after.contains("__unknown_continuation"), "{after}");
        // An earlier analyzer's graph prints as it did.
        let unmarked = graph(false);
        assert_eq!(
            run(&unmarked, &Context::current()).decompilation.text(),
            run(
                &unmarked,
                &Context::for_profile(profile::before_darwin_exit())
            )
            .decompilation
            .text()
        );
    }
}

#[cfg(test)]
mod float_slices_tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, Limits};
    use crate::decompile::pipeline::{Context, run};
    use crate::decompile::profile;

    /// `stp x29, x30, [sp, #-16]!; bl 0x2000; fcmp d8, d8; cset w0, vs;
    /// ldp x29, x30, [sp], #16; ret` in an arm64 graph of `format`: the
    /// call keeps D8, the low half of V8, and leaves its upper half
    /// unknown; the comparison reads only D8.
    fn graph(format: &str) -> FunctionGraph {
        let words: [(u32, &str); 6] = [
            (0xa9bf_7bfd, "next"),
            (0x9400_03ff, "call"),
            (0x1e68_2100, "next"),
            (0x1a9f_77e0, "next"),
            (0xa8c1_7bfd, "next"),
            (0xd65f_03c0, "return"),
        ];
        let instructions: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(index, &(word, flow))| {
                let address = 0x1000 + 4 * index as u64;
                InstructionRecord {
                    address,
                    size: 4,
                    bytes: crate::analysis::RecordBytes::new(&word.to_le_bytes()),
                    text: String::new(),
                    flow: flow.into(),
                    successors: if flow == "return" {
                        smallvec::SmallVec::new()
                    } else {
                        smallvec::smallvec![address + 4]
                    },
                    jump_table: None,
                    go_call: None,
                    thumb_it: None,
                    pe_import: None,
                    xbe_kernel_import: None,
                }
            })
            .collect();
        FunctionGraph {
            schema_version: crate::analysis::AARCH64_LITERAL_LOAD_SCHEMA,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: format.to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 8,
                max_blocks: 8,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: instructions.len(),
            blocks: vec![Block {
                start: 0x1000,
                instructions,
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: vec![0x2000],
            warnings: Vec::new(),
        }
    }

    /// Bit 66 is selected by a Mach-O arm64 graph with a scalar
    /// floating-point instruction, and there the upper half of V8 that the
    /// call left unknown no longer reaches the text; another graph keeps
    /// the profile and text below it.
    #[test]
    fn only_the_layer_reads_a_float_operand_in_its_slice() {
        let macho = graph("macho");
        let now = profile::current();
        let before = profile::before_float_slices();
        assert!(graph_has_aarch64_scalar_floats(&macho, now.ir_schema));
        assert!(!graph_has_aarch64_scalar_floats(
            &graph("elf"),
            now.ir_schema
        ));
        let mut integer = macho.clone();
        integer.blocks[0].instructions[2].bytes =
            crate::analysis::RecordBytes::new(&0xeb09_011f_u32.to_le_bytes()); // cmp x8, x9
        assert!(!graph_has_aarch64_scalar_floats(&integer, now.ir_schema));
        assert!(profile::for_graph(now, &macho).has_float_slices());
        assert!(!profile::for_graph(now, &integer).has_float_slices());
        assert!(!profile::for_graph(now, &graph("elf")).has_float_slices());

        let after = run(&macho, &Context::current());
        let earlier = run(&macho, &Context::for_profile(before));
        assert!(after.profile.has_float_slices());
        assert!(!earlier.profile.has_float_slices());
        let (after, earlier) = (after.decompilation.text(), earlier.decompilation.text());
        assert!(earlier.contains("unknown_v8"), "{earlier}");
        assert!(!after.contains("unknown_"), "{after}");
        assert_eq!(
            run(&integer, &Context::current()).decompilation.text(),
            run(&integer, &Context::for_profile(before))
                .decompilation
                .text()
        );
    }
}

#[cfg(test)]
pub(crate) mod tindex_changes_tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, Limits};
    use crate::decompile::pipeline::{Context, run};
    use crate::decompile::profile;

    const ENTRY: u64 = 0x1000;
    const TCHANGE: u64 = 0x1004;

    /// `mov x1, x0; tchangef x0, #0x2; ret` (dyld's form) in an arm64
    /// graph of `format`: with the `tchangef` continuing (`flow` `next`),
    /// as the analyzer of sweep v156 records it, or ending the path
    /// (`opaque`), as every earlier analyzer did.
    pub(crate) fn graph(flow: &'static str, format: &str) -> FunctionGraph {
        let record =
            |address: u64, word: u32, flow: &'static str, next: &[u64]| InstructionRecord {
                address,
                size: 4,
                bytes: crate::analysis::RecordBytes::new(&word.to_le_bytes()),
                text: String::new(),
                flow: flow.into(),
                successors: next.iter().copied().collect(),
                jump_table: None,
                go_call: None,
                thumb_it: None,
                pe_import: None,
                xbe_kernel_import: None,
            };
        let continues = flow == "next";
        let mut instructions = vec![
            record(ENTRY, 0xaa00_03e1, "next", &[TCHANGE]),
            record(
                TCHANGE,
                0xd590_0040,
                flow,
                if continues { &[TCHANGE + 4] } else { &[] },
            ),
        ];
        if continues {
            instructions.push(record(TCHANGE + 4, 0xd65f_03c0, "return", &[]));
        }
        FunctionGraph {
            schema_version: crate::analysis::AARCH64_LITERAL_LOAD_SCHEMA,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: format.to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: ENTRY,
            limits: Limits {
                max_instructions: 8,
                max_blocks: 8,
            },
            status: if continues {
                AnalysisStatus::Complete
            } else {
                AnalysisStatus::Partial
            },
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: instructions.len(),
            blocks: vec![Block {
                start: ENTRY,
                instructions,
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: if continues {
                Vec::new()
            } else {
                vec![format!(
                    "unsupported instruction control flow at 0x{TCHANGE:x}"
                )]
            },
        }
    }

    #[test]
    fn only_the_layer_lifts_a_tindex_change_the_graph_continues_after() {
        let now = profile::current();
        let before = profile::before_tindex_changes();
        let continued = graph("next", "macho");
        assert!(graph_has_tindex_changes(&continued, now.ir_schema));
        assert!(!graph_has_tindex_changes(
            &graph("opaque", "macho"),
            now.ir_schema
        ));
        assert!(!graph_has_tindex_changes(
            &graph("next", "elf"),
            now.ir_schema
        ));
        let lifted = lift_function_for_profile(&continued, now);
        let instruction = &lifted.blocks[0].instructions[1];
        assert_eq!(instruction.status, LiftStatus::Exact);
        assert_eq!(
            Some((instruction.status, instruction.effects.clone())),
            aarch64_system_ir::tindex_change(0xd590_0040)
        );
        assert_eq!(lifted.exact_count, 3);
        assert_eq!(
            lift_function_for_profile(&continued, before).blocks[0].instructions[1].status,
            LiftStatus::Opaque
        );
    }

    /// Under the layer the old index is a read of TIndex into X0 and the
    /// new one a kept write; before it, the instruction is opaque.
    #[test]
    fn a_tindex_change_prints_as_a_read_and_a_write_of_tindex() {
        let continued = graph("next", "macho");
        let after = run(&continued, &Context::current());
        let before = run(
            &continued,
            &Context::for_profile(profile::before_tindex_changes()),
        );
        assert!(after.profile.has_tindex_changes());
        assert!(!before.profile.has_tindex_changes());
        let (before, after) = (before.decompilation.text(), after.decompilation.text());
        assert!(after.contains("= __mrs_tindex"), "{after}");
        assert!(after.contains("__msr_tindex(2);"), "{after}");
        // tchangeb x0, x1: the new index is the low 7 bits of X1, which
        // holds the function's X0 (`mov x1, x0`).
        let mut register = continued.clone();
        register.blocks[0].instructions[1].bytes =
            crate::analysis::RecordBytes::new(&0xd584_0020_u32.to_le_bytes());
        let text = run(&register, &Context::current()).decompilation.text();
        assert!(
            text.contains("__msr_tindex(x1=") && text.contains(" & 0x7f);"),
            "{text}"
        );
        assert!(!after.contains("opaque"), "{after}");
        assert_ne!(before, after);
        // An earlier analyzer's graph prints as it did.
        let ended = graph("opaque", "macho");
        assert_eq!(
            run(&ended, &Context::current()).decompilation.text(),
            run(
                &ended,
                &Context::for_profile(profile::before_tindex_changes())
            )
            .decompilation
            .text()
        );
    }
}

#[cfg(test)]
pub(crate) mod arm64e_x1_tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, Limits};

    /// A Mach-O arm64 graph of one A64 word at `address` with `flow`.
    pub(crate) fn graph(word: u32, address: u64, flow: &'static str) -> FunctionGraph {
        FunctionGraph {
            schema_version: crate::analysis::AARCH64_LITERAL_LOAD_SCHEMA,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: "macho".to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: address,
            limits: Limits {
                max_instructions: 8,
                max_blocks: 8,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 1,
            blocks: vec![Block {
                start: address,
                instructions: vec![InstructionRecord {
                    address,
                    size: 4,
                    bytes: crate::analysis::RecordBytes::from_hex(&hex(&word.to_le_bytes()))
                        .unwrap(),
                    text: String::new(),
                    flow: flow.into(),
                    successors: smallvec::smallvec![address + 4],
                    jump_table: None,
                    go_call: None,
                    thumb_it: None,
                    pe_import: None,
                    xbe_kernel_import: None,
                }],
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn lifted(word: u32, address: u64, x1: bool) -> InstructionIr {
        let graph = graph(word, address, "next");
        lift_aarch64_record_with_x1(
            &graph,
            &graph.blocks[0].instructions[0],
            AARCH64_SYSTEM_IR_SCHEMA_VERSION,
            x1,
        )
    }

    fn x(number: u32, bits: u8) -> Value {
        Value::Read {
            location: Box::new(Location::Register {
                slice: RegisterSlice {
                    root: aarch64_x(number),
                    bits,
                    low_bit: 0,
                },
            }),
        }
    }

    fn sp() -> Value {
        Value::Read {
            location: Box::new(Location::Register {
                slice: RegisterSlice {
                    root: RegisterName::new("sp"),
                    bits: 64,
                    low_bit: 0,
                },
            }),
        }
    }

    fn constant(value: u64, bits: u16) -> Value {
        Value::Constant { value, bits }
    }

    fn binary(op: BinaryOp, left: Value, right: Value) -> Value {
        Value::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
            bits: 64,
        }
    }

    /// The value the single exact write of `word` stores, and its
    /// destination register and width.
    fn written(word: u32) -> (String, u8, Value) {
        let ir = lifted(word, 0x1000, true);
        assert_eq!(ir.status, LiftStatus::Exact, "{word:#010x}");
        let [
            Effect::Write {
                destination: Location::Register { slice },
                value,
                zero_extend_upper,
            },
        ] = &ir.effects[..]
        else {
            panic!("{word:#010x}: {:?}", ir.effects);
        };
        assert_eq!(*zero_extend_upper, slice.bits == 32);
        (slice.root.to_string(), slice.bits, value.clone())
    }

    /// Every word the layer lifts, with the text `objdump` gives it
    /// (`aarch64_ext` tests that text): without bit 63 each stays opaque.
    const WORDS: &[u32] = &[
        0x9aca_612a, // smax x10, x9, x10
        0x91c4_814a, // umax x10, x10, #0x20
        0x11c2_0020, // smax w0, w1, #-0x80
        0x5ac0_1aa8, // ctz w8, w21
        0xdac0_1c00, // cnt x0, x0
        0xdac0_2048, // abs x8, x2
        0x9a08_2f5b, // addpt x27, x26, x8, lsl #3
        0xda04_2063, // subpt x3, x3, x4
        0x9b6a_1d28, // maddpt x8, x9, x10, x7
        0x9b6a_9d28, // msubpt x8, x9, x10, x7
        0x74c0_8041, // cbbeq w1, w0, $+0x8
        0xf45f_2000, // cbhi x0, xzr, $-0x400
        0x7561_0041, // cblo w1, #0x2, $+0x8
        0xdac1_83fe, // pacnbiasppc
        0xdac1_87fe, // pacnbibsppc
        0xdac1_93fe, // autiasppcr xzr
        0xdac1_945e, // autibsppcr x2
        0xd65f_0be5, // retaasppcr x5
        0xd65f_0fe5, // retabsppcr x5
        0xdac1_8bfe, // pacia171615
        0xdac1_8ffe, // pacib171615
        0xdac1_bbfe, // autia171615
        0xdac1_bffe, // autib171615
    ];

    #[test]
    fn bit_63_lifts_only_what_the_lift_without_it_leaves_opaque() {
        for &word in WORDS {
            assert_eq!(
                lifted(word, 0x1000, false).status,
                LiftStatus::Opaque,
                "{word:#010x}"
            );
            assert_eq!(
                lifted(word, 0x1000, true).status,
                LiftStatus::Exact,
                "{word:#010x}"
            );
            assert!(graph_has_arm64e_x1_words(
                &graph(word, 0x1000, "next"),
                AARCH64_SYSTEM_IR_SCHEMA_VERSION
            ));
            // A word other images record as invalid selects nothing.
            assert!(!graph_has_arm64e_x1_words(
                &graph(word, 0x1000, "invalid"),
                AARCH64_SYSTEM_IR_SCHEMA_VERSION
            ));
        }
        // Words the lift already models, PAuth_LR forms of IR schema 34
        // among them, keep their lift and select nothing.
        for word in [
            0xdac1_a7fe_u32, // pacibsppc
            0x5520_11df,     // retabsppc $-0x238
            0xd65f_0bff,     // retaa
            0x8b08_0020,     // add x0, x1, x8
            0xd503_201f,     // nop
        ] {
            assert_eq!(
                serde_json::to_value(lifted(word, 0x1000, true)).unwrap(),
                serde_json::to_value(lifted(word, 0x1000, false)).unwrap(),
                "{word:#010x}"
            );
            assert!(!graph_has_arm64e_x1_words(
                &graph(word, 0x1000, "next"),
                AARCH64_SYSTEM_IR_SCHEMA_VERSION
            ));
        }
        let mut elf = graph(0x9aca_612a, 0x1000, "next");
        elf.format = "elf".to_owned();
        assert!(!graph_has_arm64e_x1_words(
            &elf,
            AARCH64_SYSTEM_IR_SCHEMA_VERSION
        ));
    }

    #[test]
    fn cssc_words_are_the_existing_intrinsics() {
        use Aarch64IntrinsicOp::{Absolute, CountOnes, CountTrailingZeros, Maximum, Minimum};
        let intrinsic = |op, operands| Value::Aarch64Intrinsic { op, operands };
        assert_eq!(
            written(0x9aca_612a),
            (
                "x10".to_owned(),
                64,
                intrinsic(
                    Maximum {
                        signed: true,
                        bits: 64
                    },
                    vec![x(9, 64), x(10, 64)]
                )
            )
        );
        assert_eq!(
            written(0x91c4_814a).2,
            intrinsic(
                Maximum {
                    signed: false,
                    bits: 64
                },
                vec![x(10, 64), constant(0x20, 64)]
            )
        );
        // The signed immediate is sign-extended to the operation width.
        assert_eq!(
            written(0x91c3_fc00).2,
            intrinsic(
                Maximum {
                    signed: true,
                    bits: 64
                },
                vec![x(0, 64), constant(u64::MAX, 64)]
            )
        );
        assert_eq!(
            written(0x11c2_0020),
            (
                "x0".to_owned(),
                32,
                intrinsic(
                    Maximum {
                        signed: true,
                        bits: 32
                    },
                    vec![x(1, 32), constant(0xffff_ff80, 32)]
                )
            )
        );
        assert_eq!(
            written(0x1acc_6b79).2,
            intrinsic(
                Minimum {
                    signed: true,
                    bits: 32
                },
                vec![x(27, 32), x(12, 32)]
            )
        );
        assert_eq!(
            written(0x91cf_fc00).2,
            intrinsic(
                Minimum {
                    signed: false,
                    bits: 64
                },
                vec![x(0, 64), constant(0xff, 64)]
            )
        );
        assert_eq!(
            written(0x5ac0_1aa8),
            (
                "x8".to_owned(),
                32,
                intrinsic(CountTrailingZeros { bits: 32 }, vec![x(21, 32)])
            )
        );
        assert_eq!(
            written(0xdac0_1c00).2,
            intrinsic(CountOnes { bits: 64 }, vec![x(0, 64)])
        );
        assert_eq!(
            written(0xdac0_2048).2,
            intrinsic(Absolute { bits: 64 }, vec![x(2, 64)])
        );
        // Register 31 is the zero register.
        assert_eq!(
            written(0x1adf_6fe0).2,
            intrinsic(
                Minimum {
                    signed: false,
                    bits: 32
                },
                vec![constant(0, 32), constant(0, 32)]
            )
        );
    }

    #[test]
    fn cpa_words_are_pointer_arithmetic() {
        assert_eq!(
            written(0x9a08_2f5b),
            (
                "x27".to_owned(),
                64,
                binary(
                    BinaryOp::Add,
                    x(26, 64),
                    binary(BinaryOp::ShiftLeft, x(8, 64), constant(3, 64))
                )
            )
        );
        assert_eq!(
            written(0xda04_2063).2,
            binary(BinaryOp::Subtract, x(3, 64), x(4, 64))
        );
        // Rd and Rn 31 are SP; Rm 31 is XZR.
        assert_eq!(
            written(0x9a1f_23ff),
            (
                "sp".to_owned(),
                64,
                binary(BinaryOp::Add, sp(), constant(0, 64))
            )
        );
        assert_eq!(
            written(0x9b6a_1d28).2,
            binary(
                BinaryOp::Add,
                x(7, 64),
                binary(BinaryOp::Multiply, x(9, 64), x(10, 64))
            )
        );
        assert_eq!(
            written(0x9b6a_9d28).2,
            binary(
                BinaryOp::Subtract,
                x(7, 64),
                binary(BinaryOp::Multiply, x(9, 64), x(10, 64))
            )
        );
    }

    #[test]
    fn cmpbr_words_are_compare_and_branch() {
        let branch = |word, address| {
            let ir = lifted(word, address, true);
            assert_eq!(ir.status, LiftStatus::Exact);
            let [
                Effect::RiscvBranch {
                    target,
                    predicate,
                    left,
                    right,
                },
            ] = &ir.effects[..]
            else {
                panic!("{word:#010x}: {:?}", ir.effects);
            };
            (*target, *predicate, left.clone(), (**right).clone())
        };
        // cbbeq w1, w0: the low bytes.
        assert_eq!(
            branch(0x74c0_8041, 0x1000),
            (0x1008, MipsPredicate::Eq, x(1, 8), x(0, 8))
        );
        // cbheq w1, w0: the low halfwords.
        assert_eq!(
            branch(0x74c0_c041, 0x1000),
            (0x1008, MipsPredicate::Eq, x(1, 16), x(0, 16))
        );
        // cbhi x0, xzr: unsigned x0 > 0, as 0 < x0.
        assert_eq!(
            branch(0xf45f_2000, 0x1000),
            (0x0c00, MipsPredicate::Ltu, constant(0, 64), x(0, 64))
        );
        assert_eq!(
            branch(0xf402_3fe3, 0x1000),
            (0x0ffc, MipsPredicate::Gt, x(3, 64), x(2, 64))
        );
        assert_eq!(
            branch(0x7462_9fe3, 0x1000),
            (0x13fc, MipsPredicate::Geu, x(3, 8), x(2, 8))
        );
        assert_eq!(
            branch(0x753f_bfe2, 0x1000),
            (0x0ffc, MipsPredicate::Lt, x(2, 32), constant(0x3f, 32))
        );
        assert_eq!(
            branch(0x7561_0041, 0x1000),
            (0x1008, MipsPredicate::Ltu, x(1, 32), constant(2, 32))
        );
        assert_eq!(
            branch(0xf5e1_0041, 0x1000),
            (0x1008, MipsPredicate::Ne, x(1, 64), constant(2, 64))
        );
    }

    #[test]
    fn pauth_lr_register_and_x17_forms_carry_both_modifiers() {
        let auth = |word, address| {
            let ir = lifted(word, address, true);
            assert_eq!(ir.status, LiftStatus::Exact, "{word:#010x}");
            ir.effects
        };
        let pac = |op, key, pointer, modifier, modifier2: Value, destination| {
            Effect::Aarch64PointerAuth {
                op,
                key,
                pointer,
                modifier: Some(Box::new(modifier)),
                modifier2: Some(Box::new(modifier2)),
                destination,
            }
        };
        let slice = |number| RegisterSlice {
            root: aarch64_x(number),
            bits: 64,
            low_bit: 0,
        };
        use Aarch64PacKey::{Ia, Ib};
        use Aarch64PacOp::{Authenticate, Sign};
        // PACNBIASPPC signs with the address of the instruction.
        assert_eq!(
            auth(0xdac1_83fe, 0x4000),
            [pac(
                Sign,
                Ia,
                x(30, 64),
                sp(),
                constant(0x4000, 64),
                Some(slice(30))
            )]
        );
        assert_eq!(
            auth(0xdac1_945e, 0x4000),
            [pac(
                Authenticate,
                Ib,
                x(30, 64),
                sp(),
                x(2, 64),
                Some(slice(30))
            )]
        );
        // Rn 31 is XZR.
        assert_eq!(
            auth(0xdac1_93fe, 0x4000),
            [pac(
                Authenticate,
                Ia,
                x(30, 64),
                sp(),
                constant(0, 64),
                Some(slice(30))
            )]
        );
        assert_eq!(
            auth(0xd65f_0be5, 0x4000),
            [
                pac(Authenticate, Ia, x(30, 64), sp(), x(5, 64), None),
                Effect::RegisterReturn { target: x(30, 64) }
            ]
        );
        assert_eq!(
            auth(0xdac1_bffe, 0x4000),
            [pac(
                Authenticate,
                Ib,
                x(17, 64),
                x(16, 64),
                x(15, 64),
                Some(slice(17))
            )]
        );
        assert_eq!(
            auth(0xdac1_8bfe, 0x4000),
            [pac(
                Sign,
                Ia,
                x(17, 64),
                x(16, 64),
                x(15, 64),
                Some(slice(17))
            )]
        );
    }
}

#[cfg(test)]
mod conditional_compare_tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, Limits};
    use crate::decompile::pipeline::{Context, run};
    use crate::decompile::profile;

    const ENTRY: u64 = 0x1000;
    /// fccmp d0, d2, #0x8, vc (sqlite3's form, `1e617408` with Rm 1).
    const FCCMP: u32 = 0x1e62_7408;

    /// `fcmp d0, d1; fccmp d0, d2, #0x8, vc; cset w0, mi; ret` in an arm64
    /// graph of `format`.
    fn graph(format: &str, fccmp: u32) -> FunctionGraph {
        let words = [0x1e61_2000, fccmp, 0x1a9f_57e0, 0xd65f_03c0];
        let instructions = words
            .iter()
            .enumerate()
            .map(|(index, &word)| {
                let address = ENTRY + 4 * index as u64;
                let last = index + 1 == words.len();
                InstructionRecord {
                    address,
                    size: 4,
                    bytes: crate::analysis::RecordBytes::new(&u32::to_le_bytes(word)),
                    text: String::new(),
                    flow: if last { "return" } else { "next" }.into(),
                    successors: if last {
                        smallvec::SmallVec::new()
                    } else {
                        [address + 4].into_iter().collect()
                    },
                    jump_table: None,
                    go_call: None,
                    thumb_it: None,
                    pe_import: None,
                    xbe_kernel_import: None,
                }
            })
            .collect::<Vec<_>>();
        FunctionGraph {
            schema_version: crate::analysis::AARCH64_LITERAL_LOAD_SCHEMA,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: format.to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: ENTRY,
            limits: Limits {
                max_instructions: 8,
                max_blocks: 8,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: instructions.len(),
            blocks: vec![Block {
                start: ENTRY,
                instructions,
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        }
    }

    /// The encoding fields as Arm DDI 0602 "FCCMP" gives them: Rn, Rm, the
    /// condition, the immediate flags, the precision and the signaling bit.
    #[test]
    fn fccmp_decodes_its_fields_and_only_the_layer_lifts_it() {
        let Some((LiftStatus::Exact, effects)) = aarch64_ir::lift_conditional_compare(FCCMP) else {
            panic!("fccmp not lifted");
        };
        let [
            Effect::Aarch64Float {
                op,
                bits: 64,
                operands,
                destination: None,
                merge_from: None,
            },
        ] = effects.as_slice()
        else {
            panic!("{effects:?}");
        };
        assert_eq!(
            *op,
            Aarch64FloatOp::ConditionalCompare {
                code: 7,
                fallback: 8,
                signaling: false,
            }
        );
        let register = |value: &Value| match value {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => (slice.root.to_string(), slice.bits),
                _ => panic!("{value:?}"),
            },
            _ => panic!("{value:?}"),
        };
        assert_eq!(
            operands.iter().map(register).collect::<Vec<_>>(),
            [("v0".to_owned(), 64), ("v2".to_owned(), 64)]
        );
        // fccmpe s9, s11, #0x4, gt.
        let Some((_, effects)) = aarch64_ir::lift_conditional_compare(0x1e2b_c534) else {
            panic!("fccmpe not lifted");
        };
        assert!(matches!(
            effects.as_slice(),
            [Effect::Aarch64Float {
                op: Aarch64FloatOp::ConditionalCompare {
                    code: 12,
                    fallback: 4,
                    signaling: true,
                },
                bits: 32,
                ..
            }]
        ));
        // FCSEL (bits 11:10 set), the half-precision form and a set M bit
        // are other instructions.
        for word in [0x1e62_7c00, 0x1ee2_7408, 0x9e62_7408] {
            assert!(
                aarch64_ir::lift_conditional_compare(word).is_none(),
                "{word:x}"
            );
        }
        let now = profile::current();
        let before = profile::before_a64_gaps();
        let macho = graph("macho", FCCMP);
        assert!(graph_has_aarch64_conditional_compares(
            &macho,
            now.ir_schema
        ));
        assert!(!graph_has_aarch64_conditional_compares(
            &graph("elf", FCCMP),
            now.ir_schema
        ));
        assert_eq!(
            lift_function_for_profile(&macho, now).blocks[0].instructions[1].status,
            LiftStatus::Exact
        );
        assert_eq!(
            lift_function_for_profile(&macho, before).blocks[0].instructions[1].status,
            LiftStatus::Opaque
        );
    }

    /// Under bit 69 the comparison prints by its condition and fallback
    /// flags, reading the flags of the `fcmp` before it; below the bit it is
    /// opaque, and a graph without one keeps the profile below the bit.
    #[test]
    fn fccmp_prints_its_condition_and_fallback_under_bit_69() {
        let macho = graph("macho", FCCMP);
        let after = run(&macho, &Context::current());
        let before = run(&macho, &Context::for_profile(profile::before_a64_gaps()));
        assert!(after.profile.has_a64_gaps());
        assert!(!before.profile.has_a64_gaps());
        let (before, after) = (before.decompilation.text(), after.decompilation.text());
        assert!(after.contains("__aarch64_fccmp_vc_nzcv8_64"), "{after}");
        assert!(!after.contains("opaque"), "{after}");
        assert!(before.contains("opaque"), "{before}");
        // fcmp; fcmp; cset; ret has no FCCMP and keeps the earlier profile.
        let plain = graph("macho", 0x1e62_2000);
        assert!(!run(&plain, &Context::current()).profile.has_a64_gaps());
    }
}
