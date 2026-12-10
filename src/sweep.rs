use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};

use crate::analysis::{AnalysisProfile, AnalysisStatus, Limits, analyze_function_with_profile};
use crate::arm32::ArmMode;
use crate::batch_pack::{self, PublicationStep};
#[cfg(test)]
use crate::decomp_store::cached_decompilation_for_schema;
use crate::decomp_store::{
    cached_decompilation_for_profile, save_output_for_sweep, stage_output_for_sweep,
    stage_output_in_batch,
};
use crate::decompile::callees::{self, SweepCalleeNames};
use crate::decompile::profile::{self as semantic_profiles, SemanticProfile};
use crate::decompile::{DecompilationStatus, pipeline};
#[cfg(test)]
use crate::discovery::discover;
use crate::discovery::{
    Discovery, DiscoveryLimits, DiscoveryPolicy, DiscoveryScope, DiscoveryStatus, ExecutableRange,
    FunctionCandidate, MAX_MACHO_INLINE_DATA_ENTRIES, MachoInlineDataEntry, discover_with_policy,
};
use crate::image::{ArmModeCache, GoCallIndex, Image, PeImportCache};
use crate::io_stats::{self, Op};
use crate::ir::ARM32_CONTROL_IR_SCHEMA_VERSION;
use crate::ir::ARM32_IR_SCHEMA_VERSION;
use crate::ir::ARM32_PARALLEL_IR_SCHEMA_VERSION;
use crate::ir::ARM32_TRANSFERS_IR_SCHEMA_VERSION;
use crate::ir::ARM32_WIDE_IR_SCHEMA_VERSION;
use crate::ir::I386_SEGMENT_IR_SCHEMA_VERSION;
use crate::ir::THUMB_IT_IR_SCHEMA_VERSION;
use crate::ir::{
    AARCH64_ARITHMETIC_IR_SCHEMA_VERSION, AARCH64_MULTI_VECTOR_IR_SCHEMA_VERSION,
    AARCH64_PACKED_FP_IR_SCHEMA_VERSION, AARCH64_ROUNDING_IR_SCHEMA_VERSION,
    AARCH64_SCALAR_FP_IR_SCHEMA_VERSION, AARCH64_VECTOR_IR_SCHEMA_VERSION,
    BITFIELD_IR_SCHEMA_VERSION, GO_CALL_IR_SCHEMA_VERSION, I386_GO_CALL_IR_SCHEMA_VERSION,
    I386_INTEGER_IR_SCHEMA_VERSION, I386_IR_SCHEMA_VERSION, IR_SCHEMA_VERSION,
    LEGACY_IR_SCHEMA_VERSION, PACKED_INTEGER_IR_SCHEMA_VERSION, PE_IMPORT_IR_SCHEMA_VERSION,
    PREVIOUS_IR_SCHEMA_VERSION, RETURN_IR_SCHEMA_VERSION, VECTOR_IR_SCHEMA_VERSION,
    WIDE_INTEGER_IR_SCHEMA_VERSION, X86_CORE_IR_SCHEMA_VERSION,
};
use crate::native_view::ImageSource;
use crate::store::{
    CapturedDraftSnapshot, cached_graph_with_exact_limits, cached_graph_with_profile, function_dir,
    open_snapshot, stage_function_in_batch, stage_function_unflushed, sync_directory,
    sync_function_names, sync_store_path, sync_store_root_parent,
};
use crate::sweep_results;

pub use crate::sweep_results::{
    ABORTED_DIAGNOSTIC_PREFIX, DEADLINE_DIAGNOSTIC_PREFIX, IntegrityEntry,
    IntegrityPage as SweepIntegrityPage, MAX_TRANSIENT_ATTEMPTS, PANIC_DIAGNOSTIC_PREFIX,
    RETRIES_EXHAUSTED_DIAGNOSTIC_PREFIX, ResultIntegrity,
};

#[cfg(test)]
mod action_pad_tests;
mod complete;
mod export;
mod in_flight;
mod inventory;

use inventory::InventoryIndex;

pub use complete::{
    MAX_SWEEP_WORKERS, SweepRunInput, SweepRunOptions, SweepRunReport, SweepRunUpdate,
    SweepStopReason, default_sweep_workers, run_sweep_to_completion,
    run_sweep_to_completion_with_snapshot,
};
pub use export::{StagedPseudocodeExport, export_pseudocode};

pub const MAX_SWEEP_SLICE_CANDIDATES: usize = sweep_results::MAX_BATCH_ROWS;
/// Maximum number of result batches that can share a pack and directory barrier.
const MAX_PACK_GROUP_BATCHES: usize = 4;
pub const MAX_SWEEP_PAGE_ENTRIES: usize = 128;
const MAX_MANIFEST_BYTES: u64 = 32 * 1024 * 1024;
const MAX_RESULT_BYTES: u64 = 4096;
const MAX_ERROR_CHARS: usize = 512;
const MAX_CANDIDATES: usize = crate::discovery::MAX_DISCOVERY_CANDIDATES;
/// Candidates a plan of a profile before v46 holds inside its manifest.
const MAX_INLINE_CANDIDATES: usize = 20_000;
const LEGACY_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v1");
const LEGACY_V2_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v2");
const LEGACY_V3_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v3");
const LEGACY_V4_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v4");
const LEGACY_V5_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v5");
const LEGACY_V6_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v6");
const LEGACY_V7_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v7");
const LEGACY_V8_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v8");
const LEGACY_V9_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v9");
const LEGACY_V10_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v10");
const LEGACY_V11_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v11");
const LEGACY_V12_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v12");
const LEGACY_V13_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v13");
const LEGACY_V14_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v14");
const LEGACY_V15_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v15");
const LEGACY_V16_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v16");
const LEGACY_V17_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v17");
const LEGACY_V18_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v18");
const LEGACY_V19_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v19");
const LEGACY_V20_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v20");
const LEGACY_V21_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v21");
const LEGACY_V22_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v22");
const LEGACY_V23_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v23");
const LEGACY_V24_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v24");
const LEGACY_V25_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v25");
const LEGACY_V26_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v26");
const LEGACY_V27_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v27");
const LEGACY_V28_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v28");
const LEGACY_V29_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v29");
const LEGACY_V30_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v30");
const LEGACY_V31_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v31");
const LEGACY_V32_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v32");
const LEGACY_V33_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v33");
const LEGACY_V34_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v34");
const LEGACY_V35_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v35");
const LEGACY_V36_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v36");
const LEGACY_V37_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v37");
const LEGACY_V38_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v38");
const LEGACY_V39_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v39");
const LEGACY_V40_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v40");
const LEGACY_V41_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v41");
const LEGACY_V42_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v42");
const LEGACY_V43_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v43");
const LEGACY_V44_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v44");
const LEGACY_V45_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v45");
/// Binary-scale discovery with a sealed plan; the legacy semantic profile
/// of IR schema 32.
const LEGACY_V46_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v46");
/// v46 discovery with the native decompiler pipeline: semantic profile 36
/// on IR schema 32.
const LEGACY_V47_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v47");
/// v47 semantics with verified ARM64 Mach-O import stub witnesses.
const LEGACY_V48_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v48");
/// v48 discovery with bit-extract bounded Go AArch64 dispatch recovery.
const LEGACY_V49_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v49");
/// v49 plus low-mask ARM64 and signed relative Prospero jump tables.
const LEGACY_V50_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v50");
/// v50 plus detached Mach-O arm64 cleanup traversal.
const LEGACY_V51_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v51");
/// v51 graph recovery with the PAC-LR semantic profile.
const LEGACY_V52_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v52");
/// v52 plus MIPS-I and PS-X EXE native analysis.
const LEGACY_V53_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v53");
/// v53 plus local MIPS-I O32 call effects after the delay slot.
const LEGACY_V54_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v54");
/// v54 plus a larger instruction budget for large PE x64 unwind owners.
const LEGACY_V55_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v55");
/// v55 plus PE x64 exception continuations from verified unwind metadata.
const LEGACY_V56_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v56");
/// v56 plus more verified Windows x64 language handlers.
const LEGACY_V57_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v57");
/// v57 plus verified PE x64 dispatch re-entry and sign-extended selectors.
const LEGACY_V58_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v58");
/// v58 plus verified PE x64 dispatch through immutable selector-to-row maps.
const LEGACY_V59_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v59");
/// v59 plus verified PE x64 bounds from additional selector and guard forms.
const LEGACY_V60_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v60");
/// v60 plus verified compressed C++ exception metadata on x64 PE.
const LEGACY_V61_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v61");
/// v61 plus detached Go panic-recovery paths on ARM64.
const LEGACY_V62_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v62");
/// v62 plus semantic documents for the isolated Go recovery epilogues.
const LEGACY_V63_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v63");
/// v63 plus cleanup rows in typed ARM64 Mach-O exception tables.
const LEGACY_V64_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v64");
const LEGACY_V65_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v65");
/// v65 plus a separate semantic document for Mach-O cleanup effects.
const LEGACY_V66_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v66");
/// v66 plus symbolic memory effects in the detached Mach-O cleanup document.
const LEGACY_V67_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v67");
/// v67 plus conditional flows in the detached Mach-O cleanup document.
const LEGACY_V68_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v68");
/// v68 plus guarded Mach-O inline data exclusion.
const LEGACY_V69_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v69");
/// v69 plus modeled MIPS-I multiplication and division.
const SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v70");
/// v70 plus original Xbox kernel import slot witnesses.
const LEGACY_V71_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v71");
/// v71 plus original Xbox export-backed discovery candidates.
const XBE_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v72");
/// A separate target profile for little-endian ELF32 R5900 executables.
const R5900_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v73");
/// Raw Orbis ELF plans include relocation-bound PLT candidates.
const ORBIS_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v74");
const CELL_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v75");
const PPU_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v76");
const SPU_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v77");
const R5900_FRAME_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v78");
const R5900_CONDITIONAL_MOVE_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v79");
const R5900_FLOAT_MEMORY_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v80");
const R5900_QUADWORD_MEMORY_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v81");
/// From v130: new sweeps of little-endian ELF32 R5900 executables, after
/// tail calls, EABI float arguments and returns, dead-unknown pruning and
/// the extra R5900 discovery seeds changed their candidates and
/// pseudocode. The graph, schema and semantic row are those of v81; v81
/// sweeps keep their plans, keys and pseudocode.
const R5900_TAIL_CALL_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v130");
/// From v132: new sweeps of little-endian ELF32 R5900 executables, after
/// discovery learned to step over dead GCC fragments and non-returning
/// kernel calls and to pair hoisted `lui` halves, which changed their
/// candidates. The graph, schema and semantic row are those of v130; v130
/// sweeps keep their plans, keys and pseudocode.
const R5900_DISCOVERY_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v132");
/// From v134: new sweeps of little-endian ELF32 R5900 executables, after
/// their stack slots print as named locals (`local_30`) and the addresses
/// only hidden register saves read print nothing, which changed their
/// pseudocode. The graph, schema and semantic row are those of v132; v132
/// sweeps keep their plans, keys and pseudocode.
const R5900_FRAME_LOCALS_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v134");
/// From v136: new sweeps of little-endian ELF32 R5900 executables, after
/// a call that shows no argument of the caller's own asks which argument
/// registers the callee reads at the R5900 schema (following the halves of
/// the 128-bit registers that are read, leaving out a variadic function's
/// register save area and registers handed on past a gap), and a callee
/// that takes none is called with `()`, which changed their pseudocode.
/// The graph, schema and semantic row are those of v134; v134 sweeps keep
/// their plans, keys and pseudocode.
const R5900_CALLEE_READS_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v136");
const MACHO_SELECTOR_TAIL_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v82");
const MACHO_ARC_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v83");
const AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v84");
const MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v85");
const MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v86");
const MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v87");
const MACHO_EARLY_STACK_FAILURE_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v88");
/// Mach-O arm64 from v93: v87 semantics over graphs whose detached blocks
/// also start at landing pads with catch or filter actions, so the direct
/// references made from handler code are stored. v87 sweeps keep the
/// cleanup-only traversal they were made with.
const MACHO_ACTION_PAD_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v93");
/// The same graphs for the thin desktop executables of v90, with v90's
/// semantics.
const MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v94");
/// Mach-O arm64 from v96: v93's graphs, with A64 system instructions
/// (system registers, barriers, hints, SVC; IR schema 47) lifted in the
/// functions that have them, under the system twin of v93's selection.
const MACHO_AARCH64_SYSTEM_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v96");
/// The same for the thin desktop executables of v94, over v94's selection.
const THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v97");
/// Mach-O arm64 with observed writes to convention-preserved registers.
const MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v110");
/// The same graph evidence for the thin desktop profiles of v97.
const THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v111");
/// From v117: new sweeps of every Mach-O arm64 input (v110 and v111
/// before), with their graphs and the Objective-C message twin of v111's
/// readable dispatcher (`decompile::objc_messages`): each message send is
/// annotated with its selector and what is known of its receiver, and a
/// method IMP is named above its definition. v110 and v111 sweeps keep
/// their keys and bytes.
const MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v117");
/// From v106: new sweeps of ELF AArch64 inputs (v98 before), with v98's
/// graphs (`AnalysisProfile::PreXbeKernelImports`) and the readable twin of
/// the system dispatcher of v97.
const ELF_AARCH64_SYSTEM_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v106");
/// From v126: new sweeps of ELF x86-64 inputs (v98 before), with v98's
/// graphs, discovery (the v125 stub and padding marker) and the readable
/// twin of the dispatcher that shows the floating-point value a System V
/// AMD64 function leaves in its return register and reports the
/// floating-point call arguments it does not place (semantic row 83, IR
/// schema 60). v98 and earlier sweeps keep their keys and pseudocode.
const ELF_X64_FLOAT_VALUES_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v126");
/// From v127: new sweeps of ELF AArch64 inputs (v106 before), with v106's
/// graphs (`AnalysisProfile::PreXbeKernelImports`) and the readable twin of
/// the dispatcher of semantic row 83, as for ELF x86-64 (v126). AAPCS64
/// functions show the value they leave in V0 and report the floating-point
/// call arguments they do not place. v106 and earlier sweeps keep their
/// keys and pseudocode.
const ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v127");
const AARCH64_AES_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v89");
const MACHO_AARCH64_AES_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v90");
const PE_X64_VEX_EXTRACT_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v91");
/// From v98 (track `readable`): new sweeps of PE x64, ELF x86-64 and ELF
/// AArch64 inputs, which v91, v70 and v89 made, with the same graphs
/// (`AnalysisProfile::PreXbeKernelImports`) and the readable twin of the
/// v91 dispatcher, which selects what v70 and v89 select for their graphs.
const READABLE_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v98");
/// From v99: new sweeps of thin macOS arm64 executables (v94 before), with
/// v94's graphs and the readable twin of its dispatcher.
const MACHO_READABLE_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v99");
/// From v92: new sweeps of PE32+ x64 inputs (v98 before), with v98's
/// readable dispatcher over graphs whose language handlers are identified
/// by kind (analyzer `+reachable-disassembly-v31`, `image::pe_eh::kinds`).
/// v98 and v91 sweeps keep the template-proved
/// handlers they were made with. ELF x86-64 stays on v98.
const PE_X64_HANDLER_KIND_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v92");
/// v92 with proof of FH4 catches that exit by throwing without a normal continuation.
const PE_X64_FH4_THROW_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v112");
/// From v113: new sweeps of PE32+ x64 inputs (v112 before), with v112's
/// graphs and the readable twin of the dispatcher that lifts SSE2 packed
/// conversions with IR schema 48 (semantic row 72). A function without one
/// keeps the pseudocode v112 gives it; v112 and earlier sweeps keep theirs.
const PE_X64_PACKED_CONVERT_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v113");
/// From v114: new sweeps of PE32+ x64 inputs (v113 before), with v113's
/// graphs and the readable twin of the dispatcher that renders the
/// continuations only an exception reaches (semantic row 73). A function
/// without one keeps the pseudocode v113 gives it; v113 and earlier sweeps
/// keep theirs.
const PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE: &str =
    concat!(identity_version!(), "+image-sweep-v114");
/// v115: v113's graphs and IR schema and the readable twin of the
/// dispatcher that renders floating-point arguments and return values
/// (semantic row 74, layered over row 73). Never the default for new
/// sweeps (v116 landed first and layers over row 74); plans made under it
/// keep it. A function row 72's rule does not pick keeps the pseudocode
/// v114 gives it.
const PE_X64_FLOAT_VALUES_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v115");
/// From v116: new sweeps of PE32+ x64 inputs (v114 before), with v113's
/// graphs and the readable twin of the dispatcher that shows a carried
/// return register whose value is a load however long the history of that
/// memory (semantic row 75, layered over row 74). A function without a
/// call keeps the pseudocode v115 gives it; v115 and earlier sweeps keep
/// theirs.
const PE_X64_CARRIED_LOAD_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v116");
/// From v121: new sweeps of PE32+ ARM64 inputs, ARM64X hybrids included
/// (v70 before), with the current analyzer (A64 literal loads, and the
/// ARM64X code map choosing x64 or AArch64 decoding per range; discovery
/// seeds the x64 ranges separately) and the readable twin of the dispatcher
/// of semantic row 80 (IR schema 60). v70 sweeps keep their keys.
const PE_AARCH64_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v121");
/// From v120: new sweeps of PE32 i386 inputs (v70 before), with v70's
/// graphs plus 32-bit import slots and callee stack evidence
/// (`AnalysisProfile::I386Abi`), IR schema 49 and the readable twin of the
/// dispatcher that models 32-bit x86 calls (semantic row 79). v70 and
/// earlier sweeps keep their keys.
const PE_I386_ABI_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v120");
/// From v128: new sweeps of PE32 i386 inputs (v120 before), with v120's
/// graphs (`AnalysisProfile::I386Abi`) and the readable twin of the
/// dispatcher that also shows a direct call of an import thunk (a function
/// that is one `jmp dword ptr [slot]` through an import address table slot)
/// under the import's name and prototype (semantic row 84, IR schema 60,
/// tester report H6). v120 and earlier sweeps keep their keys and pseudocode.
const PE_I386_IMPORT_THUNKS_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v128");
/// From v122: new sweeps of PE32+ x64 inputs (v116 before),
/// with v116's graphs and the
/// readable twin of the dispatcher that shows a Control Flow Guard
/// dispatch whose target no table names as a call through the target
/// (semantic row 81). A function without a call keeps the pseudocode v116
/// gives it; v116 and earlier sweeps keep theirs.
const PE_X64_GUARD_DISPATCH_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v122");
/// From v123: new sweeps of PE32+ x64 inputs (v122 before), with v116's
/// graphs and the readable twin of the dispatcher that names the resource a
/// resource-loading call with constant arguments loads (semantic row 82). A
/// function that calls no resource loader keeps the pseudocode v122 gives
/// it; v122 and earlier sweeps keep theirs.
const PE_X64_RESOURCE_CALLS_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v123");
/// From v124: new sweeps of PE32+ x64 inputs (v123 before), with v123's IR
/// schema and semantic profile (the readable twin of row 82) over graphs
/// made under `AnalysisProfile::Current`, which also reads unwind records
/// from read-only code where no loader write reaches them (images without
/// `.rdata`, such as bootmgfw.efi; analyzer
/// `+reachable-disassembly-pe-unwind-in-code-v1`). An image whose unwind
/// records are all in read-only data gets the graphs, statuses and
/// pseudocode v123 gives it, under new graph ids. v112 to v123 sweeps arrive
/// as `AnalysisProfile::PrePeUnwindInCode` and keep theirs.
const PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v124");
/// Little-endian RISC-V ELF images (RV64 and RV32), whose sweeps under
/// v70 were sealed `unsupported`. A separate profile keeps those plans and
/// their sweep ids as they were.
const RISCV_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v95");
/// PowerPC ELF images (`ppc`, `ppc64`, `ppc64le`; not Cell OS), whose
/// sweeps under v70 were sealed `unsupported`. A separate profile keeps
/// those plans and their sweep ids as they were.
const POWER_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v104");
/// From v129: new sweeps of PowerPC ELF images (v104 before) and of
/// Nintendo GameCube/Wii DOL executables (`ppc` Gekko/Broadway, whose sweeps
/// under v70 were sealed `unsupported`), with `AnalysisProfile::Current`
/// graphs (`POWER_ANALYZER` for ELF, `DOL_ANALYZER` for DOL), the PowerPC
/// prologue scan and DOL data-pointer seeds in discovery
/// (`DiscoveryPolicy::power_seeds`), and the readable twin of semantic row 85
/// (IR schema 61: PowerPC floating point, paired-single memory, small-data
/// bases and switch tables). v104 sweeps keep their plans, keys and
/// pseudocode.
const POWER_FLOAT_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v129");
/// From v131: new sweeps of PowerPC ELF images and GameCube/Wii DOL
/// executables, after byte-swapped switch tables, `r0` selectors, leaf
/// functions seeded from data after a `blr`, and console float parameters
/// changed their candidates and pseudocode. The graph, schema and semantic
/// row are those of v129; v129 sweeps keep their plans, keys and
/// pseudocode.
const POWER_SWITCH_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v131");
/// From v133: new sweeps of PowerPC ELF images and GameCube/Wii DOL
/// executables, after 32-bit PowerPC graphs end at a tail `b` and DOL
/// discovery seeds tail-call targets and unused functions after an exit,
/// which changed their candidates and pseudocode. The graph, schema and
/// semantic row are those of v131; v131 sweeps keep their plans, keys and
/// pseudocode.
const POWER_TAIL_CALL_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v133");
/// From v135: new sweeps of PowerPC ELF images and GameCube/Wii DOL
/// executables, after a callee's argument reads are read at the PowerPC
/// schema, a register handed on as another argument counts, a callee read
/// whole that takes nothing is called with `()`, and an undefined
/// division prints `__unmodeled_ppc_quotient`, which changed their
/// pseudocode. The graph, schema and semantic row are those of v133; v133
/// sweeps keep their plans, keys and pseudocode.
const POWER_CALLEE_READS_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v135");
/// MIPS32/MIPS64 ELF images (`mips32`, `mips32le`, `mipsn32`, `mipsn32le`,
/// `mips64`, `mips64le`; not the PlayStation MIPS-I or R5900 profiles),
/// whose sweeps under earlier profiles were sealed `unsupported`
/// (architecture `mips`). A separate profile keeps those plans and their
/// sweep ids as they were.
const MIPS_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v105");
/// SPARC ELF images (`sparc`, `sparcv9`), whose sweeps under v70 were
/// sealed `unsupported`. A separate profile keeps those plans and their
/// sweep ids as they were.
const SPARC_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v107");
/// AVR ELF images (`avr`), whose sweeps under v70 were sealed
/// `unsupported`. A separate profile keeps those plans and their sweep ids
/// as they were.
const AVR_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v108");
/// Xtensa ELF images (`xtensa`, `xtensa_call0`), whose sweeps under v70
/// were sealed `unsupported`. A separate profile keeps those plans and
/// their sweep ids as they were.
const XTENSA_SWEEP_PROFILE: &str = concat!(identity_version!(), "+image-sweep-v109");

/// Profiles whose plan is a sealed manifest with a chunked inventory. Every
/// profile after v45 belongs here.
fn is_sealed_profile(name: &str) -> bool {
    matches!(
        name,
        SWEEP_PROFILE
            | PE_X64_HANDLER_KIND_SWEEP_PROFILE
            | PE_X64_FH4_THROW_SWEEP_PROFILE
            | PE_X64_PACKED_CONVERT_SWEEP_PROFILE
            | PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE
            | PE_X64_FLOAT_VALUES_SWEEP_PROFILE
            | PE_X64_CARRIED_LOAD_SWEEP_PROFILE
            | PE_AARCH64_SWEEP_PROFILE
            | PE_I386_ABI_SWEEP_PROFILE
            | PE_I386_IMPORT_THUNKS_SWEEP_PROFILE
            | PE_X64_GUARD_DISPATCH_SWEEP_PROFILE
            | PE_X64_RESOURCE_CALLS_SWEEP_PROFILE
            | PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE
            | READABLE_SWEEP_PROFILE
            | ELF_X64_FLOAT_VALUES_SWEEP_PROFILE
            | ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE
            | MACHO_READABLE_SWEEP_PROFILE
            | ELF_AARCH64_SYSTEM_SWEEP_PROFILE
            | PE_X64_VEX_EXTRACT_SWEEP_PROFILE
            | MACHO_EARLY_STACK_FAILURE_SWEEP_PROFILE
            | MACHO_SELECTOR_TAIL_SWEEP_PROFILE
            | MACHO_ARC_SWEEP_PROFILE
            | AARCH64_AES_SWEEP_PROFILE
            | MACHO_AARCH64_AES_SWEEP_PROFILE
            | AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE
            | MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE
            | MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE
            | MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE
            | MACHO_ACTION_PAD_SWEEP_PROFILE
            | MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE
            | MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
            | THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
            | MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
            | THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
            | MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE
            | XBE_SWEEP_PROFILE
            | R5900_SWEEP_PROFILE
            | R5900_FRAME_SWEEP_PROFILE
            | R5900_CONDITIONAL_MOVE_SWEEP_PROFILE
            | R5900_FLOAT_MEMORY_SWEEP_PROFILE
            | R5900_QUADWORD_MEMORY_SWEEP_PROFILE
            | R5900_TAIL_CALL_SWEEP_PROFILE
            | R5900_DISCOVERY_SWEEP_PROFILE
            | R5900_FRAME_LOCALS_SWEEP_PROFILE
            | R5900_CALLEE_READS_SWEEP_PROFILE
            | ORBIS_SWEEP_PROFILE
            | CELL_SWEEP_PROFILE
            | RISCV_SWEEP_PROFILE
            | POWER_SWEEP_PROFILE
            | POWER_FLOAT_SWEEP_PROFILE
            | POWER_SWITCH_SWEEP_PROFILE
            | POWER_TAIL_CALL_SWEEP_PROFILE
            | POWER_CALLEE_READS_SWEEP_PROFILE
            | MIPS_SWEEP_PROFILE
            | SPARC_SWEEP_PROFILE
            | AVR_SWEEP_PROFILE
            | XTENSA_SWEEP_PROFILE
            | PPU_SWEEP_PROFILE
            | SPU_SWEEP_PROFILE
            | LEGACY_V71_SWEEP_PROFILE
            | LEGACY_V69_SWEEP_PROFILE
            | LEGACY_V68_SWEEP_PROFILE
            | LEGACY_V67_SWEEP_PROFILE
            | LEGACY_V66_SWEEP_PROFILE
            | LEGACY_V65_SWEEP_PROFILE
            | LEGACY_V64_SWEEP_PROFILE
            | LEGACY_V63_SWEEP_PROFILE
            | LEGACY_V62_SWEEP_PROFILE
            | LEGACY_V61_SWEEP_PROFILE
            | LEGACY_V60_SWEEP_PROFILE
            | LEGACY_V59_SWEEP_PROFILE
            | LEGACY_V58_SWEEP_PROFILE
            | LEGACY_V57_SWEEP_PROFILE
            | LEGACY_V56_SWEEP_PROFILE
            | LEGACY_V55_SWEEP_PROFILE
            | LEGACY_V54_SWEEP_PROFILE
            | LEGACY_V53_SWEEP_PROFILE
            | LEGACY_V52_SWEEP_PROFILE
            | LEGACY_V51_SWEEP_PROFILE
            | LEGACY_V50_SWEEP_PROFILE
            | LEGACY_V49_SWEEP_PROFILE
            | LEGACY_V48_SWEEP_PROFILE
            | LEGACY_V47_SWEEP_PROFILE
            | LEGACY_V46_SWEEP_PROFILE
    )
}
const FUNCTION_LIMITS: Limits = Limits {
    max_instructions: 8192,
    max_blocks: 2048,
};
const CELL_FUNCTION_LIMITS: Limits = Limits {
    max_blocks: 4096,
    max_instructions: 32_768,
};
const LARGE_PE_X64_FUNCTION_LIMITS: Limits = Limits {
    max_instructions: 16384,
    max_blocks: FUNCTION_LIMITS.max_blocks,
};
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

// Bound retained encoded and decoded allocations. Cap the number of entries
// as well so lookups and recency updates stay cheap for many small manifests.
const MAX_CACHED_PAGE_MANIFEST_BYTES: usize = 12 * 1024 * 1024;
const MAX_CACHED_PAGE_MANIFESTS: usize = 8;
static PAGE_MANIFESTS: OnceLock<Mutex<PageManifestCache>> = OnceLock::new();

struct CachedPageManifest {
    bytes: Vec<u8>,
    manifest: Arc<Manifest>,
    weight: usize,
}

struct PageManifestCache {
    entries: Vec<Arc<CachedPageManifest>>, // Least recent first.
    weight: usize,
}

impl PageManifestCache {
    fn new() -> Self {
        let entries = Vec::with_capacity(MAX_CACHED_PAGE_MANIFESTS);
        let weight = entries.capacity() * size_of::<Arc<CachedPageManifest>>();
        Self { entries, weight }
    }

    fn position(&self, binary_id: &str, sweep_id: &str) -> Option<usize> {
        self.entries.iter().position(|entry| {
            entry.manifest.binary_id == binary_id && entry.manifest.sweep_id == sweep_id
        })
    }

    fn touch(&mut self, hit: &Arc<CachedPageManifest>) {
        if let Some(index) = self
            .entries
            .iter()
            .position(|entry| Arc::ptr_eq(entry, hit))
        {
            self.entries[index..].rotate_left(1);
        }
    }

    fn insert(&mut self, entry: Arc<CachedPageManifest>) -> Vec<Arc<CachedPageManifest>> {
        let slots_weight = self.entries.capacity() * size_of::<Arc<CachedPageManifest>>();
        if slots_weight + entry.weight > MAX_CACHED_PAGE_MANIFEST_BYTES {
            return vec![entry];
        }

        let mut evicted = Vec::new();
        if let Some(index) = self.position(&entry.manifest.binary_id, &entry.manifest.sweep_id) {
            let old = self.entries.remove(index);
            self.weight -= old.weight;
            evicted.push(old);
        }
        while self.entries.len() == MAX_CACHED_PAGE_MANIFESTS
            || self.weight + entry.weight > MAX_CACHED_PAGE_MANIFEST_BYTES
        {
            let oldest = self.entries.remove(0);
            self.weight -= oldest.weight;
            evicted.push(oldest);
        }
        self.weight += entry.weight;
        self.entries.push(entry);
        evicted
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    binary_id: String,
    sweep_id: String,
    #[serde(default)]
    profile_version: Option<String>,
    #[serde(default)]
    profile: Option<ProfileKey>,
    discovery: Discovery,
    /// Where a sealed plan keeps its candidates and unexplored ranges, which
    /// are then absent from `discovery`. Never part of an unsealed manifest.
    #[serde(skip)]
    inventory: Option<InventoryIndex>,
}

/// The stored body of a sealed plan manifest. The file is the lowercase
/// SHA-256 of this body, a newline, and the body.
#[derive(Serialize, Deserialize)]
struct SealedPlan {
    binary_id: String,
    sweep_id: String,
    profile_version: String,
    profile: ProfileKey,
    /// Carries no candidates or unexplored ranges; the inventory does.
    discovery: Discovery,
    inventory: InventoryIndex,
}

const SEAL_BYTES: usize = 65;

impl Manifest {
    fn candidate_count(&self) -> usize {
        self.inventory
            .as_ref()
            .map_or(self.discovery.candidates.len(), |inventory| {
                inventory.candidate_count
            })
    }

    fn range_count(&self) -> usize {
        self.inventory
            .as_ref()
            .map_or(self.discovery.unexplored_ranges.len(), |inventory| {
                inventory.range_count
            })
    }

    fn unexplored_bytes(&self) -> u64 {
        match &self.inventory {
            Some(inventory) => inventory.unexplored_bytes,
            None => self
                .discovery
                .unexplored_ranges
                .iter()
                .fold(0u64, |total, range| {
                    total.saturating_add(range.end.saturating_sub(range.start))
                }),
        }
    }

    /// Entry addresses and instruction modes of a run of candidates.
    fn addresses(
        &self,
        root: &Path,
        directory: &Path,
        range: std::ops::Range<usize>,
    ) -> Result<Vec<(u64, Option<ArmMode>)>> {
        match &self.inventory {
            Some(inventory) => inventory.addresses(root, directory, range),
            None => Ok(self
                .discovery
                .candidates
                .get(range)
                .context("sweep candidate range exceeds candidate count")?
                .iter()
                .map(|row| (row.address, row.arm_mode))
                .collect()),
        }
    }

    fn candidates(
        &self,
        root: &Path,
        directory: &Path,
        range: std::ops::Range<usize>,
    ) -> Result<Vec<FunctionCandidate>> {
        match &self.inventory {
            Some(inventory) => inventory.candidates(root, directory, range),
            None => Ok(self
                .discovery
                .candidates
                .get(range)
                .context("sweep candidate range exceeds candidate count")?
                .to_vec()),
        }
    }

    fn ranges(
        &self,
        root: &Path,
        directory: &Path,
        range: std::ops::Range<usize>,
    ) -> Result<Vec<ExecutableRange>> {
        match &self.inventory {
            Some(inventory) => inventory.ranges(root, directory, range),
            None => Ok(self
                .discovery
                .unexplored_ranges
                .get(range)
                .context("sweep range page exceeds range count")?
                .to_vec()),
        }
    }

    fn has_batch_results(&self) -> bool {
        matches!(
            self.profile_version.as_deref(),
            Some(
                SWEEP_PROFILE
                    | PE_X64_HANDLER_KIND_SWEEP_PROFILE
                    | PE_X64_FH4_THROW_SWEEP_PROFILE
                    | PE_X64_PACKED_CONVERT_SWEEP_PROFILE
                    | PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE
                    | PE_X64_FLOAT_VALUES_SWEEP_PROFILE
                    | PE_X64_CARRIED_LOAD_SWEEP_PROFILE
                    | PE_AARCH64_SWEEP_PROFILE
                    | PE_I386_ABI_SWEEP_PROFILE
                    | PE_I386_IMPORT_THUNKS_SWEEP_PROFILE
                    | PE_X64_GUARD_DISPATCH_SWEEP_PROFILE
                    | PE_X64_RESOURCE_CALLS_SWEEP_PROFILE
                    | PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE
                    | READABLE_SWEEP_PROFILE
                    | ELF_X64_FLOAT_VALUES_SWEEP_PROFILE
                    | ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE
                    | MACHO_READABLE_SWEEP_PROFILE
                    | ELF_AARCH64_SYSTEM_SWEEP_PROFILE
                    | PE_X64_VEX_EXTRACT_SWEEP_PROFILE
                    | MACHO_SELECTOR_TAIL_SWEEP_PROFILE
                    | MACHO_ARC_SWEEP_PROFILE
                    | AARCH64_AES_SWEEP_PROFILE
                    | MACHO_AARCH64_AES_SWEEP_PROFILE
                    | AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE
                    | MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE
                    | MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE
                    | MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE
                    | MACHO_ACTION_PAD_SWEEP_PROFILE
                    | MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE
                    | MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
                    | THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
                    | MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
                    | THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
                    | MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE
                    | MACHO_EARLY_STACK_FAILURE_SWEEP_PROFILE
                    | XBE_SWEEP_PROFILE
                    | R5900_SWEEP_PROFILE
                    | R5900_FRAME_SWEEP_PROFILE
                    | R5900_CONDITIONAL_MOVE_SWEEP_PROFILE
                    | R5900_FLOAT_MEMORY_SWEEP_PROFILE
                    | R5900_QUADWORD_MEMORY_SWEEP_PROFILE
                    | R5900_TAIL_CALL_SWEEP_PROFILE
                    | R5900_DISCOVERY_SWEEP_PROFILE
                    | R5900_FRAME_LOCALS_SWEEP_PROFILE
                    | R5900_CALLEE_READS_SWEEP_PROFILE
                    | ORBIS_SWEEP_PROFILE
                    | CELL_SWEEP_PROFILE
                    | RISCV_SWEEP_PROFILE
                    | POWER_SWEEP_PROFILE
                    | POWER_FLOAT_SWEEP_PROFILE
                    | POWER_SWITCH_SWEEP_PROFILE
                    | POWER_TAIL_CALL_SWEEP_PROFILE
                    | POWER_CALLEE_READS_SWEEP_PROFILE
                    | MIPS_SWEEP_PROFILE
                    | SPARC_SWEEP_PROFILE
                    | AVR_SWEEP_PROFILE
                    | XTENSA_SWEEP_PROFILE
                    | PPU_SWEEP_PROFILE
                    | SPU_SWEEP_PROFILE
                    | LEGACY_V71_SWEEP_PROFILE
                    | LEGACY_V69_SWEEP_PROFILE
                    | LEGACY_V68_SWEEP_PROFILE
                    | LEGACY_V67_SWEEP_PROFILE
                    | LEGACY_V66_SWEEP_PROFILE
                    | LEGACY_V65_SWEEP_PROFILE
                    | LEGACY_V64_SWEEP_PROFILE
                    | LEGACY_V63_SWEEP_PROFILE
                    | LEGACY_V62_SWEEP_PROFILE
                    | LEGACY_V61_SWEEP_PROFILE
                    | LEGACY_V60_SWEEP_PROFILE
                    | LEGACY_V59_SWEEP_PROFILE
                    | LEGACY_V58_SWEEP_PROFILE
                    | LEGACY_V57_SWEEP_PROFILE
                    | LEGACY_V56_SWEEP_PROFILE
                    | LEGACY_V55_SWEEP_PROFILE
                    | LEGACY_V54_SWEEP_PROFILE
                    | LEGACY_V53_SWEEP_PROFILE
                    | LEGACY_V52_SWEEP_PROFILE
                    | LEGACY_V51_SWEEP_PROFILE
                    | LEGACY_V50_SWEEP_PROFILE
                    | LEGACY_V49_SWEEP_PROFILE
                    | LEGACY_V48_SWEEP_PROFILE
                    | LEGACY_V47_SWEEP_PROFILE
                    | LEGACY_V46_SWEEP_PROFILE
                    | LEGACY_V45_SWEEP_PROFILE
                    | LEGACY_V44_SWEEP_PROFILE
                    | LEGACY_V43_SWEEP_PROFILE
                    | LEGACY_V42_SWEEP_PROFILE
                    | LEGACY_V41_SWEEP_PROFILE
                    | LEGACY_V40_SWEEP_PROFILE
                    | LEGACY_V39_SWEEP_PROFILE
                    | LEGACY_V38_SWEEP_PROFILE
                    | LEGACY_V37_SWEEP_PROFILE
                    | LEGACY_V36_SWEEP_PROFILE
                    | LEGACY_V35_SWEEP_PROFILE
                    | LEGACY_V34_SWEEP_PROFILE
                    | LEGACY_V33_SWEEP_PROFILE
                    | LEGACY_V32_SWEEP_PROFILE
                    | LEGACY_V31_SWEEP_PROFILE
                    | LEGACY_V30_SWEEP_PROFILE
                    | LEGACY_V29_SWEEP_PROFILE
                    | LEGACY_V28_SWEEP_PROFILE
                    | LEGACY_V27_SWEEP_PROFILE
                    | LEGACY_V26_SWEEP_PROFILE
                    | LEGACY_V25_SWEEP_PROFILE
                    | LEGACY_V24_SWEEP_PROFILE
                    | LEGACY_V23_SWEEP_PROFILE
                    | LEGACY_V22_SWEEP_PROFILE
                    | LEGACY_V21_SWEEP_PROFILE
                    | LEGACY_V20_SWEEP_PROFILE
                    | LEGACY_V19_SWEEP_PROFILE
                    | LEGACY_V18_SWEEP_PROFILE
                    | LEGACY_V17_SWEEP_PROFILE
                    | LEGACY_V16_SWEEP_PROFILE
                    | LEGACY_V15_SWEEP_PROFILE
                    | LEGACY_V14_SWEEP_PROFILE
                    | LEGACY_V13_SWEEP_PROFILE
            )
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ProfileKey {
    name: String,
    function_limits: Limits,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    large_pe_x64_function_limits: Option<Limits>,
    semantic_profile: semantic_profiles::ProfileId,
    ir_schema_version: u32,
    ssa_schema_version: u32,
    decompilation_schema_version: u32,
    /// Digest of the callee name sources and the prototype database a
    /// native profile's pseudocode depends on. Absent for every profile
    /// before v47, whose keys stay as they were.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    callee_sources: Option<String>,
    /// The discovery marker of sweep v125 ([`STUB_PADDING_DISCOVERY`]):
    /// x86-64 ELF PLT import stubs are seeded from their sections and
    /// relocations, and PE x86-64 alignment padding never starts a
    /// function. Absent from every key made before v125, which keeps its
    /// sweep id and the discovery it was planned with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    discovery: Option<String>,
}

/// Sweep v125: the discovery marker new ELF x86-64 (v98) and PE32+ x64
/// (v124) plans carry. The sweep name, analysis profile (`Current` for
/// v124, `PreXbeKernelImports` for v98), graphs and pseudocode stay those
/// of the plan's profile; only discovery, and with it the sweep id,
/// changes. Plans of v124 and earlier keep their keys and discovery.
const STUB_PADDING_DISCOVERY: &str = concat!(identity_version!(), "+image-sweep-v125");

/// The key of a new plan: the latest semantic key, plus the v125 discovery
/// marker for the formats whose discovery it changes.
fn newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(latest_semantic_key(key))
}

/// The key of a v125 plan made before the readable-text layer: the typed
/// (library-types) semantic key with the v125 discovery marker. Such plans
/// keep it and their bytes.
fn typed_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(typed_semantic_key(key))
}

/// The key of a v125 plan made before types inferred from use: the
/// readable-text semantic key with the v125 discovery marker. Such plans
/// keep it and their bytes.
fn readable_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(readable_semantic_key(key))
}

/// The key of a v125 plan made before the readable-structure layer: the
/// inferred-types semantic key with the v125 discovery marker. Such plans
/// keep it and their bytes.
fn inferred_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(inferred_semantic_key(key))
}

/// The key of a v125 plan made before the readable-declarations layer: the
/// readable-structure semantic key with the v125 discovery marker. Such
/// plans keep it and their bytes.
fn structure_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(structure_semantic_key(key))
}

/// The key of a v125 plan made before the named-types layer: the
/// readable-declarations semantic key with the v125 discovery marker. Such
/// plans keep it and their bytes.
fn declarations_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(declarations_semantic_key(key))
}

/// The key of a v125 plan made before the exact-casts layer: the
/// named-types semantic key with the v125 discovery marker. Such plans keep
/// it and their bytes.
fn named_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(named_semantic_key(key))
}

/// The key of a v125 plan made before the struct-types layer: the
/// exact-casts semantic key with the v125 discovery marker. Such plans keep
/// it and their bytes.
fn casts_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(casts_semantic_key(key))
}

/// The key of a v125 plan made before the propagated-types layer: the
/// struct-types semantic key with the v125 discovery marker. Such plans
/// keep it and their bytes.
fn structs_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(structs_semantic_key(key))
}

/// The key of a v125 plan made before the callee-types layer: the
/// propagated-types semantic key with the v125 discovery marker. Such
/// plans keep it and their bytes.
fn propagated_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(propagated_semantic_key(key))
}

fn with_stub_padding_discovery(mut key: ProfileKey) -> ProfileKey {
    if matches!(
        key.name.as_str(),
        READABLE_SWEEP_PROFILE
            | ELF_X64_FLOAT_VALUES_SWEEP_PROFILE
            | PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE
    ) {
        key.discovery = Some(STUB_PADDING_DISCOVERY.to_owned());
    }
    key
}

fn current_profile() -> ProfileKey {
    profile(SWEEP_PROFILE)
}

/// Give a new plan its own semantic key while retaining the selected
/// graph, discovery, and storage policies of the named sweep profile.
fn with_explicit_call_arguments(mut key: ProfileKey) -> ProfileKey {
    let semantic = semantic_profile_of(Some(&key));
    key.semantic_profile = semantic_profiles::with_explicit_call_arguments(semantic).id;
    key
}

/// New Mach-O ARM64 and little-endian AArch64 ELF plans request signed
/// comparison recovery. Earlier plans retain their stored semantic key.
fn with_aarch64_signed_add(mut key: ProfileKey) -> ProfileKey {
    if matches!(
        key.name.as_str(),
        MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
            | THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
            | MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE
            | ELF_AARCH64_SYSTEM_SWEEP_PROFILE
            | ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE
            | PE_AARCH64_SWEEP_PROFILE
    ) {
        let semantic = semantic_profile_of(Some(&key));
        let selected = semantic_profiles::with_aarch64_signed_add(semantic);
        key.semantic_profile = selected.id;
        key.callee_sources =
            Some(crate::decompile::callees::source_digest_for_profile(selected.id).to_owned());
    }
    key
}

fn prior_semantic_key(key: ProfileKey) -> ProfileKey {
    with_aarch64_signed_add(with_explicit_call_arguments(key))
}

fn previous_current_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = prior_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic =
        semantic_profiles::with_terminal_noreturn_abi(semantic_profiles::with_objc_arc_contracts(
            semantic_profiles::with_precise_noreturn(semantic),
        ));
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before constant literals and library
/// types (sweep profiles up to v116 as first made, and v117).
fn qualified_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = previous_current_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_qualified_abi_header(semantic);
    // v117 adds the Objective-C message annotations; every other plan keeps
    // its key.
    let semantic = if key.name == MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE {
        semantic_profiles::with_objc_messages(semantic)
    } else {
        semantic
    };
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before library types: constant addresses
/// print as the strings and data names they point at
/// (`decompile::literals`). A plan made under the key before keeps it, and
/// its rows their text.
fn literal_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = qualified_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_constant_literals(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before the readable-text layer: the types
/// known prototypes give (the library-types twin,
/// `decompile::library_types`; "sweep v119" of batch 12). The sweep name
/// and its graphs stay those of the plan's format; only the semantic key,
/// and with it the sweep id, changes. Plans made under the literal or the
/// qualified key keep it and their bytes.
fn typed_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = literal_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_library_types(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before types inferred from use: the
/// readable-text layer over library types (`decompile::readable_text`):
/// typed parameters and returns, named stack buffers, implicit conversions
/// and plain C idioms. Plans made under the typed key, or an earlier one,
/// keep it and their bytes. The layer reads no source the typed key does
/// not, so the callee sources stay its.
fn readable_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = typed_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_readable_text(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before the readable-structure layer:
/// types inferred from use over the readable-text layer
/// (`decompile::inferred_types`): casts C makes implicit left out,
/// narrower integer and pointer declarations, named frame slots and
/// fixed-address globals. Plans made under the readable-text key, or an
/// earlier one, keep it and their bytes. The layer reads no further source,
/// so the callee sources stay those of the key before.
fn inferred_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = readable_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_inferred_types(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before the readable-declarations layer:
/// the readable-structure layer over inferred types
/// (`decompile::readable_structure`): shared tails printed once, joined
/// arms in copied tails, function starts by name and plain C flag tests.
/// Plans made under the inferred-types key, or an earlier one, keep it and
/// their bytes. The layer also reads the image's function starts, so its
/// callee sources are its own.
fn structure_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = inferred_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_readable_structure(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before the named-types layer: the
/// readable-declarations layer over readable structure
/// (`decompile::readable_declarations`): loads read once printed at their
/// reader past stores that miss them, `void` functions, and parameters
/// typed by the function's own prototype. Plans made under the
/// readable-structure key, or an earlier one, keep it and their bytes. The
/// layer reads no source the structure key does not (names and the
/// prototype database), so the callee sources stay its.
fn declarations_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = structure_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_readable_declarations(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before the exact-casts layer: the
/// named-types layer over readable declarations
/// (`decompile::library_types`): signed library types where every reader
/// reads the bits alike, and narrow parameters spelled with their library
/// type. Plans made under the readable-declarations key, or an earlier one,
/// keep it and their bytes. The layer reads only the prototype database,
/// which the earlier keys read, so the callee sources stay theirs.
fn named_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = declarations_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_named_types(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before the struct-types layer: the
/// exact-casts layer over named types: frame slots reused at several widths
/// named per width when every load reads the store of its own width, and
/// no cast printed that C's implicit conversions make exact. Plans made
/// under the named-types key, or an earlier one, keep it and their bytes.
/// The layer reads no further source, so the callee sources stay theirs.
fn casts_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = named_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_exact_casts(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before the propagated-types layer: the
/// struct-types layer over exact casts (`decompile::struct_types`):
/// pointers accessed at several constant offsets declared as pointers to
/// structures laid out from those accesses, which print as fields. Plans
/// made under the exact-casts key, or an earlier one, keep it and their
/// bytes. The layer reads no source, so the callee sources stay the
/// earlier keys'.
fn structs_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = casts_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_struct_types(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The semantic key of new plans before the callee-types layer: the
/// propagated-types layer over struct types (`PassSet::PROPAGATED_TYPES`):
/// a frame slot reused at several widths is one declaration where its
/// narrower loads only go to their own width, strings and library types are
/// given to the slots, globals and variables that only hold them, and a
/// choice of two strings is passed as strings. Plans made under the
/// struct-types key, or an earlier one, keep it and their bytes. The layer
/// reads no source, so the callee sources stay the earlier keys'.
fn propagated_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = structs_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_propagated_types(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// New plans print the callee-types layer over propagated types
/// (`PassSet::CALLEE_TYPES`): a direct call to a function of the image that
/// no prototype types takes the library types that function's own text
/// gives its parameters and result, and a callee whose own text is `void`
/// leaves no result. Plans made under the propagated-types key, or an
/// earlier one, keep it and their bytes. The layer reads the text of the
/// callees, so the callee sources take its own digest.
fn callee_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = propagated_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_callee_types(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The key of a v125 plan made before the array-types layer: the
/// callee-types semantic key with the v125 discovery marker. Such plans
/// keep it and their bytes.
fn callee_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(callee_semantic_key(key))
}

/// New plans print the array-types layer over callee types
/// (`PassSet::ARRAY_TYPES`): indexed accesses print as arrays, documented
/// libc and Win32 layouts name their fields, a parameter takes the type its
/// call sites agree on, and a size used as signed is no `size_t`. Plans
/// made under the callee-types key, or an earlier one, keep it and their
/// bytes. The callee sources keep the callee-types digest: the layer asks
/// the same questions of the callee source.
fn array_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = callee_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_array_types(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The key of a v125 plan made before the cast-types layer: the
/// array-types semantic key with the v125 discovery marker. Such plans
/// keep it and their bytes.
fn array_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(array_semantic_key(key))
}

/// New plans print the cast-types layer over array types
/// (`PassSet::CAST_TYPES`): casts that C's own conversions or an exact
/// type already make are not printed. Plans made under the array-types
/// key, or an earlier one, keep it and their bytes. The callee sources keep
/// the callee-types digest: the layer asks the same questions of the callee
/// source.
fn cast_types_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = array_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_cast_types(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The key of a v125 plan made before the names layer: the
/// cast-types semantic key with the v125 discovery marker. Such plans
/// keep it and their bytes.
fn cast_types_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(cast_types_semantic_key(key))
}

/// New plans print the names layer over cast types (`PassSet::NAMES`): a
/// constant address no earlier rule names prints as the import its thunk
/// reaches, an inferred function start, a constant `CFString`, a short
/// string a prototype's `char *` takes, or `&g_<address>` in mapped data.
/// Plans made under the cast-types key, or an earlier one, keep it and
/// their bytes. The layer asks the callee source about addresses
/// (`CalleeSource::address_name`), so the callee sources take its digest.
fn names_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = cast_types_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_names(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The key of a v125 plan made before the return-types layer: the
/// names semantic key with the v125 discovery marker. Such plans
/// keep it and their bytes.
fn names_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(names_semantic_key(key))
}

/// The return-types layer over names (`PassSet::RETURN_TYPES`): a
/// function every caller of which in the image ignores its result
/// registers, whose address nothing may take, is `void`. Plans made under
/// the names key, or an earlier one, keep it and their bytes. The layer
/// asks the callee source a new question (`CalleeSource::unread_result`),
/// so the callee sources take its own digest.
fn return_types_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = names_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_return_types(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The key of a v125 plan made before the use-types layer: the
/// return-types semantic key with the v125 discovery marker. Such plans
/// keep it and their bytes.
fn return_types_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(return_types_semantic_key(key))
}

/// The use-types layer over return types (`PassSet::USE_TYPES`):
/// parameters read only as signed numbers are
/// signed, and an unsigned widening of a value the text already prints
/// with an unsigned cast prints no second cast. Plans made under the
/// return-types key, or an earlier one, keep it and their bytes.
///
/// The callee sources keep the return-types digest, although the layer
/// asks the callee source new questions: which routines of the Microsoft
/// x64 C runtime a callee's code is (`CalleeSource::msvc_x64_helper`, kept
/// in a section of the callee log of its own), and, through
/// `LiteralSource`, the Mach-O import pointer slots and constant data. No
/// digest suffix marks them. The package version is part of every
/// artifact's name, so a store written by an earlier release serves none
/// of this layer's text, and no release has written use-types text
/// without these answers.
fn use_types_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = return_types_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_use_types(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

/// The key of a v125 plan made before the mixed Boolean-arithmetic layer:
/// the use-types semantic key with the v125 discovery marker. Such plans
/// keep it and their bytes.
fn use_types_newest_key(key: ProfileKey) -> ProfileKey {
    with_stub_padding_discovery(use_types_semantic_key(key))
}

/// New plans print the mixed Boolean-arithmetic layer over use types
/// (`PassSet::MBA_ADD`): `(x & y) + (x | y)` is `x + y`. Plans made under
/// the use-types key, or an earlier one, keep it and their bytes. The
/// callee sources keep the return-types digest: the layer asks the callee
/// source nothing.
fn latest_semantic_key(key: ProfileKey) -> ProfileKey {
    let mut key = use_types_semantic_key(key);
    let semantic = semantic_profile_of(Some(&key));
    let semantic = semantic_profiles::with_mba_add(semantic);
    key.semantic_profile = semantic.id;
    key.callee_sources =
        Some(crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned());
    key
}

fn detached_semantic_keys(key: ProfileKey) -> impl Iterator<Item = ProfileKey> {
    let newest = newest_key(key.clone());
    let latest = latest_semantic_key(key.clone());
    let use_types = use_types_semantic_key(key.clone());
    [
        (newest != latest).then_some(newest),
        (latest != use_types).then_some(latest),
    ]
    .into_iter()
    .flatten()
    .chain(use_types_and_older_keys(key))
}

/// The keys of plans made before the mixed Boolean-arithmetic layer, the
/// newest first: for each layer its v125 plan (the key with the discovery
/// marker), then its key.
fn use_types_and_older_keys(key: ProfileKey) -> impl Iterator<Item = ProfileKey> {
    let newest = use_types_newest_key(key.clone());
    let latest = use_types_semantic_key(key.clone());
    let return_types = return_types_semantic_key(key.clone());
    let return_types_marked = return_types_newest_key(key.clone());
    let names = names_semantic_key(key.clone());
    let names_marked = names_newest_key(key.clone());
    let cast_types = cast_types_semantic_key(key.clone());
    let cast_types_marked = cast_types_newest_key(key.clone());
    let array = array_semantic_key(key.clone());
    let array_marked = array_newest_key(key.clone());
    let callee = callee_semantic_key(key.clone());
    let callee_marked = callee_newest_key(key.clone());
    let propagated = propagated_semantic_key(key.clone());
    let propagated_marked = propagated_newest_key(key.clone());
    let structs = structs_semantic_key(key.clone());
    let structs_marked = structs_newest_key(key.clone());
    let casts = casts_semantic_key(key.clone());
    let casts_marked = casts_newest_key(key.clone());
    let named = named_semantic_key(key.clone());
    let named_marked = named_newest_key(key.clone());
    let declarations = declarations_semantic_key(key.clone());
    let declarations_marked = declarations_newest_key(key.clone());
    let structure = structure_semantic_key(key.clone());
    let structure_marked = structure_newest_key(key.clone());
    let inferred = inferred_semantic_key(key.clone());
    let inferred_marked = inferred_newest_key(key.clone());
    let readable = readable_semantic_key(key.clone());
    let readable_marked = readable_newest_key(key.clone());
    let typed = typed_semantic_key(key.clone());
    let typed_marked = typed_newest_key(key.clone());
    let literal = literal_semantic_key(key.clone());
    let qualified = qualified_semantic_key(key.clone());
    let previous_current = previous_current_semantic_key(key.clone());
    let explicit = with_explicit_call_arguments(key.clone());
    let prior = with_aarch64_signed_add(explicit.clone());
    [
        (newest != latest).then_some(newest),
        (latest != return_types).then_some(latest),
        // A v125 plan made before the use-types layer: the return-types
        // key with the discovery marker.
        (return_types_marked != return_types).then_some(return_types_marked),
        (return_types != names).then_some(return_types),
        // A v125 plan made before the return-types layer: the names
        // key with the discovery marker.
        (names_marked != names).then_some(names_marked),
        (names != cast_types).then_some(names),
        // A v125 plan made before the names layer: the cast-types
        // key with the discovery marker.
        (cast_types_marked != cast_types).then_some(cast_types_marked),
        (cast_types != array).then_some(cast_types),
        // A v125 plan made before the cast-types layer: the array-types
        // key with the discovery marker.
        (array_marked != array).then_some(array_marked),
        (array != callee).then_some(array),
        // A v125 plan made before the array-types layer: the callee-types
        // key with the discovery marker.
        (callee_marked != callee).then_some(callee_marked),
        (callee != propagated).then_some(callee),
        // A v125 plan made before the callee-types layer: the
        // propagated-types key with the discovery marker.
        (propagated_marked != propagated).then_some(propagated_marked),
        (propagated != structs).then_some(propagated),
        // A v125 plan made before the propagated-types layer: the
        // struct-types key with the discovery marker.
        (structs_marked != structs).then_some(structs_marked),
        (structs != casts).then_some(structs),
        // A v125 plan made before the struct-types layer: the exact-casts
        // key with the discovery marker.
        (casts_marked != casts).then_some(casts_marked),
        (casts != named).then_some(casts),
        // A v125 plan made before the exact-casts layer: the named-types
        // key with the discovery marker.
        (named_marked != named).then_some(named_marked),
        (named != declarations).then_some(named),
        // A v125 plan made before the named-types layer: the
        // readable-declarations key with the discovery marker.
        (declarations_marked != declarations).then_some(declarations_marked),
        (declarations != structure).then_some(declarations),
        // A v125 plan made before the readable-declarations layer: the
        // readable-structure key with the discovery marker.
        (structure_marked != structure).then_some(structure_marked),
        (structure != inferred).then_some(structure),
        // A v125 plan made before the readable-structure layer: the
        // inferred-types key with the discovery marker.
        (inferred_marked != inferred).then_some(inferred_marked),
        (inferred != readable).then_some(inferred),
        // A v125 plan made before types inferred from use: the readable
        // key with the discovery marker.
        (readable_marked != readable).then_some(readable_marked),
        (readable != typed).then_some(readable),
        // A v125 plan made before the readable-text layer: the typed key
        // with the discovery marker.
        (typed_marked != typed).then_some(typed_marked),
        (typed != literal).then_some(typed),
        (literal != qualified).then_some(literal),
        (qualified != previous_current).then_some(qualified),
        (previous_current != prior).then_some(previous_current),
        (prior != explicit).then_some(prior),
        Some(explicit),
        Some(key),
    ]
    .into_iter()
    .flatten()
}

fn profile(name: &str) -> ProfileKey {
    if name == MACHO_EARLY_STACK_FAILURE_SWEEP_PROFILE {
        let mut key = current_profile();
        key.name = name.to_owned();
        return key;
    }
    let ir_schema_version = match name {
        ELF_X64_FLOAT_VALUES_SWEEP_PROFILE | ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE => {
            crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION
        }
        MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
        | THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
        | MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
        | THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
        | MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE
        | ELF_AARCH64_SYSTEM_SWEEP_PROFILE => crate::ir::AARCH64_SYSTEM_IR_SCHEMA_VERSION,
        PE_X64_VEX_EXTRACT_SWEEP_PROFILE
        | READABLE_SWEEP_PROFILE
        | PE_X64_HANDLER_KIND_SWEEP_PROFILE
        | PE_X64_FH4_THROW_SWEEP_PROFILE => crate::ir::X86_VEX_EXTRACT_IR_SCHEMA_VERSION,
        PE_X64_PACKED_CONVERT_SWEEP_PROFILE
        | PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE
        | PE_X64_FLOAT_VALUES_SWEEP_PROFILE
        | PE_X64_CARRIED_LOAD_SWEEP_PROFILE
        | PE_X64_GUARD_DISPATCH_SWEEP_PROFILE
        | PE_X64_RESOURCE_CALLS_SWEEP_PROFILE
        | PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE => crate::ir::X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
        PE_AARCH64_SWEEP_PROFILE => crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION,
        PE_I386_ABI_SWEEP_PROFILE => crate::ir::I386_ABI_IR_SCHEMA_VERSION,
        PE_I386_IMPORT_THUNKS_SWEEP_PROFILE => crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION,
        MACHO_READABLE_SWEEP_PROFILE => crate::ir::AARCH64_AES_IR_SCHEMA_VERSION,
        PPU_SWEEP_PROFILE => crate::ir::PPU_CONDITION_IR_SCHEMA_VERSION,
        SPU_SWEEP_PROFILE => crate::ir::SPU_LOCAL_STORE_IR_SCHEMA_VERSION,
        R5900_CONDITIONAL_MOVE_SWEEP_PROFILE => crate::ir::R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION,
        R5900_FLOAT_MEMORY_SWEEP_PROFILE => crate::ir::R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION,
        R5900_QUADWORD_MEMORY_SWEEP_PROFILE
        | R5900_TAIL_CALL_SWEEP_PROFILE
        | R5900_DISCOVERY_SWEEP_PROFILE
        | R5900_FRAME_LOCALS_SWEEP_PROFILE
        | R5900_CALLEE_READS_SWEEP_PROFILE => crate::ir::R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
        MACHO_ARC_SWEEP_PROFILE => crate::ir::AARCH64_DIT_IR_SCHEMA_VERSION,
        AARCH64_AES_SWEEP_PROFILE
        | MACHO_AARCH64_AES_SWEEP_PROFILE
        | MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE => crate::ir::AARCH64_AES_IR_SCHEMA_VERSION,
        AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE
        | MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE
        | MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE
        | MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE
        | MACHO_ACTION_PAD_SWEEP_PROFILE => crate::ir::AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION,
        // v47 lifts with the native profile's schema; v46 keeps the newest
        // legacy schema its semantic profile 35 lifts with.
        SWEEP_PROFILE
        | MACHO_SELECTOR_TAIL_SWEEP_PROFILE
        | XBE_SWEEP_PROFILE
        | R5900_SWEEP_PROFILE
        | R5900_FRAME_SWEEP_PROFILE
        | ORBIS_SWEEP_PROFILE
        | CELL_SWEEP_PROFILE
        | RISCV_SWEEP_PROFILE
        | POWER_SWEEP_PROFILE
        | MIPS_SWEEP_PROFILE
        | SPARC_SWEEP_PROFILE
        | AVR_SWEEP_PROFILE
        | XTENSA_SWEEP_PROFILE
        | LEGACY_V71_SWEEP_PROFILE => crate::ir::NATIVE_IR_SCHEMA_VERSION,
        POWER_FLOAT_SWEEP_PROFILE
        | POWER_SWITCH_SWEEP_PROFILE
        | POWER_TAIL_CALL_SWEEP_PROFILE
        | POWER_CALLEE_READS_SWEEP_PROFILE => crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION,
        LEGACY_V69_SWEEP_PROFILE
        | LEGACY_V68_SWEEP_PROFILE
        | LEGACY_V67_SWEEP_PROFILE
        | LEGACY_V66_SWEEP_PROFILE
        | LEGACY_V65_SWEEP_PROFILE => crate::ir::AARCH64_DIT_IR_SCHEMA_VERSION,
        LEGACY_V64_SWEEP_PROFILE
        | LEGACY_V63_SWEEP_PROFILE
        | LEGACY_V62_SWEEP_PROFILE
        | LEGACY_V61_SWEEP_PROFILE
        | LEGACY_V60_SWEEP_PROFILE
        | LEGACY_V59_SWEEP_PROFILE
        | LEGACY_V58_SWEEP_PROFILE
        | LEGACY_V57_SWEEP_PROFILE
        | LEGACY_V56_SWEEP_PROFILE
        | LEGACY_V55_SWEEP_PROFILE
        | LEGACY_V54_SWEEP_PROFILE => crate::ir::MIPS_O32_IR_SCHEMA_VERSION,
        LEGACY_V53_SWEEP_PROFILE => crate::ir::MIPS_I_IR_SCHEMA_VERSION,
        LEGACY_V52_SWEEP_PROFILE => crate::ir::AARCH64_PAC_LR_IR_SCHEMA_VERSION,
        LEGACY_V51_SWEEP_PROFILE
        | LEGACY_V50_SWEEP_PROFILE
        | LEGACY_V49_SWEEP_PROFILE
        | LEGACY_V48_SWEEP_PROFILE
        | LEGACY_V47_SWEEP_PROFILE => crate::ir::NATIVE_COVERAGE_IR_SCHEMA_VERSION,
        LEGACY_V46_SWEEP_PROFILE => IR_SCHEMA_VERSION,
        LEGACY_V45_SWEEP_PROFILE => X86_CORE_IR_SCHEMA_VERSION,
        LEGACY_V44_SWEEP_PROFILE => AARCH64_PACKED_FP_IR_SCHEMA_VERSION,
        LEGACY_V43_SWEEP_PROFILE => AARCH64_ARITHMETIC_IR_SCHEMA_VERSION,
        LEGACY_V42_SWEEP_PROFILE => AARCH64_ROUNDING_IR_SCHEMA_VERSION,
        LEGACY_V41_SWEEP_PROFILE => AARCH64_SCALAR_FP_IR_SCHEMA_VERSION,
        LEGACY_V40_SWEEP_PROFILE => ARM32_PARALLEL_IR_SCHEMA_VERSION,
        LEGACY_V39_SWEEP_PROFILE => ARM32_WIDE_IR_SCHEMA_VERSION,
        LEGACY_V38_SWEEP_PROFILE => ARM32_TRANSFERS_IR_SCHEMA_VERSION,
        LEGACY_V37_SWEEP_PROFILE => THUMB_IT_IR_SCHEMA_VERSION,
        LEGACY_V36_SWEEP_PROFILE => ARM32_CONTROL_IR_SCHEMA_VERSION,
        LEGACY_V35_SWEEP_PROFILE => ARM32_IR_SCHEMA_VERSION,
        LEGACY_V34_SWEEP_PROFILE => I386_SEGMENT_IR_SCHEMA_VERSION,
        LEGACY_V33_SWEEP_PROFILE => I386_GO_CALL_IR_SCHEMA_VERSION,
        LEGACY_V32_SWEEP_PROFILE => I386_INTEGER_IR_SCHEMA_VERSION,
        LEGACY_V31_SWEEP_PROFILE | LEGACY_V30_SWEEP_PROFILE => I386_IR_SCHEMA_VERSION,
        LEGACY_V29_SWEEP_PROFILE => PACKED_INTEGER_IR_SCHEMA_VERSION,
        LEGACY_V28_SWEEP_PROFILE => AARCH64_MULTI_VECTOR_IR_SCHEMA_VERSION,
        LEGACY_V27_SWEEP_PROFILE => AARCH64_VECTOR_IR_SCHEMA_VERSION,
        LEGACY_V26_SWEEP_PROFILE => PE_IMPORT_IR_SCHEMA_VERSION,
        LEGACY_V25_SWEEP_PROFILE | LEGACY_V24_SWEEP_PROFILE => GO_CALL_IR_SCHEMA_VERSION,
        LEGACY_V23_SWEEP_PROFILE => WIDE_INTEGER_IR_SCHEMA_VERSION,
        LEGACY_V22_SWEEP_PROFILE => VECTOR_IR_SCHEMA_VERSION,
        LEGACY_V21_SWEEP_PROFILE | LEGACY_V20_SWEEP_PROFILE => RETURN_IR_SCHEMA_VERSION,
        LEGACY_V19_SWEEP_PROFILE => BITFIELD_IR_SCHEMA_VERSION,
        LEGACY_V18_SWEEP_PROFILE => PREVIOUS_IR_SCHEMA_VERSION,
        _ => LEGACY_IR_SCHEMA_VERSION,
    };
    let semantic = match name {
        // The row-83 dispatcher for the ELF inputs of the two formats it
        // selects: its readable twin keeps the graph's earlier selection
        // for a function row 83 does not pick.
        ELF_X64_FLOAT_VALUES_SWEEP_PROFILE | ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::system_float_values())
        }
        MACHO_AARCH64_SYSTEM_SWEEP_PROFILE | MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::macho_aarch64_system_dispatch())
        }
        THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
        | THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
        | MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE
        | ELF_AARCH64_SYSTEM_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::aarch64_system_dispatch())
        }
        READABLE_SWEEP_PROFILE
        | PE_X64_HANDLER_KIND_SWEEP_PROFILE
        | PE_X64_FH4_THROW_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::x86_vex_extract())
        }
        PE_X64_PACKED_CONVERT_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::x86_packed_convert())
        }
        PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::pe_catch_continuation())
        }
        PE_X64_FLOAT_VALUES_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::x86_float_values())
        }
        PE_X64_CARRIED_LOAD_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::x86_carried_load())
        }
        PE_AARCH64_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::aarch64_pe_gaps())
        }
        PE_I386_ABI_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::i386_abi())
        }
        // The row-84 dispatcher: its readable twin keeps row 79 for a
        // function without a direct call, and every other graph's earlier
        // selection.
        PE_I386_IMPORT_THUNKS_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::pe_i386_import_thunks())
        }
        PE_X64_GUARD_DISPATCH_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::x86_guard_dispatch())
        }
        PE_X64_RESOURCE_CALLS_SWEEP_PROFILE | PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::pe_resource_calls())
        }
        MACHO_READABLE_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::aarch64_aes_dispatch())
        }
        PE_X64_VEX_EXTRACT_SWEEP_PROFILE => semantic_profiles::x86_vex_extract(),
        PPU_SWEEP_PROFILE => semantic_profiles::ppu_condition(),
        SPU_SWEEP_PROFILE => semantic_profiles::spu_local_store(),
        R5900_CONDITIONAL_MOVE_SWEEP_PROFILE => semantic_profiles::r5900_conditional_move(),
        R5900_FLOAT_MEMORY_SWEEP_PROFILE => semantic_profiles::r5900_float_memory(),
        R5900_QUADWORD_MEMORY_SWEEP_PROFILE
        | R5900_TAIL_CALL_SWEEP_PROFILE
        | R5900_DISCOVERY_SWEEP_PROFILE
        | R5900_FRAME_LOCALS_SWEEP_PROFILE
        | R5900_CALLEE_READS_SWEEP_PROFILE => semantic_profiles::r5900_quadword_memory(),
        MACHO_ARC_SWEEP_PROFILE => semantic_profiles::macho_arc(),
        AARCH64_AES_SWEEP_PROFILE
        | MACHO_AARCH64_AES_SWEEP_PROFILE
        | MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE => semantic_profiles::aarch64_aes_dispatch(),
        AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE => semantic_profiles::aarch64_vector_compare_add(),
        MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE => semantic_profiles::macho_vector_compare_add(),
        MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE | MACHO_ACTION_PAD_SWEEP_PROFILE => {
            semantic_profiles::macho_darwin_stack_check_x12_dispatch()
        }
        MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE => {
            semantic_profiles::macho_darwin_stack_check_dispatch()
        }
        SWEEP_PROFILE
        | MACHO_SELECTOR_TAIL_SWEEP_PROFILE
        | XBE_SWEEP_PROFILE
        | R5900_SWEEP_PROFILE
        | R5900_FRAME_SWEEP_PROFILE
        | ORBIS_SWEEP_PROFILE
        | CELL_SWEEP_PROFILE
        | RISCV_SWEEP_PROFILE
        | POWER_SWEEP_PROFILE
        | MIPS_SWEEP_PROFILE
        | SPARC_SWEEP_PROFILE
        | AVR_SWEEP_PROFILE
        | XTENSA_SWEEP_PROFILE
        | LEGACY_V71_SWEEP_PROFILE => semantic_profiles::pre_ppu_condition(),
        POWER_FLOAT_SWEEP_PROFILE
        | POWER_SWITCH_SWEEP_PROFILE
        | POWER_TAIL_CALL_SWEEP_PROFILE
        | POWER_CALLEE_READS_SWEEP_PROFILE => {
            semantic_profiles::with_readable(semantic_profiles::power_float())
        }
        LEGACY_V69_SWEEP_PROFILE | LEGACY_V68_SWEEP_PROFILE => {
            semantic_profiles::macho_cleanup_branch_dit()
        }
        LEGACY_V67_SWEEP_PROFILE => {
            semantic_profiles::profile(semantic_profiles::MACHO_CLEANUP_MEMORY_DIT_PROFILE)
                .expect("historical Mach-O cleanup memory profile")
        }
        LEGACY_V66_SWEEP_PROFILE => {
            semantic_profiles::profile(semantic_profiles::MACHO_CLEANUP_DIT_PROFILE)
                .expect("historical Mach-O cleanup profile")
        }
        LEGACY_V65_SWEEP_PROFILE => semantic_profiles::aarch64_dit(),
        LEGACY_V64_SWEEP_PROFILE | LEGACY_V63_SWEEP_PROFILE => semantic_profiles::go_recovery(),
        LEGACY_V62_SWEEP_PROFILE
        | LEGACY_V61_SWEEP_PROFILE
        | LEGACY_V60_SWEEP_PROFILE
        | LEGACY_V59_SWEEP_PROFILE
        | LEGACY_V58_SWEEP_PROFILE
        | LEGACY_V57_SWEEP_PROFILE
        | LEGACY_V56_SWEEP_PROFILE
        | LEGACY_V55_SWEEP_PROFILE
        | LEGACY_V54_SWEEP_PROFILE => semantic_profiles::native(),
        LEGACY_V53_SWEEP_PROFILE => semantic_profiles::profile(semantic_profiles::MIPS_I_PROFILE)
            .expect("historical MIPS-I profile"),
        LEGACY_V52_SWEEP_PROFILE => {
            semantic_profiles::profile(semantic_profiles::AARCH64_PAC_LR_PROFILE)
                .expect("historical PAC-LR profile")
        }
        LEGACY_V51_SWEEP_PROFILE
        | LEGACY_V50_SWEEP_PROFILE
        | LEGACY_V49_SWEEP_PROFILE
        | LEGACY_V48_SWEEP_PROFILE
        | LEGACY_V47_SWEEP_PROFILE => {
            semantic_profiles::profile(semantic_profiles::NATIVE_HIR_PROFILE)
                .expect("historical native profile")
        }
        _ => semantic_profiles::legacy_for_ir(ir_schema_version),
    };
    ProfileKey {
        name: name.to_owned(),
        function_limits: if matches!(
            name,
            CELL_SWEEP_PROFILE | PPU_SWEEP_PROFILE | SPU_SWEEP_PROFILE
        ) {
            CELL_FUNCTION_LIMITS
        } else {
            FUNCTION_LIMITS
        },
        large_pe_x64_function_limits: matches!(
            name,
            SWEEP_PROFILE
                | PE_X64_HANDLER_KIND_SWEEP_PROFILE
                | PE_X64_FH4_THROW_SWEEP_PROFILE
                | PE_X64_PACKED_CONVERT_SWEEP_PROFILE
                | PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE
                | PE_X64_FLOAT_VALUES_SWEEP_PROFILE
                | PE_X64_CARRIED_LOAD_SWEEP_PROFILE
                | PE_AARCH64_SWEEP_PROFILE
                | PE_I386_ABI_SWEEP_PROFILE
                | PE_I386_IMPORT_THUNKS_SWEEP_PROFILE
                | PE_X64_GUARD_DISPATCH_SWEEP_PROFILE
                | PE_X64_RESOURCE_CALLS_SWEEP_PROFILE
                | PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE
                | READABLE_SWEEP_PROFILE
                | ELF_X64_FLOAT_VALUES_SWEEP_PROFILE
                | ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE
                | MACHO_READABLE_SWEEP_PROFILE
                | ELF_AARCH64_SYSTEM_SWEEP_PROFILE
                | PE_X64_VEX_EXTRACT_SWEEP_PROFILE
                | MACHO_SELECTOR_TAIL_SWEEP_PROFILE
                | MACHO_ARC_SWEEP_PROFILE
                | AARCH64_AES_SWEEP_PROFILE
                | MACHO_AARCH64_AES_SWEEP_PROFILE
                | AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE
                | MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE
                | MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE
                | MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE
                | MACHO_ACTION_PAD_SWEEP_PROFILE
                | MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE
                | MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
                | THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
                | MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
                | THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
                | MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE
                | LEGACY_V69_SWEEP_PROFILE
                | LEGACY_V68_SWEEP_PROFILE
                | LEGACY_V67_SWEEP_PROFILE
                | LEGACY_V66_SWEEP_PROFILE
                | LEGACY_V65_SWEEP_PROFILE
                | LEGACY_V64_SWEEP_PROFILE
                | LEGACY_V63_SWEEP_PROFILE
                | LEGACY_V62_SWEEP_PROFILE
                | LEGACY_V61_SWEEP_PROFILE
                | LEGACY_V60_SWEEP_PROFILE
                | LEGACY_V59_SWEEP_PROFILE
                | LEGACY_V58_SWEEP_PROFILE
                | LEGACY_V57_SWEEP_PROFILE
                | LEGACY_V56_SWEEP_PROFILE
                | LEGACY_V55_SWEEP_PROFILE
        )
        .then_some(LARGE_PE_X64_FUNCTION_LIMITS),
        semantic_profile: semantic.id,
        ir_schema_version,
        ssa_schema_version: semantic.ssa_schema,
        decompilation_schema_version: semantic.decompilation_schema,
        callee_sources: (!semantic.is_legacy())
            .then(|| crate::decompile::callees::source_digest_for_profile(semantic.id).to_owned()),
        discovery: None,
    }
}

/// The semantic profile a stored sweep profile pins. Only a native profile
/// is looked up by identifier; every other sweep keeps the legacy profile
/// of its IR schema.
fn semantic_profile_of(profile: Option<&ProfileKey>) -> &'static SemanticProfile {
    let ir_schema_version = profile.map_or(LEGACY_IR_SCHEMA_VERSION, |profile| {
        profile.ir_schema_version
    });
    profile
        .and_then(|profile| semantic_profiles::profile(profile.semantic_profile))
        .filter(|semantic| !semantic.is_legacy() && semantic.ir_schema == ir_schema_version)
        .unwrap_or_else(|| semantic_profiles::legacy_for_ir(ir_schema_version))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepStatus {
    Pending,
    InProgress,
    Complete,
    Partial,
    Unsupported,
    Failed,
}

#[derive(Debug, Clone, Serialize)]
pub struct SweepProgress {
    pub binary_id: String,
    pub sweep_id: String,
    pub status: SweepStatus,
    pub discovery_status: DiscoveryStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub discovery_scope: Option<DiscoveryScope>,
    pub discovery_limits: DiscoveryLimits,
    pub function_limits: Limits,
    /// Budget for an exact PE x64 unwind owner whose extent exceeds the base
    /// instruction count in bytes. Each graph records the budget it used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub large_pe_x64_function_limits: Option<Limits>,
    pub decoded_bytes: usize,
    pub decoded_instructions: usize,
    pub scanned_bytes: usize,
    pub unexplored_range_count: usize,
    pub unexplored_bytes: u64,
    /// Number of starts classified as inline data by this sweep's discovery.
    #[serde(skip_serializing_if = "is_zero")]
    pub inferred_macho_data_count: usize,
    pub candidate_count: usize,
    pub pending: usize,
    /// Count of results published by this call to run a sweep slice.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub processed_this_call: Option<usize>,
    pub complete: usize,
    /// Of `complete`, the rows whose pseudocode assumes nothing about any
    /// callee, and the rows that are complete only under the assumptions
    /// their artifacts list. Reported by `sweep_progress` for a sweep of a
    /// native semantic profile; the two add up to `complete`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complete_zero_assumptions: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complete_under_assumptions: Option<usize>,
    pub partial: usize,
    pub unsupported: usize,
    pub failed: usize,
    pub discovery_warnings: Vec<String>,
    /// Notes about the input that the native sweep does not cover (managed
    /// .NET code, for example), read from its headers for this response.
    /// They are not part of the persisted sweep plan.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub input_notes: Vec<String>,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

#[derive(Debug, Serialize)]
pub struct SweepPage {
    pub binary_id: String,
    pub sweep_id: String,
    pub offset: usize,
    pub entries: Vec<SweepEntry>,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct SweepRangePage {
    pub binary_id: String,
    pub sweep_id: String,
    pub offset: usize,
    pub ranges: Vec<ExecutableRange>,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct SweepInlineDataPage {
    pub binary_id: String,
    pub sweep_id: String,
    pub offset: usize,
    pub entries: Vec<MachoInlineDataEntry>,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct SweepEntry {
    pub candidate: FunctionCandidate,
    pub result: Option<SweepResult>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepResultStatus {
    Complete,
    Partial,
    Unsupported,
    Failed,
}

impl SweepResultStatus {
    const ALL: [Self; 4] = [
        Self::Complete,
        Self::Partial,
        Self::Unsupported,
        Self::Failed,
    ];

    fn suffix(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Partial => "partial",
            Self::Unsupported => "unsupported",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepResult {
    pub address: u64,
    pub status: SweepResultStatus,
    pub graph_status: Option<AnalysisStatus>,
    pub graph_artifact_id: Option<String>,
    pub decompilation_status: Option<DecompilationStatus>,
    pub decompilation_artifact_id: Option<String>,
    pub error: Option<String>,
    /// What the pseudocode assumes, for a row of a native semantic
    /// profile: calls under an assumed convention plus register saves it
    /// leaves out. Zero means the status holds without assumptions.
    /// Absent from rows of legacy profiles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assumptions: Option<u32>,
}

/// Why a failed row was recorded. Rows keep the four stored statuses of
/// their sweep profile; the cause is carried by a stable diagnostic prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepFailureKind {
    /// A deterministic analysis, lifting, or validation failure.
    Analysis,
    /// The analysis of this candidate panicked and was isolated.
    Panic,
    /// Every bounded attempt ended in a transient store or I/O error.
    RetriesExhausted,
    /// The candidate ran past the caller's per-candidate deadline.
    Deadline,
    /// The sweep process ended while the candidate was being analyzed (see
    /// `in_flight`): it is recorded instead of being analyzed again.
    Aborted,
}

impl SweepFailureKind {
    /// Classify the bounded diagnostic of a failed sweep row.
    pub fn of_diagnostic(diagnostic: &str) -> Self {
        if diagnostic.starts_with(PANIC_DIAGNOSTIC_PREFIX) {
            Self::Panic
        } else if diagnostic.starts_with(RETRIES_EXHAUSTED_DIAGNOSTIC_PREFIX) {
            Self::RetriesExhausted
        } else if diagnostic.starts_with(DEADLINE_DIAGNOSTIC_PREFIX) {
            Self::Deadline
        } else if diagnostic.starts_with(ABORTED_DIAGNOSTIC_PREFIX) {
            Self::Aborted
        } else {
            Self::Analysis
        }
    }
}

impl SweepResult {
    /// The cause of a failed row, or `None` for any other status.
    pub fn failure_kind(&self) -> Option<SweepFailureKind> {
        (self.status == SweepResultStatus::Failed)
            .then(|| SweepFailureKind::of_diagnostic(self.error.as_deref().unwrap_or_default()))
    }

    /// A failed row that pins no artifact and carries one bounded diagnostic.
    fn failed(address: u64, diagnostic: String) -> Self {
        Self {
            address,
            status: SweepResultStatus::Failed,
            graph_status: None,
            graph_artifact_id: None,
            decompilation_status: None,
            decompilation_artifact_id: None,
            assumptions: None,
            error: Some(diagnostic),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct SweepGraphPin {
    pub address: u64,
    pub artifact_id: String,
}

/// Capture the graph pins published at the time of one directory scan.
pub(crate) fn pinned_graphs(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
) -> Result<(SweepProgress, Vec<SweepGraphPin>)> {
    let (directory, manifest) = open_plan(root, binary_id, sweep_id)?;
    let results = directory.join("results");
    let count = manifest.candidate_count();
    let addresses = manifest.addresses(root, &directory, 0..count)?;
    let mut pins = Vec::new();
    let mut pin = |index: usize, record: SweepResult| {
        ensure!(
            record.address == addresses[index].0,
            "invalid sweep result for candidate {index}"
        );
        if let Some(artifact_id) = record.graph_artifact_id {
            crate::store::validate_binary_id(&artifact_id)?;
            pins.push((
                index,
                SweepGraphPin {
                    address: record.address,
                    artifact_id,
                },
            ));
        }
        Ok(())
    };
    let completed = if manifest.has_batch_results() {
        let index = sweep_results::scan_for_store(root, &results, count)?;
        index.visit(&results, 0..count, pin)?;
        index.statuses
    } else {
        let completed = result_index(root, &directory, count)?;
        for (index, status) in completed.iter().enumerate() {
            let Some(status) = status else { continue };
            let record: SweepResult = read_json_for_store(
                root,
                &result_path(&results, index, *status),
                MAX_RESULT_BYTES,
            )?;
            ensure!(
                record.status == *status,
                "invalid sweep result status for candidate {index}"
            );
            pin(index, record)?;
        }
        completed
    };
    pins.sort_unstable_by_key(|(index, _)| *index);
    Ok((
        progress(&manifest, &completed),
        pins.into_iter().map(|(_, pin)| pin).collect(),
    ))
}

/// Discover candidates once for this input and discovery profile. Preparing the
/// same profile again returns its current progress.
pub fn prepare_sweep(
    root: &Path,
    binary_id: &str,
    limits: DiscoveryLimits,
) -> Result<SweepProgress> {
    match open_snapshot(root, binary_id) {
        Ok(snapshot) => prepare_sweep_with_snapshot(root, binary_id, limits, &snapshot),
        Err(error) => prepare_sweep_without_snapshot(root, binary_id, limits, || Err(error)),
    }
}

/// Discover from a process-local path verified for this binary ID.
pub fn prepare_sweep_with_snapshot(
    root: &Path,
    binary_id: &str,
    limits: DiscoveryLimits,
    snapshot_path: &Path,
) -> Result<SweepProgress> {
    prepare_sweep_with_verified_source(root, binary_id, limits, snapshot_path, || {
        ImageSource::resolve_in_store(root, snapshot_path)
    })
}

/// Discover using an already verified snapshot path to choose the analysis profile.
/// The image resolver is called only for a new plan.
pub fn prepare_sweep_with_verified_source(
    root: &Path,
    binary_id: &str,
    limits: DiscoveryLimits,
    snapshot_path: &Path,
    resolve_image: impl FnOnce() -> Result<ImageSource>,
) -> Result<SweepProgress> {
    let (profile_name, verified_image) = verified_snapshot_sweep_profile(snapshot_path, binary_id)?;
    prepare_sweep_profile(
        root,
        binary_id,
        limits,
        newest_key(profile(profile_name)),
        Some(snapshot_path),
        || match verified_image {
            Some(image) => Ok(SweepPlanImage::Verified(image)),
            None => resolve_image().map(SweepPlanImage::Stored),
        },
    )
}

/// Discover from a caller's verified image resolver. With an already verified
/// snapshot path, use [`prepare_sweep_with_verified_source`] to skip resolving
/// image dependencies when reusing a prepared plan.
pub fn prepare_sweep_with_source(
    root: &Path,
    binary_id: &str,
    limits: DiscoveryLimits,
    resolve_image: impl FnOnce() -> Result<ImageSource>,
) -> Result<SweepProgress> {
    if let Ok(snapshot_path) = open_snapshot(root, binary_id) {
        return prepare_sweep_with_verified_source(
            root,
            binary_id,
            limits,
            &snapshot_path,
            resolve_image,
        );
    }
    prepare_sweep_without_snapshot(root, binary_id, limits, resolve_image)
}

/// Reuse a prepared plan of a binary whose input is no longer in the store.
/// The Mach-O arm64 action-pad plans (v93, v94) are looked up before the
/// plans they replace, so a store that holds both keeps answering with the
/// newer one.
fn prepare_sweep_without_snapshot(
    root: &Path,
    binary_id: &str,
    limits: DiscoveryLimits,
    resolve_image: impl FnOnce() -> Result<ImageSource>,
) -> Result<SweepProgress> {
    for existing_profile in [
        profile(MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE),
        profile(THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE),
        profile(MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE),
        profile(THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE),
        profile(MACHO_AARCH64_SYSTEM_SWEEP_PROFILE),
        profile(MACHO_READABLE_SWEEP_PROFILE),
        profile(MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE),
        profile(MACHO_ACTION_PAD_SWEEP_PROFILE),
    ]
    .into_iter()
    .flat_map(detached_semantic_keys)
    {
        let sweep_id = profile_id_for(limits, &existing_profile)?;
        if sweep_dir(root, binary_id, &sweep_id)?
            .join("manifest.json")
            .try_exists()?
        {
            return prepare_sweep_profile(root, binary_id, limits, existing_profile, None, || {
                resolve_image().map(SweepPlanImage::Stored)
            });
        }
    }
    prepare_earlier_sweep_without_snapshot(root, binary_id, limits, resolve_image)
}

fn prepare_earlier_sweep_without_snapshot(
    root: &Path,
    binary_id: &str,
    limits: DiscoveryLimits,
    resolve_image: impl FnOnce() -> Result<ImageSource>,
) -> Result<SweepProgress> {
    for existing_profile in [
        // Prefer the newest plan in stores that hold more than one version.
        profile(PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE),
        profile(PE_X64_RESOURCE_CALLS_SWEEP_PROFILE),
        profile(PE_X64_GUARD_DISPATCH_SWEEP_PROFILE),
        profile(PE_AARCH64_SWEEP_PROFILE),
        profile(PE_I386_IMPORT_THUNKS_SWEEP_PROFILE),
        profile(PE_I386_ABI_SWEEP_PROFILE),
        profile(PE_X64_CARRIED_LOAD_SWEEP_PROFILE),
        profile(PE_X64_FLOAT_VALUES_SWEEP_PROFILE),
        profile(PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE),
        profile(PE_X64_PACKED_CONVERT_SWEEP_PROFILE),
        profile(PE_X64_FH4_THROW_SWEEP_PROFILE),
        profile(PE_X64_HANDLER_KIND_SWEEP_PROFILE),
        profile(ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE),
        profile(ELF_X64_FLOAT_VALUES_SWEEP_PROFILE),
        profile(ELF_AARCH64_SYSTEM_SWEEP_PROFILE),
        profile(READABLE_SWEEP_PROFILE),
        profile(PE_X64_VEX_EXTRACT_SWEEP_PROFILE),
        profile(AARCH64_AES_SWEEP_PROFILE),
        profile(MACHO_AARCH64_AES_SWEEP_PROFILE),
        profile(MACHO_EARLY_STACK_FAILURE_SWEEP_PROFILE),
        profile(MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE),
        profile(MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE),
        profile(MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE),
        profile(MACHO_ARC_SWEEP_PROFILE),
        profile(MACHO_SELECTOR_TAIL_SWEEP_PROFILE),
        profile(AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE),
        profile(SPU_SWEEP_PROFILE),
        profile(PPU_SWEEP_PROFILE),
        profile(CELL_SWEEP_PROFILE),
        profile(RISCV_SWEEP_PROFILE),
        profile(POWER_CALLEE_READS_SWEEP_PROFILE),
        profile(POWER_TAIL_CALL_SWEEP_PROFILE),
        profile(POWER_SWITCH_SWEEP_PROFILE),
        profile(POWER_FLOAT_SWEEP_PROFILE),
        profile(POWER_SWEEP_PROFILE),
        profile(MIPS_SWEEP_PROFILE),
        profile(SPARC_SWEEP_PROFILE),
        profile(AVR_SWEEP_PROFILE),
        profile(XTENSA_SWEEP_PROFILE),
        profile(ORBIS_SWEEP_PROFILE),
        profile(XBE_SWEEP_PROFILE),
        profile(R5900_CALLEE_READS_SWEEP_PROFILE),
        profile(R5900_FRAME_LOCALS_SWEEP_PROFILE),
        profile(R5900_DISCOVERY_SWEEP_PROFILE),
        profile(R5900_TAIL_CALL_SWEEP_PROFILE),
        profile(R5900_QUADWORD_MEMORY_SWEEP_PROFILE),
        profile(R5900_FLOAT_MEMORY_SWEEP_PROFILE),
        profile(R5900_CONDITIONAL_MOVE_SWEEP_PROFILE),
        profile(R5900_FRAME_SWEEP_PROFILE),
        profile(R5900_SWEEP_PROFILE),
        profile(LEGACY_V71_SWEEP_PROFILE),
        current_profile(),
    ]
    .into_iter()
    .flat_map(detached_semantic_keys)
    {
        let sweep_id = profile_id_for(limits, &existing_profile)?;
        if sweep_dir(root, binary_id, &sweep_id)?
            .join("manifest.json")
            .try_exists()?
        {
            return prepare_sweep_profile(root, binary_id, limits, existing_profile, None, || {
                resolve_image().map(SweepPlanImage::Stored)
            });
        }
    }
    let resolved = resolve_image();
    let profile_name = match &resolved {
        Ok(ImageSource::Native(path)) => snapshot_sweep_profile(path).0,
        Ok(ImageSource::MachoSlice { .. }) => MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        Ok(ImageSource::Fileset { parent, .. } | ImageSource::Dyld { parent, .. })
            if arm64_view_parent(parent) =>
        {
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE
        }
        _ => SWEEP_PROFILE,
    };
    prepare_sweep_profile(
        root,
        binary_id,
        limits,
        newest_key(profile(profile_name)),
        None,
        || resolved.map(SweepPlanImage::Stored),
    )
}

/// Whether the parent of a fileset or dyld cache view holds arm64 code: a
/// 64-bit little-endian Mach-O for ARM64, or a dyld cache whose magic names
/// an arm64 architecture. Only the first 16 bytes are read.
fn arm64_view_parent(parent: &Path) -> bool {
    let mut header = [0u8; 16];
    let Ok(mut file) = File::open(parent) else {
        return false;
    };
    if file.read_exact(&mut header).is_err() {
        return false;
    }
    if header[..4] == 0xfeed_facf_u32.to_le_bytes() {
        return header[4..8] == 0x0100_000c_u32.to_le_bytes(); // CPU_TYPE_ARM64
    }
    header.starts_with(b"dyld_v1") && {
        let architecture = header[7..].trim_ascii_start();
        architecture.starts_with(b"arm64") && !architecture.starts_with(b"arm64_32")
    }
}

/// A stored fileset or dyld cache view (`objects/<xx>/<id>/input.bin`, the
/// eight-byte magic then the parent's binary ID) whose parent input in the
/// same store holds arm64 code. Only the view's first 72 bytes and the
/// parent's first 16 are read.
fn arm64_view_reference(path: &Path, file: &mut File) -> bool {
    let mut id = [0u8; 64];
    if file.read_exact(&mut id).is_err() || !id.iter().all(u8::is_ascii_hexdigit) {
        return false;
    }
    let Ok(id) = std::str::from_utf8(&id) else {
        return false;
    };
    let Some(objects) = path.parent().and_then(Path::parent).and_then(Path::parent) else {
        return false;
    };
    let stored = objects.join(&id[..2]).join(id).join("input.bin");
    if stored.is_file() {
        return arm64_view_parent(&stored);
    }
    // A dyld view selected in place names an original cache file; it is
    // re-verified before its header picks the profile.
    crate::dyld_inplace::resolve_member(path, id)
        .ok()
        .flatten()
        .is_some_and(|original| arm64_view_parent(&original))
}

/// Whether the file is a PE32 image for i386 (machine 0x14c, optional
/// header magic 0x10b). The image parser validates the rest.
fn snapshot_is_pe32_i386(file: &mut File) -> bool {
    let mut offset = [0; 4];
    if file.seek(SeekFrom::Start(0x3c)).is_err() || file.read_exact(&mut offset).is_err() {
        return false;
    }
    let offset = u64::from(u32::from_le_bytes(offset));
    let mut header = [0; 26];
    offset >= 64
        && file.seek(SeekFrom::Start(offset)).is_ok()
        && file.read_exact(&mut header).is_ok()
        && &header[..6] == b"PE\0\0\x4c\x01"
        && u16::from_le_bytes([header[20], header[21]]) >= 2
        && header[24..] == [0x0b, 0x01]
}

/// The machine of a PE32+ image header (`0x8664` x64, `0xaa64` ARM64).
fn snapshot_pe32_plus_machine(file: &mut File) -> Option<u16> {
    let mut offset = [0; 4];
    if file.seek(SeekFrom::Start(0x3c)).is_err() || file.read_exact(&mut offset).is_err() {
        return None;
    }
    let offset = u64::from(u32::from_le_bytes(offset));
    let mut header = [0; 26];
    // The image parser still validates the rest of the header and mappings.
    (offset >= 64
        && file.seek(SeekFrom::Start(offset)).is_ok()
        && file.read_exact(&mut header).is_ok()
        && &header[..4] == b"PE\0\0"
        && u16::from_le_bytes([header[20], header[21]]) >= 2
        && header[24..] == [0x0b, 0x02])
    .then(|| u16::from_le_bytes([header[4], header[5]]))
}

const MACHO_AES_HEADER_BYTES: usize = 32;

// The thin desktop test chose between v111 and v110; v117 serves both, and
// the tests keep checking the rule those plans were made with.
#[cfg_attr(not(test), allow(dead_code))]
fn macho_aes_commands_size(data: &[u8]) -> Option<usize> {
    use object::macho::{CPU_SUBTYPE_ARM64_ALL, MH_EXECUTE, MachHeader64};
    use object::read::macho::MachHeader as _;

    if !crate::image::is_thin_arm64_macho(data) {
        return None;
    }
    let endian = object::LittleEndian;
    let header = MachHeader64::parse(data, 0).ok()?;
    let bytes = header.sizeofcmds(endian) as usize;
    (header.cpusubtype(endian) == CPU_SUBTYPE_ARM64_ALL.into()
        && header.filetype(endian) == MH_EXECUTE
        && (1..=256).contains(&header.ncmds(endian))
        && (24..=16 * 1024).contains(&bytes))
    .then_some(bytes)
}

#[cfg_attr(not(test), allow(dead_code))]
fn thin_macho_aes_sweep_header(data: &[u8]) -> bool {
    use object::macho::{
        BuildVersionCommand, LC_BUILD_VERSION, LC_VERSION_MIN_IPHONEOS, LC_VERSION_MIN_MACOSX,
        LC_VERSION_MIN_TVOS, LC_VERSION_MIN_WATCHOS, MachHeader64, PLATFORM_MACOS,
    };
    use object::read::macho::MachHeader as _;

    let Some(size) = macho_aes_commands_size(data) else {
        return false;
    };
    let endian = object::LittleEndian;
    let Ok(header) = MachHeader64::parse(data, 0) else {
        return false;
    };
    let Ok(commands) = header.load_commands(endian, data, 0) else {
        return false;
    };
    let mut seen_platform = false;
    let mut parsed = 0;
    for command in commands {
        let Ok(command) = command else {
            return false;
        };
        if command.cmdsize() % 8 != 0 {
            return false;
        }
        parsed += command.cmdsize() as usize;
        match command.cmd() {
            LC_BUILD_VERSION => {
                let Ok(build) = command.data::<BuildVersionCommand<_>>() else {
                    return false;
                };
                if seen_platform
                    || build.platform.get(endian) != PLATFORM_MACOS
                    || 24 + u64::from(build.ntools.get(endian)) * 8 != u64::from(command.cmdsize())
                {
                    return false;
                }
                seen_platform = true;
            }
            LC_VERSION_MIN_MACOSX
            | LC_VERSION_MIN_IPHONEOS
            | LC_VERSION_MIN_TVOS
            | LC_VERSION_MIN_WATCHOS => return false,
            _ => {}
        }
    }
    seen_platform && parsed == size
}

#[allow(dead_code)]
fn snapshot_is_thin_macho_aes(file: &mut File, already_read: &[u8]) -> bool {
    // Only the fixed header and a bounded command area are read. The normal
    // Mach-O image parser still validates mappings and discovery inputs.
    let mut header = [0; MACHO_AES_HEADER_BYTES];
    header[..8].copy_from_slice(&already_read[..8]);
    if file.read_exact(&mut header[8..]).is_err() {
        return false;
    }
    let Some(size) = macho_aes_commands_size(&header) else {
        return false;
    };
    let mut data = vec![0; MACHO_AES_HEADER_BYTES + size];
    data[..MACHO_AES_HEADER_BYTES].copy_from_slice(&header);
    file.read_exact(&mut data[MACHO_AES_HEADER_BYTES..]).is_ok()
        && thin_macho_aes_sweep_header(&data)
}

fn snapshot_sweep_profile(path: &Path) -> (&'static str, bool) {
    use object::macho::{CPU_TYPE_X86_64, MH_EXECUTE, MH_MAGIC_64};
    let Ok(mut file) = File::open(path) else {
        return (SWEEP_PROFILE, false);
    };
    let mut header = [0; 40];
    let Ok(()) = file.read_exact(&mut header[..4]) else {
        return (SWEEP_PROFILE, false);
    };
    if &header[..4] == crate::xbe::MAGIC {
        return (XBE_SWEEP_PROFILE, false);
    }
    if header.starts_with(b"MZ") {
        return (
            match snapshot_pe32_plus_machine(&mut file) {
                Some(0x8664) => PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE,
                Some(0xaa64) => PE_AARCH64_SWEEP_PROFILE,
                _ if snapshot_is_pe32_i386(&mut file) => PE_I386_IMPORT_THUNKS_SWEEP_PROFILE,
                _ => SWEEP_PROFILE,
            },
            false,
        );
    }
    if file.read_exact(&mut header[4..8]).is_err() {
        return (SWEEP_PROFILE, false);
    }
    // Every Mach-O arm64 input plans v117 (thin desktop executables planned
    // v111 and the others v110 before).
    if crate::image::is_thin_arm64_macho(&header) {
        return (MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE, false);
    }
    if crate::macho_slice_view::has_magic(&header) {
        return (MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE, false);
    }
    if (crate::fileset_view::has_magic(&header) || crate::dyld_view::has_magic(&header))
        && arm64_view_reference(path, &mut file)
    {
        return (MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE, false);
    }
    if header.starts_with(b"\x7fELF") && file.read_exact(&mut header[8..]).is_ok() {
        if let Some(isa) = crate::cell_decode::CellIsa::for_elf_header(&header) {
            let profile = match isa {
                crate::cell_decode::CellIsa::Ppu => PPU_SWEEP_PROFILE,
                crate::cell_decode::CellIsa::Spu => SPU_SWEEP_PROFILE,
            };
            return (profile, false);
        }
        if crate::mips::is_r5900_elf_header(&header) {
            return (R5900_CALLEE_READS_SWEEP_PROFILE, false);
        }
        if header[5] == 1 && header[18..20] == crate::riscv::EM_RISCV.to_le_bytes() {
            return (RISCV_SWEEP_PROFILE, false);
        }
        if crate::power::Variant::for_elf_header(&header).is_some() {
            return (POWER_CALLEE_READS_SWEEP_PROFILE, false);
        }
        if crate::mips64::Variant::for_elf_file(path).is_some() {
            return (MIPS_SWEEP_PROFILE, false);
        }
        if crate::sparc::Variant::for_elf_header(&header).is_some() {
            return (SPARC_SWEEP_PROFILE, false);
        }
        if crate::avr::is_avr_elf_header(&header) {
            return (AVR_SWEEP_PROFILE, false);
        }
        if crate::xtensa::is_xtensa_elf_header(&header) {
            return (XTENSA_SWEEP_PROFILE, false);
        }
        match (header[4], header[5], header[6], &header[18..20]) {
            (2, 1, 1, [183, 0]) => {
                return (ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE, false);
            }
            (2, 2, 1, [0, 183]) => return (AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE, false),
            _ => {}
        }
        if header[4..7] == [2, 1, 1]
            && header[18..20] == [62, 0]
            && crate::discovery::is_orbis_elf_file(path)
        {
            return (ORBIS_SWEEP_PROFILE, false);
        }
        if header[4..7] == [2, 1, 1] && header[18..20] == [62, 0] {
            return (ELF_X64_FLOAT_VALUES_SWEEP_PROFILE, false);
        }
    }
    let thin_intel_executable = header[..4] == MH_MAGIC_64.to_le_bytes()
        && header[4..8] == CPU_TYPE_X86_64.0.to_le_bytes()
        && file.read_exact(&mut header[8..16]).is_ok()
        && header[12..16] == MH_EXECUTE.0.to_le_bytes();
    if !thin_intel_executable
        && let Ok(meta) = file.metadata()
        && meta.len() >= crate::dol::HEADER_SIZE as u64
    {
        let mut dol_header = [0_u8; crate::dol::HEADER_SIZE];
        if file.seek(SeekFrom::Start(0)).is_ok()
            && file.read_exact(&mut dol_header).is_ok()
            && crate::dol::probe(&dol_header, meta.len()).is_some()
        {
            return (POWER_CALLEE_READS_SWEEP_PROFILE, false);
        }
    }
    (SWEEP_PROFILE, thin_intel_executable)
}

fn verified_snapshot_sweep_profile(
    path: &Path,
    binary_id: &str,
) -> Result<(&'static str, Option<Box<Image>>)> {
    let (ordinary, thin_intel_executable) = snapshot_sweep_profile(path);
    if !thin_intel_executable {
        return Ok((ordinary, None));
    }
    let Some(bytes) = crate::native_view::capture_sweep_input(path, binary_id)? else {
        return Ok((ordinary, None));
    };
    if let Ok(image) = Image::open_snapshot_bytes(path, bytes)
        && !image.macho_early_stack_failure_slots().is_empty()
    {
        // Plan discovery and evidence select the key using the same
        // immutable bytes, even if the store path is replaced later.
        return Ok((
            MACHO_EARLY_STACK_FAILURE_SWEEP_PROFILE,
            Some(Box::new(image)),
        ));
    }
    Ok((ordinary, None))
}

fn prepare_sweep_profile<'a>(
    root: &Path,
    binary_id: &str,
    limits: DiscoveryLimits,
    profile: ProfileKey,
    snapshot_path: Option<&Path>,
    resolve_image: impl FnOnce() -> Result<SweepPlanImage<'a>>,
) -> Result<SweepProgress> {
    prepare_sweep_plan(
        root,
        binary_id,
        limits,
        profile,
        resolve_image,
        |sweep_id, _| {
            with_input_notes(
                root,
                snapshot_path,
                sweep_progress(root, binary_id, sweep_id)?,
            )
        },
    )
}

enum SweepPlanImage<'a> {
    Stored(ImageSource),
    Verified(Box<Image>),
    Compact(&'a CapturedDraftSnapshot),
}

impl SweepPlanImage<'_> {
    fn open(self) -> Result<Image> {
        match self {
            Self::Stored(source) => source.open(),
            Self::Verified(image) => Ok(*image),
            Self::Compact(capture) => capture.open_image(),
        }
    }
}

fn prepare_sweep_plan<'a, T>(
    root: &Path,
    binary_id: &str,
    limits: DiscoveryLimits,
    profile: ProfileKey,
    resolve_image: impl FnOnce() -> Result<SweepPlanImage<'a>>,
    ready: impl FnOnce(&str, bool) -> Result<T>,
) -> Result<T> {
    let sweep_id = profile_id_for(limits, &profile)?;
    let directory = sweep_dir(root, binary_id, &sweep_id)?;
    // Created through the store's checked path, so a planted link below
    // the store root is refused rather than followed (STO-M1).
    for leaf in ["results", "claims"] {
        crate::store::store_directory(root, &["sweeps", binary_id, &sweep_id, leaf], true)?;
    }
    let path = directory.join("manifest.json");
    if path.try_exists()? {
        sync_sweep_plan(root, &directory)?;
        return ready(&sweep_id, false);
    }

    let lock = open_lock(&directory.join("prepare.lock"))?;
    lock.lock()?;
    let fresh = !path.try_exists()?;
    if fresh {
        // A store or I/O failure while resolving the input is returned, not
        // sealed into the plan: only properties of the input (an image that
        // does not open, an object that cannot be laid out) become a
        // persisted failed or unsupported state.
        let resolved = match resolve_image() {
            Err(error)
                if !crate::image::is_object_layout_failure(&error)
                    && crate::image::unsupported_object(&error).is_none() =>
            {
                return Err(error);
            }
            resolved => resolved,
        };
        let discovery = match resolved.and_then(SweepPlanImage::open) {
            Ok(image) => discover_with_policy(
                &image,
                limits,
                DiscoveryPolicy {
                    xbe_exports: profile.name == XBE_SWEEP_PROFILE,
                    elf_plt: profile.name == ORBIS_SWEEP_PROFILE,
                    pe_hybrid_code_map: profile.name == PE_AARCH64_SWEEP_PROFILE,
                    stub_sections_and_padding: profile.discovery.as_deref()
                        == Some(STUB_PADDING_DISCOVERY),
                    objc_tail_stubs: matches!(
                        profile.name.as_str(),
                        MACHO_SELECTOR_TAIL_SWEEP_PROFILE
                            | MACHO_ARC_SWEEP_PROFILE
                            | MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE
                            | MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE
                            | MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE
                            | MACHO_AARCH64_AES_SWEEP_PROFILE
                            | MACHO_ACTION_PAD_SWEEP_PROFILE
                            | MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE
                            | MACHO_READABLE_SWEEP_PROFILE
                            | MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
                            | THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
                            | MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
                            | THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
                            | MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE
                    ),
                    power_seeds: matches!(
                        profile.name.as_str(),
                        POWER_FLOAT_SWEEP_PROFILE
                            | POWER_SWITCH_SWEEP_PROFILE
                            | POWER_TAIL_CALL_SWEEP_PROFILE
                            | POWER_CALLEE_READS_SWEEP_PROFILE
                    ),
                    r5900_frames: matches!(
                        profile.name.as_str(),
                        R5900_FRAME_SWEEP_PROFILE
                            | R5900_CONDITIONAL_MOVE_SWEEP_PROFILE
                            | R5900_FLOAT_MEMORY_SWEEP_PROFILE
                            | R5900_QUADWORD_MEMORY_SWEEP_PROFILE
                            | R5900_TAIL_CALL_SWEEP_PROFILE
                            | R5900_DISCOVERY_SWEEP_PROFILE
                            | R5900_FRAME_LOCALS_SWEEP_PROFILE
                            | R5900_CALLEE_READS_SWEEP_PROFILE
                    ),
                },
            ),
            Err(error) => {
                // An input of another kind is an unsupported state that
                // names the tool for it; a damaged native image failed.
                let routed = crate::image::unsupported_object(&error)
                    .map(str::to_owned)
                    .or_else(|| {
                        crate::image::unsupported_native_layout(&error)
                            .then(|| bounded_error(&error))
                    })
                    .or_else(|| {
                        open_snapshot(root, binary_id)
                            .ok()
                            .and_then(|snapshot| unsupported_input(&snapshot))
                    });
                Discovery {
                    status: if routed.is_some() {
                        DiscoveryStatus::Unsupported
                    } else {
                        DiscoveryStatus::Failed
                    },
                    scope: None,
                    limits,
                    candidates: Vec::new(),
                    unexplored_ranges: Vec::new(),
                    inferred_macho_data: Vec::new(),
                    decoded_instructions: 0,
                    decoded_bytes: 0,
                    scanned_bytes: 0,
                    warnings: vec![routed.unwrap_or_else(|| bounded_error(&error))],
                    limits_reached: Vec::new(),
                }
            }
        };
        link_sealed_plan(
            &directory,
            &path,
            binary_id,
            &sweep_id,
            profile,
            discovery,
            inline_draft_barriers(root),
        )?;
    }
    sync_sweep_plan(root, &directory)?;
    ready(&sweep_id, fresh)
}

/// Add the notes [`input_notes`] reads from the stored input's headers.
fn with_input_notes(
    root: &Path,
    snapshot_path: Option<&Path>,
    mut progress: SweepProgress,
) -> Result<SweepProgress> {
    if let Some(snapshot) = snapshot_path {
        progress.input_notes = input_notes(snapshot);
    } else if let Ok(snapshot) = open_snapshot(root, &progress.binary_id) {
        progress.input_notes = input_notes(&snapshot);
    }
    Ok(progress)
}

/// Notes about code the native sweep does not cover, read from the input's
/// headers: a PE with a CLI header holds managed (CIL) code, which the CIL
/// tools analyze. Bounded: at most 4 KiB of headers are read.
pub fn input_notes(path: &Path) -> Vec<String> {
    let mut notes = Vec::new();
    if pe_has_cli_header(path).unwrap_or(false) {
        notes.push(
            "this PE holds managed .NET (CIL) code: the native sweep analyzes only its native \
             code (often a single CLR entry stub). Analyze the CIL methods with the CIL tools: \
             CLI cil-sweep-prepare, cil-sweep-run and cil-decompile; MCP prepare_cil_sweep, \
             run_cil_sweep_slice, read_cil_sweep and decompile_cil_method"
                .to_owned(),
        );
    }
    notes
}

fn pe_has_cli_header(path: &Path) -> Result<bool> {
    let mut head = Vec::with_capacity(4096);
    File::open(path)?.take(4096).read_to_end(&mut head)?;
    let u16_at = |at: usize| {
        head.get(at..at + 2)
            .map(|raw| u16::from_le_bytes([raw[0], raw[1]]))
    };
    let u32_at = |at: usize| {
        head.get(at..at + 4)
            .map(|raw| u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    };
    if head.get(..2) != Some(b"MZ") {
        return Ok(false);
    }
    let Some(pe) = u32_at(0x3c).map(|at| at as usize) else {
        return Ok(false);
    };
    if head.get(pe..pe + 4) != Some(b"PE\0\0") {
        return Ok(false);
    }
    let optional = pe + 24;
    let (count_at, directories) = match u16_at(optional) {
        Some(0x10b) => (optional + 92, optional + 96),
        Some(0x20b) => (optional + 108, optional + 112),
        _ => return Ok(false),
    };
    // Data directory 14: the CLI (COM descriptor) header.
    if u32_at(count_at).is_none_or(|count| count < 15) {
        return Ok(false);
    }
    Ok(u32_at(directories + 14 * 8).is_some_and(|rva| rva != 0)
        && u32_at(directories + 14 * 8 + 4).is_some_and(|size| size != 0))
}

/// For an input the native sweep cannot open because it is another kind of
/// artifact, an explicit unsupported state naming what it is and which
/// zword command and MCP tool analyze it. `None` for an input that looks
/// like a native image (whose open failure is a failure) and on I/O errors.
pub fn unsupported_input(path: &Path) -> Option<String> {
    use crate::artifact::ArtifactKind;
    let mut head = [0_u8; 64];
    let mut file = File::open(path).ok()?;
    let length = file.metadata().ok()?.len();
    let read = file.read(&mut head).ok()?;
    let head = &head[..read];
    if length == 0 {
        return Some("the input is empty (0 bytes): there is nothing to analyze".to_owned());
    }
    // The JDK runtime image (lib/modules) starts with 0xCAFEDADA.
    if head.starts_with(&[0xda, 0xda, 0xfe, 0xca]) || head.starts_with(&[0xca, 0xfe, 0xda, 0xda]) {
        return Some(
            "this is a JDK runtime image (jimage, lib/modules): zword does not read the jimage \
             container. Analyze Java classes from .class files, JAR or JMOD archives with the \
             JVM tools: CLI jvm-sweep-prepare and jvm-decompile; MCP prepare_jvm_sweep and \
             read_jvm_sweep"
                .to_owned(),
        );
    }
    let kind = crate::artifact::kind(path).ok()?;
    let message = match kind {
        ArtifactKind::Wasm => {
            "this is a WebAssembly module: the native sweep reads ELF, PE and Mach-O machine \
             code. Use the WebAssembly tools: CLI wasm-sweep-prepare, wasm-sweep-run and \
             wasm-decompile; MCP prepare_wasm_sweep, run_wasm_sweep_slice, read_wasm_sweep and \
             decompile_wasm_function"
        }
        ArtifactKind::JavaClass => {
            "this is a Java class file: use the JVM tools: CLI jvm-sweep-prepare and \
             jvm-decompile; MCP prepare_jvm_sweep, read_jvm_sweep and read_jvm_method_instructions"
        }
        ArtifactKind::Zip => {
            "this is a ZIP archive (JAR, APK, IPA, IPSW or plain ZIP): inspect it to list its \
             members (CLI inspect, MCP inspect_artifact), materialize one (CLI materialize, MCP \
             materialize_member) and analyze that member. Java classes of a JAR or JMOD are \
             analyzed in place by the JVM tools: CLI jvm-sweep-prepare, MCP prepare_jvm_sweep"
        }
        ArtifactKind::Dex => {
            "this is Android DEX bytecode: use the DEX tools: CLI dex-sweep-prepare and \
             dex-decompile; MCP run_dex_sweep_slice, read_dex_sweep and decompile_dex_method"
        }
        ArtifactKind::DyldCache => {
            "this is a dyld shared cache: the main file holds hundreds of images. List them \
             with CLI dyld-cache <cache> images (MCP dyld_cache), pin one with CLI dyld-select \
             or dyld-cache <cache> select --image <index> (MCP select_dyld_image), then sweep \
             the returned view binary_id"
        }
        ArtifactKind::MachOFileset => {
            "this is a Mach-O fileset (MH_FILESET, such as a kernelcache): it holds many \
             images. List them with CLI inspect (MCP inspect_artifact), pin one with CLI \
             fileset-select <binary_id> <ordinal> or the kernelcache tools (MCP \
             select_fileset_image, kernelcache_select_kext), then sweep the returned view"
        }
        ArtifactKind::Img4 => {
            "this is an IMG4/IM4P container: extract its payload with CLI \
             materialize-img4-payload or decode-img4-payload (MCP materialize_img4_payload, \
             decode_img4_payload) and analyze the payload"
        }
        ArtifactKind::Dmg | ArtifactKind::EncryptedDmg => {
            "this is a disk image (UDIF DMG): materialize a volume with CLI \
             materialize-dmg-volume (MCP materialize_dmg_volume), then read its file system \
             with the HFS or APFS tools and analyze a file from it"
        }
        ArtifactKind::HfsVolume | ArtifactKind::Apfs => {
            "this is a file system volume (HFS Plus or APFS): list it with CLI hfs-catalog or \
             apple ... list (MCP read_hfs_catalog, read_apfs_directory, apple_platform), \
             materialize a file and analyze that"
        }
        ArtifactKind::Iso9660 => {
            "this is an ISO 9660 optical image: list its files with CLI inspect or MCP \
             inspect_artifact, materialize a file by its observed index with CLI materialize \
             or MCP materialize_member, then sweep the extracted executable"
        }
        ArtifactKind::Xdvdfs => {
            "this is an Xbox XDVDFS image: use CLI inspect or MCP inspect_artifact to list \
             files, then CLI materialize or MCP materialize_member to select the XBE by \
             observed index and sweep the executable child"
        }
        ArtifactKind::Slb2 => {
            "this is an SLB2 firmware package: use CLI inspect or MCP inspect_artifact to list \
             its outer entries and file offsets. Opening inner payloads is unsupported. \
             Import a standalone native executable for code analysis"
        }
        ArtifactKind::OrbisPkg => {
            "this is a PS4 CNT package. Inspect its outer table with CLI inspect or MCP inspect_artifact, then materialize supported visible metadata by index"
        }
        ArtifactKind::PlayStationPkg => {
            "this is a PlayStation PKG container. Use CLI inspect or MCP inspect_artifact to read its outer metadata. Sweeping the package payload is unsupported"
        }
        ArtifactKind::PlayStationSfo => {
            "this is a PlayStation SFO metadata file. Use CLI inspect or MCP inspect_artifact to read and page its entries"
        }
        ArtifactKind::PsTim => {
            "this is a PlayStation TIM texture. Use CLI decode-ps-tim or MCP decode_ps_tim to save an RGBA8 PNG"
        }
        ArtifactKind::PsVag => {
            "this is PlayStation VAG audio. Use CLI decode-ps-vag or MCP decode_ps_vag to save a PCM WAV"
        }
        ArtifactKind::ArArchive => {
            "this is a static archive (ar: .a or .lib): inspect it to list its members (CLI \
             inspect, MCP inspect_artifact), materialize one (CLI materialize <archive> \
             <index>, MCP materialize_member) and analyze that object; an import library's \
             members are listed as the imports they declare"
        }
        ArtifactKind::CoffObject => {
            return crate::coff_obj::probe(head, length)
                .and_then(crate::coff_obj::unsupported_reason);
        }
        ArtifactKind::Ne => crate::pe_header::legacy::LegacyFormat::Ne.reason(),
        ArtifactKind::Le => crate::pe_header::legacy::LegacyFormat::Le.reason(),
        ArtifactKind::Lx => crate::pe_header::legacy::LegacyFormat::Lx.reason(),
        // MH_PRELOAD (filetype 5): firmware whose segments describe a
        // preloaded memory image rather than a file the Mach-O loader maps.
        ArtifactKind::MachO
            if matches!(head.get(..4), Some([0xcf | 0xce, 0xfa, 0xed, 0xfe]))
                && head.get(12..16) == Some(&5u32.to_le_bytes()) =>
        {
            let arch = match head.get(4..8) {
                Some([0x0c, 0, 0, 0x01]) => "aarch64",
                Some([0x0c, 0, 0, 0]) => "arm",
                _ => "aarch64 or arm",
            };
            return Some(format!(
                "this is a Mach-O MH_PRELOAD firmware image whose segments do not map as an \
                 ordinary Mach-O file. Map it as raw firmware: CLI firmware select <file> --arch \
                 {arch} [--base <load address>] (MCP apple_firmware with operation select), then \
                 sweep the returned view; CLI firmware inspect reports its header"
            ));
        }
        ArtifactKind::Elf
        | ArtifactKind::Pe
        | ArtifactKind::PsxExe
        | ArtifactKind::Dol
        | ArtifactKind::Xbe
        | ArtifactKind::MachO
        | ArtifactKind::MachOFilesetView
        | ArtifactKind::MachOSliceView
        | ArtifactKind::DyldCacheView
        | ArtifactKind::RawFirmwareView => return None,
        ArtifactKind::Unknown => {
            "unrecognized input format: it has no ELF, PE, Mach-O, COFF, WebAssembly, JVM, DEX \
             or container header zword reads, so there is no code layout to sweep. If it is raw \
             firmware, map it at a load address with CLI firmware select (MCP apple_firmware \
             with operation select); CLI firmware inspect (MCP apple_firmware inspect) \
             identifies Apple firmware payloads"
        }
    };
    Some(message.to_owned())
}

fn sync_sweep_plan(root: &Path, directory: &Path) -> Result<()> {
    sync_store_path(root, directory)?;
    sync_store_root_parent(root)
}

pub fn sweep_progress(root: &Path, binary_id: &str, sweep_id: &str) -> Result<SweepProgress> {
    let (directory, manifest) = open_plan(root, binary_id, sweep_id)?;
    progress_from_open_plan(root, &directory, &manifest, true)
}

/// Compute the counts available from published result names. Callers that
/// show assumption counts must use sweep_progress instead.
pub(crate) fn sweep_status_progress(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
) -> Result<SweepProgress> {
    let (directory, manifest) = open_plan(root, binary_id, sweep_id)?;
    progress_from_open_plan(root, &directory, &manifest, false)
}

fn progress_from_open_plan(
    root: &Path,
    directory: &Path,
    manifest: &Manifest,
    include_assumptions: bool,
) -> Result<SweepProgress> {
    let completed = result_statuses(
        root,
        directory,
        manifest.candidate_count(),
        manifest.has_batch_results(),
    )?;
    let mut progress = progress(manifest, &completed);
    if include_assumptions && !semantic_profile_of(manifest.profile.as_ref()).is_legacy() {
        // The assumption axis is in the rows, not in their file names.
        let results = directory.join("results");
        let zero = assumption_free_rows(root, &results, manifest.candidate_count(), &completed)?;
        progress.complete_zero_assumptions = Some(zero);
        progress.complete_under_assumptions = Some(progress.complete - zero);
    }
    Ok(progress)
}

/// Per sweep results directory: the status each candidate had when its row
/// was last read, and whether that row was complete with no assumption.
struct AssumptionTally {
    statuses: Vec<Option<SweepResultStatus>>,
    zero: Vec<bool>,
    zero_count: usize,
}

/// Sweeps whose tallies a process keeps. Each costs two bytes a candidate.
const MAX_ASSUMPTION_TALLIES: usize = 64;
/// Bytes of tallies a process keeps, two a candidate: about four sweeps of
/// a million candidates. A larger sweep is counted again on every call.
const MAX_ASSUMPTION_TALLY_BYTES: usize = 8 * 1024 * 1024;

fn assumption_tallies() -> &'static Mutex<std::collections::HashMap<PathBuf, AssumptionTally>> {
    static TALLIES: OnceLock<Mutex<std::collections::HashMap<PathBuf, AssumptionTally>>> =
        OnceLock::new();
    TALLIES.get_or_init(Default::default)
}

/// Count the complete rows whose pseudocode assumes nothing. A published
/// row never changes while its status stays the same, so a process reads
/// only the rows whose status changed since its last count: repeated
/// progress calls during a sweep read the newly published batches, not
/// every row again.
fn assumption_free_rows(
    root: &Path,
    results: &Path,
    count: usize,
    completed: &[Option<SweepResultStatus>],
) -> Result<usize> {
    let taken = assumption_tallies()
        .lock()
        .ok()
        .and_then(|mut tallies| tallies.remove(results));
    let mut tally = match taken {
        Some(tally) if tally.statuses.len() == count => tally,
        _ => AssumptionTally {
            statuses: vec![None; count],
            zero: vec![false; count],
            zero_count: 0,
        },
    };
    let changed: Vec<usize> = (0..count.min(completed.len()))
        .filter(|&index| tally.statuses[index] != completed[index])
        .collect();
    if !changed.is_empty() {
        for &index in &changed {
            if std::mem::take(&mut tally.zero[index]) {
                tally.zero_count -= 1;
            }
            tally.statuses[index] = None;
        }
        let index = sweep_results::scan_for_store(root, results, count)?;
        // Read the changed candidates as runs of consecutive indices, so a
        // batch is read once per run that touches it.
        let mut start = 0;
        while start < changed.len() {
            let mut end = start + 1;
            while end < changed.len() && changed[end] == changed[end - 1] + 1 {
                end += 1;
            }
            let range = changed[start]..changed[end - 1] + 1;
            index.visit(results, range, |candidate, row| {
                // Count only rows the caller's status scan also saw, so the
                // count never exceeds the complete rows it reports.
                if completed[candidate] == Some(SweepResultStatus::Complete)
                    && row.status == SweepResultStatus::Complete
                    && row.assumptions == Some(0)
                    && !tally.zero[candidate]
                {
                    tally.zero[candidate] = true;
                    tally.zero_count += 1;
                }
                Ok(())
            })?;
            start = end;
        }
        // Statuses are recorded only once every changed row was read, and
        // only where both scans agree; a row published in between is read
        // again by the next call.
        for &position in &changed {
            if index.statuses.get(position).copied().flatten() == completed[position] {
                tally.statuses[position] = completed[position];
            } else if std::mem::take(&mut tally.zero[position]) {
                tally.zero_count -= 1;
            }
        }
    }
    let zero = tally.zero_count;
    if let Ok(mut tallies) = assumption_tallies().lock()
        && 2 * count <= MAX_ASSUMPTION_TALLY_BYTES
    {
        let held: usize = tallies.values().map(|kept| 2 * kept.statuses.len()).sum();
        if tallies.len() >= MAX_ASSUMPTION_TALLIES || held + 2 * count > MAX_ASSUMPTION_TALLY_BYTES
        {
            tallies.clear();
        }
        tallies.insert(results.to_path_buf(), tally);
    }
    Ok(zero)
}

/// Claim up to the supplied candidate budget. Claims are operating-system
/// locks, released when the owning process exits. Result publication is
/// atomic and occurs after the shared graph and semantic stores are updated.
pub fn run_sweep_slice(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    max_candidates: usize,
) -> Result<SweepProgress> {
    SweepRunner::open(root, binary_id, sweep_id)?.run(max_candidates, || {
        ImageSource::resolve_in_store(root, &open_snapshot(root, binary_id)?)?.open()
    })
}

/// Use a path previously verified for this binary ID by the process's trusted
/// snapshot resolver. Never pass an unverified path supplied by a client.
pub fn run_sweep_slice_with_snapshot(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    max_candidates: usize,
    snapshot_path: &Path,
) -> Result<SweepProgress> {
    SweepRunner::open(root, binary_id, sweep_id)?.run_with_snapshot(max_candidates, snapshot_path)
}

/// Reuses the immutable inputs for a sweep across requests. Candidate claims
/// and results remain on disk so independent processes can share the sweep.
pub struct SweepRunner {
    root: PathBuf,
    directory: PathBuf,
    addresses: Vec<(u64, Option<ArmMode>)>,
    export_plan: Option<export::ExportPlan>,
    local_claims: Mutex<Vec<bool>>,
    context: Arc<CandidateContext>,
    synced_plan_path: OnceLock<()>,
    synced_object_path: OnceLock<()>,
    /// Set once a pack commit has made the pack directory's ancestors durable.
    /// Later commits of this sweep sync only the leaf directory.
    packs_chain_synced: OnceLock<()>,
    /// The result files this runner's scans have admitted, so that a scan
    /// checks only the files published since the one before it.
    admitted_results: Mutex<sweep_results::AdmittedResults>,
    summary: SweepProgress,
    writable: bool,
    batched: bool,
    /// Publish packs in one container per result batch instead of files per
    /// function. See [`SweepRunner::use_function_files`].
    containers: bool,
}

/// The immutable inputs one candidate's analysis needs. Workers that may
/// outlive a run-to-completion call share it by reference count.
struct CandidateContext {
    root: PathBuf,
    binary_id: String,
    go_calls: GoCallIndex,
    pe_imports: PeImportCache,
    arm_modes: ArmModeCache,
    analysis_profile: AnalysisProfile,
    semantic_profile: &'static SemanticProfile,
    function_limits: Limits,
    large_pe_x64_function_limits: Option<Limits>,
    // Set only for the first run inside this process's owned private CLI store.
    no_published_candidates: bool,
    /// Set once building a shared index panicked. Later handles skip the
    /// sharing so the panic is not repeated for every handle.
    attach_panicked: AtomicBool,
    /// Set with the cause once a candidate ended with a failed read of the
    /// verified capture. The indexes above are shared from the handles of
    /// that capture and may hold what a failed read left, so this context
    /// records nothing afterwards, whatever handle it is given: the sweep
    /// has to be opened again.
    input_failed: OnceLock<String>,
    /// The candidates being analyzed, on disk, for a writable sweep; see
    /// [`in_flight`].
    in_flight: Option<in_flight::InFlight>,
    #[cfg(test)]
    fault: Mutex<Option<FaultHook>>,
    /// Makes [`CandidateContext::attach`] panic, as a malformed index would.
    #[cfg(test)]
    attach_fault: AtomicBool,
}

/// Packs encoded for the batch container that a result row will pin.
type StagedPacks = Vec<batch_pack::Staged>;

/// What became of one claimed candidate.
enum CandidateOutcome {
    /// A result row to publish. Deterministic failures are rows.
    Row(SweepResult),
    /// The analysis panicked. The failed row carries the diagnostic, and
    /// process-local state touched by the panic must be reopened.
    Panicked(SweepResult),
    /// A store or I/O error that may not repeat. Nothing is recorded.
    Transient(String),
    /// The verified input could not be read back as verified while this
    /// candidate, or one before it, was analyzed (see
    /// [`Image::capture_failure`]). Whatever the analysis produced is
    /// discarded, nothing is recorded, and the run ends with
    /// [`SweepInputFailed`].
    InputFailed(String),
}

/// A sweep stopped because its verified input changed or became unreadable
/// while it ran. A read that fails is answered as "nothing there" in many
/// places of the analysis (an absent table, an unnamed import), so no
/// function finished after the first failed read is recorded: those
/// candidates stay pending, and rows recorded before it were computed from
/// verified bytes alone. Running the sweep again verifies the input again.
#[derive(Debug, Clone)]
pub struct SweepInputFailed {
    /// The first failed read.
    pub cause: String,
}

impl std::fmt::Display for SweepInputFailed {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "the sweep input changed or became unreadable during the run: {}. Functions analyzed \
             after that were not recorded and stay pending; results recorded before it were \
             computed from verified bytes",
            self.cause
        )
    }
}

impl std::error::Error for SweepInputFailed {}

/// Refuse to save anything computed from `image` once a read of its verified
/// capture failed.
fn capture_intact(image: &Image) -> Result<()> {
    match image.capture_failure() {
        Some(cause) => Err(SweepInputFailed { cause }.into()),
        None => Ok(()),
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum Fault {
    Panic,
    /// An operating-system error kind that can succeed when repeated.
    Transient,
    /// The storage-limit error of the semantic pack writer, as the JSON
    /// serializer wraps it. It is shaped as I/O but repeats on every attempt.
    StorageLimit,
    OversizedExportText,
}

/// Consecutive transient errors in one slice that mean the store itself is
/// unavailable rather than one candidate. The slice then fails without
/// recording exhausted retries, so an outage cannot turn pending candidates
/// into failed rows.
const MAX_SLICE_TRANSIENT_STREAK: usize = 8;

/// Maps a candidate index to a fault injected when its analysis starts.
#[cfg(test)]
type FaultHook = Arc<dyn Fn(usize) -> Option<Fault> + Send + Sync>;

impl CandidateContext {
    /// Open an image handle and share the per-image indexes with it. The
    /// indexes are parsed from untrusted metadata when the first handle is
    /// attached. If that panics, the handle is reopened, because the panic
    /// may have poisoned a lock it owns, and is used without sharing: each
    /// candidate that needs an index then builds it under its own isolation
    /// and fails alone, and every other candidate is unaffected.
    fn open_attached(&self, open_image: &dyn Fn() -> Result<Image>) -> Result<Image> {
        let open = || {
            let mut image = open_image()?;
            if matches!(
                self.analysis_profile,
                AnalysisProfile::MachoEarlyStackFailure
            ) {
                // Full sweeps already supply checked owned bytes. A slice
                // must reach the same verifier before using this key.
                if !image.has_owned_snapshot() {
                    let path = open_snapshot(&self.root, &self.binary_id)?;
                    let bytes = crate::native_view::capture_sweep_input(&path, &self.binary_id)?
                        .context("early Mach-O sweep requires a bounded verified snapshot")?;
                    image = Image::open_snapshot_bytes(&path, bytes)?;
                }
                ensure!(
                    !image.macho_early_stack_failure_slots().is_empty(),
                    "early Mach-O sweep requires its verified loader evidence"
                );
            }
            Ok(image)
        };
        let image = open()?;
        if self.attach_panicked.load(Ordering::Relaxed)
            || sweep_results::isolate(|| self.attach(&image)).is_ok()
        {
            return Ok(image);
        }
        self.attach_panicked.store(true, Ordering::Relaxed);
        drop(image);
        open()
    }

    /// Share the per-image indexes that are expensive to rebuild.
    fn attach(&self, image: &Image) {
        #[cfg(test)]
        if self.attach_fault.load(Ordering::Relaxed) {
            panic!("injected fault while sharing image indexes");
        }
        if image.is_arm32_elf() {
            image.reuse_arm32_modes(&self.arm_modes);
        }
        if self
            .analysis_profile
            .enables_go_calls_for(&image.info.format, &image.info.architecture)
        {
            image.reuse_go_call_index(&self.go_calls);
        }
        if image.info.architecture != "i386"
            && self.analysis_profile.enables_pe_imports(&image.info.format)
        {
            image.reuse_pe_import_index(&self.pe_imports);
        }
    }

    /// Analyze one claimed candidate so that neither a panic nor a transient
    /// error escapes into the rows of the other candidates in its batch.
    /// `abandoned` is polled between stages; once it reports true the
    /// outcome is discarded by the caller and remaining stages are skipped.
    ///
    /// With `staging`, new packs are encoded into it for the batch container
    /// of the candidate's result row instead of being published as files of
    /// their own. They belong to the row of a `Row` outcome only.
    fn analyze(
        &self,
        image: &Image,
        index: usize,
        candidate: (u64, Option<ArmMode>),
        abandoned: &dyn Fn() -> bool,
        staging: Option<&mut StagedPacks>,
        fresh_text: Option<&mut Option<export::FreshText>>,
        callee_names: Option<&SweepCalleeNames>,
    ) -> CandidateOutcome {
        if let Some(cause) = self.input_failed.get() {
            return CandidateOutcome::InputFailed(cause.clone());
        }
        // A candidate whose analysis ended an earlier process of this sweep
        // is recorded, not analyzed again.
        if self
            .in_flight
            .as_ref()
            .is_some_and(|in_flight| in_flight.aborted(index))
        {
            return CandidateOutcome::Row(SweepResult::failed(
                candidate.0,
                in_flight::aborted_diagnostic(),
            ));
        }
        // Marked before the analysis starts and cleared when it returns,
        // whatever it returns, so that only an analysis that ends the
        // process leaves its candidate marked.
        let _in_flight = self
            .in_flight
            .as_ref()
            .and_then(|in_flight| in_flight.begin(index));
        let outcome = sweep_results::isolate(|| {
            analyze_candidate(
                self,
                image,
                index,
                candidate,
                abandoned,
                staging,
                fresh_text,
                callee_names,
            )
        })
        .unwrap_or_else(|diagnostic| {
            CandidateOutcome::Panicked(SweepResult::failed(candidate.0, diagnostic))
        });
        // Asked after the candidate's work, whatever it returned: the mark is
        // set before a failed read returns, so an outcome that passes here
        // read verified bytes only, also through tables other handles filled.
        match image.capture_failure() {
            Some(cause) => {
                let _ = self.input_failed.set(cause.clone());
                CandidateOutcome::InputFailed(cause)
            }
            None => outcome,
        }
    }

    /// Count a transient attempt against the held claim. The returned row
    /// ends the retries; `None` leaves the candidate pending.
    fn transient_row(&self, attempts: u32, address: u64, error: &str) -> Option<SweepResult> {
        (attempts >= MAX_TRANSIENT_ATTEMPTS).then(|| {
            SweepResult::failed(
                address,
                sweep_results::retries_exhausted_diagnostic(attempts, error),
            )
        })
    }
}

/// Candidates per claim chunk of a sealed-plan sweep (profiles v46 and
/// later): chunk `k` holds candidates `k * CLAIM_CHUNK ..`. See
/// [`SweepRunner::claim_pending`].
const CLAIM_CHUNK: usize = sweep_results::MAX_BATCH_ROWS;

/// The lock on one claim chunk's file, shared by every claim this runner
/// took under it in one claim call.
struct ChunkLock {
    file: File,
    chunk: usize,
    /// Held exclusively: this runner owns every unfinished candidate of the
    /// chunk and no per-candidate claim file is needed. Shared: each claimed
    /// candidate also holds its own claim file.
    exclusive: bool,
    /// Set when the chunk may still have an unpublished candidate once this
    /// lock is released, so its file must stay. See [`Claim`].
    unpublished: AtomicBool,
}

/// One held candidate claim.
///
/// Sweeps before v46 use one claim file per candidate, `claims/<index>.lock`,
/// locked exclusively, as released versions do. Sealed-plan sweeps add claim
/// chunks: a claimant either locks `claims/chunk-<k>.lock` exclusively and
/// owns every unfinished candidate of chunk `k` without a file per
/// candidate, or locks it shared and then each candidate's own file
/// exclusively. A per-candidate file is still created in an exclusive chunk
/// when a transient attempt has to be recorded, because the attempt count
/// lives in it.
pub(crate) struct Claim {
    file: Option<File>,
    chunk: Option<Arc<ChunkLock>>,
}

impl Drop for Claim {
    /// A claim dropped without [`SweepRunner::release_claim`] reporting its
    /// candidate published may leave that candidate unpublished.
    fn drop(&mut self) {
        if let Some(chunk) = self.chunk.take() {
            chunk.unpublished.store(true, Ordering::Relaxed);
        }
    }
}

impl Claim {
    fn candidate(file: File) -> Self {
        Self {
            file: Some(file),
            chunk: None,
        }
    }
}

struct ClaimReservation<'a> {
    claims: &'a Mutex<Vec<bool>>,
    index: usize,
}

impl Drop for ClaimReservation<'_> {
    fn drop(&mut self) {
        let mut claims = self
            .claims
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        claims[self.index] = false;
    }
}

impl SweepRunner {
    /// Prepare a durable plan and keep its verified state in this process.
    pub fn prepare(
        root: &Path,
        binary_id: &str,
        limits: DiscoveryLimits,
    ) -> Result<(Self, SweepProgress)> {
        let progress = prepare_sweep(root, binary_id, limits)?;
        Self::open_prepared(root, binary_id, progress)
    }

    /// Start with the snapshot path previously returned by the store for this ID.
    /// Recheck it before discovery and retry resolution if that path changed.
    pub fn prepare_with_snapshot(
        root: &Path,
        binary_id: &str,
        limits: DiscoveryLimits,
        snapshot_path: &Path,
    ) -> Result<(Self, SweepProgress)> {
        if !crate::store::snapshot_matches(snapshot_path, binary_id, None)? {
            return Self::prepare(root, binary_id, limits);
        }
        if crate::capsule::reuse_draft_plan(root) {
            return Self::prepare_draft_with_snapshot(root, binary_id, limits, snapshot_path, None);
        }
        let progress = prepare_sweep_with_snapshot(root, binary_id, limits, snapshot_path)?;
        Self::open_prepared(root, binary_id, progress)
    }

    pub(crate) fn prepare_with_compact_capture(
        root: &Path,
        limits: DiscoveryLimits,
        capture: &CapturedDraftSnapshot,
    ) -> Result<Option<(Self, SweepProgress)>> {
        let bytes = capture.bytes();
        let snapshot = capture.snapshot();
        if bytes.len() < 32
            || !crate::image::is_thin_arm64_macho(bytes)
            || !snapshot.path.starts_with(root)
            || snapshot.path.file_name() != Some(std::ffi::OsStr::new("input.bin"))
            || !crate::capsule::owns_compact_memory_store(root)
        {
            return Ok(None);
        }
        use object::macho::{MH_BUNDLE, MH_DYLIB, MH_EXECUTE};
        let file_type = &bytes[12..16];
        if ![MH_EXECUTE, MH_DYLIB, MH_BUNDLE]
            .iter()
            .any(|kind| file_type == kind.0.to_le_bytes().as_slice())
        {
            return Ok(None);
        }
        // Keep the store-path check and the old resolution path if it fails.
        if !crate::store::snapshot_matches(
            &snapshot.path,
            &snapshot.binary_id,
            Some(snapshot.size),
        )? {
            return Ok(None);
        }
        Self::prepare_draft_with_snapshot(
            root,
            &snapshot.binary_id,
            limits,
            &snapshot.path,
            Some(capture),
        )
        .map(Some)
    }

    fn prepare_draft_with_snapshot(
        root: &Path,
        binary_id: &str,
        limits: DiscoveryLimits,
        snapshot_path: &Path,
        capture: Option<&CapturedDraftSnapshot>,
    ) -> Result<(Self, SweepProgress)> {
        let (profile_name, verified_image) = if capture.is_some() {
            // A captured draft is thin Mach-O arm64: v117 (v111 or v110
            // before).
            (MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE, None)
        } else {
            verified_snapshot_sweep_profile(snapshot_path, binary_id)?
        };
        let add_input_notes = |progress| {
            if capture.is_some() {
                // The captured source is thin Mach-O, with no PE CLI header.
                Ok(progress)
            } else {
                with_input_notes(root, Some(snapshot_path), progress)
            }
        };
        prepare_sweep_plan(
            root,
            binary_id,
            limits,
            newest_key(profile(profile_name)),
            || match (capture, verified_image) {
                (Some(capture), _) => Ok(SweepPlanImage::Compact(capture)),
                (None, Some(image)) => Ok(SweepPlanImage::Verified(image)),
                (None, None) => {
                    ImageSource::resolve_in_store(root, snapshot_path).map(SweepPlanImage::Stored)
                }
            },
            |sweep_id, fresh| {
                if !fresh {
                    let progress = add_input_notes(sweep_progress(root, binary_id, sweep_id)?)?;
                    return Self::open_prepared(root, binary_id, progress);
                }
                let (directory, manifest, seal) = open_plan_with_seal(root, binary_id, sweep_id)?;
                let progress =
                    add_input_notes(progress_from_open_plan(root, &directory, &manifest, true)?)?;
                if seal.is_none()
                    || progress.pending == 0
                    || progress.pending != progress.candidate_count
                    || !matches!(
                        progress.discovery_status,
                        DiscoveryStatus::Complete | DiscoveryStatus::Partial
                    )
                {
                    return Self::open_prepared(root, binary_id, progress);
                }
                // The persisted seal, profile and result namespace supplied
                // the pending progress. Read candidate address chunks as
                // usual, without reopening and decoding the same manifest.
                let runner = Self::from_open_plan(root, directory, manifest, seal)?;
                runner.synced_plan_path.get_or_init(|| ());
                Ok((runner, progress))
            },
        )
    }

    fn open_prepared(
        root: &Path,
        binary_id: &str,
        progress: SweepProgress,
    ) -> Result<(Self, SweepProgress)> {
        let runner = Self::open(root, binary_id, &progress.sweep_id)?;
        // Preparation has already synced this plan and its directory ancestry.
        runner.synced_plan_path.get_or_init(|| ());
        Ok((runner, progress))
    }

    pub fn open(root: &Path, binary_id: &str, sweep_id: &str) -> Result<Self> {
        let (directory, manifest, seal) = open_plan_with_seal(root, binary_id, sweep_id)?;
        Self::from_open_plan(root, directory, manifest, seal)
    }

    fn from_open_plan(
        root: &Path,
        directory: PathBuf,
        manifest: Manifest,
        seal: Option<[u8; SEAL_BYTES]>,
    ) -> Result<Self> {
        // A previous process may have linked a reusable pack before it
        // published the result. A new runner must see that name even when
        // this process recently listed the directory.
        batch_pack::forget_binary_listing(root, &manifest.binary_id)?;
        let summary = initial_progress(&manifest);
        let addresses = manifest.addresses(root, &directory, 0..manifest.candidate_count())?;
        let writable = manifest.profile.as_ref() == Some(&current_profile())
            || manifest.profile.as_ref() == Some(&profile(PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_X64_RESOURCE_CALLS_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_X64_GUARD_DISPATCH_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_X64_FLOAT_VALUES_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_X64_CARRIED_LOAD_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_I386_ABI_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_I386_IMPORT_THUNKS_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_AARCH64_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_X64_PACKED_CONVERT_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_X64_FH4_THROW_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_X64_HANDLER_KIND_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(READABLE_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(ELF_X64_FLOAT_VALUES_SWEEP_PROFILE))
            || manifest.profile.as_ref()
                == Some(&profile(ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(ELF_AARCH64_SYSTEM_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(MACHO_READABLE_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PE_X64_VEX_EXTRACT_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(AARCH64_AES_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(MACHO_AARCH64_AES_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(MACHO_EARLY_STACK_FAILURE_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(MACHO_ACTION_PAD_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(MACHO_AARCH64_SYSTEM_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE))
            || manifest.profile.as_ref()
                == Some(&profile(MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE))
            || manifest.profile.as_ref()
                == Some(&profile(THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE))
            || manifest.profile.as_ref()
                == Some(&profile(MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE))
            || manifest.profile.as_ref()
                == Some(&profile(MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(MACHO_SELECTOR_TAIL_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(MACHO_ARC_SWEEP_PROFILE))
            || manifest.profile.as_ref()
                == Some(&profile(AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE))
            || manifest.profile.as_ref()
                == Some(&profile(MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(XBE_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(R5900_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(R5900_FRAME_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(R5900_CONDITIONAL_MOVE_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(R5900_FLOAT_MEMORY_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(R5900_QUADWORD_MEMORY_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(R5900_TAIL_CALL_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(R5900_DISCOVERY_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(R5900_FRAME_LOCALS_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(R5900_CALLEE_READS_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(ORBIS_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(CELL_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(RISCV_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(POWER_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(POWER_FLOAT_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(POWER_SWITCH_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(POWER_TAIL_CALL_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(POWER_CALLEE_READS_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(MIPS_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(SPARC_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(AVR_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(XTENSA_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(PPU_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(SPU_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V71_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V69_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V68_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V67_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V66_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V65_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V64_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V63_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V62_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V61_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V60_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V59_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V58_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V57_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V56_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V55_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V54_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V53_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V52_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V51_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V50_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V49_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V48_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V47_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V46_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V45_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V44_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V43_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V42_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V41_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V40_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V39_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V38_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V37_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V36_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V35_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V34_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V33_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V32_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V31_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V30_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V29_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V28_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V27_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V26_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V25_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V24_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V23_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V22_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V21_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V20_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V19_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V18_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V17_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V16_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V15_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V14_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V13_SWEEP_PROFILE))
            || manifest.profile.as_ref() == Some(&profile(LEGACY_V12_SWEEP_PROFILE))
            || manifest.profile.as_ref().is_some_and(|key| {
                is_sealed_profile(&key.name)
                    && (*key == with_explicit_call_arguments(profile(&key.name))
                        || *key == prior_semantic_key(profile(&key.name))
                        || *key == previous_current_semantic_key(profile(&key.name))
                        || *key == qualified_semantic_key(profile(&key.name))
                        || *key == literal_semantic_key(profile(&key.name))
                        || *key == typed_semantic_key(profile(&key.name))
                        || *key == typed_newest_key(profile(&key.name))
                        || *key == readable_semantic_key(profile(&key.name))
                        || *key == readable_newest_key(profile(&key.name))
                        || *key == structure_semantic_key(profile(&key.name))
                        || *key == structure_newest_key(profile(&key.name))
                        || *key == declarations_semantic_key(profile(&key.name))
                        || *key == declarations_newest_key(profile(&key.name))
                        || *key == named_semantic_key(profile(&key.name))
                        || *key == named_newest_key(profile(&key.name))
                        || *key == casts_semantic_key(profile(&key.name))
                        || *key == casts_newest_key(profile(&key.name))
                        || *key == structs_semantic_key(profile(&key.name))
                        || *key == structs_newest_key(profile(&key.name))
                        || *key == propagated_semantic_key(profile(&key.name))
                        || *key == propagated_newest_key(profile(&key.name))
                        || *key == callee_semantic_key(profile(&key.name))
                        || *key == callee_newest_key(profile(&key.name))
                        || *key == array_semantic_key(profile(&key.name))
                        || *key == array_newest_key(profile(&key.name))
                        || *key == cast_types_semantic_key(profile(&key.name))
                        || *key == cast_types_newest_key(profile(&key.name))
                        || *key == names_semantic_key(profile(&key.name))
                        || *key == names_newest_key(profile(&key.name))
                        || *key == return_types_semantic_key(profile(&key.name))
                        || *key == return_types_newest_key(profile(&key.name))
                        || *key == use_types_semantic_key(profile(&key.name))
                        || *key == use_types_newest_key(profile(&key.name))
                        || *key == latest_semantic_key(profile(&key.name))
                        || *key == newest_key(profile(&key.name)))
            });
        let batched = manifest.has_batch_results();
        let analysis_profile = match manifest.profile_version.as_deref() {
            Some(MACHO_EARLY_STACK_FAILURE_SWEEP_PROFILE) => {
                AnalysisProfile::MachoEarlyStackFailure
            }
            // Earlier Mach-O arm64 profiles stay below, with the analyzer
            // that decodes cleanup-only landing pads.
            Some(
                MACHO_ACTION_PAD_SWEEP_PROFILE
                | MACHO_AARCH64_AES_ACTION_PAD_SWEEP_PROFILE
                | MACHO_READABLE_SWEEP_PROFILE
                | MACHO_AARCH64_SYSTEM_SWEEP_PROFILE
                | THIN_MACHO_AARCH64_SYSTEM_SWEEP_PROFILE,
            ) => AnalysisProfile::PreAarch64CalleeWrites,
            Some(
                MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
                | THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
                | MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
            ) => AnalysisProfile::Current,
            Some(
                XBE_SWEEP_PROFILE
                | R5900_SWEEP_PROFILE
                | R5900_FRAME_SWEEP_PROFILE
                | R5900_CONDITIONAL_MOVE_SWEEP_PROFILE
                | R5900_FLOAT_MEMORY_SWEEP_PROFILE
                | R5900_QUADWORD_MEMORY_SWEEP_PROFILE
                | R5900_TAIL_CALL_SWEEP_PROFILE
                | R5900_DISCOVERY_SWEEP_PROFILE
                | R5900_FRAME_LOCALS_SWEEP_PROFILE
                | R5900_CALLEE_READS_SWEEP_PROFILE
                | CELL_SWEEP_PROFILE
                | RISCV_SWEEP_PROFILE
                | POWER_FLOAT_SWEEP_PROFILE
                | POWER_SWITCH_SWEEP_PROFILE
                | POWER_TAIL_CALL_SWEEP_PROFILE
                | POWER_CALLEE_READS_SWEEP_PROFILE
                | MIPS_SWEEP_PROFILE
                | SPARC_SWEEP_PROFILE
                | AVR_SWEEP_PROFILE
                | XTENSA_SWEEP_PROFILE
                | PPU_SWEEP_PROFILE
                | SPU_SWEEP_PROFILE
                | LEGACY_V71_SWEEP_PROFILE
                | PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE,
            ) => AnalysisProfile::Current,
            // `Current` before PE x64 unwind records were read from
            // read-only code (v124), and before PowerPC switch tables
            // (v129). v121 is here for the x64 ranges of an ARM64X image,
            // saved as PE x86-64 graphs; its ARM64 graphs are those of
            // `Current`.
            Some(
                PE_X64_FH4_THROW_SWEEP_PROFILE
                | PE_X64_PACKED_CONVERT_SWEEP_PROFILE
                | PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE
                | PE_X64_FLOAT_VALUES_SWEEP_PROFILE
                | PE_X64_CARRIED_LOAD_SWEEP_PROFILE
                | PE_AARCH64_SWEEP_PROFILE
                | PE_X64_GUARD_DISPATCH_SWEEP_PROFILE
                | PE_X64_RESOURCE_CALLS_SWEEP_PROFILE
                // PowerPC ELF before switch-table recovery (v129).
                | POWER_SWEEP_PROFILE,
            ) => AnalysisProfile::PrePeUnwindInCode,
            Some(PE_X64_HANDLER_KIND_SWEEP_PROFILE) => AnalysisProfile::PrePeFh4Rethrows,
            Some(PE_I386_ABI_SWEEP_PROFILE | PE_I386_IMPORT_THUNKS_SWEEP_PROFILE) => {
                AnalysisProfile::I386Abi
            }
            Some(LEGACY_V53_SWEEP_PROFILE) => AnalysisProfile::PreMipsO32,
            Some(
                SWEEP_PROFILE
                | READABLE_SWEEP_PROFILE
                | ELF_X64_FLOAT_VALUES_SWEEP_PROFILE
                | ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE
                | ELF_AARCH64_SYSTEM_SWEEP_PROFILE
                | PE_X64_VEX_EXTRACT_SWEEP_PROFILE
                | MACHO_SELECTOR_TAIL_SWEEP_PROFILE
                | MACHO_ARC_SWEEP_PROFILE
                | AARCH64_AES_SWEEP_PROFILE
                | MACHO_AARCH64_AES_SWEEP_PROFILE
                | AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE
                | MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE
                | MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE
                | MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE
                | ORBIS_SWEEP_PROFILE
                | LEGACY_V69_SWEEP_PROFILE
                | LEGACY_V68_SWEEP_PROFILE
                | LEGACY_V67_SWEEP_PROFILE
                | LEGACY_V66_SWEEP_PROFILE
                | LEGACY_V65_SWEEP_PROFILE
                | LEGACY_V64_SWEEP_PROFILE,
            ) => AnalysisProfile::PreXbeKernelImports,
            Some(LEGACY_V63_SWEEP_PROFILE | LEGACY_V62_SWEEP_PROFILE) => {
                AnalysisProfile::PreMachoTypedLsda
            }
            Some(LEGACY_V61_SWEEP_PROFILE) => AnalysisProfile::PreGoPanicRecovery,
            Some(LEGACY_V60_SWEEP_PROFILE) => AnalysisProfile::PrePeFh4,
            Some(LEGACY_V59_SWEEP_PROFILE) => AnalysisProfile::PrePeSwitchBounds,
            Some(LEGACY_V58_SWEEP_PROFILE) => AnalysisProfile::PrePeRemappedSwitches,
            Some(LEGACY_V57_SWEEP_PROFILE) => AnalysisProfile::PrePeDispatchReentry,
            Some(LEGACY_V56_SWEEP_PROFILE) => AnalysisProfile::PreVerifiedPeHandlers,
            Some(
                LEGACY_V55_SWEEP_PROFILE
                | LEGACY_V54_SWEEP_PROFILE
                | LEGACY_V52_SWEEP_PROFILE
                | LEGACY_V51_SWEEP_PROFILE,
            ) => AnalysisProfile::PrePeExceptionScopes,
            Some(LEGACY_V50_SWEEP_PROFILE) => AnalysisProfile::PreMachoCleanup,
            Some(LEGACY_V49_SWEEP_PROFILE) => AnalysisProfile::PreExtendedDispatch,
            Some(
                LEGACY_V48_SWEEP_PROFILE | LEGACY_V47_SWEEP_PROFILE | LEGACY_V46_SWEEP_PROFILE,
            ) => AnalysisProfile::PreBoundedDispatch,
            Some(
                LEGACY_V45_SWEEP_PROFILE
                | LEGACY_V44_SWEEP_PROFILE
                | LEGACY_V43_SWEEP_PROFILE
                | LEGACY_V42_SWEEP_PROFILE
                | LEGACY_V41_SWEEP_PROFILE
                | LEGACY_V40_SWEEP_PROFILE,
            ) => AnalysisProfile::PreFunctionBounds,
            Some(LEGACY_V39_SWEEP_PROFILE | LEGACY_V38_SWEEP_PROFILE) => {
                AnalysisProfile::PreArm32Parallel
            }
            Some(LEGACY_V37_SWEEP_PROFILE) => AnalysisProfile::PreArm32Transfers,
            Some(
                LEGACY_V36_SWEEP_PROFILE
                | LEGACY_V35_SWEEP_PROFILE
                | LEGACY_V34_SWEEP_PROFILE
                | LEGACY_V33_SWEEP_PROFILE,
            ) => AnalysisProfile::PreThumbIt,
            Some(
                LEGACY_V32_SWEEP_PROFILE
                | LEGACY_V31_SWEEP_PROFILE
                | LEGACY_V30_SWEEP_PROFILE
                | LEGACY_V29_SWEEP_PROFILE
                | LEGACY_V28_SWEEP_PROFILE
                | LEGACY_V27_SWEEP_PROFILE
                | LEGACY_V26_SWEEP_PROFILE,
            ) => AnalysisProfile::PreI386GoCalls,
            Some(LEGACY_V25_SWEEP_PROFILE) => AnalysisProfile::PrePeImports,
            Some(LEGACY_V24_SWEEP_PROFILE) => AnalysisProfile::PrePeGoCalls,
            Some(
                LEGACY_V23_SWEEP_PROFILE
                | LEGACY_V22_SWEEP_PROFILE
                | LEGACY_V21_SWEEP_PROFILE
                | LEGACY_V20_SWEEP_PROFILE
                | LEGACY_V19_SWEEP_PROFILE
                | LEGACY_V18_SWEEP_PROFILE
                | LEGACY_V17_SWEEP_PROFILE,
            ) => AnalysisProfile::PreGoCalls,
            Some(LEGACY_V16_SWEEP_PROFILE) => AnalysisProfile::MachoTables,
            Some(LEGACY_V15_SWEEP_PROFILE) => AnalysisProfile::ElfTables,
            Some(LEGACY_V14_SWEEP_PROFILE) => AnalysisProfile::X86Tables,
            _ => AnalysisProfile::Direct,
        };
        let semantic_profile = semantic_profile_of(manifest.profile.as_ref());
        let no_published_candidates = crate::capsule::skip_draft_candidate_cache(root)
            && batched
            && addresses.windows(2).all(|pair| pair[0].0 < pair[1].0)
            && {
                let leaf = function_dir(root, &manifest.binary_id, 0)?;
                let functions = leaf.parent().context("function directory has no parent")?;
                let packs = batch_pack::directory(root, &manifest.binary_id)?;
                [functions, packs.as_path()].into_iter().all(|path| {
                    fs::symlink_metadata(path)
                        .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
                })
            };
        let in_flight = writable.then(|| in_flight::InFlight::new(directory.join("claims")));
        Ok(Self {
            root: root.to_owned(),
            directory,
            local_claims: Mutex::new(vec![false; addresses.len()]),
            context: Arc::new(CandidateContext {
                root: root.to_owned(),
                binary_id: manifest.binary_id.clone(),
                go_calls: OnceLock::new(),
                pe_imports: OnceLock::new(),
                arm_modes: ArmModeCache::default(),
                analysis_profile,
                semantic_profile,
                function_limits: summary.function_limits,
                large_pe_x64_function_limits: summary.large_pe_x64_function_limits,
                no_published_candidates,
                attach_panicked: AtomicBool::new(false),
                input_failed: OnceLock::new(),
                in_flight,
                #[cfg(test)]
                fault: Mutex::new(None),
                #[cfg(test)]
                attach_fault: AtomicBool::new(false),
            }),
            synced_plan_path: OnceLock::new(),
            synced_object_path: OnceLock::new(),
            packs_chain_synced: OnceLock::new(),
            admitted_results: Mutex::default(),
            addresses,
            export_plan: seal.zip(manifest.inventory).map(export::ExportPlan::new),
            summary,
            writable,
            batched,
            // Sweeps that publish one result file per candidate keep one
            // pack file per artifact, as the releases that wrote them did.
            containers: batched
                && std::env::var_os("ZWORD_SWEEP_LAYOUT").is_none_or(|layout| layout != "files"),
        })
    }

    /// Publish the packs of this runner's results as one file per graph and
    /// per decompilation in each function's directory, the layout of earlier
    /// releases, instead of one container per result batch. Artifact IDs and
    /// result rows are the same in both layouts, and a store may hold both.
    /// Releases that predate batch containers can read only this layout.
    /// Setting `ZWORD_SWEEP_LAYOUT=files` selects it for every runner.
    pub fn use_function_files(&mut self) {
        self.containers = false;
    }

    pub fn progress(&self) -> Result<SweepProgress> {
        let completed = result_statuses(
            &self.root,
            &self.directory,
            self.addresses.len(),
            self.batched,
        )?;
        Ok(finalize_progress(self.summary.clone(), &completed))
    }

    /// The path must come from the process's trusted snapshot resolver.
    pub fn run_with_snapshot(&self, max_candidates: usize, path: &Path) -> Result<SweepProgress> {
        self.run(max_candidates, || {
            ImageSource::resolve_in_store(&self.root, path)?.open()
        })
    }

    /// Load a caller-verified image only if an unfinished candidate is claimed.
    ///
    /// Each candidate is isolated: a panic becomes a failed row whose
    /// diagnostic starts with [`PANIC_DIAGNOSTIC_PREFIX`], and the rest of
    /// the slice is published. A transient store or I/O error records no row;
    /// the candidate stays pending for a later slice until
    /// [`MAX_TRANSIENT_ATTEMPTS`] attempts, counted across processes, end
    /// that way, after which a failed row starting with
    /// [`RETRIES_EXHAUSTED_DIAGNOSTIC_PREFIX`] is recorded. Eight consecutive
    /// transient errors in one batched slice mean the store is unavailable:
    /// the slice publishes the rows analyzed before them, records no
    /// exhausted retries, and returns an error.
    pub fn run(
        &self,
        max_candidates: usize,
        open_image: impl Fn() -> Result<Image>,
    ) -> Result<SweepProgress> {
        ensure!(
            (1..=MAX_SWEEP_SLICE_CANDIDATES).contains(&max_candidates),
            "sweep slice budget must be 1..={MAX_SWEEP_SLICE_CANDIDATES}"
        );
        ensure!(
            self.writable,
            "legacy sweep is read-only; prepare a sweep with the current analysis profile"
        );
        #[cfg(windows)]
        {
            sweep_results::admit_private_write_directory(&self.directory)?;
            sweep_results::admit_private_write_directory(&self.directory.join("claims"))?;
            sweep_results::admit_private_write_directory(&self.directory.join("results"))?;
        }
        if self.synced_plan_path.get().is_none() {
            sync_sweep_plan(&self.root, &self.directory)?;
            let _ = self.synced_plan_path.set(());
        }
        self.recover_in_flight()?;
        if self.batched {
            self.run_batch(max_candidates, open_image)
        } else {
            self.run_legacy_slice(max_candidates, open_image)
        }
    }

    /// Find the candidates whose analysis ended an earlier process of this
    /// sweep (see [`in_flight`]), so that they are recorded as failed
    /// instead of being analyzed again.
    fn recover_in_flight(&self) -> Result<()> {
        let Some(in_flight) = &self.context.in_flight else {
            return Ok(());
        };
        in_flight.recover(|| self.scan_statuses(&self.directory.join("results")))
    }

    /// The published status of every candidate, from the names in
    /// `results`, this sweep's results directory.
    fn scan_statuses(&self, results: &Path) -> Result<Vec<Option<SweepResultStatus>>> {
        let mut admitted = self
            .admitted_results
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        sweep_results::scan_statuses_for_runner(
            &self.root,
            results,
            self.addresses.len(),
            &mut admitted,
        )
    }

    fn sync_function_paths(&self, address: u64) -> Result<()> {
        let leaf = function_dir(&self.root, &self.summary.binary_id, address)?;
        let functions = leaf
            .parent()
            .context("saved function has no parent directory")?;
        // Packs in batch containers are synced when their container is
        // committed. Only per-function pack files live under this directory.
        if !functions.try_exists()? {
            return Ok(());
        }
        sync_directory(functions)?;
        // New address entries require a barrier for every batch. The higher
        // directory entries are stable once verified by this live runner.
        if self.synced_object_path.get().is_none() {
            let object = functions
                .parent()
                .context("functions directory has no object")?;
            sync_store_path(&self.root, object)?;
            let _ = self.synced_object_path.set(());
        }
        Ok(())
    }

    fn reserve_batch<'a>(
        &'a self,
        next: &mut usize,
        completed: &[Option<SweepResultStatus>],
        limit: usize,
    ) -> Vec<ClaimReservation<'a>> {
        self.reserve_range(next, completed.len(), completed, limit)
    }

    /// Reserve in this process up to `limit` unfinished candidates of
    /// `*next..end` that this runner does not hold yet.
    fn reserve_range<'a>(
        &'a self,
        next: &mut usize,
        end: usize,
        completed: &[Option<SweepResultStatus>],
        limit: usize,
    ) -> Vec<ClaimReservation<'a>> {
        let mut reservations = Vec::with_capacity(limit.min(end.saturating_sub(*next)));
        let mut active = self
            .local_claims
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        while *next < end && reservations.len() < limit {
            let index = *next;
            *next += 1;
            if completed[index].is_some() || active[index] {
                continue;
            }
            active[index] = true;
            reservations.push(ClaimReservation {
                claims: &self.local_claims,
                index,
            });
        }
        reservations
    }

    /// Count the unfinished candidates of `start..end` this runner does not
    /// hold, and reserve all of them when there are at most `limit`.
    fn reserve_all_or_none<'a>(
        &'a self,
        start: usize,
        end: usize,
        completed: &[Option<SweepResultStatus>],
        limit: usize,
    ) -> (usize, Vec<ClaimReservation<'a>>) {
        let mut active = self
            .local_claims
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let free = (start..end)
            .filter(|&index| completed[index].is_none() && !active[index])
            .count();
        if free == 0 || free > limit {
            return (free, Vec::new());
        }
        let mut reservations = Vec::with_capacity(free);
        for index in start..end {
            if completed[index].is_none() && !active[index] {
                active[index] = true;
                reservations.push(ClaimReservation {
                    claims: &self.local_claims,
                    index,
                });
            }
        }
        (free, reservations)
    }

    /// Whether this sweep's claims use claim chunks; see [`Claim`].
    fn chunked_claims(&self) -> bool {
        self.batched && self.context.analysis_profile.recovers_function_bounds()
    }

    fn chunk_path(&self, chunk: usize) -> PathBuf {
        self.directory
            .join("claims")
            .join(format!("chunk-{chunk}.lock"))
    }

    /// Take the operating-system claims of up to `limit` unfinished
    /// candidates, lowest index first, skipping candidates this process or
    /// another one already holds. `completed` is refreshed while the claims
    /// are held, so every returned candidate is unpublished.
    ///
    /// A `completed` of the sweep's length is taken as this runner's view
    /// from its last claim and its own publications since. It only chooses
    /// which candidates to try: rows another process published since are
    /// found by the scan after locking, which every call makes. An empty
    /// `completed` is scanned first.
    ///
    /// With `whole_chunks`, a claim chunk is claimed whole even when that
    /// takes up to `CLAIM_CHUNK - 1` candidates more than `limit`.
    fn claim_pending<'a>(
        &'a self,
        limit: usize,
        completed: &mut Vec<Option<SweepResultStatus>>,
        whole_chunks: bool,
    ) -> Result<Vec<(Claim, ClaimReservation<'a>)>> {
        let results = self.directory.join("results");
        let claims_dir = self.directory.join("claims");
        let count = self.addresses.len();
        let mut scanned = false;
        if completed.len() != count {
            *completed = self.scan_statuses(&results)?;
            scanned = true;
        }
        let chunked = self.chunked_claims();
        let mut claims = Vec::with_capacity(limit);
        let mut next = 0;
        while claims.len() < limit {
            let previous = claims.len();
            while next < count && claims.len() < limit {
                if chunked {
                    let wanted = if whole_chunks {
                        usize::MAX
                    } else {
                        limit - claims.len()
                    };
                    self.claim_in_chunk(&mut next, completed, wanted, &mut claims)?;
                    continue;
                }
                for reservation in self.reserve_batch(&mut next, completed, limit - claims.len()) {
                    let index = reservation.index;
                    let file = open_lock(&claims_dir.join(format!("{index}.lock")))?;
                    match io_stats::timed(Op::Lock, || file.try_lock()) {
                        // Drop the authoritative lock before releasing the reservation.
                        Ok(()) => claims.push((Claim::candidate(file), reservation)),
                        Err(TryLockError::WouldBlock) => {}
                        Err(TryLockError::Error(error)) => return Err(error.into()),
                    }
                }
            }
            if claims.len() == previous {
                break;
            }
            // A worker can commit and release its claim after our first scan.
            // Rescan while holding every selected claim before analyzing it.
            *completed = self.scan_statuses(&results)?;
            scanned = true;
            claims.retain(|(_, reservation)| completed[reservation.index].is_none());
        }
        if !scanned {
            // Nothing was claimed from a carried-over view: report what is
            // published now.
            *completed = self.scan_statuses(&results)?;
        }
        Ok(claims)
    }

    /// Claim unfinished candidates of the chunk that holds `*next`, from
    /// `*next` on, and advance `*next`. The chunk is locked exclusively when
    /// every candidate this runner can reserve there fits in `wanted`, and
    /// shared, with a claim file per candidate, otherwise or when the
    /// exclusive lock is refused. A chunk held exclusively elsewhere is
    /// skipped.
    fn claim_in_chunk<'a>(
        &'a self,
        next: &mut usize,
        completed: &[Option<SweepResultStatus>],
        wanted: usize,
        claims: &mut Vec<(Claim, ClaimReservation<'a>)>,
    ) -> Result<()> {
        let count = self.addresses.len();
        let chunk = *next / CLAIM_CHUNK;
        let first = chunk * CLAIM_CHUNK;
        let end = (first + CLAIM_CHUNK).min(count);
        let start = *next;
        let (free, reservations) = self.reserve_all_or_none(start, end, completed, wanted);
        if free == 0 {
            *next = end;
            return Ok(());
        }
        let file = open_lock(&self.chunk_path(chunk))?;
        if !reservations.is_empty() {
            match io_stats::timed(Op::Lock, || file.try_lock()) {
                Ok(()) => {
                    let unfinished = (first..end)
                        .filter(|&index| completed[index].is_none())
                        .count();
                    // Every unfinished candidate of the chunk is reserved
                    // here, unless another claim of this runner holds some.
                    let covers = start == first && reservations.len() == unfinished;
                    let lock = Arc::new(ChunkLock {
                        file,
                        chunk,
                        exclusive: true,
                        unpublished: AtomicBool::new(!covers),
                    });
                    for reservation in reservations {
                        let claim = Claim {
                            file: None,
                            chunk: Some(Arc::clone(&lock)),
                        };
                        claims.push((claim, reservation));
                    }
                    *next = end;
                    return Ok(());
                }
                Err(TryLockError::WouldBlock) => {}
                Err(TryLockError::Error(error)) => return Err(error.into()),
            }
        }
        drop(reservations);
        match io_stats::timed(Op::Lock, || file.try_lock_shared()) {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                *next = end;
                return Ok(());
            }
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
        let lock = Arc::new(ChunkLock {
            file,
            chunk,
            exclusive: false,
            unpublished: AtomicBool::new(true),
        });
        let claims_dir = self.directory.join("claims");
        for reservation in self.reserve_range(next, end, completed, wanted) {
            let index = reservation.index;
            let file = open_lock(&claims_dir.join(format!("{index}.lock")))?;
            match io_stats::timed(Op::Lock, || file.try_lock()) {
                Ok(()) => claims.push((
                    Claim {
                        file: Some(file),
                        chunk: Some(Arc::clone(&lock)),
                    },
                    reservation,
                )),
                Err(TryLockError::WouldBlock) => {}
                Err(TryLockError::Error(error)) => return Err(error.into()),
            }
        }
        Ok(())
    }

    /// Count one transient attempt of a held claim in its candidate's claim
    /// file, creating the file in an exclusive chunk. See
    /// [`sweep_results::record_transient_attempt`]; a record that cannot be
    /// opened reports only this attempt.
    fn record_attempt(&self, index: usize, claim: &mut Claim) -> u32 {
        if claim.file.is_none() {
            let path = self.directory.join("claims").join(format!("{index}.lock"));
            match open_lock(&path) {
                Ok(file) => claim.file = Some(file),
                Err(_) => return 1,
            }
        }
        claim
            .file
            .as_ref()
            .map_or(1, sweep_results::record_transient_attempt)
    }

    /// Release one held claim. The claim file of a published candidate is
    /// removed, so a finished sweep leaves no file per candidate behind. This
    /// is safe at any moment after publication: every claimant scans the
    /// results again after it locks a claim file, whichever file it locked,
    /// and drops a claim whose candidate is published. The file of an
    /// unpublished candidate stays, because it counts transient attempts,
    /// and so does a file that counted any, as the record of those attempts.
    ///
    /// A chunk file is removed by the release of the last claim under an
    /// exclusive lock of it, once every candidate of the chunk is published,
    /// by the same argument: whoever locks a removed chunk file's old copy
    /// finds every candidate of it published.
    fn release_claim(&self, index: usize, mut claim: Claim, published: bool) {
        let chunk = claim.chunk.take();
        if let Some(file) = claim.file.take() {
            let published = published && file.metadata().is_ok_and(|metadata| metadata.len() == 0);
            let path = self.directory.join("claims").join(format!("{index}.lock"));
            remove_released(file, &path, published);
        }
        let Some(chunk) = chunk else {
            return;
        };
        if !published {
            chunk.unpublished.store(true, Ordering::Relaxed);
        }
        if let Ok(lock) = Arc::try_unwrap(chunk) {
            let remove = lock.exclusive && !lock.unpublished.load(Ordering::Relaxed);
            let path = self.chunk_path(lock.chunk);
            remove_released(lock.file, &path, remove);
        }
    }

    /// Remove the claim files a finished sweep no longer needs. A process
    /// killed between publishing a batch and releasing its claims leaves
    /// their files behind. Once every candidate is published no claim is
    /// needed again, so the empty ones are removed; a file that recorded
    /// transient attempts is kept as that record.
    fn remove_idle_claims(&self) {
        let Ok(entries) = fs::read_dir(self.directory.join("claims")) else {
            return;
        };
        for entry in entries.flatten() {
            let idle = entry.file_name().to_string_lossy().ends_with(".lock")
                && entry
                    .metadata()
                    .is_ok_and(|metadata| metadata.is_file() && metadata.len() == 0);
            if idle {
                let _ = io_stats::timed(Op::Remove, || fs::remove_file(entry.path()));
            }
        }
    }

    fn make_packs_durable(
        &self,
        rows: &[(usize, SweepResult)],
        packs: Option<&mut batch_pack::BatchWriter>,
    ) -> Result<()> {
        if let Some(packs) = packs {
            if self.packs_chain_synced.get().is_some() {
                packs.commit_leaf_only()?;
            } else if packs.commit()?.is_some() {
                // Only a commit that published a container synced the
                // ancestors. An empty writer returns `None` without syncing.
                let _ = self.packs_chain_synced.set(());
            }
        }
        if let Some((_, pinned)) = rows.iter().find(|(_, row)| row.graph_artifact_id.is_some()) {
            self.sync_function_paths(pinned.address)?;
        }
        Ok(())
    }

    /// Publish compressed batches sharing one pack commit and one
    /// result-directory barrier. `linked_chunks` tracks successful hard
    /// links, so retries never republish an earlier batch.
    fn publish_batch_group(
        &self,
        rows: &[(usize, SweepResult)],
        packs: &mut batch_pack::BatchWriter,
        linked_chunks: &mut usize,
        archive: &mut Option<StagedPseudocodeExport>,
    ) -> Result<()> {
        let batch_count = rows.len().div_ceil(MAX_SWEEP_SLICE_CANDIDATES);
        ensure!(
            (2..=MAX_PACK_GROUP_BATCHES).contains(&batch_count) && *linked_chunks <= batch_count,
            "invalid grouped result publication"
        );
        let results = self.directory.join("results");
        if *linked_chunks < batch_count {
            let staged = sweep_results::stage_compressed_batches(
                &results,
                rows.chunks(MAX_SWEEP_SLICE_CANDIDATES).skip(*linked_chunks),
            )?;
            let inline = inline_draft_barriers(&self.root);
            let sync_files = || sync_staged_batches(&staged, inline);
            // A failed private-file sync discards these stages. Retrying
            // sync on a file with a prior writeback error is insufficient.
            let pending_packs = packs.has_pending_commit();
            let mut commit = || self.make_packs_durable(rows, Some(packs));
            if pending_packs {
                sync_private_file_with(inline, sync_files, commit)?;
            } else {
                commit()?;
                sync_files()?;
            }
            for batch in staged {
                StagedPseudocodeExport::record_batch(archive, &batch);
                batch.link()?;
                *linked_chunks += 1;
            }
        }
        sync_directory(&results)?;
        batch_pack::fault_at(PublicationStep::BatchPublished);
        Ok(())
    }

    /// Make rows durable in increasing candidate order. The claims of these
    /// candidates must still be held. `packs` holds the packs these rows pin
    /// that are not published yet. Its container is made durable first, so
    /// no row is visible before every pack it names can be read after a
    /// crash. A failed call can be repeated with the same arguments.
    fn publish_rows(
        &self,
        rows: &[(usize, SweepResult)],
        packs: Option<&mut batch_pack::BatchWriter>,
        archive: &mut Option<StagedPseudocodeExport>,
    ) -> Result<()> {
        let results = self.directory.join("results");
        let pending_packs = packs
            .as_ref()
            .is_some_and(|packs| packs.has_pending_commit());
        let make_packs_durable = || self.make_packs_durable(rows, packs);
        if self.batched {
            // Sealed-plan sweeps (v46 and later) store their batches deflated.
            if self.context.analysis_profile.recovers_function_bounds() {
                if pending_packs || archive.is_some() {
                    // A private result file may be synced while its packs
                    // are committed. Link the result only after both finish.
                    let batch = sweep_results::stage_compressed_batch(&results, rows)?;
                    if pending_packs {
                        sync_private_file_with(
                            inline_draft_barriers(&self.root),
                            || batch.sync(),
                            make_packs_durable,
                        )?;
                    } else {
                        make_packs_durable()?;
                        batch.sync()?;
                    }
                    StagedPseudocodeExport::record_batch(archive, &batch);
                    batch.publish()?;
                } else {
                    make_packs_durable()?;
                    sweep_results::publish_compressed_batch(&results, rows)?;
                }
            } else {
                make_packs_durable()?;
                sweep_results::publish_batch(&results, rows)?;
            }
            batch_pack::fault_at(PublicationStep::BatchPublished);
            return Ok(());
        }
        make_packs_durable()?;
        for (index, row) in rows {
            let path = result_path(&results, *index, row.status);
            // The claim is held, so an existing record is this call's own
            // row from an attempt that failed after linking it.
            if !path.try_exists()? {
                link_json_record(&path, row, MAX_RESULT_BYTES)?;
            }
        }
        sync_directory(&results)
    }

    fn run_batch(
        &self,
        max_candidates: usize,
        open_image: impl Fn() -> Result<Image>,
    ) -> Result<SweepProgress> {
        let results = self.directory.join("results");
        let mut completed = Vec::new();
        let mut claims = self.claim_pending(max_candidates, &mut completed, false)?;
        let mut processed = 0;
        if !claims.is_empty() {
            let mut image = None;
            let mut rows = Vec::with_capacity(claims.len());
            let mut stopped = None;
            // Every pack of this slice goes to one container, which is made
            // durable once, just before the rows that pin its packs.
            let mut container = batch_pack::BatchWriter::new(&self.root, &self.summary.binary_id)?;
            // Transient errors since the last candidate that produced a row
            // of its own, and the rows those errors exhausted.
            let (mut streak, mut streak_rows) = (0, 0);
            for (claim, reservation) in &mut claims {
                let index = reservation.index;
                let opened = match &image {
                    Some(opened) => opened,
                    None => match self.context.open_attached(&open_image) {
                        Ok(opened) => image.insert(opened),
                        // Nothing was analyzed, so the claims are released
                        // without a row, as before isolation.
                        Err(error) if rows.is_empty() => return Err(error),
                        Err(error) => {
                            stopped =
                                Some(error.context("reopening the image after an isolated panic"));
                            break;
                        }
                    },
                };
                let candidate = self.addresses[index];
                let mut packs = StagedPacks::new();
                let staging = self.containers.then_some(&mut packs);
                let outcome =
                    self.context
                        .analyze(opened, index, candidate, &|| false, staging, None, None);
                match outcome {
                    CandidateOutcome::Row(row) => {
                        (streak, streak_rows) = (0, 0);
                        // A staging file that cannot be written leaves the
                        // rows before it without their packs. Nothing is
                        // published and every claim is released.
                        for pack in packs {
                            container.append(pack)?;
                        }
                        rows.push((index, row));
                    }
                    CandidateOutcome::Panicked(row) => {
                        (streak, streak_rows) = (0, 0);
                        rows.push((index, row));
                        // The panic may have poisoned a lock owned by the image.
                        image = None;
                    }
                    CandidateOutcome::Transient(error) => {
                        streak += 1;
                        let attempts = self.record_attempt(index, claim);
                        if let Some(row) = self.context.transient_row(attempts, candidate.0, &error)
                        {
                            streak_rows += 1;
                            rows.push((index, row));
                        }
                        if streak >= MAX_SLICE_TRANSIENT_STREAK {
                            // The store is unavailable. Record none of the
                            // retries this streak exhausted.
                            rows.truncate(rows.len() - streak_rows);
                            stopped = Some(anyhow::anyhow!(
                                "sweep store is unavailable: {streak} consecutive transient \
                                 errors; last: {error}"
                            ));
                            break;
                        }
                    }
                    CandidateOutcome::InputFailed(cause) => {
                        // The rows before this one were finished while every
                        // read was answered with verified bytes.
                        stopped = Some(SweepInputFailed { cause }.into());
                        break;
                    }
                }
            }
            if !rows.is_empty() {
                self.publish_rows(&rows, Some(&mut container), &mut None)?;
                processed = rows.len();
                for (index, result) in rows {
                    completed[index] = Some(result.status);
                }
            }
            if let Some(error) = stopped {
                return Err(error);
            }
        }
        for (claim, reservation) in claims {
            self.release_claim(
                reservation.index,
                claim,
                completed[reservation.index].is_some(),
            );
        }
        let mut needs_result_sync = processed == 0;
        if completed.iter().any(Option::is_none) {
            let latest = self.scan_statuses(&results)?;
            needs_result_sync |= completed
                .iter()
                .zip(&latest)
                .any(|(before, after)| before.is_none() && after.is_some());
            completed = latest;
        }
        // Another writer may have linked a visible batch before its directory
        // sync failed. Cover the observed rows before reporting progress.
        if needs_result_sync && completed.iter().any(Option::is_some) {
            sync_directory(&results)?;
        }
        if completed.iter().all(Option::is_some) {
            self.remove_idle_claims();
        }
        let mut progress = finalize_progress(self.summary.clone(), &completed);
        progress.processed_this_call = Some(processed);
        io_stats::flush("sweep_slice", processed);
        Ok(progress)
    }

    fn run_legacy_slice(
        &self,
        max_candidates: usize,
        open_image: impl Fn() -> Result<Image>,
    ) -> Result<SweepProgress> {
        let results = self.directory.join("results");
        let claims = self.directory.join("claims");
        let count = self.addresses.len();
        let mut completed = result_index(&self.root, &self.directory, count)?;
        let mut image = None;
        let mut remaining = max_candidates;
        for (index, &candidate) in self.addresses.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            if completed[index].is_some() {
                continue;
            }
            let claim = open_lock(&claims.join(format!("{index}.lock")))?;
            match claim.try_lock() {
                Ok(()) => {}
                Err(TryLockError::WouldBlock) => continue,
                Err(TryLockError::Error(error)) => return Err(error.into()),
            }
            // Another worker may have completed the candidate since the scan.
            let mut already_done = false;
            for status in SweepResultStatus::ALL {
                if result_path(&results, index, status).try_exists()? {
                    completed[index] = Some(status);
                    already_done = true;
                    break;
                }
            }
            if already_done {
                continue;
            }
            let opened = match &image {
                Some(image) => image,
                None => image.insert(open_image()?),
            };
            let result =
                match self
                    .context
                    .analyze(opened, index, candidate, &|| false, None, None, None)
                {
                    CandidateOutcome::Row(row) => row,
                    CandidateOutcome::Panicked(row) => {
                        // The panic may have poisoned a lock owned by the image.
                        image = None;
                        row
                    }
                    CandidateOutcome::Transient(error) => {
                        let attempts = sweep_results::record_transient_attempt(&claim);
                        match self.context.transient_row(attempts, candidate.0, &error) {
                            Some(row) => row,
                            None => continue,
                        }
                    }
                    CandidateOutcome::InputFailed(cause) => {
                        return Err(SweepInputFailed { cause }.into());
                    }
                };
            if result.graph_artifact_id.is_some() {
                self.sync_function_paths(result.address)?;
            }
            link_json_record(
                &result_path(&results, index, result.status),
                &result,
                MAX_RESULT_BYTES,
            )?;
            completed[index] = Some(result.status);
            remaining -= 1;
        }
        // Published results are immutable. Refresh only if another claim holder
        // can have published results missing from this slice's view.
        if completed.iter().any(Option::is_none) {
            completed = result_index(&self.root, &self.directory, count)?;
        }
        if completed.iter().any(Option::is_some) {
            sync_directory(&results)?;
        }
        let mut progress = finalize_progress(self.summary.clone(), &completed);
        progress.processed_this_call = Some(max_candidates - remaining);
        Ok(progress)
    }
}

pub fn read_sweep_page(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    offset: usize,
    limit: usize,
) -> Result<SweepPage> {
    let (directory, manifest) = open_sweep_page_manifest(root, binary_id, sweep_id)?;
    let count = manifest.candidate_count();
    let end = page_end(offset, limit, count)?;
    let results = directory.join("results");
    let index = manifest
        .has_batch_results()
        .then(|| sweep_results::scan_for_store(root, &results, count))
        .transpose()?;
    let entries = read_sweep_entries(
        root,
        &directory,
        &manifest,
        &results,
        offset..end,
        index.as_ref(),
    )?;
    Ok(SweepPage {
        binary_id: manifest.binary_id.clone(),
        sweep_id: manifest.sweep_id.clone(),
        offset,
        entries,
        next_offset: (end < count).then_some(end),
    })
}

fn read_sweep_entries(
    root: &Path,
    directory: &Path,
    manifest: &Manifest,
    results: &Path,
    range: std::ops::Range<usize>,
    index: Option<&sweep_results::ResultIndex>,
) -> Result<Vec<SweepEntry>> {
    let offset = range.start;
    let mut entries: Vec<_> = manifest
        .candidates(root, directory, range.clone())?
        .into_iter()
        .map(|candidate| SweepEntry {
            candidate,
            result: None,
        })
        .collect();
    if let Some(index) = index {
        index.visit(results, range, |index, record| {
            let entry = &mut entries[index - offset];
            ensure!(
                record.address == entry.candidate.address,
                "invalid sweep result for candidate {index}"
            );
            entry.result = Some(record);
            Ok(())
        })?;
    } else {
        for (index, entry) in range.zip(&mut entries) {
            for status in SweepResultStatus::ALL {
                let path = result_path(results, index, status);
                if path.try_exists()? {
                    let record: SweepResult = read_json_for_store(root, &path, MAX_RESULT_BYTES)?;
                    ensure!(
                        entry.result.is_none()
                            && record.address == entry.candidate.address
                            && record.status == status,
                        "invalid sweep result for candidate {index}"
                    );
                    entry.result = Some(record);
                }
            }
        }
    }
    Ok(entries)
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum SweepKind {
    Native,
    Cil,
    Dex,
    Jvm,
    Wasm,
}

pub fn read_sweep_integrity(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    kind: SweepKind,
    offset: usize,
    limit: usize,
) -> Result<SweepIntegrityPage> {
    ensure!(
        (1..=MAX_SWEEP_PAGE_ENTRIES).contains(&limit),
        "sweep page limit must be 1..={MAX_SWEEP_PAGE_ENTRIES}"
    );
    let read = match kind {
        SweepKind::Native => read_native_integrity,
        SweepKind::Cil => crate::cil_sweep::read_integrity,
        SweepKind::Dex => crate::dex_sweep::read_integrity,
        SweepKind::Jvm => crate::jvm_sweep::read_integrity,
        SweepKind::Wasm => crate::wasm_sweep::read_integrity,
    };
    read(root, binary_id, sweep_id, offset, limit)
}

fn read_native_integrity(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    offset: usize,
    limit: usize,
) -> Result<SweepIntegrityPage> {
    let (directory, manifest) = open_sweep_page_manifest(root, binary_id, sweep_id)?;
    let results = directory.join("results");
    let count = manifest.candidate_count();
    let first = offset.min(count);
    let addresses = manifest.addresses(
        root,
        &directory,
        first..offset.saturating_add(limit).min(count),
    )?;
    let index = sweep_results::scan_for_store(root, &results, count)?;
    index.integrity_page(
        &results,
        binary_id,
        sweep_id,
        0,
        offset,
        limit,
        |index, record: &SweepResult| {
            ensure!(
                index
                    .checked_sub(first)
                    .and_then(|index| addresses.get(index))
                    .is_some_and(|&(address, _)| record.address == address),
                "invalid sweep result for candidate {index}"
            );
            Ok(())
        },
    )
}

pub fn read_sweep_ranges(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    offset: usize,
    limit: usize,
) -> Result<SweepRangePage> {
    let (directory, manifest) = open_sweep_page_manifest(root, binary_id, sweep_id)?;
    let count = manifest.range_count();
    let end = page_end(offset, limit, count)?;
    Ok(SweepRangePage {
        binary_id: manifest.binary_id.clone(),
        sweep_id: manifest.sweep_id.clone(),
        offset,
        ranges: manifest.ranges(root, &directory, offset..end)?,
        next_offset: (end < count).then_some(end),
    })
}

pub fn read_sweep_inline_data(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    offset: usize,
    limit: usize,
) -> Result<SweepInlineDataPage> {
    let (_, manifest) = open_sweep_page_manifest(root, binary_id, sweep_id)?;
    let entries = &manifest.discovery.inferred_macho_data;
    let end = page_end(offset, limit, entries.len())?;
    Ok(SweepInlineDataPage {
        binary_id: manifest.binary_id.clone(),
        sweep_id: manifest.sweep_id.clone(),
        offset,
        entries: entries[offset..end].to_vec(),
        next_offset: (end < entries.len()).then_some(end),
    })
}

fn page_end(offset: usize, limit: usize, total: usize) -> Result<usize> {
    ensure!(
        (1..=MAX_SWEEP_PAGE_ENTRIES).contains(&limit),
        "sweep page limit must be 1..={MAX_SWEEP_PAGE_ENTRIES}"
    );
    ensure!(offset <= total, "sweep page offset exceeds total {total}");
    Ok(offset.saturating_add(limit).min(total))
}

/// The error of an analysis that stopped at a stage boundary because the
/// owner of its expired deadline has already recorded the candidate.
const ABANDONED_ANALYSIS: &str = "abandoned after its deadline expired";

fn analyze_candidate(
    context: &CandidateContext,
    image: &Image,
    index: usize,
    candidate: (u64, Option<ArmMode>),
    abandoned: &dyn Fn() -> bool,
    mut staging: Option<&mut StagedPacks>,
    fresh_text: Option<&mut Option<export::FreshText>>,
    callee_names: Option<&SweepCalleeNames>,
) -> CandidateOutcome {
    let (root, binary_id) = (context.root.as_path(), context.binary_id.as_str());
    let (profile, semantic_profile) = (context.analysis_profile, context.semantic_profile);
    let (address, arm_mode) = candidate;
    #[cfg(test)]
    let fault = {
        let hook = context
            .fault
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone();
        hook.and_then(|hook| hook(index))
    };
    #[cfg(not(test))]
    let _ = index;
    let mut result = SweepResult {
        address,
        status: SweepResultStatus::Failed,
        graph_status: None,
        graph_artifact_id: None,
        decompilation_status: None,
        decompilation_artifact_id: None,
        error: None,
        assumptions: None,
    };
    // Ciphertext is observed but never decodable. From profile v46 on that
    // is an unsupported row carrying the reason, not an analysis failure.
    if profile.recovers_function_bounds() && image.is_encrypted_address(address) {
        let reason = image
            .info
            .encryption
            .as_ref()
            .map_or("", |encryption| encryption.reason.as_str());
        result.status = SweepResultStatus::Unsupported;
        result.error = Some(
            format!("unsupported: 0x{address:x} is in an encrypted Mach-O range; {reason}")
                .chars()
                .take(MAX_ERROR_CHARS)
                .collect(),
        );
        return CandidateOutcome::Row(result);
    }
    let mut address_synced = false;
    // Set when a result would pin a pack that an earlier writer published.
    let mut reused = false;
    let batch = staging.is_some();
    let check_published = !batch || !context.no_published_candidates;
    let operation = (|| -> Result<SweepResultStatus> {
        #[cfg(test)]
        match fault {
            Some(Fault::Panic) => panic!("injected fault for candidate {index}"),
            Some(Fault::Transient) => {
                let kind = std::io::ErrorKind::TimedOut;
                return Err(std::io::Error::new(kind, "injected transient fault").into());
            }
            Some(Fault::StorageLimit) => {
                struct Full;
                impl Write for Full {
                    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                        Err(std::io::Error::other(
                            "serialized artifact exceeds storage limit",
                        ))
                    }
                    fn flush(&mut self) -> std::io::Result<()> {
                        Ok(())
                    }
                }
                serde_json::to_writer(Full, &address)?;
            }
            Some(Fault::OversizedExportText) | None => {}
        }
        let large_limits = context.large_pe_x64_function_limits.filter(|_| {
            image
                .pe_x64_unwind_owner_extent(address)
                .is_some_and(|extent| {
                    // Each x64 instruction consumes at least one byte.
                    extent.end - extent.start > context.function_limits.max_instructions as u64
                })
        });
        let limits = large_limits.unwrap_or(context.function_limits);
        let saved = if !check_published {
            None
        } else if large_limits.is_some() {
            // Reuse the same graph ID whether the store is fresh or contains
            // a complete graph pinned to some other instruction limit.
            cached_graph_with_exact_limits(root, binary_id, address, limits, profile)?
        } else {
            cached_graph_with_profile(root, binary_id, address, limits, profile)?
        };
        let (graph, artifact_id, staged_graph) = match saved
            .filter(|saved| arm_mode.is_none_or(|mode| saved.arm_mode() == Some(mode)))
        {
            Some(saved) => {
                reused = true;
                result.graph_artifact_id = Some(saved.artifact_id()?);
                let (graph, artifact_id) =
                    saved.load(limits.max_instructions, limits.max_blocks)?;
                (graph, artifact_id, None)
            }
            None => {
                let graph =
                    analyze_function_with_profile(image, address, limits, profile, arm_mode)?;
                result.graph_status = Some(graph.status);
                if let Some(packs) = staging.as_deref_mut() {
                    let (artifact_id, staged) =
                        stage_function_in_batch(root, binary_id, &graph, profile, check_published)?;
                    reused |= staged.is_none();
                    packs.extend(staged);
                    // The graph commits with its batch even when the
                    // semantic stages that follow fail.
                    result.graph_artifact_id = Some(artifact_id.clone());
                    (graph, artifact_id, None)
                } else {
                    let staged = stage_function_unflushed(root, binary_id, &graph, profile)?;
                    (graph, staged.artifact_id().to_owned(), Some(staged))
                }
            }
        };
        let graph_status = graph.status;
        result.graph_status = Some(graph_status);
        // The owner of an expired deadline has already recorded this
        // candidate. Skip the lifting and rendering it will discard.
        ensure!(!abandoned(), ABANDONED_ANALYSIS);
        // Names and prototypes of callees: a function of the pinned binary,
        // named by the profile key's callee digest.
        let callees = (!semantic_profile.is_legacy()).then(|| match callee_names {
            Some(cache) => callees::for_sweep(root, binary_id, image, cache),
            None => callees::for_binary(root, binary_id, Some(image)),
        });
        let semantic_profile = match callees.as_deref() {
            Some(callees) => {
                semantic_profiles::for_graph_with_callees(semantic_profile, &graph, callees)
            }
            None => semantic_profiles::for_graph(semantic_profile, &graph),
        };
        let cached = if check_published {
            cached_decompilation_for_profile(
                root,
                binary_id,
                address,
                &artifact_id,
                semantic_profile,
            )
        } else {
            Ok(None)
        };
        // The answers it gave are stored with the documents derived later.
        let render_graph = move || {
            let context = pipeline::Context::for_profile(semantic_profile);
            let (mut output, answers) = match callees {
                Some(callees) => {
                    let recording = crate::decomp_store::Recording::new(callees.as_ref());
                    let output = pipeline::run_owned_with(graph, &context, &recording);
                    (output, Some(recording.into_log()))
                }
                None => (pipeline::run_owned(graph, &context), None),
            };
            // The sweep only stores the output: what no stored document
            // reads is not held while the documents are encoded.
            output.release_working_state();
            (output, answers)
        };
        let saved = match (staged_graph, cached) {
            (Some(graph), Ok(None)) => {
                let (graph, semantics) = graph.sync_with(|_| {
                    let (output, answers) = render_graph();
                    // Lifting and rendering have no cancellation points. Do
                    // not add a semantic pack no result row will pin.
                    ensure!(!abandoned(), ABANDONED_ANALYSIS);
                    stage_output_for_sweep(root, binary_id, &artifact_id, &output, answers.as_ref())
                })?;
                // These packs are published here, before the caller sees the
                // outcome, and a later run would find them as cached work.
                capture_intact(image)?;
                let (saved_graph, linked) = graph.publish_with(|| semantics?.publish_pack(root))?;
                address_synced = true;
                result.graph_artifact_id = Some(saved_graph.artifact_id);
                linked?.finish()?
            }
            (graph, cached) => {
                if let Some(graph) = graph {
                    capture_intact(image)?;
                    result.graph_artifact_id = Some(graph.sync()?.publish()?.artifact_id);
                    address_synced = true;
                }
                if let Some(saved) = cached? {
                    reused = true;
                    saved
                } else {
                    let (output, answers) = render_graph();
                    ensure!(!abandoned(), ABANDONED_ANALYSIS);
                    let answers = answers.as_ref();
                    if let Some(packs) = staging.as_deref_mut() {
                        let (saved, staged) = stage_output_in_batch(
                            root,
                            binary_id,
                            &artifact_id,
                            &output,
                            answers,
                            check_published,
                        )?;
                        if let Some(fresh) = fresh_text.filter(|_| !reused && staged.is_some()) {
                            *fresh =
                                export::FreshText::capture(&saved, &output.decompilation.lines);
                            #[cfg(test)]
                            if matches!(fault, Some(Fault::OversizedExportText))
                                && let Some(text) = fresh
                            {
                                text.defer_text();
                            }
                        }
                        reused |= staged.is_none();
                        packs.extend(staged);
                        saved
                    } else {
                        capture_intact(image)?;
                        let saved =
                            save_output_for_sweep(root, binary_id, &artifact_id, &output, answers)?;
                        address_synced = true;
                        saved
                    }
                }
            }
        };
        result.decompilation_status = Some(saved.status);
        result.decompilation_artifact_id = Some(saved.artifact_id);
        result.assumptions = saved
            .confidence
            .map(|confidence| confidence.abi_assumed_calls + confidence.alias_assumptions);
        Ok(match saved.status {
            // A native profile's own status already reflects every gap of
            // the graph that is not accounted for where it occurs.
            DecompilationStatus::Complete
                if graph_status == AnalysisStatus::Complete || !semantic_profile.is_legacy() =>
            {
                SweepResultStatus::Complete
            }
            DecompilationStatus::Complete | DecompilationStatus::Partial => {
                SweepResultStatus::Partial
            }
            DecompilationStatus::Unsupported => SweepResultStatus::Unsupported,
            DecompilationStatus::Failed => SweepResultStatus::Failed,
        })
    })();
    match operation {
        Ok(status) => result.status = status,
        // Repeating the candidate can succeed, so no row is recorded.
        Err(error) if sweep_results::is_transient(&error) => {
            return CandidateOutcome::Transient(bounded_error(&error));
        }
        Err(error) => result.error = Some(bounded_error(&error)),
    }
    // A readable cached pack may have been linked by an earlier writer that
    // exited before syncing its directory. Verify this barrier before pinning it.
    // Packs staged for this candidate's batch are synced with their container.
    // Publishing a pack file syncs its function directory only: a reused pack
    // may be held by a batch container, whose directory that sync does not
    // cover, so a reused pack is checked even when a pack file was published.
    let unsynced = reused || (!batch && !address_synced);
    if unsynced
        && result.graph_artifact_id.is_some()
        && let Err(error) = sync_function_names(root, binary_id, address)
    {
        return CandidateOutcome::Transient(bounded_error(&error));
    }
    CandidateOutcome::Row(result)
}

fn bounded_error(error: &anyhow::Error) -> String {
    format!("{error:#}").chars().take(MAX_ERROR_CHARS).collect()
}

fn progress(manifest: &Manifest, completed: &[Option<SweepResultStatus>]) -> SweepProgress {
    finalize_progress(initial_progress(manifest), completed)
}

fn initial_progress(manifest: &Manifest) -> SweepProgress {
    let discovery = &manifest.discovery;
    SweepProgress {
        binary_id: manifest.binary_id.clone(),
        sweep_id: manifest.sweep_id.clone(),
        status: SweepStatus::Pending,
        discovery_status: discovery.status,
        discovery_scope: discovery.scope,
        discovery_limits: discovery.limits,
        function_limits: manifest
            .profile
            .as_ref()
            .map_or(FUNCTION_LIMITS, |profile| profile.function_limits),
        large_pe_x64_function_limits: manifest
            .profile
            .as_ref()
            .and_then(|profile| profile.large_pe_x64_function_limits),
        decoded_bytes: discovery.decoded_bytes,
        decoded_instructions: discovery.decoded_instructions,
        scanned_bytes: discovery.scanned_bytes,
        unexplored_range_count: manifest.range_count(),
        unexplored_bytes: manifest.unexplored_bytes(),
        inferred_macho_data_count: discovery.inferred_macho_data.len(),
        candidate_count: manifest.candidate_count(),
        pending: 0,
        processed_this_call: None,
        complete: 0,
        complete_zero_assumptions: None,
        complete_under_assumptions: None,
        partial: 0,
        unsupported: 0,
        failed: 0,
        discovery_warnings: discovery.warnings.clone(),
        input_notes: Vec::new(),
    }
}

fn finalize_progress(
    mut result: SweepProgress,
    completed: &[Option<SweepResultStatus>],
) -> SweepProgress {
    for status in completed {
        match status {
            None => result.pending += 1,
            Some(SweepResultStatus::Complete) => result.complete += 1,
            Some(SweepResultStatus::Partial) => result.partial += 1,
            Some(SweepResultStatus::Unsupported) => result.unsupported += 1,
            Some(SweepResultStatus::Failed) => result.failed += 1,
        }
    }
    result.status = match result.discovery_status {
        DiscoveryStatus::Unsupported => SweepStatus::Unsupported,
        DiscoveryStatus::Failed => SweepStatus::Failed,
        _ if result.pending > 0 && result.pending == result.candidate_count => SweepStatus::Pending,
        _ if result.pending > 0 => SweepStatus::InProgress,
        _ if result.failed > 0 && result.failed == result.candidate_count => SweepStatus::Failed,
        _ if result.unsupported > 0 && result.unsupported == result.candidate_count => {
            SweepStatus::Unsupported
        }
        DiscoveryStatus::Complete
            if result.complete == result.candidate_count && result.unexplored_range_count == 0 =>
        {
            SweepStatus::Complete
        }
        _ => SweepStatus::Partial,
    };
    result
}

#[cfg(test)]
fn profile_id(limits: DiscoveryLimits) -> Result<String> {
    profile_id_for(limits, &current_profile())
}

fn profile_id_for(limits: DiscoveryLimits, profile: &ProfileKey) -> Result<String> {
    let fields = (
        &profile.name,
        limits,
        profile.function_limits,
        profile.semantic_profile,
        profile.ir_schema_version,
        profile.ssa_schema_version,
        profile.decompilation_schema_version,
    );
    let bytes = match (
        &profile.callee_sources,
        profile.large_pe_x64_function_limits,
    ) {
        // Profiles before v47 keep the digest of the seven fields alone.
        (None, None) => serde_json::to_vec(&fields)?,
        (Some(sources), None) => serde_json::to_vec(&(fields, sources))?,
        (sources, Some(large_limits)) => match &profile.discovery {
            None => serde_json::to_vec(&(fields, sources, large_limits))?,
            // Sweep v125 and later name their discovery; earlier keys keep
            // their ids.
            Some(discovery) => serde_json::to_vec(&(fields, sources, large_limits, discovery))?,
        },
    };
    ensure!(
        profile.discovery.is_none() || profile.large_pe_x64_function_limits.is_some(),
        "a sweep profile with a discovery marker must have large PE x64 function limits"
    );
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn legacy_v2_profile_id(limits: DiscoveryLimits) -> Result<String> {
    profile_id_for(
        limits,
        &ProfileKey {
            name: LEGACY_V2_SWEEP_PROFILE.to_owned(),
            function_limits: FUNCTION_LIMITS,
            large_pe_x64_function_limits: None,
            semantic_profile: 1,
            ir_schema_version: 2,
            ssa_schema_version: 1,
            decompilation_schema_version: 1,
            callee_sources: None,
            discovery: None,
        },
    )
}

fn legacy_profile_id(limits: DiscoveryLimits) -> Result<String> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&(
            LEGACY_SWEEP_PROFILE,
            limits,
            FUNCTION_LIMITS
        ))?)
    ))
}

fn sweep_dir(root: &Path, binary_id: &str, sweep_id: &str) -> Result<PathBuf> {
    for id in [binary_id, sweep_id] {
        ensure!(
            id.len() == 64
                && id
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
            "invalid sweep or binary digest"
        );
    }
    Ok(root.join("sweeps").join(binary_id).join(sweep_id))
}

/// Open a plan without loading a sealed plan's inventory. Candidates and
/// unexplored ranges are read through the manifest's accessors.
fn open_plan(root: &Path, binary_id: &str, sweep_id: &str) -> Result<(PathBuf, Manifest)> {
    let (directory, manifest, _) = open_plan_with_seal(root, binary_id, sweep_id)?;
    Ok((directory, manifest))
}

pub(crate) use export::{RetainedExport, write_capsule_row};

pub(crate) struct CapsulePlan {
    inventory: InventoryIndex,
}

impl CapsulePlan {
    pub(crate) fn open(
        bytes: &[u8],
        binary_id: &str,
        sweep_id: &str,
        max_candidates: usize,
    ) -> Result<Self> {
        ensure!(
            sealed_body(bytes)?.is_some(),
            "capsule requires a sealed sweep plan"
        );
        let manifest =
            decode_sweep_manifest(bytes, Path::new("capsule:manifest"), binary_id, sweep_id)?;
        ensure!(
            matches!(
                manifest.discovery.status,
                DiscoveryStatus::Complete | DiscoveryStatus::Partial
            ),
            "capsule requires a supported sweep plan"
        );
        let inventory = manifest
            .inventory
            .context("capsule requires a candidate inventory")?;
        inventory.validate(max_candidates)?;
        Ok(Self { inventory })
    }

    pub(crate) fn inventory_name(&self) -> &str {
        self.inventory.capsule_name()
    }

    pub(crate) fn addresses(&self, inventory: &[u8]) -> Result<Vec<u64>> {
        self.inventory.capsule_addresses(inventory)
    }
}

fn open_plan_with_seal(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
) -> Result<(PathBuf, Manifest, Option<[u8; SEAL_BYTES]>)> {
    let directory = sweep_dir(root, binary_id, sweep_id)?;
    let path = directory.join("manifest.json");
    let bytes = read_record_for_store(root, &path, MAX_MANIFEST_BYTES)?;
    let manifest = decode_sweep_manifest(&bytes, &path, binary_id, sweep_id)?;
    let seal = manifest.inventory.as_ref().map(|_| {
        bytes[..SEAL_BYTES]
            .try_into()
            .expect("validated plan has a SHA-256 header")
    });
    Ok((directory, manifest, seal))
}

fn read_plan_record(root: &Path, path: &Path) -> Result<Vec<u8>> {
    let file = crate::source_index::open_checked(path, false)
        .with_context(|| format!("opening {}", path.display()))?;
    crate::store::trust::admit_local_cached_file(root, path, &file)?;
    read_opened_record(file, MAX_MANIFEST_BYTES)
}

/// Open a plan with every candidate and unexplored range in memory, as an
/// unsealed manifest holds them.
#[cfg(test)]
fn open_sweep(root: &Path, binary_id: &str, sweep_id: &str) -> Result<(PathBuf, Manifest)> {
    let (directory, mut manifest) = open_plan(root, binary_id, sweep_id)?;
    if manifest.inventory.is_some() {
        manifest.discovery.candidates =
            manifest.candidates(root, &directory, 0..manifest.candidate_count())?;
        manifest.discovery.unexplored_ranges =
            manifest.ranges(root, &directory, 0..manifest.range_count())?;
        manifest.inventory = None;
    }
    Ok((directory, manifest))
}

/// Publish a prepared plan: the inventory under its content
/// name, then the sealed manifest that lists the inventory's chunk digests.
fn link_sealed_plan(
    directory: &Path,
    path: &Path,
    binary_id: &str,
    sweep_id: &str,
    profile: ProfileKey,
    mut discovery: Discovery,
    inline: bool,
) -> Result<()> {
    ensure!(
        valid_macho_data(&discovery.inferred_macho_data),
        "invalid inferred Mach-O data entries"
    );
    let candidates = std::mem::take(&mut discovery.candidates);
    let ranges = std::mem::take(&mut discovery.unexplored_ranges);
    let inventory = inventory::stage(&candidates, &ranges, temporary_path(directory)?)?;
    drop((candidates, ranges));
    let body = serde_json::to_vec(&SealedPlan {
        binary_id: binary_id.to_owned(),
        sweep_id: sweep_id.to_owned(),
        profile_version: profile.name.clone(),
        profile,
        discovery,
        inventory: inventory.index().clone(),
    })?;
    let mut bytes = format!("{:x}\n", Sha256::digest(&body)).into_bytes();
    bytes.extend(body);
    let manifest = stage_record(path, &bytes, MAX_MANIFEST_BYTES)?;
    sync_private_file_with(inline, || inventory.sync(), || manifest.sync())?;
    inventory.publish(directory)?;
    manifest.publish()
}

fn inline_draft_barriers(root: &Path) -> bool {
    crate::capsule::inline_draft_barriers(root)
}

/// All private files are synced before any one of them can be linked.
fn sync_staged_batches(batches: &[sweep_results::StagedBatch], inline: bool) -> Result<()> {
    if inline {
        return batches
            .iter()
            .try_for_each(sweep_results::StagedBatch::sync);
    }
    match batches {
        [] => Ok(()),
        [batch] => batch.sync(),
        [batch, remaining @ ..] => sync_private_file_with(
            false,
            || sync_staged_batches(remaining, false),
            || batch.sync(),
        ),
    }
}

/// A private file can be synced alongside independent work. Always join the
/// helper before returning so callers can safely discard or publish it.
fn sync_private_file_with(
    inline: bool,
    sync: impl Fn() -> Result<()> + Sync,
    other: impl FnOnce() -> Result<()>,
) -> Result<()> {
    // In the authorized private draft the methods still validate and advance
    // their writer states, but their filesystem barriers are deferred.
    if inline {
        other()?;
        return sync();
    }
    std::thread::scope(|scope| {
        match io_stats::timed(Op::Spawn, || {
            std::thread::Builder::new().spawn_scoped(scope, &sync)
        }) {
            Ok(worker) => {
                let result = other();
                let synced = worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("sweep file sync worker panicked"));
                result?;
                synced?
            }
            Err(_) => {
                other()?;
                sync()
            }
        }
    })
}

/// Verify the seal of a manifest that starts with one, and return its body.
fn sealed_body(bytes: &[u8]) -> Result<Option<&[u8]>> {
    if bytes.first() == Some(&b'{') {
        return Ok(None);
    }
    ensure!(
        bytes.len() > SEAL_BYTES && bytes[SEAL_BYTES - 1] == b'\n',
        "invalid sweep manifest seal"
    );
    let (seal, body) = bytes.split_at(SEAL_BYTES);
    ensure!(
        format!("{:x}", Sha256::digest(body)).as_bytes() == &seal[..SEAL_BYTES - 1],
        "sweep manifest digest mismatch"
    );
    Ok(Some(body))
}

fn open_sweep_page_manifest(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
) -> Result<(PathBuf, Arc<Manifest>)> {
    let directory = sweep_dir(root, binary_id, sweep_id)?;
    let path = directory.join("manifest.json");
    let bytes = read_record_for_store(root, &path, MAX_MANIFEST_BYTES)?;
    let cache = PAGE_MANIFESTS.get_or_init(|| Mutex::new(PageManifestCache::new()));
    let hit = cache.lock().ok().and_then(|cached| {
        cached
            .position(binary_id, sweep_id)
            .map(|index| Arc::clone(&cached.entries[index]))
    });
    if let Some(hit) = hit
        && hit.bytes == bytes
    {
        if let Ok(mut cached) = cache.lock() {
            cached.touch(&hit);
        }
        return Ok((directory, Arc::clone(&hit.manifest)));
    }

    let manifest = Arc::new(decode_sweep_manifest(&bytes, &path, binary_id, sweep_id)?);
    let weight = cached_page_manifest_size(&bytes, &manifest);
    let entry = Arc::new(CachedPageManifest {
        bytes,
        manifest: Arc::clone(&manifest),
        weight,
    });
    if let Ok(mut cached) = cache.lock() {
        let evicted = cached.insert(entry);
        drop(cached);
        drop(evicted);
    }
    Ok((directory, manifest))
}

fn cached_page_manifest_size(bytes: &Vec<u8>, manifest: &Manifest) -> usize {
    fn allocation<T>(vector: &Vec<T>) -> usize {
        vector.capacity() * size_of::<T>()
    }
    let discovery = &manifest.discovery;
    size_of::<CachedPageManifest>() + size_of::<Manifest>()
        + 4 * size_of::<usize>() // The two Arc reference-count headers.
        + bytes.capacity()
        + manifest.binary_id.capacity()
        + manifest.sweep_id.capacity()
        + manifest.profile_version.as_ref().map_or(0, String::capacity)
        + manifest.profile.as_ref().map_or(0, |profile| profile.name.capacity())
        + manifest.inventory.as_ref().map_or(0, InventoryIndex::weight)
        + allocation(&discovery.candidates)
        + discovery.candidates.iter().map(|row| {
            row.name.as_ref().map_or(0, String::capacity) + allocation(&row.evidence)
        }).sum::<usize>()
        + allocation(&discovery.unexplored_ranges)
        + allocation(&discovery.inferred_macho_data)
        + discovery.inferred_macho_data.iter()
            .map(|entry| entry.witness_bytes.capacity())
            .sum::<usize>()
        + allocation(&discovery.warnings)
        + discovery.warnings.iter().map(String::capacity).sum::<usize>()
}

fn valid_macho_data(entries: &[MachoInlineDataEntry]) -> bool {
    entries.len() <= MAX_MACHO_INLINE_DATA_ENTRIES
        && entries
            .windows(2)
            .all(|pair| pair[0].address < pair[1].address)
        && entries.iter().all(|entry| {
            let bytes = &entry.witness_bytes;
            (8..=96).contains(&bytes.len())
                && bytes.len() % 8 == 0
                && entry.address.is_multiple_of(4)
                && entry.witness_address.is_multiple_of(4)
                && entry.entry_file_offset.checked_add(4).is_some()
                && entry
                    .witness_file_offset
                    .checked_add((bytes.len() / 2) as u64)
                    .is_some()
                && entry.address >= entry.data_address
                && entry
                    .data_address
                    .checked_add(u64::from(entry.data_bytes))
                    .is_some_and(|end| {
                        entry
                            .address
                            .checked_add(4)
                            .is_some_and(|word_end| word_end <= end)
                    })
                && match entry.kind {
                    crate::discovery::MachoInlineDataKind::SignedRelativeDispatchSlot => {
                        bytes.len() == 64
                            && (4..=1024).contains(&entry.data_bytes)
                            && entry.data_bytes.is_multiple_of(4)
                    }
                    crate::discovery::MachoInlineDataKind::FixedSizeLiteralRead => {
                        (8..=64).contains(&entry.data_bytes) && entry.data_bytes.is_multiple_of(8)
                    }
                }
                && bytes
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        })
}

fn decode_sweep_manifest(
    bytes: &[u8],
    path: &Path,
    binary_id: &str,
    sweep_id: &str,
) -> Result<Manifest> {
    if let Some(body) = sealed_body(bytes)? {
        let plan: SealedPlan =
            serde_json::from_slice(body).with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            plan.binary_id == binary_id
                && plan.sweep_id == sweep_id
                && is_sealed_profile(&plan.profile_version)
                && plan.profile.name == plan.profile_version
                && profile_id_for(plan.discovery.limits, &plan.profile)? == sweep_id
                && plan.discovery.candidates.is_empty()
                && plan.discovery.unexplored_ranges.is_empty()
                && valid_macho_data(&plan.discovery.inferred_macho_data),
            "invalid sweep manifest"
        );
        plan.inventory.validate(MAX_CANDIDATES)?;
        return Ok(Manifest {
            binary_id: plan.binary_id,
            sweep_id: plan.sweep_id,
            profile_version: Some(plan.profile_version),
            profile: Some(plan.profile),
            discovery: plan.discovery,
            inventory: Some(plan.inventory),
        });
    }
    let manifest: Manifest =
        serde_json::from_slice(bytes).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        manifest.binary_id == binary_id
            && manifest.sweep_id == sweep_id
            && match (&manifest.profile, manifest.profile_version.as_deref()) {
                (
                    Some(profile),
                    Some(
                        version @ (LEGACY_V45_SWEEP_PROFILE
                        | LEGACY_V44_SWEEP_PROFILE
                        | LEGACY_V43_SWEEP_PROFILE
                        | LEGACY_V42_SWEEP_PROFILE
                        | LEGACY_V41_SWEEP_PROFILE
                        | LEGACY_V40_SWEEP_PROFILE
                        | LEGACY_V39_SWEEP_PROFILE
                        | LEGACY_V38_SWEEP_PROFILE
                        | LEGACY_V37_SWEEP_PROFILE
                        | LEGACY_V36_SWEEP_PROFILE
                        | LEGACY_V35_SWEEP_PROFILE
                        | LEGACY_V34_SWEEP_PROFILE
                        | LEGACY_V33_SWEEP_PROFILE
                        | LEGACY_V32_SWEEP_PROFILE
                        | LEGACY_V31_SWEEP_PROFILE
                        | LEGACY_V30_SWEEP_PROFILE
                        | LEGACY_V29_SWEEP_PROFILE
                        | LEGACY_V28_SWEEP_PROFILE
                        | LEGACY_V27_SWEEP_PROFILE
                        | LEGACY_V26_SWEEP_PROFILE
                        | LEGACY_V25_SWEEP_PROFILE
                        | LEGACY_V24_SWEEP_PROFILE
                        | LEGACY_V23_SWEEP_PROFILE
                        | LEGACY_V22_SWEEP_PROFILE
                        | LEGACY_V21_SWEEP_PROFILE
                        | LEGACY_V20_SWEEP_PROFILE
                        | LEGACY_V19_SWEEP_PROFILE
                        | LEGACY_V18_SWEEP_PROFILE
                        | LEGACY_V17_SWEEP_PROFILE
                        | LEGACY_V16_SWEEP_PROFILE
                        | LEGACY_V15_SWEEP_PROFILE
                        | LEGACY_V14_SWEEP_PROFILE
                        | LEGACY_V13_SWEEP_PROFILE
                        | LEGACY_V12_SWEEP_PROFILE
                        | LEGACY_V11_SWEEP_PROFILE
                        | LEGACY_V10_SWEEP_PROFILE
                        | LEGACY_V9_SWEEP_PROFILE
                        | LEGACY_V8_SWEEP_PROFILE
                        | LEGACY_V7_SWEEP_PROFILE
                        | LEGACY_V6_SWEEP_PROFILE
                        | LEGACY_V5_SWEEP_PROFILE
                        | LEGACY_V4_SWEEP_PROFILE
                        | LEGACY_V3_SWEEP_PROFILE),
                    ),
                ) => {
                    profile.name == version
                        && profile_id_for(manifest.discovery.limits, profile)? == sweep_id
                }
                (None, Some(LEGACY_V2_SWEEP_PROFILE)) => {
                    legacy_v2_profile_id(manifest.discovery.limits)? == sweep_id
                }
                (None, None) => legacy_profile_id(manifest.discovery.limits)? == sweep_id,
                _ => false,
            }
            && manifest.discovery.inferred_macho_data.is_empty()
            && manifest.discovery.candidates.len() <= MAX_INLINE_CANDIDATES,
        "invalid sweep manifest"
    );
    Ok(manifest)
}

fn result_path(results: &Path, index: usize, status: SweepResultStatus) -> PathBuf {
    results.join(format!("{index}-{}.json", status.suffix()))
}

fn result_statuses(
    root: &Path,
    directory: &Path,
    count: usize,
    batched: bool,
) -> Result<Vec<Option<SweepResultStatus>>> {
    if batched {
        sweep_results::scan_statuses_for_store(root, &directory.join("results"), count)
    } else {
        result_index(root, directory, count)
    }
}

/// Count progress using directory entries. Candidate records are read and
/// validated when requested via the page API.
fn result_index(
    root: &Path,
    directory: &Path,
    candidate_count: usize,
) -> Result<Vec<Option<SweepResultStatus>>> {
    let mut statuses = vec![None; candidate_count];
    let results = directory.join("results");
    crate::store::trust::admit_local_cached_directory(root, &results)?;
    for entry in fs::read_dir(&results)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str().and_then(|name| name.strip_suffix(".json")) else {
            continue;
        };
        let (index, suffix) = name.split_once('-').context("invalid sweep result name")?;
        let index = index.parse::<usize>()?;
        let status = SweepResultStatus::ALL
            .into_iter()
            .find(|status| status.suffix() == suffix)
            .context("invalid sweep result status")?;
        let slot = statuses
            .get_mut(index)
            .context("sweep result index exceeds candidate count")?;
        ensure!(
            slot.replace(status).is_none() && entry.file_type()?.is_file(),
            "invalid or duplicate sweep result for candidate {index}"
        );
        #[cfg(windows)]
        {
            let path = entry.path();
            let opened = File::open(&path)?;
            crate::store::trust::admit_local_cached_file(root, &path, &opened)?;
        }
    }
    Ok(statuses)
}

/// Close a released claim file and remove its name when `remove` is set.
fn remove_released(file: File, path: &Path, remove: bool) {
    // Windows cannot reopen a name whose deletion is pending on an open
    // handle, so the handle is closed first there.
    if cfg!(unix) && remove {
        let _ = io_stats::timed(Op::Remove, || fs::remove_file(path));
    }
    drop(file);
    if !cfg!(unix) && remove {
        let _ = io_stats::timed(Op::Remove, || fs::remove_file(path));
    }
}

pub(crate) fn open_lock(path: &Path) -> Result<File> {
    let open = || {
        io_stats::timed(Op::Create, || {
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
        })
    };
    // The claim file of a published candidate is removed by its publisher.
    // On Windows a name whose file is being deleted cannot be opened until
    // the deletion completes, which takes a moment. Wait up to 100 ms for
    // the name before reporting that it cannot be opened.
    let mut attempts = 0;
    loop {
        match open() {
            Err(error)
                if cfg!(windows)
                    && error.kind() == std::io::ErrorKind::PermissionDenied
                    && attempts < 50 =>
            {
                attempts += 1;
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            result => {
                let file = result?;
                #[cfg(windows)]
                crate::windows_path_trust::windows_profile::verify_private_file(&file)?;
                return Ok(file);
            }
        }
    }
}

pub(crate) fn read_json_for_store<T: DeserializeOwned>(
    root: &Path,
    path: &Path,
    limit: u64,
) -> Result<T> {
    let bytes = read_record_for_store(root, path, limit)?;
    serde_json::from_slice(&bytes).with_context(|| format!("reading {}", path.display()))
}

fn read_record_for_store(root: &Path, path: &Path, limit: u64) -> Result<Vec<u8>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    crate::store::trust::admit_local_cached_file(root, path, &file)?;
    read_opened_record(file, limit)
}

fn read_opened_record(file: File, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "sweep record exceeds {limit} bytes"
    );
    Ok(bytes)
}

pub(crate) fn publish_json(path: &Path, value: &impl Serialize, limit: u64) -> Result<()> {
    link_json_record(path, value, limit)?;
    if let Some(directory) = path.parent()
        && let Ok(directory) = File::open(directory)
    {
        let _ = directory.sync_all();
    }
    Ok(())
}

fn link_json_record(path: &Path, value: &impl Serialize, limit: u64) -> Result<()> {
    link_record(path, &serde_json::to_vec(value)?, limit)
}

fn temporary_path(directory: &Path) -> Result<PathBuf> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    Ok(directory.join(format!(".sweep-{}-{now}-{serial}.tmp", std::process::id())))
}

fn link_record(path: &Path, bytes: &[u8], limit: u64) -> Result<()> {
    let record = stage_record(path, bytes, limit)?;
    record.sync()?;
    record.publish()
}

struct StagedRecord<'a> {
    file: Option<File>,
    temporary: PathBuf,
    destination: &'a Path,
    synced: AtomicBool,
}

impl StagedRecord<'_> {
    fn sync(&self) -> Result<()> {
        if !crate::capsule::omit_draft_sync(&self.temporary) {
            let file = self.file.as_ref().expect("staged sweep record is open");
            io_stats::timed(Op::FileSync, || file.sync_all())?;
        }
        self.synced.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn publish(mut self) -> Result<()> {
        ensure!(
            self.synced.load(Ordering::Relaxed),
            "staged sweep record must be synced before publication"
        );
        drop(self.file.take());
        io_stats::timed(Op::Link, || {
            fs::hard_link(&self.temporary, self.destination)
        })?;
        Ok(())
    }
}

impl Drop for StagedRecord<'_> {
    fn drop(&mut self) {
        drop(self.file.take());
        let _ = io_stats::timed(Op::Remove, || fs::remove_file(&self.temporary));
    }
}

fn stage_record<'a>(path: &'a Path, bytes: &[u8], limit: u64) -> Result<StagedRecord<'a>> {
    ensure!(
        bytes.len() as u64 <= limit,
        "sweep record exceeds {limit} bytes"
    );
    let directory = path.parent().context("sweep record has no parent")?;
    sweep_results::admit_private_write_directory(directory)?;
    let temporary = temporary_path(directory)?;
    let file = io_stats::timed(Op::Create, || {
        sweep_results::create_private_sweep_file(&temporary)
    })?;
    let mut staged = StagedRecord {
        file: Some(file),
        temporary,
        destination: path,
        synced: AtomicBool::new(false),
    };
    staged
        .file
        .as_mut()
        .expect("staged sweep record is open")
        .write_all(bytes)?;
    Ok(staged)
}

#[cfg(test)]
mod tests {
    /// The sweep id as it was computed when `ProfileKey::semantic_profile`
    /// was a `u32`: the same tuple digested with the id narrowed.
    fn u32_profile_id_for(limits: super::DiscoveryLimits, profile: &super::ProfileKey) -> String {
        use sha2::{Digest, Sha256};
        let fields = (
            &profile.name,
            limits,
            profile.function_limits,
            u32::try_from(profile.semantic_profile).expect("a former id fits in 32 bits"),
            profile.ir_schema_version,
            profile.ssa_schema_version,
            profile.decompilation_schema_version,
        );
        let bytes = match (
            &profile.callee_sources,
            profile.large_pe_x64_function_limits,
        ) {
            (None, None) => serde_json::to_vec(&fields),
            (Some(sources), None) => serde_json::to_vec(&(fields, sources)),
            (sources, Some(large)) => match &profile.discovery {
                None => serde_json::to_vec(&(fields, sources, large)),
                Some(discovery) => serde_json::to_vec(&(fields, sources, large, discovery)),
            },
        }
        .unwrap();
        format!("{:x}", Sha256::digest(bytes))
    }

    #[test]
    fn sweep_keys_written_with_u32_ids_keep_their_bytes_and_sweep_ids() {
        let limits = super::DiscoveryLimits::default();
        let names = [
            super::SWEEP_PROFILE,
            super::LEGACY_V71_SWEEP_PROFILE,
            super::XBE_SWEEP_PROFILE,
            super::MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE,
            super::MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
            super::PE_X64_CARRIED_LOAD_SWEEP_PROFILE,
            super::ELF_AARCH64_SYSTEM_SWEEP_PROFILE,
        ];
        let mut keys = Vec::new();
        for name in names {
            let key = super::profile(name);
            // The newest key written with a `u32` id: the one before the
            // callee-types layer, the first above 32 bits.
            keys.push(super::propagated_newest_key(key.clone()));
            keys.push(super::with_explicit_call_arguments(key.clone()));
            for detached in super::detached_semantic_keys(key.clone()) {
                if detached.semantic_profile > u64::from(u32::MAX) {
                    // Only keys of the callee-types layer are wider.
                    assert!(super::semantic_profile_of(Some(&detached)).has_callee_types());
                    assert!(
                        detached == super::latest_semantic_key(key.clone())
                            || detached == super::newest_key(key.clone())
                            || detached == super::callee_semantic_key(key.clone())
                            || detached == super::callee_newest_key(key.clone())
                            || detached == super::array_semantic_key(key.clone())
                            || detached == super::array_newest_key(key.clone())
                            || detached == super::cast_types_semantic_key(key.clone())
                            || detached == super::cast_types_newest_key(key.clone())
                            || detached == super::names_semantic_key(key.clone())
                            || detached == super::names_newest_key(key.clone())
                            || detached == super::return_types_semantic_key(key.clone())
                            || detached == super::return_types_newest_key(key.clone())
                            || detached == super::use_types_semantic_key(key.clone())
                            || detached == super::use_types_newest_key(key.clone())
                    );
                    continue;
                }
                keys.push(detached);
            }
            keys.push(key);
        }
        let mut wide = 0;
        for key in keys {
            let narrow = u32::try_from(key.semantic_profile).unwrap();
            wide += usize::from(narrow > i32::MAX as u32);
            // The stored key: the id is the same digits, and a key written
            // with the narrow id reads back as this key.
            let json = serde_json::to_string(&key).unwrap();
            assert!(
                json.contains(&format!("\"semantic_profile\":{narrow},")),
                "{json}"
            );
            let old: super::ProfileKey = serde_json::from_str(&json).unwrap();
            assert_eq!(old, key);
            assert_eq!(
                super::profile_id_for(limits, &key).unwrap(),
                u32_profile_id_for(limits, &key)
            );
            assert_eq!(super::semantic_profile_of(Some(&old)).id >> 32, 0);
        }
        // The newest keys use the top bit of the former id.
        assert!(wide > 0);
    }

    #[test]
    fn a_sweep_key_with_an_id_above_32_bits_persists_and_reloads() {
        let limits = super::DiscoveryLimits::default();
        let mut key = super::callee_newest_key(super::profile(super::SWEEP_PROFILE));
        let current =
            super::semantic_profiles::without_callee_types(super::semantic_profile_of(Some(&key)));
        let probe = super::semantic_profiles::with_callee_types(current);
        assert!(probe.id > u64::from(u32::MAX));
        key.semantic_profile = current.id;
        let before = super::profile_id_for(limits, &key).unwrap();
        key.semantic_profile = probe.id;
        let json = serde_json::to_string(&key).unwrap();
        assert!(
            json.contains(&format!("\"semantic_profile\":{},", probe.id)),
            "{json}"
        );
        let reloaded: super::ProfileKey = serde_json::from_str(&json).unwrap();
        assert_eq!(reloaded, key);
        assert_eq!(super::semantic_profile_of(Some(&reloaded)), probe);
        let after = super::profile_id_for(limits, &reloaded).unwrap();
        assert_ne!(after, before);
        assert_eq!(after, super::profile_id_for(limits, &key).unwrap());
    }

    #[test]
    fn darwin_stack_check_has_a_separate_frozen_sweep_key() {
        let limits = super::DiscoveryLimits::default();
        let v85 = super::profile(super::MACHO_VECTOR_COMPARE_ADD_SWEEP_PROFILE);
        let v86 = super::profile(super::MACHO_DARWIN_STACK_CHECK_SWEEP_PROFILE);
        assert_eq!(v85.semantic_profile, 59);
        let dispatcher = super::semantic_profiles::macho_darwin_stack_check_dispatch();
        assert_eq!(v86.semantic_profile, 62);
        assert_eq!(v86.ir_schema_version, 44);
        assert_eq!(super::semantic_profile_of(Some(&v86)), dispatcher);
        assert_eq!(dispatcher.ir_schema, v86.ir_schema_version);
        assert_eq!(
            super::semantic_profile_of(Some(&v85)),
            super::semantic_profiles::macho_vector_compare_add()
        );
        assert_eq!(v85.ir_schema_version, v86.ir_schema_version);
        assert_eq!(
            v85.callee_sources.as_deref(),
            Some(crate::decompile::callees::source_digest())
        );
        assert_ne!(v85.callee_sources, v86.callee_sources);
        assert_ne!(
            super::profile_id_for(limits, &v85).unwrap(),
            super::profile_id_for(limits, &v86).unwrap()
        );
        let v87 = super::profile(super::MACHO_DARWIN_STACK_CHECK_X12_SWEEP_PROFILE);
        assert_eq!(v87.semantic_profile, 65);
        assert_eq!(v87.ir_schema_version, 44);
        assert_eq!(
            super::semantic_profile_of(Some(&v87)),
            super::semantic_profiles::macho_darwin_stack_check_x12_dispatch()
        );
        assert_eq!(v87.callee_sources, v86.callee_sources);
        assert_ne!(
            super::profile_id_for(limits, &v86).unwrap(),
            super::profile_id_for(limits, &v87).unwrap()
        );
    }

    use super::*;
    use crate::store::snapshot_input;

    struct Fixture {
        root: PathBuf,
        binary_id: String,
        #[cfg(windows)]
        snapshot: PathBuf,
    }

    impl Fixture {
        fn build(machine: u16) -> Self {
            Self::build_with_code(machine, &[0xe8, 2, 0, 0, 0, 0xc3, 0xcc, 0xc3])
        }

        fn build_with_code(machine: u16, code: &[u8]) -> Self {
            let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            // Milliseconds keep a deep Windows temporary path under
            // MAX_PATH, which icacls still enforces.
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis();
            #[cfg(windows)]
            let base = PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap());
            #[cfg(not(windows))]
            let base = std::env::temp_dir();
            let root = base.join(format!("zword-sweep-{}-{now}-{serial}", std::process::id()));
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
            }
            #[cfg(not(unix))]
            fs::create_dir(&root).unwrap();
            #[cfg(windows)]
            crate::store::trust::prepare_store_root(&root).unwrap();
            let source = root.join("fixture.elf");
            let mut bytes = vec![0_u8; 0x100 + code.len()];
            bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
            bytes[18..20].copy_from_slice(&machine.to_le_bytes());
            bytes[24..32].copy_from_slice(&0x1000_u64.to_le_bytes());
            bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
            bytes[54..56].copy_from_slice(&56_u16.to_le_bytes());
            bytes[56..58].copy_from_slice(&1_u16.to_le_bytes());
            bytes[64..68].copy_from_slice(&1_u32.to_le_bytes());
            bytes[68..72].copy_from_slice(&5_u32.to_le_bytes());
            bytes[72..80].copy_from_slice(&0x100_u64.to_le_bytes());
            bytes[80..88].copy_from_slice(&0x1000_u64.to_le_bytes());
            bytes[96..104].copy_from_slice(&(code.len() as u64).to_le_bytes());
            bytes[104..112].copy_from_slice(&(code.len() as u64).to_le_bytes());
            bytes[0x100..].copy_from_slice(code);
            fs::write(&source, bytes).unwrap();
            let snapshot = snapshot_input(&source, &root, 4096).unwrap();
            Self {
                root,
                binary_id: snapshot.binary_id,
                #[cfg(windows)]
                snapshot: snapshot.path,
            }
        }

        fn prepare(&self) -> SweepProgress {
            prepare_sweep(&self.root, &self.binary_id, DiscoveryLimits::default()).unwrap()
        }

        /// A plan under the named profile, as `prepare` made it for this
        /// input before v98 replaced the default.
        fn prepare_profile(&self, name: &str) -> SweepProgress {
            let snapshot = open_snapshot(&self.root, &self.binary_id).unwrap();
            prepare_sweep_profile(
                &self.root,
                &self.binary_id,
                DiscoveryLimits::default(),
                profile(name),
                Some(&snapshot),
                || ImageSource::resolve_in_store(&self.root, &snapshot).map(SweepPlanImage::Stored),
            )
            .unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            #[cfg(windows)]
            if let Ok(metadata) = self.snapshot.metadata() {
                let mut permissions = metadata.permissions();
                permissions.set_readonly(false);
                let _ = fs::set_permissions(&self.snapshot, permissions);
            }
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[cfg(windows)]
    fn grant_world_mutation(path: &Path) -> Result<()> {
        let rights = if path.is_dir() {
            "*S-1-1-0:(OI)(CI)(M)"
        } else {
            "*S-1-1-0:(M)"
        };
        let output = std::process::Command::new("icacls")
            .arg(path)
            .arg("/grant")
            .arg(rights)
            .output()?;
        ensure!(
            output.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    #[cfg(windows)]
    fn grant_world_read_directory(path: &Path) -> Result<()> {
        let output = std::process::Command::new("icacls")
            .arg(path)
            .arg("/grant")
            .arg("*S-1-1-0:(OI)(CI)(R)")
            .output()?;
        ensure!(
            output.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn local_sweep_refuses_public_manifest_before_cached_page() -> Result<()> {
        let fixture = Fixture::build(62);
        let sweep_id = fixture.prepare().sweep_id;
        assert_eq!(
            crate::store::trust::origin(&fixture.root),
            crate::store::trust::Origin::Local
        );
        let manifest =
            sweep_dir(&fixture.root, &fixture.binary_id, &sweep_id)?.join("manifest.json");
        grant_world_mutation(&manifest)?;
        let error =
            read_sweep_page(&fixture.root, &fixture.binary_id, &sweep_id, 0, 1).unwrap_err();
        assert!(
            error.is::<crate::store::trust::UnsafeLocalCache>(),
            "{error:#}"
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn local_sweep_refuses_public_inventory_before_cached_page() -> Result<()> {
        let fixture = Fixture::build(62);
        let sweep_id = fixture.prepare().sweep_id;
        let (directory, manifest) = open_plan(&fixture.root, &fixture.binary_id, &sweep_id)?;
        let inventory = directory.join(
            manifest
                .inventory
                .as_ref()
                .context("sealed inventory")?
                .capsule_name(),
        );
        grant_world_mutation(&inventory)?;
        let error =
            read_sweep_page(&fixture.root, &fixture.binary_id, &sweep_id, 0, 1).unwrap_err();
        assert!(
            error.is::<crate::store::trust::UnsafeLocalCache>(),
            "{error:#}"
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn local_sweep_refuses_public_result_status_file() -> Result<()> {
        let fixture = Fixture::build(62);
        let sweep_id = fixture.prepare().sweep_id;
        let results = sweep_dir(&fixture.root, &fixture.binary_id, &sweep_id)?.join("results");
        fs::create_dir_all(&results)?;
        let result = result_path(&results, 0, SweepResultStatus::Complete);
        fs::write(&result, b"{}")?;
        grant_world_mutation(&result)?;
        let error = sweep_results::scan_for_store(&fixture.root, &results, 1)
            .err()
            .context("public result file was admitted")?;
        assert!(
            error.is::<crate::store::trust::UnsafeLocalCache>(),
            "{error:#}"
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn runner_scan_checks_a_result_file_once_and_a_replaced_name_again() -> Result<()> {
        let fixture = Fixture::build(62);
        let sweep_id = fixture.prepare().sweep_id;
        let results = sweep_dir(&fixture.root, &fixture.binary_id, &sweep_id)?.join("results");
        fs::create_dir_all(&results)?;
        let mut admitted = sweep_results::AdmittedResults::default();
        let refused = |scan: Result<Vec<Option<SweepResultStatus>>>, what: &str| {
            let error = scan.err().with_context(|| format!("{what} was admitted"))?;
            ensure!(
                error.is::<crate::store::trust::UnsafeLocalCache>(),
                "{what}: {error:#}"
            );
            Ok(())
        };

        let first = result_path(&results, 0, SweepResultStatus::Complete);
        fs::write(&first, b"{}")?;
        for _ in 0..2 {
            let scanned =
                sweep_results::scan_statuses_for_runner(&fixture.root, &results, 2, &mut admitted)?;
            assert_eq!(scanned, [Some(SweepResultStatus::Complete), None]);
            assert_eq!(admitted.len(), 1);
        }
        assert_eq!(
            sweep_results::scan_statuses_for_store(&fixture.root, &results, 2)?,
            [Some(SweepResultStatus::Complete), None]
        );

        // A file that appears after the first scan is checked when it appears.
        let second = result_path(&results, 1, SweepResultStatus::Failed);
        fs::write(&second, b"{}")?;
        grant_world_mutation(&second)?;
        refused(
            sweep_results::scan_statuses_for_runner(&fixture.root, &results, 2, &mut admitted),
            "a public result file published after the first scan",
        )?;
        fs::remove_file(&second)?;

        // An admitted name that now stands for another file is checked again.
        fs::remove_file(&first)?;
        fs::write(&first, b"{}")?;
        grant_world_mutation(&first)?;
        refused(
            sweep_results::scan_statuses_for_runner(&fixture.root, &results, 2, &mut admitted),
            "a public file under an admitted name",
        )?;

        // A private file under the name is admitted and remembered, and a
        // name that is gone is forgotten.
        fs::remove_file(&first)?;
        fs::write(&first, b"{}")?;
        let scanned =
            sweep_results::scan_statuses_for_runner(&fixture.root, &results, 2, &mut admitted)?;
        assert_eq!(scanned, [Some(SweepResultStatus::Complete), None]);
        assert_eq!(admitted.len(), 1);
        fs::remove_file(&first)?;
        let scanned =
            sweep_results::scan_statuses_for_runner(&fixture.root, &results, 2, &mut admitted)?;
        assert_eq!(scanned, [None, None]);
        assert_eq!(admitted.len(), 0);

        // Every scan checks the directory, whatever it remembers of its files.
        fs::write(&first, b"{}")?;
        sweep_results::scan_statuses_for_runner(&fixture.root, &results, 2, &mut admitted)?;
        grant_world_mutation(&results)?;
        refused(
            sweep_results::scan_statuses_for_runner(&fixture.root, &results, 2, &mut admitted),
            "a public results directory",
        )
    }

    #[cfg(windows)]
    #[test]
    fn local_sweep_refuses_public_empty_results_directory() -> Result<()> {
        let fixture = Fixture::build(62);
        let sweep_id = fixture.prepare().sweep_id;
        let results = sweep_dir(&fixture.root, &fixture.binary_id, &sweep_id)?.join("results");
        fs::create_dir_all(&results)?;
        grant_world_mutation(&results)?;
        let error = sweep_progress(&fixture.root, &fixture.binary_id, &sweep_id)
            .err()
            .context("public results directory was admitted")?;
        assert!(
            error.is::<crate::store::trust::UnsafeLocalCache>(),
            "{error:#}"
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn sweep_record_write_refuses_public_nonempty_plan_directory() -> Result<()> {
        let fixture = Fixture::build(62);
        let sweep_id = fixture.prepare().sweep_id;
        let directory = sweep_dir(&fixture.root, &fixture.binary_id, &sweep_id)?;
        grant_world_read_directory(&directory)?;
        let output = directory.join("private-note.json");
        let error = publish_json(&output, &serde_json::json!({"secret": "fixture"}), 1024)
            .err()
            .context("public sweep directory accepted a record write")?;
        assert!(
            error
                .to_string()
                .contains("nonempty confidential directory"),
            "{error:#}"
        );
        assert!(!output.exists());
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn sweep_record_write_repairs_empty_directory_before_bytes() -> Result<()> {
        let fixture = Fixture::build(62);
        let directory = fixture.root.join("private-record-test");
        fs::create_dir(&directory)?;
        grant_world_read_directory(&directory)?;
        let output = directory.join("record.json");
        publish_json(&output, &serde_json::json!({"secret": "fixture"}), 1024)?;
        crate::windows_path_trust::windows_profile::verify_confidential_directory(&directory)?;
        crate::windows_path_trust::windows_profile::verify_private_file(&File::open(&output)?)?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn sweep_inventory_stage_refuses_public_nonempty_directory() -> Result<()> {
        let fixture = Fixture::build(62);
        let directory = fixture.root.join("private-inventory-test");
        fs::create_dir(&directory)?;
        fs::write(directory.join("existing"), b"fixture")?;
        grant_world_read_directory(&directory)?;
        let temporary = directory.join("inventory.tmp");
        let error = inventory::stage(&[], &[], temporary.clone())
            .err()
            .context("public sweep directory accepted an inventory stage")?;
        assert!(
            error
                .to_string()
                .contains("nonempty confidential directory"),
            "{error:#}"
        );
        assert!(!temporary.exists());
        Ok(())
    }

    #[test]
    fn aarch64_aes_macho_sweep_requires_one_bounded_desktop_platform_command() {
        use object::macho::{
            CPU_SUBTYPE_ARM64_ALL, CPU_SUBTYPE_ARM64E, CPU_TYPE_ARM64, LC_BUILD_VERSION,
            MH_EXECUTE, MH_MAGIC_64, PLATFORM_IOS, PLATFORM_MACOS,
        };
        let mut header: Vec<u8> = [
            MH_MAGIC_64,
            CPU_TYPE_ARM64.0,
            CPU_SUBTYPE_ARM64_ALL.0,
            MH_EXECUTE.0,
            1,
            24,
            0,
            0,
            LC_BUILD_VERSION.0,
            24,
            PLATFORM_MACOS.0,
            0,
            0,
            0,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        assert!(thin_macho_aes_sweep_header(&header));
        header[40..44].copy_from_slice(&PLATFORM_IOS.0.to_le_bytes());
        assert!(!thin_macho_aes_sweep_header(&header));
        header[40..44].copy_from_slice(&PLATFORM_MACOS.0.to_le_bytes());
        header[8..12].copy_from_slice(&CPU_SUBTYPE_ARM64E.0.to_le_bytes());
        assert!(!thin_macho_aes_sweep_header(&header));
        header[8..12].copy_from_slice(&CPU_SUBTYPE_ARM64_ALL.0.to_le_bytes());
        assert!(!thin_macho_aes_sweep_header(&header[..header.len() - 1]));
        header.extend_from_within(32..);
        header[16..20].copy_from_slice(&2_u32.to_le_bytes());
        header[20..24].copy_from_slice(&48_u32.to_le_bytes());
        assert!(!thin_macho_aes_sweep_header(&header));
        header[20..24].copy_from_slice(&16_392_u32.to_le_bytes());
        assert!(macho_aes_commands_size(&header).is_none());
    }

    #[test]
    fn aarch64_aes_sweep_keeps_frozen_graphs_and_replays_both_semantics() -> Result<()> {
        use crate::decomp_store::{
            MAX_SEMANTIC_PAGE_BYTES, SemanticDocument, export_decompilation_pack,
            read_semantic_document_page,
        };
        use crate::ir::{FunctionIr, LiftStatus};
        use base64::{Engine, engine::general_purpose::STANDARD};

        let code: Vec<u8> = [
            0x6e21_8c00_u32, // cmeq v0.16b, v0.16b, v1.16b
            0x4e28_4840,     // aese v0.16b, v2.16b
            0x4e28_6800,     // aesmc v0.16b, v0.16b
            0x4e08_3c00,     // umov x0, v0.d[0]
            0xd65f_03c0,     // ret
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        let fixture = Fixture::build_with_code(183, &code);
        let (root, binary) = (&fixture.root, &fixture.binary_id);
        let snapshot = open_snapshot(root, binary)?;
        let limits = DiscoveryLimits::default();
        let old = prepare_sweep_profile(
            root,
            binary,
            limits,
            profile(AARCH64_VECTOR_COMPARE_ADD_SWEEP_PROFILE),
            Some(&snapshot),
            || ImageSource::resolve_in_store(root, &snapshot).map(SweepPlanImage::Stored),
        )?;
        let current = fixture.prepare();
        assert_ne!(old.sweep_id, current.sweep_id);
        let candidate = |sweep: &str| -> Result<SweepResult> {
            assert_eq!(run_sweep_slice(root, binary, sweep, 8)?.pending, 0);
            read_sweep_page(root, binary, sweep, 0, 8)?
                .entries
                .into_iter()
                .find(|row| row.candidate.address == 0x1000)
                .and_then(|row| row.result)
                .context("missing stored AArch64 entry")
        };
        let old_row = candidate(&old.sweep_id)?;
        let new_row = candidate(&current.sweep_id)?;
        assert!(old_row.graph_artifact_id.is_some());
        assert_eq!(old_row.graph_artifact_id, new_row.graph_artifact_id);
        assert_ne!(
            old_row.decompilation_artifact_id,
            new_row.decompilation_artifact_id
        );

        #[cfg(windows)]
        {
            let mut permissions = fs::metadata(&snapshot)?.permissions();
            permissions.set_readonly(false);
            fs::set_permissions(&snapshot, permissions)?;
        }
        fs::remove_file(&snapshot)?;
        assert_eq!(fixture.prepare().sweep_id, current.sweep_id);

        for (row, schema, status) in [
            (old_row, 44, LiftStatus::Opaque),
            // New ELF AArch64 plans default to v127, whose IR schema 60
            // lifts the AES instructions exactly.
            (new_row, 60, LiftStatus::Exact),
        ] {
            let pin = row
                .decompilation_artifact_id
                .as_deref()
                .context("missing semantic pin")?;
            let page = read_semantic_document_page(
                root,
                binary,
                0x1000,
                pin,
                SemanticDocument::Ir,
                0,
                MAX_SEMANTIC_PAGE_BYTES,
            )?;
            assert_eq!(page.next_offset, None);
            let ir: FunctionIr = serde_json::from_slice(&STANDARD.decode(page.data_base64)?)?;
            assert_eq!(ir.schema_version, schema);
            let statuses: Vec<_> = ir
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .filter(|inst| matches!(inst.address, 0x1004 | 0x1008))
                .map(|inst| inst.status)
                .collect();
            assert_eq!(statuses, [status, status]);
            export_decompilation_pack(root, binary, 0x1000, pin, 1 << 20)?;
        }
        Ok(())
    }

    #[test]
    fn aarch64_elf_vector_sweep_activates_and_reopens_the_frozen_plan() -> Result<()> {
        use base64::{Engine, engine::general_purpose::STANDARD};

        use crate::decomp_store::{
            MAX_SEMANTIC_PAGE_BYTES, SemanticDocument, export_decompilation_pack,
            read_decompilation_page, read_semantic_document_page,
        };
        use crate::decompile::pipeline;
        use crate::ir::{FunctionIr, LiftStatus};
        use crate::lookup::{self, QuickOutcome};

        let code: Vec<u8> = [
            0x4e01_0c40_u32, // dup v0.16b, w2
            0x6e20_8c23,     // cmeq v3.16b, v1.16b, v0.16b
            0x4e23_bc63,     // addp v3.16b, v3.16b, v3.16b
            0x4e08_3c60,     // umov x0, v3.d[0]
            0x9400_0002,     // bl 0x1018
            0xd65f_03c0,     // ret
            0x5280_00e0,     // mov w0, #7
            0xd65f_03c0,     // ret
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        let fixture = Fixture::build_with_code(183, &code);
        let (root, binary) = (&fixture.root, &fixture.binary_id);
        let snapshot = open_snapshot(root, binary)?;
        let limits = DiscoveryLimits::default();
        let old = prepare_sweep_profile(
            root,
            binary,
            limits,
            profile(SWEEP_PROFILE),
            Some(&snapshot),
            || ImageSource::resolve_in_store(root, &snapshot).map(SweepPlanImage::Stored),
        )?;
        let entry = 0x1000;
        let helper = 0x1018;
        let row = |sweep: &str, address| -> Result<SweepResult> {
            read_sweep_page(root, binary, sweep, 0, 32)?
                .entries
                .into_iter()
                .find(|row| row.candidate.address == address)
                .and_then(|row| row.result)
                .with_context(|| format!("missing published entry 0x{address:x}"))
        };
        let page = |row: &SweepResult| {
            read_decompilation_page(
                root,
                binary,
                row.address,
                row.decompilation_artifact_id.as_deref().unwrap(),
                0,
                128,
            )
        };
        let pack = |row: &SweepResult| {
            export_decompilation_pack(
                root,
                binary,
                row.address,
                row.decompilation_artifact_id.as_deref().unwrap(),
                1 << 20,
            )
        };

        let archived = run_sweep_slice(root, binary, &old.sweep_id, 1)?;
        assert!(archived.pending > 0);
        let old_entry = row(&old.sweep_id, entry)?;
        let old_text = page(&old_entry)?;
        let old_pack = pack(&old_entry)?;
        assert_eq!(old_text.artifact.ir_schema_version, 36);
        assert_eq!(old_text.artifact.ir_status, AnalysisStatus::Partial);
        assert!(
            pipeline::cached_current_for_pin(
                root,
                binary,
                entry,
                old_entry.graph_artifact_id.as_deref().unwrap(),
            )?
            .is_none()
        );
        let detached_plan = || {
            prepare_sweep_without_snapshot(root, binary, limits, || {
                panic!("a sealed plan should not need its image to reopen")
            })
        };
        assert_eq!(detached_plan()?.sweep_id, old.sweep_id);

        // The default for this input is v98 now (its own test); v89, which
        // this test is about, is prepared by name.
        let current = fixture.prepare_profile(AARCH64_AES_SWEEP_PROFILE);
        assert_eq!(
            current.sweep_id,
            profile_id_for(limits, &profile(AARCH64_AES_SWEEP_PROFILE))?
        );
        assert_ne!(old.sweep_id, current.sweep_id);
        assert_eq!(current.candidate_count, old.candidate_count);
        assert_eq!(detached_plan()?.sweep_id, current.sweep_id);
        assert!(run_sweep_slice(root, binary, &current.sweep_id, 1)?.pending > 0);

        // Resume both immutable plan revisions and preserve unchanged rows.
        for id in [&old.sweep_id, &current.sweep_id] {
            let runner = SweepRunner::open(root, binary, id)?;
            assert!(runner.writable && runner.batched);
            assert!(matches!(
                runner.context.analysis_profile,
                AnalysisProfile::PreXbeKernelImports
            ));
            assert_eq!(runner.run_with_snapshot(32, &snapshot)?.pending, 0);
        }
        let current_entry = row(&current.sweep_id, entry)?;
        let new_text = page(&current_entry)?;
        let new_pack = pack(&current_entry)?;
        assert_eq!(old_entry.graph_artifact_id, current_entry.graph_artifact_id);
        assert_ne!(
            old_entry.decompilation_artifact_id,
            current_entry.decompilation_artifact_id
        );
        assert_eq!(new_text.artifact.ir_schema_version, 44);
        // The modeled vector effects do not make the helper call exact.
        assert_eq!(new_text.artifact.ir_status, AnalysisStatus::Partial);
        let ir_page = read_semantic_document_page(
            root,
            binary,
            entry,
            current_entry.decompilation_artifact_id.as_deref().unwrap(),
            SemanticDocument::Ir,
            0,
            MAX_SEMANTIC_PAGE_BYTES,
        )?;
        assert_eq!(ir_page.next_offset, None);
        let ir: FunctionIr = serde_json::from_slice(&STANDARD.decode(ir_page.data_base64)?)?;
        assert_eq!(
            (ir.exact_count, ir.partial_count, ir.opaque_count),
            (5, 1, 0)
        );
        let partial: Vec<_> = ir
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|instruction| instruction.status == LiftStatus::Partial)
            .map(|instruction| instruction.address)
            .collect();
        assert_eq!(partial, [entry + 0x10]);

        let old_helper = row(&old.sweep_id, helper)?;
        let new_helper = row(&current.sweep_id, helper)?;
        assert_eq!(old_helper.graph_artifact_id, new_helper.graph_artifact_id);
        assert_eq!(
            old_helper.decompilation_artifact_id,
            new_helper.decompilation_artifact_id
        );

        let quick = lookup::decompile_at(root, binary, entry, 128, || {
            lookup::open_image_in_store(root, binary)
        })?;
        let QuickOutcome::Decompiled(quick) = quick else {
            panic!("the ordinary function endpoint must decompile the ELF entry");
        };
        assert_eq!(quick.decompilation.artifact.ir_schema_version, 60);
        let quick_pin = &quick.decompilation.artifact.artifact_id;

        #[cfg(windows)]
        {
            let mut permissions = fs::metadata(&snapshot)?.permissions();
            permissions.set_readonly(false);
            fs::set_permissions(&snapshot, permissions)?;
        }
        fs::remove_file(&snapshot)?;
        assert!(open_snapshot(root, binary).is_err());
        assert_eq!(fixture.prepare().sweep_id, current.sweep_id);
        let cached = lookup::decompile_at(root, binary, entry, 128, || {
            panic!("a pinned graph and its current semantic artifact need no image")
        })?;
        let QuickOutcome::Decompiled(cached) = cached else {
            panic!("the ordinary endpoint must reopen the current artifact");
        };
        assert!(cached.decompilation_cached);
        assert_eq!(&cached.decompilation.artifact.artifact_id, quick_pin);

        // Pack exports verify fresh IR, SSA and HIR derivation against the
        // recorded callee log and bypass the same-process document cache.
        assert_eq!(pack(&old_entry)?, old_pack);
        assert_eq!(pack(&current_entry)?, new_pack);
        Ok(())
    }

    #[test]
    fn pseudocode_export_publishes_the_finalized_pins_without_replacing_a_file() -> Result<()> {
        use base64::{Engine, engine::general_purpose::STANDARD};

        let fixture = Fixture::build(62);
        let snapshot = open_snapshot(&fixture.root, &fixture.binary_id)?;
        let (runner, plan) = SweepRunner::prepare_with_snapshot(
            &fixture.root,
            &fixture.binary_id,
            DiscoveryLimits::default(),
            &snapshot,
        )?;
        assert_eq!(fixture.prepare().sweep_id, plan.sweep_id);
        let output = fixture.root.join("functions.tsv");
        let export =
            || export_pseudocode(&fixture.root, &fixture.binary_id, &plan.sweep_id, &output);
        assert!(export().unwrap_err().to_string().contains("still pending"));
        assert!(!output.exists());
        let report = runner.run_to_completion_from_store(
            &SweepRunOptions {
                workers: Some(1),
                ..Default::default()
            },
            &mut |_| {},
        )?;
        assert_eq!(report.stop_reason, SweepStopReason::Finished);
        assert_eq!(export()?, plan.candidate_count);
        let archive = fs::read_to_string(&output)?;
        let rows = archive.lines().collect::<Vec<_>>();
        assert_eq!(rows.len(), plan.candidate_count);
        assert!(!rows.is_empty());
        for row in rows {
            let fields = row.split('\t').collect::<Vec<_>>();
            assert_eq!(fields.len(), 4);
            let details: serde_json::Value = serde_json::from_str(fields[3])?;
            let pin = details["decompilation_artifact_id"].as_str().unwrap();
            let address = u64::from_str_radix(&fields[0][2..], 16)?;
            let page = crate::decomp_store::read_decompilation_page(
                &fixture.root,
                &fixture.binary_id,
                address,
                pin,
                0,
                128,
            )?;
            assert_eq!(page.next_offset, None);
            let expected = page
                .lines
                .into_iter()
                .map(|line| line.text)
                .collect::<Vec<_>>();
            assert_eq!(STANDARD.decode(fields[2])?, expected.join("\n").as_bytes());
            assert_eq!(details["sweep_status"], fields[1]);
        }
        assert!(export().is_err());
        assert_eq!(fs::read_to_string(&output)?, archive);
        Ok(())
    }

    /// A sectionless x86-64 ELF at 0x1000. `main` calls `fail`, a lone UD2,
    /// then `leaf`, and returns. Profile v46 ends `main` at the first call;
    /// every older profile follows the fallthrough.
    ///
    /// ```text
    /// 0x1000 main: e8 0b 00 00 00   call 0x1010
    ///              e8 16 00 00 00   call 0x1020
    ///              c3               ret
    /// 0x1010 fail: 0f 0b            ud2
    /// 0x1020 leaf: b8 2a 00 00 00   mov eax,42
    ///              c3               ret
    /// ```
    fn pinned_fixture_store() -> (PathBuf, String, PathBuf) {
        let mut code = [0xcc_u8; 0x26];
        code[..0x0b].copy_from_slice(&[0xe8, 0x0b, 0, 0, 0, 0xe8, 0x16, 0, 0, 0, 0xc3]);
        code[0x10..0x12].copy_from_slice(&[0x0f, 0x0b]);
        code[0x20..0x26].copy_from_slice(&[0xb8, 0x2a, 0, 0, 0, 0xc3]);
        let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        #[cfg(windows)]
        let base = PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap());
        #[cfg(not(windows))]
        let base = std::env::temp_dir();
        let root = base.join(format!(
            "zword-sweep-pin-{}-{now}-{serial}",
            std::process::id()
        ));
        #[cfg(windows)]
        crate::windows_path_trust::windows_profile::preflight_confidential_directory(&root)
            .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
        }
        #[cfg(not(unix))]
        fs::create_dir(&root).unwrap();
        #[cfg(windows)]
        crate::windows_path_trust::windows_profile::admit_or_protect_empty_confidential_directory(
            &root,
        )
        .unwrap();
        let source = root.join("fixture.elf");
        let mut bytes = vec![0_u8; 0x100 + code.len()];
        bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        bytes[18..20].copy_from_slice(&62_u16.to_le_bytes());
        bytes[24..32].copy_from_slice(&0x1000_u64.to_le_bytes());
        bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
        bytes[54..56].copy_from_slice(&56_u16.to_le_bytes());
        bytes[56..58].copy_from_slice(&1_u16.to_le_bytes());
        bytes[64..68].copy_from_slice(&1_u32.to_le_bytes());
        bytes[68..72].copy_from_slice(&5_u32.to_le_bytes());
        bytes[72..80].copy_from_slice(&0x100_u64.to_le_bytes());
        bytes[80..88].copy_from_slice(&0x1000_u64.to_le_bytes());
        bytes[96..104].copy_from_slice(&(code.len() as u64).to_le_bytes());
        bytes[104..112].copy_from_slice(&(code.len() as u64).to_le_bytes());
        bytes[0x100..].copy_from_slice(&code);
        fs::write(&source, bytes).unwrap();
        let snapshot = snapshot_input(&source, &root, 4096).unwrap();
        (root, snapshot.binary_id, snapshot.path)
    }

    /// SHA-256 over every graph and semantic pack of the store (path below
    /// the store, then bytes) and over the result of each sweep row.
    fn pinned_artifact_digest(root: &Path, binary_id: &str, sweep_id: &str) -> String {
        fn walk(directory: &Path, found: &mut Vec<PathBuf>) {
            for entry in fs::read_dir(directory).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, found);
                } else {
                    found.push(path);
                }
            }
        }
        let mut files = Vec::new();
        walk(&root.join("objects"), &mut files);
        files.retain(|path| path.extension().is_some_and(|kind| kind == "pack"));
        files.sort();
        let mut hasher = Sha256::new();
        let mut packs = 0;
        for path in &files {
            let relative = path.strip_prefix(root).unwrap().to_string_lossy();
            hasher.update(relative.replace('\\', "/").as_bytes());
            hasher.update(fs::read(path).unwrap());
            packs += 1;
        }
        // Three graphs and three semantic packs.
        assert_eq!(packs, 6);
        let page = read_sweep_page(root, binary_id, sweep_id, 0, 16).unwrap();
        assert_eq!(page.entries.len(), 3);
        for entry in &page.entries {
            hasher.update(serde_json::to_vec(&entry.result).unwrap());
        }
        format!("{:x}", hasher.finalize())
    }

    fn remove_pinned_store(root: &Path, snapshot: &Path) {
        #[cfg(windows)]
        if let Ok(metadata) = snapshot.metadata() {
            let mut permissions = metadata.permissions();
            permissions.set_readonly(false);
            let _ = fs::set_permissions(snapshot, permissions);
        }
        let _ = snapshot;
        let _ = fs::remove_dir_all(root);
    }

    /// The digest was recorded by sweeping this fixture on commit eb1c2e4,
    /// where v45 was the current profile and neither noreturn evidence,
    /// boundary classification nor non-entry table guards existed.
    const PINNED_V45_DIGEST: &str =
        "61379aa4fcaed6680575aa3c166ba305de466df929fc832c1d59da76a469553c";

    #[test]
    fn v45_sweep_artifacts_are_byte_identical_to_the_recorded_baseline() {
        let (root, binary_id, snapshot) = pinned_fixture_store();
        let prepared = prepare_sweep(&root, &binary_id, DiscoveryLimits::default()).unwrap();
        assert_eq!(prepared.candidate_count, 3);

        // The plan a v45 release wrote: the same candidates in one unsealed
        // manifest under the v45 profile key.
        let (_, manifest) = open_sweep(&root, &binary_id, &prepared.sweep_id).unwrap();
        let profile = profile(LEGACY_V45_SWEEP_PROFILE);
        let legacy = profile_id_for(manifest.discovery.limits, &profile).unwrap();
        let directory = sweep_dir(&root, &binary_id, &legacy).unwrap();
        fs::create_dir_all(directory.join("results")).unwrap();
        fs::create_dir_all(directory.join("claims")).unwrap();
        publish_json(
            &directory.join("manifest.json"),
            &Manifest {
                sweep_id: legacy.clone(),
                profile_version: Some(LEGACY_V45_SWEEP_PROFILE.to_owned()),
                profile: Some(profile),
                ..manifest
            },
            MAX_MANIFEST_BYTES,
        )
        .unwrap();
        // The digest was recorded on per-function pack files, the layout a
        // v45 release wrote; batch containers hold the same artifact IDs.
        let mut runner = SweepRunner::open(&root, &binary_id, &legacy).unwrap();
        runner.use_function_files();
        while runner
            .run(8, || {
                ImageSource::resolve_in_store(&root, &open_snapshot(&root, &binary_id)?)?.open()
            })
            .unwrap()
            .pending
            != 0
        {}
        assert_eq!(
            pinned_artifact_digest(&root, &binary_id, &legacy),
            PINNED_V45_DIGEST
        );
        // Under v45 `main` keeps both calls and its RET.
        let image = Image::open(&open_snapshot(&root, &binary_id).unwrap()).unwrap();
        let limits = FUNCTION_LIMITS;
        let old = analyze_function_with_profile(
            &image,
            0x1000,
            limits,
            AnalysisProfile::PreFunctionBounds,
            None,
        )
        .unwrap();
        assert_eq!(old.instruction_count, 3);
        assert_eq!(
            old.boundary_confidence,
            crate::analysis::BoundaryConfidence::Unknown
        );
        // Under v46 it ends at the call to the UD2, with the evidence.
        let new =
            analyze_function_with_profile(&image, 0x1000, limits, AnalysisProfile::Current, None)
                .unwrap();
        assert_eq!(new.instruction_count, 1);
        assert_eq!(new.noreturn_calls(), [0x1000]);
        drop(image);

        // The v46 sweep of the same store writes different graphs for
        // `main` and leaves the v45 rows as they were.
        while run_sweep_slice(&root, &binary_id, &prepared.sweep_id, 8)
            .unwrap()
            .pending
            != 0
        {}
        let rows = |sweep: &str| {
            read_sweep_page(&root, &binary_id, sweep, 0, 16)
                .unwrap()
                .entries
                .into_iter()
                .map(|entry| entry.result.unwrap().graph_artifact_id.unwrap())
                .collect::<Vec<_>>()
        };
        let (old_rows, new_rows) = (rows(&legacy), rows(&prepared.sweep_id));
        assert!(old_rows.iter().zip(&new_rows).all(|(old, new)| old != new));
        remove_pinned_store(&root, &snapshot);
    }

    #[test]
    fn resumes_after_claim_release_and_preserves_coverage_and_artifacts() {
        let fixture = Fixture::build(62);
        let initial = fixture.prepare();
        let (root, binary_id, sweep_id) = (&fixture.root, &fixture.binary_id, &initial.sweep_id);
        assert_eq!(initial.pending, 2);
        assert_eq!(initial.unexplored_bytes, 1);
        let directory = sweep_dir(root, binary_id, sweep_id).unwrap();
        // Another claimant holds candidate 0 alone: its chunk shared, its
        // own claim file exclusively.
        let chunk = open_lock(&directory.join("claims/chunk-0.lock")).unwrap();
        chunk.lock_shared().unwrap();
        let claimed = open_lock(&directory.join("claims/0.lock")).unwrap();
        claimed.lock().unwrap();
        let claimed = (claimed, chunk);
        let runner = SweepRunner::open(root, binary_id, sweep_id).unwrap();
        let image = || Image::open(&open_snapshot(root, binary_id)?);

        let first_slice = runner.run(1, image).unwrap();
        assert_eq!(first_slice.status, SweepStatus::InProgress);
        assert_eq!(first_slice.pending, 1);
        assert_eq!(first_slice.processed_this_call, Some(1));
        let blocked = runner
            .run(2, || {
                panic!("a slice with only locked candidates needs no image")
            })
            .unwrap();
        assert_eq!(blocked.pending, 1);
        assert_eq!(blocked.processed_this_call, Some(0));
        assert_eq!(fixture.prepare().pending, 1);
        let first_page = read_sweep_page(root, binary_id, sweep_id, 0, 1).unwrap();
        assert_eq!(first_page.next_offset, Some(1));
        assert!(first_page.entries[0].result.is_none());
        drop(claimed);

        let finished = runner.run(1, image).unwrap();
        assert_eq!(finished.status, SweepStatus::Partial);
        assert_eq!(finished.pending, 0);
        assert_eq!(finished.failed, 0);
        let noop = runner
            .run(1, || {
                panic!("a finished sweep does not need to open its image")
            })
            .unwrap();
        assert_eq!(noop.pending, 0);
        assert_eq!(noop.processed_this_call, Some(0));
        assert_eq!(noop.complete, finished.complete);
        assert_eq!(noop.partial, finished.partial);
        let page = read_sweep_page(root, binary_id, sweep_id, 0, 2).unwrap();
        assert_eq!(page.next_offset, None);
        for entry in page.entries {
            let result = entry.result.unwrap();
            assert!(result.graph_artifact_id.is_some());
            assert!(result.decompilation_artifact_id.is_some());
        }
        let ranges = read_sweep_ranges(root, binary_id, sweep_id, 0, 1).unwrap();
        assert_eq!(
            ranges.ranges,
            vec![ExecutableRange {
                start: 0x1006,
                end: 0x1007
            }]
        );
    }

    #[test]
    fn page_manifest_cache_evicts_the_least_recent_entry_at_the_count_limit() {
        let fixture = Fixture::build(62);
        let sweep_id = fixture.prepare().sweep_id;
        let (_, manifest) = open_sweep(&fixture.root, &fixture.binary_id, &sweep_id).unwrap();
        let mut cache = PageManifestCache::new();
        let entry = |serial| cache_test_entry(&manifest, serial, 0);

        let first = entry(0);
        assert!(cache.insert(Arc::clone(&first)).is_empty());
        for serial in 1..MAX_CACHED_PAGE_MANIFESTS {
            assert!(cache.insert(entry(serial)).is_empty());
        }
        cache.touch(&first);

        let evicted = cache.insert(entry(MAX_CACHED_PAGE_MANIFESTS));
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].manifest.binary_id, format!("{:064x}", 1));
        assert!(
            cache
                .position(&first.manifest.binary_id, &sweep_id)
                .is_some()
        );
        assert_eq!(cache.entries.len(), MAX_CACHED_PAGE_MANIFESTS);
    }

    #[test]
    fn page_manifest_cache_accounts_for_replacements_and_total_weight() {
        let fixture = Fixture::build(62);
        let sweep_id = fixture.prepare().sweep_id;
        let (_, manifest) = open_sweep(&fixture.root, &fixture.binary_id, &sweep_id).unwrap();
        let mut cache = PageManifestCache::new();
        let entry = |serial, bytes| cache_test_entry(&manifest, serial, bytes);
        let slots_weight = cache.weight;
        let size = MAX_CACHED_PAGE_MANIFEST_BYTES / 3;

        let first = entry(0, size);
        let second = entry(1, size);
        assert!(cache.insert(Arc::clone(&first)).is_empty());
        assert!(cache.insert(Arc::clone(&second)).is_empty());
        let evicted = cache.insert(entry(2, size));
        assert_eq!(evicted.len(), 1);
        assert!(Arc::ptr_eq(&evicted[0], &first));

        let replacement = entry(1, size / 2);
        let evicted = cache.insert(Arc::clone(&replacement));
        assert_eq!(evicted.len(), 1);
        assert!(Arc::ptr_eq(&evicted[0], &second));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(
            cache.weight,
            slots_weight + cache.entries[0].weight + replacement.weight
        );

        let oversized = entry(3, MAX_CACHED_PAGE_MANIFEST_BYTES);
        let evicted = cache.insert(Arc::clone(&oversized));
        assert_eq!(evicted.len(), 1);
        assert!(Arc::ptr_eq(&evicted[0], &oversized));
        assert_eq!(cache.entries.len(), 2);
        assert!(cache.weight <= MAX_CACHED_PAGE_MANIFEST_BYTES);
    }

    fn cache_test_entry(
        manifest: &Manifest,
        serial: usize,
        capacity: usize,
    ) -> Arc<CachedPageManifest> {
        let mut manifest: Manifest =
            serde_json::from_slice(&serde_json::to_vec(manifest).unwrap()).unwrap();
        manifest.binary_id = format!("{serial:064x}");
        let bytes = Vec::with_capacity(capacity);
        let weight = cached_page_manifest_size(&bytes, &manifest);
        Arc::new(CachedPageManifest {
            bytes,
            manifest: Arc::new(manifest),
            weight,
        })
    }

    /// The same discovery under an older writable profile, as a store
    /// written by an earlier release holds it. Returns the sweep ID.
    fn legacy_plan(fixture: &Fixture, current: &str, name: &str) -> String {
        let (_, manifest) = open_sweep(&fixture.root, &fixture.binary_id, current).unwrap();
        let profile = profile(name);
        let id = profile_id_for(manifest.discovery.limits, &profile).unwrap();
        assert_ne!(id, current);
        let directory = sweep_dir(&fixture.root, &fixture.binary_id, &id).unwrap();
        fs::create_dir_all(directory.join("results")).unwrap();
        fs::create_dir_all(directory.join("claims")).unwrap();
        publish_json(
            &directory.join("manifest.json"),
            &Manifest {
                sweep_id: id.clone(),
                profile_version: Some(name.to_owned()),
                profile: Some(profile),
                ..manifest
            },
            MAX_MANIFEST_BYTES,
        )
        .unwrap();
        id
    }

    #[test]
    fn xbe_export_sweep_preserves_the_v71_plan_and_prefers_v72_offline() -> Result<()> {
        let fixture = Fixture::build(62);
        let limits = DiscoveryLimits::default();
        let root = &fixture.root;
        let binary_id = &fixture.binary_id;
        // The ordinary ELF plan of v70, whose class the XBE plans narrow.
        let ordinary = fixture.prepare_profile(SWEEP_PROFILE);
        assert_eq!(ordinary.sweep_id, profile_id(limits)?);
        let (_, ordinary) = open_sweep(root, binary_id, &ordinary.sweep_id)?;

        let xbe = root.join("signature.xbe");
        fs::write(&xbe, crate::xbe::MAGIC)?;
        assert_eq!(snapshot_sweep_profile(&xbe), (XBE_SWEEP_PROFILE, false));
        let seal = |name| -> Result<String> {
            let key = profile(name);
            let id = profile_id_for(limits, &key)?;
            let directory = sweep_dir(root, binary_id, &id)?;
            crate::store::private_directory_builder(true).create(directory.join("results"))?;
            crate::store::private_directory_builder(true).create(directory.join("claims"))?;
            link_sealed_plan(
                &directory,
                &directory.join("manifest.json"),
                binary_id,
                &id,
                key,
                ordinary.discovery.clone(),
                false,
            )?;
            let runner = SweepRunner::open(root, binary_id, &id)?;
            assert!(runner.writable && runner.batched);
            assert!(matches!(
                runner.context.analysis_profile,
                AnalysisProfile::Current
            ));
            Ok(id)
        };
        let offline = || {
            prepare_sweep_without_snapshot(root, binary_id, limits, || {
                panic!("reopening a sealed plan must not resolve its image")
            })
        };
        let legacy = seal(LEGACY_V71_SWEEP_PROFILE)?;
        assert_eq!(
            legacy,
            "8daf23c6af6b7da4b99e4d7596f9976c2d3862f8bd73bf6cc956f0831dc89e02"
        );
        assert_eq!(offline()?.sweep_id, legacy);
        let updated = seal(XBE_SWEEP_PROFILE)?;
        assert_ne!(updated, legacy);
        assert_eq!(offline()?.sweep_id, updated);
        assert_eq!(sweep_progress(root, binary_id, &legacy)?.sweep_id, legacy);
        Ok(())
    }

    /// `ZWORD_SWEEP_DUMP=<file>` writes, for the profiles whose sweep IDs
    /// the tests above pin (v67, v68, v71, v72) and the default, the
    /// profile key, the sweep ID and every row and artifact of a finished
    /// sweep of the fixture, for `scripts/prototypes/compare_artifacts.py`.
    #[test]
    fn dump_pinned_sweep_profiles() -> Result<()> {
        let Some(dump) = std::env::var_os("ZWORD_SWEEP_DUMP") else {
            return Ok(());
        };
        let fixture = Fixture::build(62);
        let limits = DiscoveryLimits::default();
        let (root, binary_id) = (&fixture.root, &fixture.binary_id);
        let ordinary = fixture.prepare_profile(SWEEP_PROFILE);
        let (_, plan) = open_sweep(root, binary_id, &ordinary.sweep_id)?;
        let default_id = fixture.prepare().sweep_id;
        let mut sweeps = serde_json::Map::new();
        for name in [
            LEGACY_V67_SWEEP_PROFILE,
            LEGACY_V68_SWEEP_PROFILE,
            SWEEP_PROFILE,
            LEGACY_V71_SWEEP_PROFILE,
            XBE_SWEEP_PROFILE,
            "default",
        ] {
            let (key, id) = if name == "default" {
                (None, default_id.clone())
            } else {
                let key = profile(name);
                let id = profile_id_for(limits, &key)?;
                let directory = sweep_dir(root, binary_id, &id)?;
                if !directory.join("manifest.json").exists() {
                    crate::store::private_directory_builder(true)
                        .create(directory.join("results"))?;
                    crate::store::private_directory_builder(true)
                        .create(directory.join("claims"))?;
                    link_sealed_plan(
                        &directory,
                        &directory.join("manifest.json"),
                        binary_id,
                        &id,
                        key.clone(),
                        plan.discovery.clone(),
                        false,
                    )?;
                }
                (Some(key), id)
            };
            while run_sweep_slice(root, binary_id, &id, 32)?.pending > 0 {}
            let page = read_sweep_page(root, binary_id, &id, 0, 128)?;
            assert!(
                page.next_offset.is_none(),
                "the fixture sweep fits one page"
            );
            let mut artifacts = Vec::new();
            for entry in &page.entries {
                if let Some(result) = &entry.result
                    && let Some(artifact) = &result.decompilation_artifact_id
                {
                    artifacts.push(crate::decomp_store::artifact_contents(
                        root,
                        binary_id,
                        result.address,
                        artifact,
                    )?);
                }
            }
            sweeps.insert(
                name.to_owned(),
                serde_json::json!({
                    "sweep_id": id,
                    "profile": key,
                    "page": page,
                    "artifacts": artifacts,
                }),
            );
        }
        let report = serde_json::json!({
            "proto_db_digest": crate::decompile::protos::PROTO_DB_DIGEST,
            "sweeps": sweeps,
        });
        fs::write(dump, serde_json::to_vec_pretty(&report)?)?;
        Ok(())
    }

    /// Sealed PE x64 plans of v112 to v123, and v121 (whose ARM64X x64
    /// ranges are PE x86-64 graphs), resume with the graphs they were made
    /// with (`PrePeUnwindInCode`); only v124 reads unwind records in code.
    #[test]
    fn only_v124_plans_read_pe_x64_unwind_records_in_code() -> Result<()> {
        let fixture = Fixture::build(62);
        let limits = DiscoveryLimits::default();
        let (root, binary_id) = (&fixture.root, &fixture.binary_id);
        let ordinary = fixture.prepare_profile(SWEEP_PROFILE);
        let (_, ordinary) = open_sweep(root, binary_id, &ordinary.sweep_id)?;
        let analysis_profile = |name| -> Result<AnalysisProfile> {
            let key = profile(name);
            let id = profile_id_for(limits, &key)?;
            let directory = sweep_dir(root, binary_id, &id)?;
            fs::create_dir_all(directory.join("results"))?;
            fs::create_dir_all(directory.join("claims"))?;
            link_sealed_plan(
                &directory,
                &directory.join("manifest.json"),
                binary_id,
                &id,
                key,
                ordinary.discovery.clone(),
                false,
            )?;
            Ok(SweepRunner::open(root, binary_id, &id)?
                .context
                .analysis_profile)
        };
        for name in [
            PE_X64_FH4_THROW_SWEEP_PROFILE,
            PE_X64_PACKED_CONVERT_SWEEP_PROFILE,
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            PE_X64_FLOAT_VALUES_SWEEP_PROFILE,
            PE_X64_CARRIED_LOAD_SWEEP_PROFILE,
            PE_AARCH64_SWEEP_PROFILE,
            PE_X64_GUARD_DISPATCH_SWEEP_PROFILE,
            PE_X64_RESOURCE_CALLS_SWEEP_PROFILE,
        ] {
            assert!(
                matches!(analysis_profile(name)?, AnalysisProfile::PrePeUnwindInCode),
                "{name}"
            );
        }
        assert!(matches!(
            analysis_profile(PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE)?,
            AnalysisProfile::Current
        ));
        assert!(matches!(
            analysis_profile(PE_X64_HANDLER_KIND_SWEEP_PROFILE)?,
            AnalysisProfile::PrePeFh4Rethrows
        ));
        Ok(())
    }

    #[test]
    fn qualified_abi_header_uses_new_sweep_key_and_keeps_previous_key_discoverable() {
        let base = profile(READABLE_SWEEP_PROFILE);
        let previous = previous_current_semantic_key(base.clone());
        let current = latest_semantic_key(base.clone());
        assert_ne!(previous, current);
        assert!(
            !semantic_profiles::profile(previous.semantic_profile)
                .unwrap()
                .has_qualified_abi_header()
        );
        assert!(
            semantic_profiles::profile(current.semantic_profile)
                .unwrap()
                .has_qualified_abi_header()
        );
        assert!(detached_semantic_keys(base).any(|key| key == previous));
    }

    #[test]
    fn v127_is_the_default_for_elf_aarch64_with_the_graphs_of_v106() -> Result<()> {
        let code: Vec<u8> = [
            0xd538_d081_u32, // mrs x1, tpidr_el1
            0xd503_3bbf,     // dmb ish
            0xd65f_03c0,     // ret
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        let fixture = Fixture::build_with_code(183, &code);
        let limits = DiscoveryLimits::default();
        let default = fixture.prepare();
        assert_eq!(
            default.sweep_id,
            profile_id_for(
                limits,
                &newest_key(profile(ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE))
            )?
        );
        assert!(ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE.ends_with("+image-sweep-v127"));
        assert!(ELF_AARCH64_SYSTEM_SWEEP_PROFILE.ends_with("+image-sweep-v106"));
        let runner = SweepRunner::open(&fixture.root, &fixture.binary_id, &default.sweep_id)?;
        assert!(runner.writable);
        assert!(matches!(
            runner.context.analysis_profile,
            AnalysisProfile::PreXbeKernelImports
        ));
        let v127 = profile(ELF_AARCH64_SYSTEM_FLOAT_VALUES_SWEEP_PROFILE);
        let semantic = semantic_profiles::profile(v127.semantic_profile).unwrap();
        assert!(semantic.is_readable());
        assert_eq!(
            v127.ir_schema_version,
            crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION
        );
        // The same graphs as v106; row 83's lift and pseudocode.
        let v106 = fixture.prepare_profile(ELF_AARCH64_SYSTEM_SWEEP_PROFILE);
        for id in [&v106.sweep_id, &default.sweep_id] {
            assert_eq!(
                run_sweep_slice(&fixture.root, &fixture.binary_id, id, 8)?.pending,
                0
            );
        }
        let row = |id: &str| -> Result<SweepResult> {
            read_sweep_page(&fixture.root, &fixture.binary_id, id, 0, 8)?
                .entries
                .into_iter()
                .find(|row| row.candidate.address == 0x1000)
                .and_then(|row| row.result)
                .context("missing stored AArch64 entry")
        };
        let (old, new) = (row(&v106.sweep_id)?, row(&default.sweep_id)?);
        assert_eq!(old.graph_artifact_id, new.graph_artifact_id);
        assert_ne!(old.decompilation_artifact_id, new.decompilation_artifact_id);
        Ok(())
    }

    /// A small GameCube DOL: `__start` calls `__init_registers` (which sets
    /// r13 and r2) and a switch on an absolute table; a second switch uses
    /// a table-relative table addressed from r2; a function that only a
    /// data word names reads through r13.
    fn dol_fixture() -> Vec<u8> {
        let mut file = vec![0_u8; 0x240];
        let put = |file: &mut Vec<u8>, at: usize, value: u32| {
            file[at..at + 4].copy_from_slice(&value.to_be_bytes());
        };
        // .text0: file 0x100, 0x80003100, 0x100 bytes.
        put(&mut file, 0x00, 0x100);
        put(&mut file, 0x48, 0x8000_3100);
        put(&mut file, 0x90, 0x100);
        // .data0: file 0x200, 0x80004000, 0x40 bytes.
        put(&mut file, 0x1c, 0x200);
        put(&mut file, 0x64, 0x8000_4000);
        put(&mut file, 0xac, 0x40);
        // .bss and the entry.
        put(&mut file, 0xd8, 0x8000_5000);
        put(&mut file, 0xdc, 0x1000);
        put(&mut file, 0xe0, 0x8000_3100);
        let text: &[(u32, &[u32])] = &[
            // __start: bl __init_registers; bl switch_absolute; blr
            (0x8000_3100, &[0x4800_0021, 0x4800_003d, 0x4e80_0020]),
            // __init_registers: lis r13,0x8001; addi r13,r13,-0x8000;
            // lis r2,0x8000; ori r2,r2,0x6000; blr
            (
                0x8000_3120,
                &[
                    0x3da0_8001,
                    0x39ad_8000,
                    0x3c40_8000,
                    0x6042_6000,
                    0x4e80_0020,
                ],
            ),
            // switch_absolute: cmplwi r3,2; bgt 0x80003170;
            // lis r4,0x8000; addi r4,r4,0x4000; slwi r0,r3,2;
            // lwzx r0,r4,r0; mtctr r0; bctr
            (
                0x8000_3140,
                &[
                    0x2803_0002,
                    0x4181_002c,
                    0x3c80_8000,
                    0x3884_4000,
                    0x5460_103a,
                    0x7c04_002e,
                    0x7c09_03a6,
                    0x4e80_0420,
                    // cases: li r3,10; blr / li r3,20; blr / li r3,0; blr
                    0x3860_000a,
                    0x4e80_0020,
                    0x3860_0014,
                    0x4e80_0020,
                    0x3860_0000,
                    0x4e80_0020,
                ],
            ),
            // switch_relative: cmplwi r3,1; bgt 0x800031a8;
            // addi r4,r2,-0x1ff0; slwi r0,r3,2; lwzx r0,r4,r0;
            // add r0,r0,r4; mtctr r0; bctr; li r3,1; blr; li r3,2; blr
            (
                0x8000_3180,
                &[
                    0x2803_0001,
                    0x4181_0024,
                    0x3882_e010,
                    0x5460_103a,
                    0x7c04_002e,
                    0x7c00_2214,
                    0x7c09_03a6,
                    0x4e80_0420,
                    0x3860_0001,
                    0x4e80_0020,
                    0x3860_0002,
                    0x4e80_0020,
                ],
            ),
            // by_pointer: stwu r1,-0x10(r1); lwz r3,-0x4000(r13);
            // addi r1,r1,0x10; blr
            (
                0x8000_31c0,
                &[0x9421_fff0, 0x806d_c000, 0x3821_0010, 0x4e80_0020],
            ),
        ];
        for (address, words) in text {
            for (index, word) in words.iter().enumerate() {
                let at = 0x100 + (*address - 0x8000_3100) as usize + 4 * index;
                put(&mut file, at, *word);
            }
        }
        let data: &[u32] = &[
            // The absolute table at 0x80004000.
            0x8000_3160,
            0x8000_3168,
            0x8000_3170,
            0,
            // The table-relative table at 0x80004010.
            0x8000_31a0_u32.wrapping_sub(0x8000_4010),
            0x8000_31a8_u32.wrapping_sub(0x8000_4010),
            0,
            0,
            // A pointer to by_pointer, and one to a case label.
            0x8000_31c0,
            0x8000_3168,
        ];
        for (index, word) in data.iter().enumerate() {
            put(&mut file, 0x200 + 4 * index, *word);
        }
        file
    }

    #[test]
    fn a_dol_plans_v129_and_recovers_small_data_switches_and_data_pointers() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "zword-sweep-dol-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root)?;
        let path = root.join("game.dol");
        fs::write(&path, dol_fixture())?;
        let picked = snapshot_sweep_profile(&path);
        let image = crate::image::Image::open(&path);
        let _ = fs::remove_dir_all(&root);
        assert_eq!(picked, (POWER_CALLEE_READS_SWEEP_PROFILE, false));
        assert!(POWER_CALLEE_READS_SWEEP_PROFILE.ends_with("+image-sweep-v135"));
        let v129 = profile(POWER_CALLEE_READS_SWEEP_PROFILE);
        assert_eq!(
            v129.ir_schema_version,
            crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION
        );
        assert!(crate::decompile::profile::has_power_float(
            v129.semantic_profile
        ));
        let image = image?;
        assert_eq!(image.info.format, crate::dol::FORMAT);
        assert_eq!(
            image.power_small_data_bases(),
            (Some(0x8000_8000), Some(0x8000_6000))
        );

        // The data word seeds by_pointer; the case label it also names is
        // not a function.
        let discovery = crate::discovery::discover(&image, DiscoveryLimits::default());
        let by_pointer = discovery
            .candidates
            .iter()
            .find(|candidate| candidate.address == 0x8000_31c0)
            .expect("by_pointer is discovered");
        assert!(by_pointer.evidence.iter().any(|evidence| matches!(
            evidence,
            crate::discovery::CandidateEvidence::DataPointer { slot: 0x8000_4020 }
        )));
        assert!(
            discovery
                .candidates
                .iter()
                .all(|candidate| candidate.address != 0x8000_3168)
        );

        let limits = crate::analysis::Limits {
            max_instructions: 256,
            max_blocks: 64,
        };
        let jump_table = |entry: u64| {
            let graph = crate::analysis::analyze_function(&image, entry, limits).unwrap();
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .find_map(|record| record.jump_table.clone())
                .unwrap_or_else(|| panic!("no jump table in {entry:#x}: {graph:#?}"))
        };
        let absolute = jump_table(0x8000_3140);
        assert_eq!(absolute.encoding, "ppc32_absolute_u32");
        assert_eq!(absolute.table_address, 0x8000_4000);
        assert_eq!(absolute.default_address, Some(0x8000_3170));
        assert_eq!(
            absolute
                .entries
                .iter()
                .map(|entry| entry.target_address)
                .collect::<Vec<_>>(),
            [0x8000_3160, 0x8000_3168, 0x8000_3170]
        );
        let relative = jump_table(0x8000_3180);
        assert_eq!(relative.encoding, "ppc32_table_relative_i32");
        assert_eq!(relative.table_address, 0x8000_4010);
        assert_eq!(relative.target_base, Some(0x8000_4010));
        assert_eq!(
            relative
                .entries
                .iter()
                .map(|entry| entry.target_address)
                .collect::<Vec<_>>(),
            [0x8000_31a0, 0x8000_31a8]
        );

        // r13 folds to its base: the load reads 0x80004000.
        let graph = crate::analysis::analyze_function(&image, 0x8000_31c0, limits)?;
        let callees = crate::decompile::callees::CalleeNames::build(&image, None);
        let text = crate::decompile::pipeline::run_with(
            &graph,
            &crate::decompile::pipeline::Context::current(),
            &callees,
        )
        .decompilation
        .text();
        assert!(
            text.contains("80004000") && !text.contains("r13"),
            "r13 was not folded:\n{text}"
        );
        Ok(())
    }

    #[test]
    fn dol_stack_arguments_print_their_values_not_byte_swaps() -> Result<()> {
        let mut file = vec![0_u8; 0x300];
        let put = |buf: &mut [u8], offset: usize, word: u32| {
            buf[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
        };
        // Text 0: file 0x100, address 0x80003100, size 0x100.
        put(&mut file, 0x00, 0x100);
        put(&mut file, 0x48, 0x8000_3100);
        put(&mut file, 0x90, 0x100);
        // Data 0: file 0x200, address 0x80004000, size 0x100.
        put(&mut file, 0x1c, 0x200);
        put(&mut file, 0x64, 0x8000_4000);
        put(&mut file, 0xac, 0x100);
        put(&mut file, 0xe0, 0x8000_3100);
        // mflr r0; stwu r1, -0x20(r1); stw r0, 0x24(r1); li r3..r10, 1..8;
        // li r0, 0xa8; stw r0, 8(r1); bl 0x80003148; lwz r0, 0x24(r1);
        // addi r1, r1, 0x20; mtlr r0; blr. 0x80003148: blr.
        let words: [u32; 19] = [
            0x7c08_02a6,
            0x9421_ffe0,
            0x9001_0024,
            0x3860_0001,
            0x3880_0002,
            0x38a0_0003,
            0x38c0_0004,
            0x38e0_0005,
            0x3900_0006,
            0x3920_0007,
            0x3940_0008,
            0x3800_00a8,
            0x9001_0008,
            0x4800_0015,
            0x8001_0024,
            0x3821_0020,
            0x7c08_03a6,
            0x4e80_0020,
            0x4e80_0020,
        ];
        for (index, word) in words.iter().enumerate() {
            put(&mut file, 0x100 + 4 * index, *word);
        }
        let root = std::env::temp_dir().join(format!(
            "zword-sweep-dol-stack-arguments-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root)?;
        let path = root.join("stack_arguments.dol");
        fs::write(&path, &file)?;
        let image = crate::image::Image::open(&path)?;
        let _ = fs::remove_dir_all(&root);
        let limits = crate::analysis::Limits {
            max_instructions: 256,
            max_blocks: 64,
        };
        let callees = crate::decompile::callees::CalleeNames::build(&image, None);
        let graph = crate::analysis::analyze_function(&image, 0x8000_3100, limits)?;
        let text = crate::decompile::pipeline::run_with(
            &graph,
            &crate::decompile::pipeline::Context::current(),
            &callees,
        )
        .decompilation
        .text();
        // The ninth argument is the word the callee reads with its own
        // big-endian load, and its store is shown only as that argument.
        assert!(
            text.contains("sub_80003148(1, 2, 3, 4, 5, 6, 7, 8, /*?*/ 0xa8)"),
            "expected the stored value as the stack argument:\n{text}"
        );
        assert!(
            !text.contains("__byte_swap") && !text.contains("= 0xa8;"),
            "expected no byte swap and no separate store:\n{text}"
        );
        assert!(
            text.contains("1 store of stack arguments shown only as the arguments of their calls"),
            "expected the store to be folded into the call:\n{text}"
        );
        Ok(())
    }

    #[test]
    fn dol_recovers_r0_switch_blr_leaf_clean_loads_and_float_params() -> Result<()> {
        let mut file = vec![0_u8; 0x300];
        let put = |buf: &mut [u8], offset: usize, word: u32| {
            buf[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
        };
        // Text 0: file 0x100, address 0x80003100, size 0x100.
        put(&mut file, 0x00, 0x100);
        put(&mut file, 0x48, 0x8000_3100);
        put(&mut file, 0x90, 0x100);
        // Data 0: file 0x200, address 0x80004000, size 0x100.
        put(&mut file, 0x1c, 0x200);
        put(&mut file, 0x64, 0x8000_4000);
        put(&mut file, 0xac, 0x100);
        // Entry = 0x80003100.
        put(&mut file, 0xe0, 0x8000_3100);

        let text: &[(u64, &[u32])] = &[
            // 0x80003100: switch with r0 as the selector (lwz r0, 8(r3);
            // cmplwi r0, 1; bgt 0x8000312c; lis r4, 0x8000; addi r4, r4, 0x4000;
            // slwi r0, r0, 2; lwzx r0, r4, r0; mtctr r0; bctr;
            // case 0: li r3, 10; blr; case 1/default: li r3, 20; blr)
            (
                0x8000_3100,
                &[
                    0x8003_0008,
                    0x2800_0001,
                    0x4181_0024,
                    0x3c80_8000,
                    0x3884_4000,
                    0x5400_103a,
                    0x7c04_002e,
                    0x7c09_03a6,
                    0x4e80_0420,
                    0x3860_000a,
                    0x4e80_0020,
                    0x3860_0014,
                    0x4e80_0020,
                ],
            ),
            // 0x80003134: leaf function directly after blr, seeded only by .data:
            // lwz r3, 0(r3); blr
            (0x8000_3134, &[0x8063_0000, 0x4e80_0020]),
            // 0x80003140: float params ppc_f1, ppc_f2 passed to 0x80003168:
            // mflr r0; stwu r1, -0x10(r1); stw r0, 0x14(r1); fadds f1, f1, f2;
            // bl 0x80003168; lwz r0, 0x14(r1); addi r1, r1, 0x10; mtlr r0; blr
            (
                0x8000_3140,
                &[
                    0x7c08_02a6,
                    0x9421_fff0,
                    0x9001_0014,
                    0xec21_102a,
                    0x4800_0019,
                    0x8001_0014,
                    0x3821_0010,
                    0x7c08_03a6,
                    0x4e80_0020,
                ],
            ),
            // 0x80003168: blr
            (0x8000_3168, &[0x4e80_0020]),
        ];
        for (address, words) in text {
            for (index, word) in words.iter().enumerate() {
                let at = 0x100 + (*address - 0x8000_3100) as usize + 4 * index;
                put(&mut file, at, *word);
            }
        }
        let data: &[u32] = &[
            0x8000_3124, // switch case 0
            0x8000_312c, // switch case 1
            0x8000_3134, // pointer to blr-preceded leaf
            0x8000_3140, // pointer to float caller
        ];
        for (index, word) in data.iter().enumerate() {
            put(&mut file, 0x200 + 4 * index, *word);
        }

        let root = std::env::temp_dir().join(format!(
            "zword-sweep-dol-r0-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root)?;
        let path = root.join("r0_switch.dol");
        fs::write(&path, &file)?;
        let image = crate::image::Image::open(&path)?;
        let _ = fs::remove_dir_all(&root);

        let discovery = crate::discovery::discover(&image, DiscoveryLimits::default());
        assert!(
            discovery
                .candidates
                .iter()
                .any(|c| c.address == 0x8000_3134),
            "expected blr-preceded leaf function at 0x80003134 to be discovered"
        );
        assert!(
            discovery
                .candidates
                .iter()
                .all(|c| c.address != 0x8000_3124),
            "switch case label after bctr must not be seeded"
        );

        let limits = crate::analysis::Limits {
            max_instructions: 256,
            max_blocks: 64,
        };
        let callees = crate::decompile::callees::CalleeNames::build(&image, None);

        // 1. r0-selector switch recovers as a structured C switch, not __jump_indirect.
        let switch_graph = crate::analysis::analyze_function(&image, 0x8000_3100, limits)?;
        let switch_text = crate::decompile::pipeline::run_with(
            &switch_graph,
            &crate::decompile::pipeline::Context::current(),
            &callees,
        )
        .decompilation
        .text();
        assert!(
            switch_text.contains("switch (") && !switch_text.contains("__jump_indirect"),
            "expected structured switch for r0 selector:\n{switch_text}"
        );
        assert!(
            !switch_text.contains("__load_le32")
                && !switch_text.contains("__byte_swap_lane_bits32_32"),
            "expected clean big-endian load without byte-swap noise:\n{switch_text}"
        );

        // 2. Big-endian leaf load prints cleanly as *(uint32_t*)ppc32_r3.
        let leaf_graph = crate::analysis::analyze_function(&image, 0x8000_3134, limits)?;
        let leaf_text = crate::decompile::pipeline::run_with(
            &leaf_graph,
            &crate::decompile::pipeline::Context::current(),
            &callees,
        )
        .decompilation
        .text();
        assert!(
            leaf_text.contains("*(uint32_t*)ppc32_r3")
                && !leaf_text.contains("__load_le32")
                && !leaf_text.contains("__byte_swap_lane_bits32_32"),
            "expected clean big-endian dereference:\n{leaf_text}"
        );

        // 3. PPC32 float parameters and float call argument render cleanly.
        let float_graph = crate::analysis::analyze_function(&image, 0x8000_3140, limits)?;
        let float_text = crate::decompile::pipeline::run_with(
            &float_graph,
            &crate::decompile::pipeline::Context::current(),
            &callees,
        )
        .decompilation
        .text();
        assert!(
            float_text.contains("uint64_t ppc_f1")
                && float_text.contains("uint64_t ppc_f2")
                && float_text.contains("/*double*/"),
            "expected ppc_f1/ppc_f2 params and float call arg:\n{float_text}"
        );
        Ok(())
    }

    #[test]
    fn console_profiles_from_v130_keep_earlier_keys_under_new_names() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "zword-sweep-v130-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root)?;
        let path = root.join("r5900.elf");
        let mut bytes = vec![0_u8; 0x200];
        bytes[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
        bytes[16..20].copy_from_slice(&[2, 0, 8, 0]);
        // ISA III, machine 5900, EABI64.
        bytes[36..40].copy_from_slice(&0x2092_4000_u32.to_le_bytes());
        fs::write(&path, &bytes)?;
        let picked = snapshot_sweep_profile(&path);
        let _ = fs::remove_dir_all(&root);
        // New R5900 plans select v136. Tail calls, float arguments and
        // discovery changed the candidates and pseudocode of v81's analysis
        // (v130), then discovery (v132), frame locals (v134) and callee
        // reads (v136), so each needs its own sweep ids; earlier names keep
        // their keys.
        assert_eq!(picked, (R5900_CALLEE_READS_SWEEP_PROFILE, false));
        for (new, old, version) in [
            (
                R5900_TAIL_CALL_SWEEP_PROFILE,
                R5900_QUADWORD_MEMORY_SWEEP_PROFILE,
                "+image-sweep-v130",
            ),
            (
                POWER_SWITCH_SWEEP_PROFILE,
                POWER_FLOAT_SWEEP_PROFILE,
                "+image-sweep-v131",
            ),
            (
                R5900_DISCOVERY_SWEEP_PROFILE,
                R5900_TAIL_CALL_SWEEP_PROFILE,
                "+image-sweep-v132",
            ),
            (
                POWER_TAIL_CALL_SWEEP_PROFILE,
                POWER_SWITCH_SWEEP_PROFILE,
                "+image-sweep-v133",
            ),
            (
                R5900_FRAME_LOCALS_SWEEP_PROFILE,
                R5900_DISCOVERY_SWEEP_PROFILE,
                "+image-sweep-v134",
            ),
            (
                POWER_CALLEE_READS_SWEEP_PROFILE,
                POWER_TAIL_CALL_SWEEP_PROFILE,
                "+image-sweep-v135",
            ),
            (
                R5900_CALLEE_READS_SWEEP_PROFILE,
                R5900_FRAME_LOCALS_SWEEP_PROFILE,
                "+image-sweep-v136",
            ),
        ] {
            assert!(new.ends_with(version));
            assert!(is_sealed_profile(new) && is_sealed_profile(old));
            let new_key = profile(new);
            let mut renamed = profile(old);
            renamed.name = new_key.name.clone();
            assert_eq!(new_key, renamed);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &new_key)?,
                profile_id_for(DiscoveryLimits::default(), &profile(old))?
            );
        }
        Ok(())
    }

    #[test]
    fn v128_is_the_default_for_pe32_i386_and_v120_and_v70_keep_their_keys() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "zword-sweep-v128-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root)?;
        let path = root.join("pe32.bin");
        let mut bytes = vec![0_u8; 0x200];
        bytes[..2].copy_from_slice(b"MZ");
        bytes[0x3c..0x40].copy_from_slice(&0x80_u32.to_le_bytes());
        bytes[0x80..0x86].copy_from_slice(b"PE\0\0\x4c\x01");
        bytes[0x94..0x96].copy_from_slice(&224_u16.to_le_bytes());
        bytes[0x98..0x9a].copy_from_slice(&0x10b_u16.to_le_bytes());
        fs::write(&path, &bytes)?;
        let picked = snapshot_sweep_profile(&path).0;
        // A PE32+ optional header on an i386 machine is not selected.
        bytes[0x98..0x9a].copy_from_slice(&0x20b_u16.to_le_bytes());
        fs::write(&path, &bytes)?;
        let other = snapshot_sweep_profile(&path).0;
        let _ = fs::remove_dir_all(&root);
        // New PE32 i386 plans select v128 (semantic row 84, PE32 import
        // thunks named; v120 before): v120's graphs, row 84's dispatcher.
        assert_eq!(picked, PE_I386_IMPORT_THUNKS_SWEEP_PROFILE);
        assert_eq!(other, SWEEP_PROFILE);
        assert!(PE_I386_IMPORT_THUNKS_SWEEP_PROFILE.ends_with("+image-sweep-v128"));
        assert!(is_sealed_profile(PE_I386_IMPORT_THUNKS_SWEEP_PROFILE));
        let v128 = profile(PE_I386_IMPORT_THUNKS_SWEEP_PROFILE);
        assert_eq!(
            v128.ir_schema_version,
            crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION
        );
        assert_eq!(
            v128.semantic_profile,
            semantic_profiles::with_readable(semantic_profiles::pe_i386_import_thunks()).id
        );
        // v120 keeps its key, schema and semantic row.
        assert!(PE_I386_ABI_SWEEP_PROFILE.ends_with("+image-sweep-v120"));
        assert!(is_sealed_profile(PE_I386_ABI_SWEEP_PROFILE));
        let v120 = profile(PE_I386_ABI_SWEEP_PROFILE);
        assert_eq!(v120.ir_schema_version, 49);
        assert_eq!(
            v120.semantic_profile,
            semantic_profiles::with_readable(semantic_profiles::i386_abi()).id
        );
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v120)?,
            profile_id_for(DiscoveryLimits::default(), &profile(SWEEP_PROFILE))?
        );
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v128)?,
            profile_id_for(DiscoveryLimits::default(), &v120)?
        );
        // v70 is unchanged: IR schema 38 and its semantic row.
        assert_eq!(
            profile(SWEEP_PROFILE).ir_schema_version,
            crate::ir::NATIVE_IR_SCHEMA_VERSION
        );
        Ok(())
    }

    #[test]
    fn v116_is_the_default_for_pe_x64_and_earlier_profiles_keep_their_keys() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "zword-sweep-v112-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root)?;
        let path = root.join("pe32plus.bin");
        let mut bytes = vec![0_u8; 0x200];
        bytes[..2].copy_from_slice(b"MZ");
        bytes[0x3c..0x40].copy_from_slice(&0x80_u32.to_le_bytes());
        bytes[0x80..0x86].copy_from_slice(b"PE\0\0\x64\x86");
        bytes[0x94..0x96].copy_from_slice(&240_u16.to_le_bytes());
        bytes[0x98..0x9a].copy_from_slice(&0x20b_u16.to_le_bytes());
        fs::write(&path, &bytes)?;
        let picked = snapshot_sweep_profile(&path).0;
        // The same bytes as PE32: the earlier default.
        bytes[0x98..0x9a].copy_from_slice(&0x10b_u16.to_le_bytes());
        fs::write(&path, &bytes)?;
        let pe32 = snapshot_sweep_profile(&path).0;
        let _ = fs::remove_dir_all(&root);
        assert_eq!(picked, PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE);
        assert_eq!(pe32, SWEEP_PROFILE);
        assert!(PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE.ends_with("+image-sweep-v124"));
        assert!(is_sealed_profile(PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE));
        // v124 is v123's key under its own name: the same IR schema, semantic
        // profile and callee digest over graphs of `AnalysisProfile::Current`,
        // which reads unwind records in read-only code. v123 keeps its key.
        let v124 = profile(PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE);
        let mut v123_renamed = profile(PE_X64_RESOURCE_CALLS_SWEEP_PROFILE);
        v123_renamed.name = v124.name.clone();
        assert_eq!(v124, v123_renamed);
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v124)?,
            profile_id_for(
                DiscoveryLimits::default(),
                &profile(PE_X64_RESOURCE_CALLS_SWEEP_PROFILE)
            )?
        );
        assert!(PE_X64_RESOURCE_CALLS_SWEEP_PROFILE.ends_with("+image-sweep-v123"));
        assert!(is_sealed_profile(PE_X64_RESOURCE_CALLS_SWEEP_PROFILE));
        // v123 is v122's key with the readable twin of the dispatcher that
        // names the resources of resource-loading calls (row 82, over row 81);
        // v122 keeps its key.
        let v123 = profile(PE_X64_RESOURCE_CALLS_SWEEP_PROFILE);
        let mut over_v114 = profile(PE_X64_GUARD_DISPATCH_SWEEP_PROFILE);
        over_v114.name = v123.name.clone();
        over_v114.semantic_profile =
            semantic_profiles::with_readable(semantic_profiles::pe_resource_calls()).id;
        // The callee answers include the image's resources: a digest of
        // their own.
        assert_ne!(v123.callee_sources, over_v114.callee_sources);
        over_v114.callee_sources = v123.callee_sources.clone();
        assert_eq!(v123, over_v114);
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v123)?,
            profile_id_for(
                DiscoveryLimits::default(),
                &profile(PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE)
            )?
        );
        assert!(PE_X64_GUARD_DISPATCH_SWEEP_PROFILE.ends_with("+image-sweep-v122"));
        assert!(is_sealed_profile(PE_X64_GUARD_DISPATCH_SWEEP_PROFILE));
        // v122 is v116's key with the readable twin of row 81; v116 keeps
        // its key.
        let v122 = profile(PE_X64_GUARD_DISPATCH_SWEEP_PROFILE);
        let mut over_v116 = profile(PE_X64_CARRIED_LOAD_SWEEP_PROFILE);
        over_v116.name = v122.name.clone();
        over_v116.semantic_profile =
            semantic_profiles::with_readable(semantic_profiles::x86_guard_dispatch()).id;
        assert_eq!(v122, over_v116);
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v122)?,
            profile_id_for(
                DiscoveryLimits::default(),
                &profile(PE_X64_CARRIED_LOAD_SWEEP_PROFILE)
            )?
        );
        assert!(PE_X64_CARRIED_LOAD_SWEEP_PROFILE.ends_with("+image-sweep-v116"));
        assert!(is_sealed_profile(PE_X64_CARRIED_LOAD_SWEEP_PROFILE));
        // v116 is v113's key with the readable twin of the dispatcher that
        // shows carried registers through loads (row 75, over row 74); v115,
        // v114 and v113 keep their keys.
        let v116 = profile(PE_X64_CARRIED_LOAD_SWEEP_PROFILE);
        let mut over_v113 = profile(PE_X64_PACKED_CONVERT_SWEEP_PROFILE);
        over_v113.name = v116.name.clone();
        over_v113.semantic_profile =
            semantic_profiles::with_readable(semantic_profiles::x86_carried_load()).id;
        assert_eq!(v116, over_v113);
        assert_eq!(v116.ir_schema_version, 48);
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v116)?,
            profile_id_for(
                DiscoveryLimits::default(),
                &profile(PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE)
            )?
        );
        // v115 is v113's key with the readable twin of the dispatcher that
        // renders floating-point values (row 74, over row 73).
        assert!(PE_X64_FLOAT_VALUES_SWEEP_PROFILE.ends_with("+image-sweep-v115"));
        assert!(is_sealed_profile(PE_X64_FLOAT_VALUES_SWEEP_PROFILE));
        let v115 = profile(PE_X64_FLOAT_VALUES_SWEEP_PROFILE);
        let mut over_v113 = profile(PE_X64_PACKED_CONVERT_SWEEP_PROFILE);
        over_v113.name = v115.name.clone();
        over_v113.semantic_profile =
            semantic_profiles::with_readable(semantic_profiles::x86_float_values()).id;
        assert_eq!(v115, over_v113);
        assert_eq!(v115.ir_schema_version, 48);
        for other in [
            PE_X64_CARRIED_LOAD_SWEEP_PROFILE,
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
        ] {
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &v115)?,
                profile_id_for(DiscoveryLimits::default(), &profile(other))?
            );
        }
        assert!(PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE.ends_with("+image-sweep-v114"));
        assert!(is_sealed_profile(PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE));
        // v114 is v113's key with the readable twin of the dispatcher that
        // renders exception continuations; v113 keeps its key.
        let v114 = profile(PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE);
        let mut over_v113 = profile(PE_X64_PACKED_CONVERT_SWEEP_PROFILE);
        over_v113.name = v114.name.clone();
        over_v113.semantic_profile =
            semantic_profiles::with_readable(semantic_profiles::pe_catch_continuation()).id;
        assert_eq!(v114, over_v113);
        assert_eq!(v114.ir_schema_version, 48);
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v114)?,
            profile_id_for(
                DiscoveryLimits::default(),
                &profile(PE_X64_PACKED_CONVERT_SWEEP_PROFILE)
            )?
        );
        assert!(PE_X64_PACKED_CONVERT_SWEEP_PROFILE.ends_with("+image-sweep-v113"));
        assert!(is_sealed_profile(PE_X64_PACKED_CONVERT_SWEEP_PROFILE));
        // v113 is v112's key with IR schema 48 and the readable twin of the
        // packed-conversion dispatcher; v112 keeps its key.
        let v113 = profile(PE_X64_PACKED_CONVERT_SWEEP_PROFILE);
        let mut over_v112 = profile(PE_X64_FH4_THROW_SWEEP_PROFILE);
        over_v112.name = v113.name.clone();
        over_v112.ir_schema_version = crate::ir::X86_PACKED_CONVERT_IR_SCHEMA_VERSION;
        over_v112.semantic_profile =
            semantic_profiles::with_readable(semantic_profiles::x86_packed_convert()).id;
        assert_eq!(v113, over_v112);
        assert_eq!(v113.ir_schema_version, 48);
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v113)?,
            profile_id_for(
                DiscoveryLimits::default(),
                &profile(PE_X64_FH4_THROW_SWEEP_PROFILE)
            )?
        );
        assert!(PE_X64_HANDLER_KIND_SWEEP_PROFILE.ends_with("+image-sweep-v92"));
        assert!(is_sealed_profile(PE_X64_HANDLER_KIND_SWEEP_PROFILE));
        assert!(PE_X64_FH4_THROW_SWEEP_PROFILE.ends_with("+image-sweep-v112"));
        assert!(is_sealed_profile(PE_X64_FH4_THROW_SWEEP_PROFILE));

        let v92 = profile(PE_X64_HANDLER_KIND_SWEEP_PROFILE);
        let v112 = profile(PE_X64_FH4_THROW_SWEEP_PROFILE);
        let mut expected = profile(READABLE_SWEEP_PROFILE);
        expected.name = v92.name.clone();
        assert_eq!(v92, expected);
        expected.name = v112.name.clone();
        assert_eq!(v112, expected);
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v92)?,
            profile_id_for(DiscoveryLimits::default(), &v112)?
        );
        assert!(
            semantic_profiles::profile(v92.semantic_profile)
                .unwrap()
                .is_readable()
        );
        // v98 keeps its key, so its plans and sweep ids stay as they were.
        let limits = DiscoveryLimits::default();
        assert_ne!(
            profile_id_for(limits, &profile(PE_X64_HANDLER_KIND_SWEEP_PROFILE))?,
            profile_id_for(limits, &profile(READABLE_SWEEP_PROFILE))?
        );
        Ok(())
    }

    #[test]
    fn v121_is_the_default_for_pe_arm64_and_v70_keeps_its_key() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "zword-sweep-v121-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root)?;
        let path = root.join("arm64.bin");
        let mut bytes = vec![0_u8; 0x200];
        bytes[..2].copy_from_slice(b"MZ");
        bytes[0x3c..0x40].copy_from_slice(&0x80_u32.to_le_bytes());
        bytes[0x80..0x86].copy_from_slice(b"PE\0\0\x64\xaa");
        bytes[0x94..0x96].copy_from_slice(&240_u16.to_le_bytes());
        bytes[0x98..0x9a].copy_from_slice(&0x20b_u16.to_le_bytes());
        fs::write(&path, &bytes)?;
        let picked = snapshot_sweep_profile(&path).0;
        bytes[0x84..0x86].copy_from_slice(&0x8664_u16.to_le_bytes());
        fs::write(&path, &bytes)?;
        let x64 = snapshot_sweep_profile(&path).0;
        bytes[0x84..0x86].copy_from_slice(&0x01c4_u16.to_le_bytes());
        fs::write(&path, &bytes)?;
        let other = snapshot_sweep_profile(&path).0;
        let _ = fs::remove_dir_all(&root);
        assert_eq!(picked, PE_AARCH64_SWEEP_PROFILE);
        assert_eq!(x64, PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE);
        assert_eq!(other, SWEEP_PROFILE);
        assert!(PE_AARCH64_SWEEP_PROFILE.ends_with("+image-sweep-v121"));
        assert!(is_sealed_profile(PE_AARCH64_SWEEP_PROFILE));
        let v121 = profile(PE_AARCH64_SWEEP_PROFILE);
        assert_eq!(v121.ir_schema_version, 60);
        assert_eq!(
            v121.semantic_profile,
            semantic_profiles::with_readable(semantic_profiles::aarch64_pe_gaps()).id
        );
        // v70, which PE ARM64 inputs used before, keeps its key.
        let v70 = profile(SWEEP_PROFILE);
        assert_eq!(v70.ir_schema_version, crate::ir::NATIVE_IR_SCHEMA_VERSION);
        assert_eq!(
            v70.semantic_profile,
            semantic_profiles::pre_ppu_condition().id
        );
        let limits = DiscoveryLimits::default();
        assert_ne!(
            profile_id_for(limits, &latest_semantic_key(v121))?,
            profile_id_for(limits, &latest_semantic_key(v70))?
        );
        Ok(())
    }

    /// Not a fixture: in the store the environment names, prepare the plan
    /// that sweep profile v112 made for a PE32+ x64 input before v113
    /// became the default, and write its sweep id. `sweep-run` then replays
    /// it, so the rows an earlier build stored under v112 can be compared
    /// with the rows this build gives the same profile.
    #[test]
    #[ignore = "prepares a v112 plan in a real store: set ZWORD_V112_STORE, _BINARY and _OUT"]
    fn prepare_the_v112_plan_of_a_stored_pe_x64_input() {
        let variable = |name: &str| {
            std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this replay"))
        };
        let store = variable("ZWORD_V112_STORE");
        let binary = variable("ZWORD_V112_BINARY");
        let out = variable("ZWORD_V112_OUT");
        let root = Path::new(&store);
        let snapshot = open_snapshot(root, &binary).unwrap();
        let prepared = prepare_sweep_profile(
            root,
            &binary,
            DiscoveryLimits::default(),
            qualified_semantic_key(profile(PE_X64_FH4_THROW_SWEEP_PROFILE)),
            Some(&snapshot),
            || ImageSource::resolve_in_store(root, &snapshot).map(SweepPlanImage::Stored),
        )
        .unwrap();
        fs::write(&out, &prepared.sweep_id).unwrap();
    }

    /// As the v112 replay above, for the plan sweep profile v113 made
    /// before v114 became the default.
    #[test]
    #[ignore = "prepares a v113 plan in a real store: set ZWORD_V113_STORE, _BINARY and _OUT"]
    fn prepare_the_v113_plan_of_a_stored_pe_x64_input() {
        let variable = |name: &str| {
            std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this replay"))
        };
        let store = variable("ZWORD_V113_STORE");
        let binary = variable("ZWORD_V113_BINARY");
        let out = variable("ZWORD_V113_OUT");
        let root = Path::new(&store);
        let snapshot = open_snapshot(root, &binary).unwrap();
        let prepared = prepare_sweep_profile(
            root,
            &binary,
            DiscoveryLimits::default(),
            qualified_semantic_key(profile(PE_X64_PACKED_CONVERT_SWEEP_PROFILE)),
            Some(&snapshot),
            || ImageSource::resolve_in_store(root, &snapshot).map(SweepPlanImage::Stored),
        )
        .unwrap();
        fs::write(&out, &prepared.sweep_id).unwrap();
    }

    /// As the v112 replay above, for the plan of a thin Mach-O arm64 input
    /// that sweep profile v111 (or, with ZWORD_V110_PLAN set, v110) made
    /// before v117 became the default.
    #[test]
    #[ignore = "prepares a v111 plan in a real store: set ZWORD_V111_STORE, _BINARY and _OUT"]
    fn prepare_the_v111_plan_of_a_stored_macho_arm64_input() {
        let variable = |name: &str| {
            std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this replay"))
        };
        let store = variable("ZWORD_V111_STORE");
        let binary = variable("ZWORD_V111_BINARY");
        let out = variable("ZWORD_V111_OUT");
        let name = if std::env::var_os("ZWORD_V110_PLAN").is_some() {
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
        } else {
            THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE
        };
        let root = Path::new(&store);
        let snapshot = open_snapshot(root, &binary).unwrap();
        let prepared = prepare_sweep_profile(
            root,
            &binary,
            DiscoveryLimits::default(),
            qualified_semantic_key(profile(name)),
            Some(&snapshot),
            || ImageSource::resolve_in_store(root, &snapshot).map(SweepPlanImage::Stored),
        )
        .unwrap();
        fs::write(&out, &prepared.sweep_id).unwrap();
    }

    /// As the v113 replay above, for the plan sweep profile v114 made
    /// before v116 became the default.
    #[test]
    #[ignore = "prepares a v114 plan in a real store: set ZWORD_V114_STORE, _BINARY and _OUT"]
    fn prepare_the_v114_plan_of_a_stored_pe_x64_input() {
        let variable = |name: &str| {
            std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this replay"))
        };
        let store = variable("ZWORD_V114_STORE");
        let binary = variable("ZWORD_V114_BINARY");
        let out = variable("ZWORD_V114_OUT");
        let root = Path::new(&store);
        let snapshot = open_snapshot(root, &binary).unwrap();
        let prepared = prepare_sweep_profile(
            root,
            &binary,
            DiscoveryLimits::default(),
            qualified_semantic_key(profile(PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE)),
            Some(&snapshot),
            || ImageSource::resolve_in_store(root, &snapshot).map(SweepPlanImage::Stored),
        )
        .unwrap();
        fs::write(&out, &prepared.sweep_id).unwrap();
    }

    /// As above, for the plan sweep profile v116 made before row 74 was
    /// layered under its row 75 (run it on the build that made the rows).
    #[test]
    #[ignore = "prepares a v116 plan in a real store: set ZWORD_V116_STORE, _BINARY and _OUT"]
    fn prepare_the_v116_plan_of_a_stored_pe_x64_input() {
        let variable = |name: &str| {
            std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this replay"))
        };
        let store = variable("ZWORD_V116_STORE");
        let binary = variable("ZWORD_V116_BINARY");
        let out = variable("ZWORD_V116_OUT");
        let root = Path::new(&store);
        let snapshot = open_snapshot(root, &binary).unwrap();
        let prepared = prepare_sweep_profile(
            root,
            &binary,
            DiscoveryLimits::default(),
            qualified_semantic_key(profile(PE_X64_CARRIED_LOAD_SWEEP_PROFILE)),
            Some(&snapshot),
            || ImageSource::resolve_in_store(root, &snapshot).map(SweepPlanImage::Stored),
        )
        .unwrap();
        fs::write(&out, &prepared.sweep_id).unwrap();
    }

    /// Prepare, in a real store, the plan a build before library types made
    /// for a stored input of any format (its sweep profile with the
    /// qualified semantic key), and write its sweep id. `sweep-run` then
    /// replays it, so the rows an earlier build stored can be compared byte
    /// for byte with the rows this build gives the same key.
    #[test]
    #[ignore = "prepares a pre-library-types plan: set ZWORD_PREVIOUS_STORE, _BINARY and _OUT"]
    fn prepare_the_plan_before_library_types_of_a_stored_input() {
        let variable = |name: &str| {
            std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this replay"))
        };
        let store = variable("ZWORD_PREVIOUS_STORE");
        let binary = variable("ZWORD_PREVIOUS_BINARY");
        let out = variable("ZWORD_PREVIOUS_OUT");
        let root = Path::new(&store);
        let snapshot = open_snapshot(root, &binary).unwrap();
        let (name, _) = verified_snapshot_sweep_profile(&snapshot, &binary).unwrap();
        let prepared = prepare_sweep_profile(
            root,
            &binary,
            DiscoveryLimits::default(),
            qualified_semantic_key(profile(name)),
            Some(&snapshot),
            || ImageSource::resolve_in_store(root, &snapshot).map(SweepPlanImage::Stored),
        )
        .unwrap();
        fs::write(&out, &prepared.sweep_id).unwrap();
    }

    #[test]
    fn v117_is_the_default_for_macho_arm64_and_v110_v111_keep_their_keys() {
        assert!(MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE.ends_with("+image-sweep-v117"));
        assert!(is_sealed_profile(MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE));
        // v117 is v111's key with the Objective-C message twin of its
        // semantic profile.
        let v117 = latest_semantic_key(profile(MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE));
        let v111 = latest_semantic_key(profile(THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE));
        let mut over_v111 = v111.clone();
        over_v111.name = v117.name.clone();
        over_v111.semantic_profile = semantic_profiles::with_objc_messages(
            semantic_profiles::profile(v111.semantic_profile).unwrap(),
        )
        .id;
        assert_eq!(v117, over_v111);
        let semantic = semantic_profiles::profile(v117.semantic_profile).unwrap();
        assert!(semantic.renders_objc_messages());
        assert_eq!(
            semantic_profiles::base_profile_id(semantic.id),
            semantic_profiles::AARCH64_SYSTEM_DISPATCH_PROFILE
        );
        // v110 and v111 keep their semantic profiles, without annotations.
        for name in [
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            THIN_MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
        ] {
            let key = latest_semantic_key(profile(name));
            assert!(
                !semantic_profiles::profile(key.semantic_profile)
                    .unwrap()
                    .renders_objc_messages()
            );
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &key).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &v117).unwrap()
            );
        }
    }

    #[test]
    fn new_plans_print_library_types_and_earlier_keys_stay_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
        ] {
            let latest = typed_semantic_key(profile(name));
            let qualified = qualified_semantic_key(profile(name));
            assert_eq!(latest.name, qualified.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(semantic.has_library_types(), "{name}");
            assert!(!semantic.has_readable_text(), "{name}");
            assert!(
                !semantic_profiles::profile(qualified.semantic_profile)
                    .unwrap()
                    .has_library_types()
            );
            // Library types over constant literals over the qualified key.
            let literal = literal_semantic_key(profile(name));
            assert_eq!(
                semantic_profiles::without_library_types(semantic).id,
                literal.semantic_profile
            );
            assert_eq!(
                semantic_profiles::without_constant_literals(
                    semantic_profiles::profile(literal.semantic_profile).unwrap()
                )
                .id,
                qualified.semantic_profile
            );
            assert_ne!(latest.callee_sources, literal.callee_sources);
            assert_ne!(literal.callee_sources, qualified.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            // v98 plans from v125 on carry the discovery marker first, over
            // the named-types key, and the readable-declarations,
            // readable-structure, inferred-types, readable-text and typed
            // keys' v125 plans follow theirs.
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
                assert_eq!(keys.remove(6), propagated_newest_key(profile(name)));
                assert_eq!(keys.remove(7), structs_newest_key(profile(name)));
                assert_eq!(keys.remove(8), casts_newest_key(profile(name)));
                assert_eq!(keys.remove(9), named_newest_key(profile(name)));
                assert_eq!(keys.remove(10), declarations_newest_key(profile(name)));
                assert_eq!(keys.remove(11), structure_newest_key(profile(name)));
                assert_eq!(keys.remove(12), inferred_newest_key(profile(name)));
                assert_eq!(keys.remove(13), readable_newest_key(profile(name)));
                assert_eq!(keys.remove(14), typed_newest_key(profile(name)));
            }
            assert_eq!(keys[0], use_types_semantic_key(profile(name)));
            assert_eq!(keys[6], propagated_semantic_key(profile(name)));
            assert_eq!(keys[7], structs_semantic_key(profile(name)));
            assert_eq!(keys[8], casts_semantic_key(profile(name)));
            assert_eq!(keys[9], named_semantic_key(profile(name)));
            assert_eq!(keys[10], declarations_semantic_key(profile(name)));
            assert_eq!(keys[11], structure_semantic_key(profile(name)));
            assert_eq!(keys[12], inferred_semantic_key(profile(name)));
            assert_eq!(keys[13], readable_semantic_key(profile(name)));
            assert_eq!(keys[14], latest);
            assert_eq!(keys[15], literal);
            assert_eq!(keys[16], qualified);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &qualified).unwrap()
            );
        }
    }

    /// New plans print the readable-text layer over library types; the
    /// typed key stays findable, with its own sweep id, and the layer reads
    /// no further callee source.
    #[test]
    fn new_plans_print_readable_text_and_the_typed_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = readable_semantic_key(profile(name));
            let typed = typed_semantic_key(profile(name));
            assert_eq!(latest.name, typed.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(semantic.has_readable_text() && semantic.has_library_types());
            assert!(!semantic.has_inferred_types());
            assert_eq!(
                semantic_profiles::without_readable_text(semantic).id,
                typed.semantic_profile
            );
            assert_eq!(latest.callee_sources, typed.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            // The v125 discovery-marked keys (ELF x86-64 v98 here) come
            // first and after the named-types, readable-declarations,
            // readable-structure, inferred-types and readable-text keys.
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
                assert_eq!(keys.remove(6), propagated_newest_key(profile(name)));
                assert_eq!(keys.remove(7), structs_newest_key(profile(name)));
                assert_eq!(keys.remove(8), casts_newest_key(profile(name)));
                assert_eq!(keys.remove(9), named_newest_key(profile(name)));
                assert_eq!(keys.remove(10), declarations_newest_key(profile(name)));
                assert_eq!(keys.remove(11), structure_newest_key(profile(name)));
                assert_eq!(keys.remove(12), inferred_newest_key(profile(name)));
                assert_eq!(keys.remove(13), readable_newest_key(profile(name)));
                assert_eq!(keys.remove(14), typed_newest_key(profile(name)));
            }
            assert_eq!(keys[13], latest);
            assert_eq!(keys[14], typed);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &typed).unwrap()
            );
        }
    }

    /// New plans print types inferred from use over the readable-text
    /// layer; the readable-text key stays findable, with its own sweep id,
    /// and the layer reads no further callee source.
    #[test]
    fn new_plans_print_inferred_types_and_the_readable_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = inferred_semantic_key(profile(name));
            let readable = readable_semantic_key(profile(name));
            assert_eq!(latest.name, readable.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(semantic.has_inferred_types() && semantic.has_readable_text());
            assert!(!semantic.has_readable_structure());
            assert_eq!(
                semantic_profiles::without_inferred_types(semantic).id,
                readable.semantic_profile
            );
            assert_eq!(latest.callee_sources, readable.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
                assert_eq!(keys.remove(6), propagated_newest_key(profile(name)));
                assert_eq!(keys.remove(7), structs_newest_key(profile(name)));
                assert_eq!(keys.remove(8), casts_newest_key(profile(name)));
                assert_eq!(keys.remove(9), named_newest_key(profile(name)));
                assert_eq!(keys.remove(10), declarations_newest_key(profile(name)));
                assert_eq!(keys.remove(11), structure_newest_key(profile(name)));
                assert_eq!(keys.remove(12), inferred_newest_key(profile(name)));
                assert_eq!(keys.remove(13), readable_newest_key(profile(name)));
                assert_eq!(keys.remove(14), typed_newest_key(profile(name)));
            }
            assert_eq!(keys[12], latest);
            assert_eq!(keys[13], readable);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &readable).unwrap()
            );
        }
    }

    /// New plans print the readable-structure layer over inferred types; the
    /// inferred-types key stays findable, with its own sweep id, and the
    /// layer's callee sources (function starts) are its own.
    #[test]
    fn new_plans_print_readable_structure_and_the_inferred_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = structure_semantic_key(profile(name));
            let inferred = inferred_semantic_key(profile(name));
            assert_eq!(latest.name, inferred.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(semantic.has_readable_structure() && semantic.has_inferred_types());
            assert!(semantic.has_readable_text());
            assert!(!semantic.has_readable_declarations());
            assert_eq!(
                semantic_profiles::without_readable_structure(semantic).id,
                inferred.semantic_profile
            );
            assert_ne!(latest.callee_sources, inferred.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
                assert_eq!(keys.remove(6), propagated_newest_key(profile(name)));
                assert_eq!(keys.remove(7), structs_newest_key(profile(name)));
                assert_eq!(keys.remove(8), casts_newest_key(profile(name)));
                assert_eq!(keys.remove(9), named_newest_key(profile(name)));
                assert_eq!(keys.remove(10), declarations_newest_key(profile(name)));
                assert_eq!(keys.remove(11), structure_newest_key(profile(name)));
                assert_eq!(keys.remove(12), inferred_newest_key(profile(name)));
                assert_eq!(keys.remove(13), readable_newest_key(profile(name)));
                assert_eq!(keys.remove(14), typed_newest_key(profile(name)));
            }
            assert_eq!(keys[11], latest);
            assert_eq!(keys[12], inferred);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &inferred).unwrap()
            );
        }
    }

    /// New plans print the readable-declarations layer over readable
    /// structure; the readable-structure key stays findable, with its own
    /// sweep id, and the layer reads no further callee source.
    #[test]
    fn new_plans_print_readable_declarations_and_the_structure_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = declarations_semantic_key(profile(name));
            let structure = structure_semantic_key(profile(name));
            assert_eq!(latest.name, structure.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(!semantic.has_named_types());
            assert!(semantic.has_readable_declarations() && semantic.has_readable_structure());
            assert!(semantic.has_inferred_types() && semantic.has_readable_text());
            assert_eq!(
                semantic_profiles::without_readable_declarations(semantic).id,
                structure.semantic_profile
            );
            assert_eq!(latest.callee_sources, structure.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
                assert_eq!(keys.remove(6), propagated_newest_key(profile(name)));
                assert_eq!(keys.remove(7), structs_newest_key(profile(name)));
                assert_eq!(keys.remove(8), casts_newest_key(profile(name)));
                assert_eq!(keys.remove(9), named_newest_key(profile(name)));
                assert_eq!(keys.remove(10), declarations_newest_key(profile(name)));
                assert_eq!(keys.remove(11), structure_newest_key(profile(name)));
                assert_eq!(keys.remove(12), inferred_newest_key(profile(name)));
                assert_eq!(keys.remove(13), readable_newest_key(profile(name)));
                assert_eq!(keys.remove(14), typed_newest_key(profile(name)));
            }
            assert_eq!(keys[10], latest);
            assert_eq!(keys[11], structure);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &structure).unwrap()
            );
        }
    }

    /// New plans print the named-types layer over readable declarations;
    /// the readable-declarations key stays findable, with its own sweep id,
    /// and the layer reads no further callee source.
    #[test]
    fn new_plans_print_named_types_and_the_declarations_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = named_semantic_key(profile(name));
            let declarations = declarations_semantic_key(profile(name));
            assert_eq!(latest.name, declarations.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(!semantic.has_exact_casts());
            assert!(semantic.has_named_types() && semantic.has_readable_declarations());
            assert!(semantic.has_readable_structure() && semantic.has_inferred_types());
            assert_eq!(
                semantic_profiles::without_named_types(semantic).id,
                declarations.semantic_profile
            );
            assert_eq!(latest.callee_sources, declarations.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
                assert_eq!(keys.remove(6), propagated_newest_key(profile(name)));
                assert_eq!(keys.remove(7), structs_newest_key(profile(name)));
                assert_eq!(keys.remove(8), casts_newest_key(profile(name)));
                assert_eq!(keys.remove(9), named_newest_key(profile(name)));
                assert_eq!(keys.remove(10), declarations_newest_key(profile(name)));
                assert_eq!(keys.remove(11), structure_newest_key(profile(name)));
                assert_eq!(keys.remove(12), inferred_newest_key(profile(name)));
                assert_eq!(keys.remove(13), readable_newest_key(profile(name)));
                assert_eq!(keys.remove(14), typed_newest_key(profile(name)));
            }
            assert_eq!(keys[9], latest);
            assert_eq!(keys[10], declarations);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &declarations).unwrap()
            );
        }
    }

    /// New plans print the exact-casts layer over named types; the
    /// named-types key stays findable, with its own sweep id, and the layer
    /// reads no further callee source.
    #[test]
    fn new_plans_print_exact_casts_and_the_named_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = casts_semantic_key(profile(name));
            let named = named_semantic_key(profile(name));
            assert_eq!(latest.name, named.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(!semantic.has_struct_types());
            assert!(semantic.has_exact_casts() && semantic.has_named_types());
            assert!(semantic.has_readable_declarations() && semantic.has_readable_structure());
            assert_eq!(
                semantic_profiles::without_exact_casts(semantic).id,
                named.semantic_profile
            );
            assert_eq!(latest.callee_sources, named.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
                assert_eq!(keys.remove(6), propagated_newest_key(profile(name)));
                assert_eq!(keys.remove(7), structs_newest_key(profile(name)));
                assert_eq!(keys.remove(8), casts_newest_key(profile(name)));
                assert_eq!(keys.remove(9), named_newest_key(profile(name)));
                assert_eq!(keys.remove(10), declarations_newest_key(profile(name)));
                assert_eq!(keys.remove(11), structure_newest_key(profile(name)));
                assert_eq!(keys.remove(12), inferred_newest_key(profile(name)));
                assert_eq!(keys.remove(13), readable_newest_key(profile(name)));
                assert_eq!(keys.remove(14), typed_newest_key(profile(name)));
            }
            assert_eq!(keys[8], latest);
            assert_eq!(keys[9], named);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &named).unwrap()
            );
        }
    }

    /// New plans print the struct-types layer over exact casts; the
    /// exact-casts key stays findable, with its own sweep id, and the layer
    /// reads no further callee source.
    #[test]
    fn new_plans_print_struct_types_and_the_casts_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = structs_semantic_key(profile(name));
            let casts = casts_semantic_key(profile(name));
            assert_eq!(latest.name, casts.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(!semantic.has_propagated_types());
            assert!(semantic.has_struct_types() && semantic.has_exact_casts());
            assert!(semantic.has_named_types() && semantic.has_inferred_types());
            assert_eq!(
                semantic_profiles::without_struct_types(semantic).id,
                casts.semantic_profile
            );
            assert_eq!(latest.callee_sources, casts.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
                assert_eq!(keys.remove(6), propagated_newest_key(profile(name)));
                assert_eq!(keys.remove(7), structs_newest_key(profile(name)));
                assert_eq!(keys.remove(8), casts_newest_key(profile(name)));
                assert_eq!(keys.remove(9), named_newest_key(profile(name)));
                assert_eq!(keys.remove(10), declarations_newest_key(profile(name)));
                assert_eq!(keys.remove(11), structure_newest_key(profile(name)));
                assert_eq!(keys.remove(12), inferred_newest_key(profile(name)));
                assert_eq!(keys.remove(13), readable_newest_key(profile(name)));
                assert_eq!(keys.remove(14), typed_newest_key(profile(name)));
            }
            assert_eq!(keys[7], latest);
            assert_eq!(keys[8], casts);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &casts).unwrap()
            );
        }
    }

    /// New plans print the propagated-types layer over struct types; the
    /// struct-types key stays findable, with its own sweep id, and the
    /// layer reads no further callee source.
    #[test]
    fn new_plans_print_propagated_types_and_the_structs_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = propagated_semantic_key(profile(name));
            let structs = structs_semantic_key(profile(name));
            assert_eq!(latest.name, structs.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(!semantic.has_callee_types());
            assert!(semantic.has_propagated_types() && semantic.has_struct_types());
            assert!(semantic.has_exact_casts() && semantic.has_inferred_types());
            assert_eq!(
                semantic_profiles::without_propagated_types(semantic).id,
                structs.semantic_profile
            );
            assert_eq!(latest.callee_sources, structs.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
                assert_eq!(keys.remove(6), propagated_newest_key(profile(name)));
                assert_eq!(keys.remove(7), structs_newest_key(profile(name)));
                assert_eq!(keys.remove(8), casts_newest_key(profile(name)));
                assert_eq!(keys.remove(9), named_newest_key(profile(name)));
                assert_eq!(keys.remove(10), declarations_newest_key(profile(name)));
                assert_eq!(keys.remove(11), structure_newest_key(profile(name)));
                assert_eq!(keys.remove(12), inferred_newest_key(profile(name)));
                assert_eq!(keys.remove(13), readable_newest_key(profile(name)));
                assert_eq!(keys.remove(14), typed_newest_key(profile(name)));
            }
            assert_eq!(keys[6], latest);
            assert_eq!(keys[7], structs);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &structs).unwrap()
            );
        }
    }

    /// New plans print the callee-types layer over propagated types; the
    /// propagated-types key stays findable, with its own sweep id, and the
    /// layer reads the callees' code, so the callee sources take their own
    /// digest.
    #[test]
    fn new_plans_print_callee_types_and_the_propagated_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let callee = callee_semantic_key(profile(name));
            let propagated = propagated_semantic_key(profile(name));
            assert_eq!(callee.name, propagated.name);
            let semantic = semantic_profiles::profile(callee.semantic_profile).unwrap();
            assert!(semantic.has_callee_types() && semantic.has_propagated_types());
            assert!(semantic.has_struct_types() && semantic.has_inferred_types());
            assert!(!semantic.has_array_types());
            assert!(callee.semantic_profile > u64::from(u32::MAX));
            assert_eq!(
                semantic_profiles::without_callee_types(semantic).id,
                propagated.semantic_profile
            );
            assert_ne!(callee.callee_sources, propagated.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
                assert_eq!(keys.remove(6), propagated_newest_key(profile(name)));
            }
            assert_eq!(keys[5], callee);
            assert_eq!(keys[6], propagated);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &callee).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &propagated).unwrap()
            );
        }
    }

    /// New plans print the array-types layer over callee types; the
    /// callee-types key stays findable, with its own sweep id, and the
    /// layer asks the callee source nothing new, so the callee sources keep
    /// the callee-types digest.
    #[test]
    fn new_plans_print_array_types_and_the_callee_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = array_semantic_key(profile(name));
            let callee = callee_semantic_key(profile(name));
            assert_eq!(latest.name, callee.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(semantic.has_array_types() && semantic.has_callee_types());
            assert!(!semantic.has_cast_types());
            assert_eq!(
                semantic_profiles::without_array_types(semantic).id,
                callee.semantic_profile
            );
            assert_eq!(latest.callee_sources, callee.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
                assert_eq!(keys.remove(5), callee_newest_key(profile(name)));
            }
            assert_eq!(keys[4], latest);
            assert_eq!(keys[5], callee);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &callee).unwrap()
            );
        }
    }

    /// New plans print the cast-types layer over array types; the
    /// array-types key stays findable, with its own sweep id, and the layer
    /// asks the callee source nothing new, so the callee sources keep the
    /// callee-types digest.
    #[test]
    fn new_plans_print_cast_types_and_the_array_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = cast_types_semantic_key(profile(name));
            let array = array_semantic_key(profile(name));
            assert_eq!(latest.name, array.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(semantic.has_cast_types() && semantic.has_array_types());
            assert_eq!(
                semantic_profiles::without_cast_types(semantic).id,
                array.semantic_profile
            );
            assert_eq!(latest.callee_sources, array.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
                assert_eq!(keys.remove(4), array_newest_key(profile(name)));
            }
            assert_eq!(keys[3], latest);
            assert_eq!(keys[4], array);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &array).unwrap()
            );
        }
    }

    /// New plans print the names layer over cast types; the cast-types key
    /// stays findable, with its own sweep id, and the layer asks the callee
    /// source about addresses, so the callee sources take its own digest.
    #[test]
    fn new_plans_print_names_and_the_cast_types_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = names_semantic_key(profile(name));
            let cast_types = cast_types_semantic_key(profile(name));
            assert_eq!(latest.name, cast_types.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(semantic.has_names() && semantic.has_cast_types());
            assert_eq!(
                semantic_profiles::without_names(semantic).id,
                cast_types.semantic_profile
            );
            assert_ne!(latest.callee_sources, cast_types.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
                assert_eq!(keys.remove(3), cast_types_newest_key(profile(name)));
            }
            assert_eq!(keys[2], latest);
            assert_eq!(keys[3], cast_types);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &cast_types).unwrap()
            );
        }
    }

    /// The return-types layer over names; the names key stays findable,
    /// with its own sweep id, and the layer asks the callee source a new
    /// question, so the callee sources take its own digest.
    #[test]
    fn new_plans_print_return_types_and_the_names_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let returns = return_types_semantic_key(profile(name));
            let names = names_semantic_key(profile(name));
            assert_eq!(returns.name, names.name);
            let semantic = semantic_profiles::profile(returns.semantic_profile).unwrap();
            assert!(semantic.has_return_types() && semantic.has_names());
            assert!(!semantic.has_use_types());
            assert_eq!(
                semantic_profiles::without_return_types(semantic).id,
                names.semantic_profile
            );
            assert_ne!(returns.callee_sources, names.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
                assert_eq!(keys.remove(2), names_newest_key(profile(name)));
            }
            assert_eq!(keys[1], returns);
            assert_eq!(keys[2], names);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &returns).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &names).unwrap()
            );
        }
    }

    /// The use-types layer over return types; the
    /// return-types key stays findable, with its own sweep id. The callee
    /// sources keep the return-types digest although the layer asks the
    /// callee source new questions (the Microsoft x64 run-time routines,
    /// the Mach-O import pointer slots and constant data):
    /// `use_types_semantic_key` says why no digest suffix marks them.
    #[test]
    fn the_use_types_key_prints_use_types_and_the_return_types_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = use_types_semantic_key(profile(name));
            let returns = return_types_semantic_key(profile(name));
            assert_eq!(latest.name, returns.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(semantic.has_use_types() && semantic.has_return_types());
            assert!(!semantic.has_mba_add());
            assert_eq!(
                semantic_profiles::without_use_types(semantic).id,
                returns.semantic_profile
            );
            assert_eq!(latest.callee_sources, returns.callee_sources);
            let mut keys: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
                assert_eq!(keys.remove(1), return_types_newest_key(profile(name)));
            }
            assert_eq!(keys[0], latest);
            assert_eq!(keys[1], returns);
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &returns).unwrap()
            );
        }
    }

    /// New plans print the mixed Boolean-arithmetic layer over use types;
    /// the use-types key stays findable, with its own sweep id, and every
    /// older key follows it in the order it had. The layer asks the callee
    /// source nothing, so the callee sources keep the use-types digest.
    #[test]
    fn new_plans_recover_additions_and_the_use_types_key_stays_findable() {
        for name in [
            PE_X64_CATCH_CONTINUATION_SWEEP_PROFILE,
            READABLE_SWEEP_PROFILE,
            MACHO_AARCH64_CALLEE_WRITES_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
        ] {
            let latest = latest_semantic_key(profile(name));
            let uses = use_types_semantic_key(profile(name));
            assert_eq!(latest.name, uses.name);
            let semantic = semantic_profiles::profile(latest.semantic_profile).unwrap();
            assert!(semantic.has_mba_add() && semantic.has_use_types());
            assert_eq!(
                semantic_profiles::without_mba_add(semantic).id,
                uses.semantic_profile
            );
            assert_eq!(latest.semantic_profile, uses.semantic_profile | (1 << 38));
            assert_eq!(latest.callee_sources, uses.callee_sources);
            // Only the semantic profile differs.
            let mut below = latest.clone();
            below.semantic_profile = uses.semantic_profile;
            assert_eq!(below, uses);
            let mut keys: Vec<ProfileKey> = detached_semantic_keys(profile(name)).collect();
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), newest_key(profile(name)));
                assert_ne!(newest_key(profile(name)), latest);
            } else {
                assert_eq!(newest_key(profile(name)), latest);
            }
            assert_eq!(keys.remove(0), latest);
            // Every earlier key, as it was listed before the layer.
            let older: Vec<ProfileKey> = use_types_and_older_keys(profile(name)).collect();
            assert_eq!(keys, older);
            if name == READABLE_SWEEP_PROFILE {
                assert_eq!(keys.remove(0), use_types_newest_key(profile(name)));
            }
            assert_eq!(keys[0], uses);
            assert!(!keys.contains(&latest));
            assert_ne!(
                profile_id_for(DiscoveryLimits::default(), &latest).unwrap(),
                profile_id_for(DiscoveryLimits::default(), &uses).unwrap()
            );
        }
    }

    #[test]
    fn v125_discovery_marks_new_elf_and_pe_x64_plans_only() -> Result<()> {
        let limits = DiscoveryLimits::default();
        assert!(STUB_PADDING_DISCOVERY.ends_with("+image-sweep-v125"));
        for name in [READABLE_SWEEP_PROFILE, PE_X64_UNWIND_IN_CODE_SWEEP_PROFILE] {
            let latest = latest_semantic_key(profile(name));
            let newest = newest_key(profile(name));
            assert_eq!(newest.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            // Only the marker differs: graphs, IR, semantic key and callee
            // digest are the profile's.
            let mut unmarked = newest.clone();
            unmarked.discovery = None;
            assert_eq!(unmarked, latest);
            assert_ne!(
                profile_id_for(limits, &newest)?,
                profile_id_for(limits, &latest)?
            );
            // Earlier plans stay findable after the marked key.
            let all: Vec<ProfileKey> = detached_semantic_keys(profile(name)).collect();
            assert_eq!(all[0], newest);
            assert_eq!(all[1], latest);
            // A v125 plan made before the mixed Boolean-arithmetic layer:
            // the use-types key with the marker.
            let keys = &all[2..];
            let uses = use_types_newest_key(profile(name));
            assert_eq!(uses.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[0], uses);
            assert_eq!(keys[1], use_types_semantic_key(profile(name)));
            assert_ne!(
                profile_id_for(limits, &newest)?,
                profile_id_for(limits, &uses)?
            );
            // A v125 plan made before the use-types layer: the
            // return-types key with the marker.
            let returns = return_types_newest_key(profile(name));
            assert_eq!(returns.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[2], returns);
            assert_eq!(keys[3], return_types_semantic_key(profile(name)));
            // A v125 plan made before the return-types layer: the names
            // key with the marker.
            let names = names_newest_key(profile(name));
            assert_eq!(names.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[4], names);
            assert_eq!(keys[5], names_semantic_key(profile(name)));
            // A v125 plan made before the names layer: the cast-types
            // key with the marker.
            let cast_types = cast_types_newest_key(profile(name));
            assert_eq!(
                cast_types.discovery.as_deref(),
                Some(STUB_PADDING_DISCOVERY)
            );
            assert_eq!(keys[6], cast_types);
            assert_eq!(keys[7], cast_types_semantic_key(profile(name)));
            // A v125 plan made before the cast-types layer: the array-types
            // key with the marker.
            let array = array_newest_key(profile(name));
            assert_eq!(array.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[8], array);
            assert_eq!(keys[9], array_semantic_key(profile(name)));
            // A v125 plan made before the array-types layer: the
            // callee-types key with the marker.
            let callee = callee_newest_key(profile(name));
            assert_eq!(callee.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[10], callee);
            assert_eq!(keys[11], callee_semantic_key(profile(name)));
            // A v125 plan made before the callee-types layer: the
            // propagated-types key with the marker; then one made before the
            // propagated-types layer: the
            // struct-types key with the marker, then ones made before the
            // struct-types, exact-casts, named-types, readable-declarations and readable-structure
            // layers, types inferred from use and the readable-text layer:
            // the casts, named, declarations, structure, inferred, readable and
            // typed keys with the marker; every other key after them is unmarked.
            let propagated = propagated_newest_key(profile(name));
            assert_eq!(
                propagated.discovery.as_deref(),
                Some(STUB_PADDING_DISCOVERY)
            );
            assert_eq!(keys[12], propagated);
            assert_eq!(keys[13], propagated_semantic_key(profile(name)));
            let structs = structs_newest_key(profile(name));
            assert_eq!(structs.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[14], structs);
            assert_eq!(keys[15], structs_semantic_key(profile(name)));
            let casts = casts_newest_key(profile(name));
            assert_eq!(casts.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[16], casts);
            assert_eq!(keys[17], casts_semantic_key(profile(name)));
            let named = named_newest_key(profile(name));
            assert_eq!(named.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[18], named);
            assert_eq!(keys[19], named_semantic_key(profile(name)));
            let declarations = declarations_newest_key(profile(name));
            assert_eq!(
                declarations.discovery.as_deref(),
                Some(STUB_PADDING_DISCOVERY)
            );
            assert_eq!(keys[20], declarations);
            assert_eq!(keys[21], declarations_semantic_key(profile(name)));
            let structure = structure_newest_key(profile(name));
            assert_eq!(structure.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[22], structure);
            assert_eq!(keys[23], structure_semantic_key(profile(name)));
            let inferred = inferred_newest_key(profile(name));
            assert_eq!(inferred.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[24], inferred);
            assert_eq!(keys[25], inferred_semantic_key(profile(name)));
            let readable = readable_newest_key(profile(name));
            assert_eq!(readable.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[26], readable);
            assert_eq!(keys[27], readable_semantic_key(profile(name)));
            let typed = typed_newest_key(profile(name));
            assert_eq!(typed.discovery.as_deref(), Some(STUB_PADDING_DISCOVERY));
            assert_eq!(keys[28], typed);
            assert_eq!(keys[29], typed_semantic_key(profile(name)));
            assert!(
                [
                    &keys[1], &keys[3], &keys[5], &keys[7], &keys[9], &keys[11], &keys[13],
                    &keys[15], &keys[17], &keys[19], &keys[21], &keys[23], &keys[25], &keys[27],
                ]
                .into_iter()
                .chain(&keys[29..])
                .all(|key| key.discovery.is_none())
            );
            // The key round-trips through a sealed plan's JSON.
            let stored: ProfileKey = serde_json::from_slice(&serde_json::to_vec(&newest)?)?;
            assert_eq!(stored, newest);
        }
        // Every other profile, v123 among them, keeps its keys and ids.
        for name in [
            PE_X64_RESOURCE_CALLS_SWEEP_PROFILE,
            PE_AARCH64_SWEEP_PROFILE,
            ELF_AARCH64_SYSTEM_SWEEP_PROFILE,
            MACHO_AARCH64_OBJC_MESSAGES_SWEEP_PROFILE,
            SWEEP_PROFILE,
        ] {
            assert_eq!(
                newest_key(profile(name)),
                latest_semantic_key(profile(name))
            );
        }
        // A key without the marker serializes exactly as before v125.
        let json = serde_json::to_string(&latest_semantic_key(profile(READABLE_SWEEP_PROFILE)))?;
        assert!(!json.contains("discovery"));
        Ok(())
    }

    #[test]
    fn v98_is_the_default_for_elf_x86_64_and_keeps_the_key_of_v91() -> Result<()> {
        let fixture = Fixture::build(62);
        let limits = DiscoveryLimits::default();
        let default = fixture.prepare();
        // New plans carry the v125 discovery marker over v126's latest key.
        assert_eq!(
            default.sweep_id,
            profile_id_for(
                limits,
                &newest_key(profile(ELF_X64_FLOAT_VALUES_SWEEP_PROFILE))
            )?
        );
        assert!(ELF_X64_FLOAT_VALUES_SWEEP_PROFILE.ends_with("+image-sweep-v126"));
        assert_eq!(
            newest_key(profile(ELF_X64_FLOAT_VALUES_SWEEP_PROFILE))
                .discovery
                .as_deref(),
            Some(STUB_PADDING_DISCOVERY)
        );
        assert!(READABLE_SWEEP_PROFILE.ends_with("+image-sweep-v98"));
        let runner = SweepRunner::open(&fixture.root, &fixture.binary_id, &default.sweep_id)?;
        assert!(runner.writable && runner.batched);
        assert!(matches!(
            runner.context.analysis_profile,
            AnalysisProfile::PreXbeKernelImports
        ));
        // v98 is v91's key with the readable twin of v91's dispatcher.
        let v91 = profile(PE_X64_VEX_EXTRACT_SWEEP_PROFILE);
        let v98 = profile(READABLE_SWEEP_PROFILE);
        let readable = semantic_profiles::profile(v98.semantic_profile).unwrap();
        assert!(readable.is_readable());
        assert_eq!(
            semantic_profiles::without_readable(readable).id,
            v91.semantic_profile
        );
        let mut expected = v91;
        expected.name = v98.name.clone();
        expected.semantic_profile = v98.semantic_profile;
        assert_eq!(v98, expected);
        // The graphs are v98's; the pseudocode is row 83's. v98 keeps its
        // key and its planned rows.
        let old = fixture.prepare_profile(READABLE_SWEEP_PROFILE);
        for id in [&old.sweep_id, &default.sweep_id] {
            assert_eq!(
                run_sweep_slice(&fixture.root, &fixture.binary_id, id, 8)?.pending,
                0
            );
        }
        let rows = |id: &str| -> Result<Vec<SweepResult>> {
            Ok(
                read_sweep_page(&fixture.root, &fixture.binary_id, id, 0, 8)?
                    .entries
                    .into_iter()
                    .filter_map(|entry| entry.result)
                    .collect(),
            )
        };
        let (old_rows, new_rows) = (rows(&old.sweep_id)?, rows(&default.sweep_id)?);
        assert_eq!(old_rows.len(), new_rows.len());
        for (old, new) in old_rows.iter().zip(&new_rows) {
            assert_eq!(old.graph_artifact_id, new.graph_artifact_id);
            assert_ne!(old.decompilation_artifact_id, new.decompilation_artifact_id);
            // Row 83 reports a floating-point value that reaches a return
            // without being shown (here the entry value of a bare return) or
            // a call argument it does not place; it never makes a row more
            // complete than v98 did.
            assert!(
                new.status == old.status
                    || (old.status == SweepResultStatus::Complete
                        && new.status == SweepResultStatus::Partial),
                "{:#x}: {:?} -> {:?}",
                old.address,
                old.status,
                new.status
            );
        }
        Ok(())
    }

    #[test]
    fn explicit_call_arguments_sweep_keeps_historical_pins() -> Result<()> {
        let fixture = Fixture::build(62);
        let archived = fixture.prepare_profile(READABLE_SWEEP_PROFILE);
        let current = fixture.prepare();
        assert_ne!(archived.sweep_id, current.sweep_id);
        assert_eq!(archived.candidate_count, current.candidate_count);
        let root = &fixture.root;
        let binary = &fixture.binary_id;
        let read = |id: &str| -> Result<(String, String, String)> {
            assert_eq!(run_sweep_slice(root, binary, id, 8)?.pending, 0);
            let row = read_sweep_page(root, binary, id, 0, 8)?
                .entries
                .into_iter()
                .find(|row| row.candidate.address == 0x1000)
                .and_then(|row| row.result)
                .context("missing sweep entry")?;
            let decomp = row
                .decompilation_artifact_id
                .context("missing pseudocode")?;
            let page = crate::decomp_store::read_decompilation_page(
                root,
                binary,
                row.address,
                &decomp,
                0,
                128,
            )?;
            let text = page
                .lines
                .iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            Ok((
                row.graph_artifact_id.context("missing graph")?,
                decomp,
                text,
            ))
        };
        let before = read(&archived.sweep_id)?;
        let after = read(&current.sweep_id)?;
        assert_eq!(before.0, after.0);
        assert_ne!(before.1, after.1);
        assert!(before.2.contains("sub_1007()"), "{}", before.2);
        assert!(after.2.contains("sub_1007(?)"), "{}", after.2);
        assert_eq!(read(&archived.sweep_id)?, before);
        assert_eq!(fixture.prepare().sweep_id, current.sweep_id);
        Ok(())
    }

    #[test]
    fn a_float_return_survives_in_the_durable_sweep_of_an_elf_x86_64_image() -> Result<()> {
        // cvtsi2sd xmm0, edi; ret: a System V AMD64 double return.
        let fixture = Fixture::build_with_code(62, &[0xf2, 0x0f, 0x2a, 0xc7, 0xc3]);
        let current = fixture.prepare();
        let archived = fixture.prepare_profile(READABLE_SWEEP_PROFILE);
        let read = |id: &str| -> Result<(SweepResultStatus, DecompilationStatus, String)> {
            assert_eq!(
                run_sweep_slice(&fixture.root, &fixture.binary_id, id, 8)?.pending,
                0
            );
            let row = read_sweep_page(&fixture.root, &fixture.binary_id, id, 0, 8)?
                .entries
                .into_iter()
                .find(|row| row.candidate.address == 0x1000)
                .and_then(|row| row.result)
                .context("missing sweep entry")?;
            let decomp = row
                .decompilation_artifact_id
                .context("missing pseudocode")?;
            let page = crate::decomp_store::read_decompilation_page(
                &fixture.root,
                &fixture.binary_id,
                row.address,
                &decomp,
                0,
                128,
            )?;
            let text = page
                .lines
                .iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            Ok((row.status, page.artifact.status, text))
        };
        let (old_status, old_decompilation, old_text) = read(&archived.sweep_id)?;
        assert_eq!(old_status, SweepResultStatus::Complete);
        assert_eq!(old_decompilation, DecompilationStatus::Complete);
        assert!(old_text.contains("void "), "{old_text}");
        assert!(!old_text.contains("/*double*/"), "{old_text}");
        let (new_status, new_decompilation, new_text) = read(&current.sweep_id)?;
        assert_eq!(new_status, SweepResultStatus::Complete);
        assert_eq!(new_decompilation, DecompilationStatus::Complete);
        assert!(new_text.contains("/*double*/"), "{new_text}");
        // The stored artifact, read again, is the one the sweep wrote.
        assert_eq!(
            read(&current.sweep_id)?,
            (new_status, new_decompilation, new_text)
        );
        Ok(())
    }

    #[test]
    fn v68_sealed_plan_keeps_its_key_and_resumes_with_the_same_artifacts() -> Result<()> {
        let fixture = Fixture::build(62);
        // v70, whose artifacts v68 shares; v98 renders the readable twin.
        let current = fixture.prepare_profile(SWEEP_PROFILE);
        let root = &fixture.root;
        let binary_id = &fixture.binary_id;
        let current_dir = sweep_dir(root, binary_id, &current.sweep_id)?;
        let original = fs::read(current_dir.join("manifest.json"))?;
        let mut plan: SealedPlan = serde_json::from_slice(sealed_body(&original)?.unwrap())?;
        let legacy_profile = profile(LEGACY_V68_SWEEP_PROFILE);
        let legacy = profile_id_for(plan.discovery.limits, &legacy_profile)?;
        // The default-limits v68 ID under prototype database 7f567d92. The
        // prior release's real iOS v68 plan had 613efcd9 under database
        // c12b3517: the key includes the database digest, so the database
        // change of 2026-12-06 moved it (docs/prototype-sources.md).
        assert_eq!(
            legacy,
            "98a9531933e17967a1436ebcb2a4b2df739cead4a02dd805e4f61f0c8193d324"
        );
        assert_ne!(legacy, current.sweep_id);
        plan.sweep_id = legacy.clone();
        plan.profile_version = LEGACY_V68_SWEEP_PROFILE.to_owned();
        plan.profile = legacy_profile;
        let legacy_dir = sweep_dir(root, binary_id, &legacy)?;
        fs::create_dir_all(legacy_dir.join("results"))?;
        fs::create_dir_all(legacy_dir.join("claims"))?;
        for entry in fs::read_dir(current_dir)? {
            let entry = entry?;
            if entry
                .file_name()
                .to_string_lossy()
                .starts_with("inventory-")
            {
                fs::copy(entry.path(), legacy_dir.join(entry.file_name()))?;
            }
        }
        let body = serde_json::to_vec(&plan)?;
        let mut bytes = format!("{:x}\n", Sha256::digest(&body)).into_bytes();
        bytes.extend(body);
        fs::write(legacy_dir.join("manifest.json"), &bytes)?;

        let runner = SweepRunner::open(root, binary_id, &legacy)?;
        assert!(runner.writable && runner.batched);
        assert!(matches!(
            runner.context.analysis_profile,
            AnalysisProfile::PreXbeKernelImports
        ));
        let inline_data = read_sweep_inline_data(root, binary_id, &legacy, 0, 2)?;
        assert!(inline_data.entries.is_empty() && inline_data.next_offset.is_none());
        let partial = run_sweep_slice(root, binary_id, &legacy, 1)?;
        assert_eq!(partial.pending, 1);
        assert!(
            serde_json::to_value(&partial)?
                .get("inferred_macho_data_count")
                .is_none()
        );
        assert_eq!(run_sweep_slice(root, binary_id, &legacy, 2)?.pending, 0);
        assert_eq!(
            run_sweep_slice(root, binary_id, &current.sweep_id, 2)?.pending,
            0
        );
        let old = read_sweep_page(root, binary_id, &legacy, 0, 2)?;
        let new = read_sweep_page(root, binary_id, &current.sweep_id, 0, 2)?;
        assert_eq!(
            serde_json::to_value(old.entries)?,
            serde_json::to_value(new.entries)?
        );
        assert_eq!(fs::read(legacy_dir.join("manifest.json"))?, bytes);
        Ok(())
    }

    /// Every file of a sealed plan is covered by a digest. The fixture's
    /// plan is small enough to flip one bit in every byte of both files.
    #[test]
    fn sealed_plan_detects_every_single_bit_change() {
        let fixture = Fixture::build(62);
        let initial = fixture.prepare();
        let (root, binary_id, sweep_id) = (&fixture.root, &fixture.binary_id, &initial.sweep_id);
        let directory = sweep_dir(root, binary_id, sweep_id).unwrap();
        let read = || -> Result<String> {
            let page = read_sweep_page(root, binary_id, sweep_id, 0, 2)?;
            let ranges = read_sweep_ranges(root, binary_id, sweep_id, 0, 2)?;
            let progress = sweep_progress(root, binary_id, sweep_id)?;
            let addresses = SweepRunner::open(root, binary_id, sweep_id)?.addresses;
            Ok(serde_json::to_string(&(page, ranges, progress, addresses))?)
        };
        let intact = read().unwrap();
        // The entry at 0x1000 calls 0x1007; 0x1006 is one INT3 of padding.
        assert!(intact.contains("\"address\":4096") && intact.contains("\"address\":4103"));
        assert!(intact.contains("\"start\":4102,\"end\":4103"));

        let mut files = Vec::new();
        for entry in fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if name == "manifest.json" || name.starts_with("inventory-") {
                files.push(path);
            }
        }
        assert_eq!(
            files.len(),
            2,
            "a sealed plan is a manifest and an inventory"
        );
        let mut flips = 0;
        for path in &files {
            let original = fs::read(path).unwrap();
            assert!(!original.is_empty());
            for offset in 0..original.len() {
                let mut damaged = original.clone();
                damaged[offset] ^= 1 << (offset % 8);
                fs::write(path, &damaged).unwrap();
                assert!(
                    read().is_err(),
                    "bit {} of byte {offset} of {} was not verified",
                    offset % 8,
                    path.display()
                );
                flips += 1;
            }
            // A longer or shorter file is not the sealed one either.
            for length in [original.len() - 1, original.len() + 1] {
                let mut damaged = original.clone();
                damaged.resize(length, b'0');
                fs::write(path, &damaged).unwrap();
                assert!(read().is_err(), "length {length} of {}", path.display());
            }
            fs::write(path, &original).unwrap();
            assert_eq!(read().unwrap(), intact);
        }
        assert!(flips > 500, "only {flips} bytes were covered");
    }

    #[test]
    fn sealed_plan_pages_a_chunked_inventory() {
        // 1,300 candidates span three candidate chunks of 512, and 5,000
        // ranges span two range chunks of 4,096. Every page boundary case
        // is compared with the vectors the inventory was written from.
        let fixture = Fixture::build(62);
        let directory = fixture.root.join("inventory");
        fs::create_dir(&directory).unwrap();
        let candidates: Vec<_> = (0..1300_u64)
            .map(|index| FunctionCandidate {
                address: 0x1000 + index * 16,
                arm_mode: (index % 3 == 1).then_some(ArmMode::Thumb),
                code_architecture: None,
                name: (index % 7 == 0).then(|| format!("function_{index}")),
                confidence: crate::discovery::CandidateConfidence::Inferred,
                evidence: vec![crate::discovery::CandidateEvidence::DirectCall { source: index }],
                extent: None,
            })
            .collect();
        let ranges: Vec<_> = (0..5000_u64)
            .map(|index| ExecutableRange {
                start: index * 32,
                end: index * 32 + 1 + index % 5,
            })
            .collect();
        let index = inventory::write(
            &directory,
            &candidates,
            &ranges,
            &directory.join("staging.tmp"),
        )
        .unwrap();
        index.validate(MAX_CANDIDATES).unwrap();
        assert_eq!(index.candidate_count, 1300);
        assert_eq!(index.range_count, 5000);
        // Ranges are 1, 2, 3, 4, 5 bytes long in turn: 1,000 of each.
        assert_eq!(index.unexplored_bytes, 1000 * (1 + 2 + 3 + 4 + 5));
        for range in [0..0, 0..1, 511..513, 1023..1025, 1299..1300, 0..1300] {
            assert_eq!(
                index
                    .candidates(&fixture.root, &directory, range.clone())
                    .unwrap(),
                candidates[range.clone()]
            );
            let expected: Vec<_> = candidates[range.clone()]
                .iter()
                .map(|row| (row.address, row.arm_mode))
                .collect();
            assert_eq!(
                index.addresses(&fixture.root, &directory, range).unwrap(),
                expected
            );
        }
        for range in [0..0, 4095..4097, 4999..5000, 0..5000] {
            assert_eq!(
                index
                    .ranges(&fixture.root, &directory, range.clone())
                    .unwrap(),
                ranges[range]
            );
        }
        assert!(
            index
                .candidates(&fixture.root, &directory, 1299..1301)
                .is_err()
        );
        assert!(index.ranges(&fixture.root, &directory, 5000..5001).is_err());
        assert!(index.validate(1299).is_err());
    }

    #[test]
    fn paged_inventory_checks_current_manifest_bytes_after_warming() {
        let fixture = Fixture::build(62);
        let initial = fixture.prepare();
        // An unsealed plan carries no digest: its readers return whatever a
        // well-formed manifest holds, as they did when v45 wrote it.
        let legacy = legacy_plan(&fixture, &initial.sweep_id, LEGACY_V45_SWEEP_PROFILE);
        let (root, binary_id, sweep_id) = (&fixture.root, &fixture.binary_id, &legacy);
        let path = sweep_dir(root, binary_id, sweep_id)
            .unwrap()
            .join("manifest.json");
        let original = fs::read(&path).unwrap();
        let page = || read_sweep_page(root, binary_id, sweep_id, 0, 1);
        let ranges = || read_sweep_ranges(root, binary_id, sweep_id, 0, 1);
        let before = page().unwrap();
        let original_ranges = ranges().unwrap().ranges;

        let mut changed: Manifest = serde_json::from_slice(&original).unwrap();
        changed.discovery.candidates[0].name = Some("changed fixture name".to_owned());
        changed.discovery.unexplored_ranges.clear();
        fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert_eq!(
            page().unwrap().entries[0].candidate.name.as_deref(),
            Some("changed fixture name")
        );
        assert!(ranges().unwrap().ranges.is_empty());

        changed.binary_id.replace_range(..1, "!");
        fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(page().is_err());
        assert!(ranges().is_err());

        fs::remove_file(&path).unwrap();
        assert!(page().is_err());
        assert!(ranges().is_err());

        fs::write(&path, original).unwrap();
        assert_eq!(
            page().unwrap().entries[0].candidate,
            before.entries[0].candidate
        );
        assert_eq!(ranges().unwrap().ranges, original_ranges);
    }

    #[test]
    fn concurrent_slices_publish_one_result_per_candidate() {
        let fixture = Fixture::build(62);
        let initial = fixture.prepare();
        let (root, binary_id, sweep_id) = (&fixture.root, &fixture.binary_id, &initial.sweep_id);
        let runner = SweepRunner::open(root, binary_id, sweep_id).unwrap();
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let run = || {
                barrier.wait();
                runner
                    .run(1, || Image::open(&open_snapshot(root, binary_id)?))
                    .unwrap()
            };
            let first = scope.spawn(run);
            assert_eq!(run().processed_this_call, Some(1));
            assert_eq!(first.join().unwrap().processed_this_call, Some(1));
        });
        let progress = sweep_progress(root, binary_id, sweep_id).unwrap();
        assert_eq!(progress.pending, 0);
        assert_eq!(progress.complete + progress.partial, 2);
    }

    #[test]
    fn a_claim_chunk_held_exclusively_elsewhere_blocks_its_candidates() {
        let fixture = Fixture::build(62);
        let initial = fixture.prepare();
        let (root, binary_id, sweep_id) = (&fixture.root, &fixture.binary_id, &initial.sweep_id);
        let directory = sweep_dir(root, binary_id, sweep_id).unwrap();
        let chunk = open_lock(&directory.join("claims/chunk-0.lock")).unwrap();
        chunk.lock().unwrap();
        let runner = SweepRunner::open(root, binary_id, sweep_id).unwrap();
        let blocked = runner
            .run(2, || panic!("no candidate of a held chunk is claimed"))
            .unwrap();
        assert_eq!(blocked.processed_this_call, Some(0));
        assert_eq!(blocked.pending, 2);
        // A claim file of its own does not make a candidate claimable.
        assert!(!directory.join("claims/0.lock").exists());
        drop(chunk);
        let done = runner
            .run(2, || Image::open(&open_snapshot(root, binary_id)?))
            .unwrap();
        assert_eq!(done.processed_this_call, Some(2));
        assert_eq!(done.pending, 0);
        assert!(!directory.join("claims/chunk-0.lock").exists());
    }

    #[test]
    fn local_reservations_skip_disk_claims_and_release_on_failed_work() -> Result<()> {
        let fixture = Fixture::build(62);
        let initial = fixture.prepare();
        let runner = SweepRunner::open(&fixture.root, &fixture.binary_id, &initial.sweep_id)?;
        let snapshot = open_snapshot(&fixture.root, &fixture.binary_id)?;
        let claims = runner.directory.join("claims");
        let reservation = runner.reserve_batch(&mut 0, &[None, None], 1);
        assert_eq!(reservation[0].index, 0);

        let progress = runner.run_with_snapshot(1, &snapshot)?;
        assert_eq!(progress.processed_this_call, Some(1));
        assert_eq!(progress.pending, 1);
        assert!(!claims.join("0.lock").exists());
        // The disk claim of the published candidate is removed with its row.
        assert!(!claims.join("1.lock").exists());
        assert!(
            read_sweep_page(&fixture.root, &fixture.binary_id, &initial.sweep_id, 1, 1)?.entries[0]
                .result
                .is_some()
        );
        drop(reservation);

        assert!(
            runner
                .run(1, || anyhow::bail!("fixture image open failed"))
                .is_err()
        );
        // The failed slice held candidate 0 in an exclusive chunk, without
        // a file of its own, and released the chunk with it unpublished.
        assert!(!claims.join("0.lock").exists());
        assert!(claims.join("chunk-0.lock").is_file());
        let chunk = open_lock(&claims.join("chunk-0.lock"))?;
        assert!(chunk.try_lock().is_ok());
        drop(chunk);
        let progress = runner.run_with_snapshot(1, &snapshot)?;
        assert_eq!(progress.processed_this_call, Some(1));
        assert_eq!(progress.pending, 0);
        // Every candidate of the chunk is published: no claim file is left.
        assert!(!claims.join("chunk-0.lock").exists());
        assert!(!claims.join("0.lock").exists());
        Ok(())
    }

    #[test]
    fn publishes_multiple_claims_as_one_batch_and_releases_failed_attempts() {
        let fixture = Fixture::build(62);
        let prepared = fixture.prepare();
        let (root, binary_id, sweep_id) = (&fixture.root, &fixture.binary_id, &prepared.sweep_id);
        let runner = SweepRunner::open(root, binary_id, sweep_id).unwrap();
        let directory = sweep_dir(root, binary_id, sweep_id)
            .unwrap()
            .join("results");
        assert!(
            runner
                .run(2, || anyhow::bail!("fixture image open failed"))
                .is_err()
        );
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        assert_eq!(runner.progress().unwrap().pending, 2);
        let progress = runner
            .run(2, || Image::open(&open_snapshot(root, binary_id)?))
            .unwrap();
        assert_eq!(progress.processed_this_call, Some(2));
        assert_eq!(progress.pending, 0);
        let files = fs::read_dir(&directory)
            .unwrap()
            .collect::<std::io::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(files.len(), 1);
        // A sealed-plan sweep stores its batch as compact rows, deflated.
        assert_eq!(files[0].path().extension().unwrap(), "cbatch");
        for offset in 0..2 {
            let page = read_sweep_page(root, binary_id, sweep_id, offset, 1).unwrap();
            assert!(
                page.entries[0]
                    .result
                    .as_ref()
                    .unwrap()
                    .decompilation_artifact_id
                    .is_some()
            );
        }
        let (progress, pins) = pinned_graphs(root, binary_id, sweep_id).unwrap();
        assert_eq!(pins.len(), 2);
        assert!(pins[0].address < pins[1].address);
        assert_eq!(progress.pending, 0);
    }

    #[test]
    fn failed_semantic_publication_preserves_the_graph_pin() -> Result<()> {
        let reference = Fixture::build(62);
        let initial = reference.prepare();
        run_sweep_slice(&reference.root, &reference.binary_id, &initial.sweep_id, 1)?;
        let reference_page = read_sweep_page(
            &reference.root,
            &reference.binary_id,
            &initial.sweep_id,
            0,
            1,
        )?;
        let expected = reference_page.entries[0].result.as_ref().unwrap();
        let graph_id = expected.graph_artifact_id.as_deref().unwrap();
        let semantic_id = expected.decompilation_artifact_id.as_deref().unwrap();

        let fixture = Fixture::build(62);
        let plan = fixture.prepare();
        let directory =
            crate::store::function_dir(&fixture.root, &fixture.binary_id, expected.address)?;
        crate::store::private_directory_builder(true).create(&directory)?;
        let collision = directory.join(format!("decompilation-{semantic_id}.pack"));
        let mut collision_file = crate::store::private_file_options().open(&collision)?;
        collision_file.write_all(b"damaged pack")?;
        drop(collision_file);

        let progress = run_sweep_slice(&fixture.root, &fixture.binary_id, &plan.sweep_id, 1)?;
        assert_eq!(progress.failed, 1);
        let page = read_sweep_page(&fixture.root, &fixture.binary_id, &plan.sweep_id, 0, 1)?;
        let failed = page.entries[0].result.as_ref().unwrap();
        assert_eq!(failed.status, SweepResultStatus::Failed);
        assert_eq!(failed.graph_status, expected.graph_status);
        assert_eq!(failed.graph_artifact_id.as_deref(), Some(graph_id));
        assert!(failed.decompilation_artifact_id.is_none());
        let first_error = failed.error.as_deref().context("failed row has no error")?;
        assert!(
            first_error.contains("semantic pack footer is truncated"),
            "unexpected semantic publication failure: {first_error}"
        );
        let graph = crate::store::read_function_page_artifact(
            &fixture.root,
            &fixture.binary_id,
            failed.address,
            0,
            1,
            Some(graph_id),
        )?;
        assert_eq!(graph.artifact_id, graph_id);
        assert!(
            cached_decompilation_for_schema(
                &fixture.root,
                &fixture.binary_id,
                failed.address,
                graph_id,
                IR_SCHEMA_VERSION,
            )?
            .is_none()
        );

        fs::remove_file(collision)?;
        let image = Image::open(&open_snapshot(&fixture.root, &fixture.binary_id)?)?;
        let runner = SweepRunner::open(&fixture.root, &fixture.binary_id, &plan.sweep_id)?;
        let outcome = analyze_candidate(
            &runner.context,
            &image,
            0,
            (failed.address, None),
            &|| false,
            None,
            None,
            None,
        );
        let CandidateOutcome::Row(retried) = outcome else {
            anyhow::bail!("the repaired candidate must produce a result row");
        };
        assert_eq!(
            retried.status, expected.status,
            "initial error: {:?}; retry error: {:?}",
            failed.error, retried.error
        );
        assert_eq!(
            retried.decompilation_artifact_id.as_deref(),
            Some(semantic_id)
        );
        Ok(())
    }

    /// A result must not pin a pack whose name may not be durable. A batch
    /// container's writer syncs the container before linking its name, and
    /// may be killed before it syncs the directory. Publishing a pack file
    /// syncs the function directory only, so a result that pairs a new pack
    /// file with a graph reused from a container must sync the container
    /// directory as well.
    #[test]
    fn a_pack_file_result_syncs_the_container_of_a_graph_it_reuses() -> Result<()> {
        let fixture = Fixture::build(62);
        let plan = fixture.prepare();
        let image = Image::open(&open_snapshot(&fixture.root, &fixture.binary_id)?)?;
        let runner = SweepRunner::open(&fixture.root, &fixture.binary_id, &plan.sweep_id)?;
        let candidate = runner.addresses[0];

        // A container that holds the candidate's graph and no decompilation.
        let mut packs = StagedPacks::new();
        let staged = analyze_candidate(
            &runner.context,
            &image,
            0,
            candidate,
            &|| false,
            Some(&mut packs),
            None,
            None,
        );
        let CandidateOutcome::Row(staged) = staged else {
            anyhow::bail!("the candidate must produce a result row");
        };
        assert_eq!(packs.len(), 2);
        let mut container = batch_pack::BatchWriter::new(&fixture.root, &fixture.binary_id)?;
        for pack in packs {
            if pack.kind() == batch_pack::Kind::Graph {
                container.append(pack)?;
            }
        }
        container.commit()?.context("the graph container")?;
        drop(container);
        let containers = batch_pack::directory(&fixture.root, &fixture.binary_id)?;

        // The same candidate in the pack-file layout: the graph is reused
        // from the container and the decompilation becomes a pack file.
        crate::store::SYNCED_DIRECTORIES.with(|recorded| *recorded.borrow_mut() = Some(Vec::new()));
        let outcome = analyze_candidate(
            &runner.context,
            &image,
            0,
            candidate,
            &|| false,
            None,
            None,
            None,
        );
        let synced = crate::store::SYNCED_DIRECTORIES
            .with(|recorded| recorded.borrow_mut().take())
            .context("recorded directory syncs")?;
        let CandidateOutcome::Row(row) = outcome else {
            anyhow::bail!("the candidate must produce a result row");
        };
        assert_eq!(row.graph_artifact_id, staged.graph_artifact_id);
        assert_eq!(
            row.decompilation_artifact_id,
            staged.decompilation_artifact_id
        );
        let function = function_dir(&fixture.root, &fixture.binary_id, candidate.0)?;
        let graph = row.graph_artifact_id.as_deref().context("graph pin")?;
        let semantic = row
            .decompilation_artifact_id
            .as_deref()
            .context("semantic pin")?;
        assert!(!function.join(format!("manifest-{graph}.pack")).exists());
        assert!(
            function
                .join(format!("decompilation-{semantic}.pack"))
                .is_file()
        );
        assert!(
            synced.contains(&containers),
            "the container directory was not synced: {synced:?}"
        );
        Ok(())
    }

    #[test]
    fn function_lookup_does_not_read_unrequested_result_batches() -> Result<()> {
        let fixture = Fixture::build(62);
        let sweep_id = fixture.prepare().sweep_id;
        let root = &fixture.root;
        let binary_id = &fixture.binary_id;
        let results = sweep_dir(root, binary_id, &sweep_id)?.join("results");

        let first = run_sweep_slice(root, binary_id, &sweep_id, 1)?;
        assert_eq!(first.pending, 1);
        let first_batch = fs::read_dir(&results)?.next().unwrap()?.path();
        let done = run_sweep_slice(root, binary_id, &sweep_id, 1)?;
        assert_eq!(done.pending, 0);
        let batches = fs::read_dir(&results)?.collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(batches.len(), 2);
        let second_batch = batches
            .into_iter()
            .map(|entry| entry.path())
            .find(|path| *path != first_batch)
            .unwrap();
        fs::write(second_batch, b"damaged result batch")?;

        let page = |offset| {
            crate::lookup::find_functions(
                root,
                binary_id,
                &sweep_id,
                &crate::lookup::FunctionQuery::default(),
                offset,
                1,
                1,
            )
        };
        let first_page = page(0)?;
        assert_eq!(first_page.total, 2);
        assert_eq!(first_page.sweep.pending, 0);
        assert_eq!(first_page.functions[0].address, 0x1000);
        assert!(first_page.functions[0].graph_artifact_id.is_some());
        assert_eq!(
            crate::catalog::best_native_sweep(root, binary_id)?.as_deref(),
            Some(sweep_id.as_str()),
        );
        assert!(page(1).is_err());
        assert!(sweep_progress(root, binary_id, &sweep_id).is_err());
        Ok(())
    }

    #[test]
    fn resumes_v12_sweeps_using_individual_results() {
        let fixture = Fixture::build(62);
        let current = fixture.prepare();
        let (_, manifest) =
            open_sweep(&fixture.root, &fixture.binary_id, &current.sweep_id).unwrap();
        let profile = profile(LEGACY_V12_SWEEP_PROFILE);
        let id = profile_id_for(manifest.discovery.limits, &profile).unwrap();
        assert_ne!(id, current.sweep_id);
        let dir = sweep_dir(&fixture.root, &fixture.binary_id, &id).unwrap();
        fs::create_dir_all(dir.join("results")).unwrap();
        fs::create_dir_all(dir.join("claims")).unwrap();
        publish_json(
            &dir.join("manifest.json"),
            &Manifest {
                sweep_id: id.clone(),
                profile_version: Some(LEGACY_V12_SWEEP_PROFILE.to_owned()),
                profile: Some(profile),
                ..manifest
            },
            MAX_MANIFEST_BYTES,
        )
        .unwrap();
        let progress = run_sweep_slice(&fixture.root, &fixture.binary_id, &id, 2).unwrap();
        assert_eq!(progress.pending, 0);
        assert_eq!(progress.processed_this_call, Some(2));
        let files = fs::read_dir(dir.join("results"))
            .unwrap()
            .collect::<std::io::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(files.len(), 2);
        assert!(
            files
                .iter()
                .all(|entry| entry.path().extension().unwrap() == "json")
        );
        let (_, pins) = pinned_graphs(&fixture.root, &fixture.binary_id, &id).unwrap();
        assert_eq!(pins.len(), 2);
    }

    #[test]
    fn preserves_unsupported_coverage_and_checks_bounds() {
        // EM_S390: an architecture zword does not decode (RISC-V, e_machine
        // 243, is decoded from sweep profile v95 on, SPARC from v107).
        let fixture = Fixture::build(22);
        let initial = fixture.prepare();
        let (root, binary_id, sweep_id) = (&fixture.root, &fixture.binary_id, &initial.sweep_id);
        assert_eq!(initial.status, SweepStatus::Unsupported);
        assert_eq!(initial.unexplored_bytes, 8);
        assert_eq!(
            run_sweep_slice(root, binary_id, sweep_id, 1)
                .unwrap()
                .status,
            SweepStatus::Unsupported
        );
        assert!(run_sweep_slice(root, binary_id, sweep_id, 0).is_err());
        assert!(read_sweep_page(root, binary_id, sweep_id, 1, 1).is_err());
        assert!(sweep_progress(root, "../invalid", sweep_id).is_err());
    }

    #[test]
    fn legacy_profile_is_readable_but_cannot_mix_new_semantics() {
        let fixture = Fixture::build(62);
        let limits = DiscoveryLimits::default();
        let sweep_id = legacy_profile_id(limits).unwrap();
        let directory = sweep_dir(&fixture.root, &fixture.binary_id, &sweep_id).unwrap();
        fs::create_dir_all(directory.join("results")).unwrap();
        fs::create_dir_all(directory.join("claims")).unwrap();
        let snapshot = open_snapshot(&fixture.root, &fixture.binary_id).unwrap();
        let discovery = discover(&Image::open(&snapshot).unwrap(), limits);
        let legacy = Manifest {
            binary_id: fixture.binary_id.clone(),
            sweep_id: sweep_id.clone(),
            profile_version: None,
            profile: None,
            discovery: discovery.clone(),
            inventory: None,
        };
        publish_json(
            &directory.join("manifest.json"),
            &legacy,
            MAX_MANIFEST_BYTES,
        )
        .unwrap();
        assert_eq!(
            sweep_progress(&fixture.root, &fixture.binary_id, &sweep_id)
                .unwrap()
                .pending,
            2
        );
        assert!(run_sweep_slice(&fixture.root, &fixture.binary_id, &sweep_id, 1).is_err());
        assert_eq!(
            read_sweep_page(&fixture.root, &fixture.binary_id, &sweep_id, 0, 1)
                .unwrap()
                .entries
                .len(),
            1
        );
        assert_ne!(profile_id(limits).unwrap(), sweep_id);

        let v2_id = legacy_v2_profile_id(limits).unwrap();
        let v2_dir = sweep_dir(&fixture.root, &fixture.binary_id, &v2_id).unwrap();
        fs::create_dir_all(v2_dir.join("results")).unwrap();
        fs::create_dir_all(v2_dir.join("claims")).unwrap();
        publish_json(
            &v2_dir.join("manifest.json"),
            &Manifest {
                binary_id: fixture.binary_id.clone(),
                sweep_id: v2_id.clone(),
                profile_version: Some(LEGACY_V2_SWEEP_PROFILE.to_owned()),
                profile: None,
                discovery: discovery.clone(),
                inventory: None,
            },
            MAX_MANIFEST_BYTES,
        )
        .unwrap();
        assert_eq!(
            sweep_progress(&fixture.root, &fixture.binary_id, &v2_id)
                .unwrap()
                .pending,
            2
        );
        assert!(run_sweep_slice(&fixture.root, &fixture.binary_id, &v2_id, 1).is_err());

        let mut v4_profile = current_profile();
        v4_profile.name = LEGACY_V4_SWEEP_PROFILE.to_owned();
        let v4_id = profile_id_for(limits, &v4_profile).unwrap();
        assert_ne!(profile_id(limits).unwrap(), v4_id);
        let v4_dir = sweep_dir(&fixture.root, &fixture.binary_id, &v4_id).unwrap();
        fs::create_dir_all(v4_dir.join("results")).unwrap();
        publish_json(
            &v4_dir.join("manifest.json"),
            &Manifest {
                binary_id: fixture.binary_id.clone(),
                sweep_id: v4_id.clone(),
                profile_version: Some(LEGACY_V4_SWEEP_PROFILE.to_owned()),
                profile: Some(v4_profile),
                discovery,
                inventory: None,
            },
            MAX_MANIFEST_BYTES,
        )
        .unwrap();
        assert_eq!(
            sweep_progress(&fixture.root, &fixture.binary_id, &v4_id)
                .unwrap()
                .pending,
            2
        );
        assert_eq!(
            read_sweep_page(&fixture.root, &fixture.binary_id, &v4_id, 0, 1)
                .unwrap()
                .entries[0]
                .candidate
                .address,
            0x1000
        );
        let error = run_sweep_slice(&fixture.root, &fixture.binary_id, &v4_id, 1).unwrap_err();
        assert!(error.to_string().contains("legacy sweep is read-only"));
    }

    #[test]
    fn v47_is_the_default_and_a_v45_sweep_resumes_with_its_own_artifacts() {
        let schemas = |profile: &ProfileKey| {
            (
                profile.semantic_profile,
                profile.ir_schema_version,
                profile.ssa_schema_version,
                profile.decompilation_schema_version,
            )
        };
        // Shipped profiles keep the keys their sweep IDs are derived from.
        let v45 = profile(LEGACY_V45_SWEEP_PROFILE);
        assert_eq!(schemas(&v45), (35, 32, 8, 10));
        assert_eq!(schemas(&profile(LEGACY_V44_SWEEP_PROFILE)), (34, 31, 8, 10));
        assert_eq!(schemas(&profile(LEGACY_V18_SWEEP_PROFILE)), (11, 8, 8, 10));
        assert_eq!(schemas(&profile(LEGACY_V12_SWEEP_PROFILE)), (10, 7, 8, 10));
        assert!(v45.name.ends_with("+image-sweep-v45"));
        // The new graph recovery keeps the v47 and v48 semantic profile.
        let v47 = profile(LEGACY_V47_SWEEP_PROFILE);
        let v48 = profile(LEGACY_V48_SWEEP_PROFILE);
        let v49 = profile(LEGACY_V49_SWEEP_PROFILE);
        let v50 = profile(LEGACY_V50_SWEEP_PROFILE);
        let v51 = profile(LEGACY_V51_SWEEP_PROFILE);
        let v52 = profile(LEGACY_V52_SWEEP_PROFILE);
        let v53 = profile(LEGACY_V53_SWEEP_PROFILE);
        let v54 = profile(LEGACY_V54_SWEEP_PROFILE);
        let v55 = profile(LEGACY_V55_SWEEP_PROFILE);
        let v56 = profile(LEGACY_V56_SWEEP_PROFILE);
        let v57 = profile(LEGACY_V57_SWEEP_PROFILE);
        let v58 = profile(LEGACY_V58_SWEEP_PROFILE);
        let v59 = profile(LEGACY_V59_SWEEP_PROFILE);
        let v60 = profile(LEGACY_V60_SWEEP_PROFILE);
        let v61 = profile(LEGACY_V61_SWEEP_PROFILE);
        let v62 = profile(LEGACY_V62_SWEEP_PROFILE);
        let v63 = profile(LEGACY_V63_SWEEP_PROFILE);
        let v64 = profile(LEGACY_V64_SWEEP_PROFILE);
        let v65 = profile(LEGACY_V65_SWEEP_PROFILE);
        let v66 = profile(LEGACY_V66_SWEEP_PROFILE);
        let v67 = profile(LEGACY_V67_SWEEP_PROFILE);
        let v68 = profile(LEGACY_V68_SWEEP_PROFILE);
        assert_eq!(schemas(&v47), (36, 33, 9, 11));
        assert_eq!(schemas(&v48), schemas(&v47));
        assert_eq!(schemas(&v49), schemas(&v48));
        assert_eq!(schemas(&v50), schemas(&v49));
        assert_eq!(schemas(&v51), schemas(&v50));
        assert_eq!(schemas(&v52), (37, 34, 9, 11));
        assert_eq!(schemas(&v53), (38, 35, 9, 11));
        assert_eq!(schemas(&v54), (39, 36, 9, 11));
        assert_eq!(schemas(&v55), schemas(&v54));
        assert_eq!(schemas(&v56), schemas(&v55));
        assert_eq!(schemas(&v57), schemas(&v56));
        assert_eq!(schemas(&v58), schemas(&v57));
        assert_eq!(schemas(&v59), schemas(&v58));
        assert_eq!(schemas(&v60), schemas(&v59));
        assert_eq!(schemas(&v61), schemas(&v60));
        assert_eq!(schemas(&v62), schemas(&v61));
        assert_eq!(schemas(&v63), (40, 36, 9, 11));
        assert_eq!(schemas(&v64), schemas(&v63));
        assert_eq!(schemas(&v65), (41, 37, 9, 11));
        assert_eq!(schemas(&v66), (43, 37, 9, 11));
        assert_eq!(schemas(&v67), (45, 37, 9, 11));
        assert_eq!(schemas(&v68), (47, 37, 9, 11));
        assert_eq!(
            v68.large_pe_x64_function_limits,
            v67.large_pe_x64_function_limits
        );
        // The v67 ID with default limits under prototype database 7f567d92
        // (the memory release emitted 0d8167ac under database c12b3517; see
        // docs/prototype-sources.md).
        assert_eq!(
            profile_id_for(DiscoveryLimits::default(), &v67).unwrap(),
            "e28ef21bda729ad04db841245c4b9d979449bb4d622fd3ec6e6d8b9c0edfbbb0",
        );
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v67).unwrap(),
            profile_id_for(DiscoveryLimits::default(), &v68).unwrap(),
        );
        assert_eq!(
            v67.large_pe_x64_function_limits,
            v66.large_pe_x64_function_limits
        );
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v66).unwrap(),
            profile_id_for(DiscoveryLimits::default(), &v67).unwrap(),
        );
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v65).unwrap(),
            profile_id_for(DiscoveryLimits::default(), &v66).unwrap(),
        );
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v64).unwrap(),
            profile_id_for(DiscoveryLimits::default(), &v65).unwrap(),
        );
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v62).unwrap(),
            profile_id_for(DiscoveryLimits::default(), &v63).unwrap(),
        );
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v63).unwrap(),
            profile_id_for(DiscoveryLimits::default(), &v64).unwrap(),
        );
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v61).unwrap(),
            profile_id_for(DiscoveryLimits::default(), &v62).unwrap(),
        );
        assert!(v54.large_pe_x64_function_limits.is_none());
        assert_eq!(
            v55.large_pe_x64_function_limits,
            Some(LARGE_PE_X64_FUNCTION_LIMITS)
        );
        assert_eq!(
            v56.large_pe_x64_function_limits,
            v55.large_pe_x64_function_limits
        );
        assert_eq!(
            v57.large_pe_x64_function_limits,
            v56.large_pe_x64_function_limits
        );
        assert_ne!(
            profile_id_for(DiscoveryLimits::default(), &v54).unwrap(),
            profile_id_for(DiscoveryLimits::default(), &v55).unwrap(),
        );
        assert_eq!(v47.callee_sources, v48.callee_sources);
        assert_eq!(v48.callee_sources, v49.callee_sources);
        assert_eq!(v49.callee_sources, v50.callee_sources);
        assert_eq!(v50.callee_sources, v51.callee_sources);
        assert!(v47.name.ends_with("+image-sweep-v47"));
        assert!(v48.name.ends_with("+image-sweep-v48"));
        assert!(v49.name.ends_with("+image-sweep-v49"));
        assert!(v50.name.ends_with("+image-sweep-v50"));
        assert!(v51.name.ends_with("+image-sweep-v51"));
        assert!(v52.name.ends_with("+image-sweep-v52"));
        assert!(is_sealed_profile(LEGACY_V51_SWEEP_PROFILE));
        assert!(is_sealed_profile(LEGACY_V50_SWEEP_PROFILE));
        assert!(is_sealed_profile(LEGACY_V49_SWEEP_PROFILE));
        let limits = DiscoveryLimits::default();
        let id = profile_id_for(limits, &v45).unwrap();
        assert_ne!(
            profile_id(limits).unwrap(),
            profile_id_for(limits, &v47).unwrap()
        );
        assert_ne!(
            profile_id(limits).unwrap(),
            profile_id_for(limits, &v48).unwrap()
        );
        assert_ne!(id, profile_id(limits).unwrap());
        assert_eq!(semantic_profile_of(Some(&v47)).id, 36);
        assert_eq!(semantic_profile_of(Some(&v45)).id, 35);
        assert_eq!(
            semantic_profile_of(Some(&profile(LEGACY_V44_SWEEP_PROFILE))).id,
            34
        );
        assert_eq!(semantic_profile_of(None).id, 10);
        // v46 is the sealed discovery profile with the legacy semantic
        // profile of IR schema 32.
        assert_eq!(
            semantic_profile_of(Some(&profile(LEGACY_V46_SWEEP_PROFILE))).id,
            35
        );
        assert!(is_sealed_profile(LEGACY_V46_SWEEP_PROFILE));
        assert!(is_sealed_profile(LEGACY_V47_SWEEP_PROFILE));
        assert!(is_sealed_profile(LEGACY_V48_SWEEP_PROFILE));
        assert!(is_sealed_profile(LEGACY_V66_SWEEP_PROFILE));
        assert!(is_sealed_profile(LEGACY_V67_SWEEP_PROFILE));
        assert!(is_sealed_profile(LEGACY_V68_SWEEP_PROFILE));
        assert!(is_sealed_profile(SWEEP_PROFILE));
        assert!(is_sealed_profile(MACHO_EARLY_STACK_FAILURE_SWEEP_PROFILE));
        let early = profile(MACHO_EARLY_STACK_FAILURE_SWEEP_PROFILE);
        let mut old = current_profile();
        assert_ne!(early.name, old.name);
        assert_eq!(
            semantic_profile_of(Some(&early)).id,
            semantic_profile_of(Some(&old)).id
        );
        old.name.clone_from(&early.name);
        assert_eq!(early, old);
        assert!(!is_sealed_profile(LEGACY_V45_SWEEP_PROFILE));

        // A sweep stored under v45 resumes and saves legacy artifacts,
        // beside the default profile's artifacts for the same graphs.
        let fixture = Fixture::build(62);
        let snapshot = open_snapshot(&fixture.root, &fixture.binary_id).unwrap();
        let discovery = discover(&Image::open(&snapshot).unwrap(), limits);
        let directory = sweep_dir(&fixture.root, &fixture.binary_id, &id).unwrap();
        crate::store::private_directory_builder(true)
            .create(directory.join("results"))
            .unwrap();
        crate::store::private_directory_builder(true)
            .create(directory.join("claims"))
            .unwrap();
        publish_json(
            &directory.join("manifest.json"),
            &Manifest {
                binary_id: fixture.binary_id.clone(),
                sweep_id: id.clone(),
                profile_version: Some(LEGACY_V45_SWEEP_PROFILE.to_owned()),
                profile: Some(v45),
                discovery,
                inventory: None,
            },
            MAX_MANIFEST_BYTES,
        )
        .unwrap();
        let progress = run_sweep_slice(&fixture.root, &fixture.binary_id, &id, 2).unwrap();
        assert_eq!((progress.pending, progress.failed), (0, 0));
        // A legacy sweep has one status axis.
        let legacy_progress = sweep_progress(&fixture.root, &fixture.binary_id, &id).unwrap();
        assert_eq!(legacy_progress.complete_zero_assumptions, None);
        assert_eq!(legacy_progress.complete_under_assumptions, None);
        // v70, the ELF x86-64 default before v98: its native artifacts are
        // the plain native profile's.
        let default = fixture.prepare_profile(SWEEP_PROFILE);
        assert_ne!(default.sweep_id, id);
        let progress =
            run_sweep_slice(&fixture.root, &fixture.binary_id, &default.sweep_id, 2).unwrap();
        assert_eq!(progress.pending, 0);
        // A native sweep reports both: complete without any assumption,
        // and complete under the assumptions its artifacts list.
        let native_progress =
            sweep_progress(&fixture.root, &fixture.binary_id, &default.sweep_id).unwrap();
        let (zero, under) = (
            native_progress.complete_zero_assumptions.unwrap(),
            native_progress.complete_under_assumptions.unwrap(),
        );
        assert_eq!(zero + under, native_progress.complete);
        let rows = |sweep_id: &str| {
            read_sweep_page(&fixture.root, &fixture.binary_id, sweep_id, 0, 2)
                .unwrap()
                .entries
                .into_iter()
                .map(|entry| entry.result.unwrap())
                .collect::<Vec<_>>()
        };
        let (legacy, native) = (rows(&id), rows(&default.sweep_id));
        assert_eq!(native.len(), 2);
        let mut counted_zero = 0;
        for (native, legacy) in native.iter().zip(&legacy) {
            assert_eq!(native.address, legacy.address);
            // v47 analyzes under v46's function bounds, so its graphs are
            // pinned separately from v45's.
            assert!(native.graph_artifact_id.is_some() && legacy.graph_artifact_id.is_some());
            assert_ne!(
                native.decompilation_artifact_id,
                legacy.decompilation_artifact_id
            );
            let schemas = |artifact: &Option<String>| {
                let page = crate::decomp_store::read_decompilation_page(
                    &fixture.root,
                    &fixture.binary_id,
                    native.address,
                    artifact.as_deref().unwrap(),
                    0,
                    1,
                )
                .unwrap();
                (
                    page.artifact.schema_version,
                    page.artifact.ssa_schema_version,
                )
            };
            assert_eq!(schemas(&native.decompilation_artifact_id), (11, 9));
            assert_eq!(schemas(&legacy.decompilation_artifact_id), (10, 8));
            // Only a native row carries the assumption count, so a legacy
            // row keeps its bytes.
            assert_eq!(legacy.assumptions, None);
            assert!(
                !serde_json::to_string(legacy)
                    .unwrap()
                    .contains("assumptions")
            );
            assert!(native.assumptions.is_some());
            if native.status == SweepResultStatus::Complete && native.assumptions == Some(0) {
                counted_zero += 1;
            }
            let native_graph_id = native.graph_artifact_id.as_deref().unwrap();
            let graph_id = legacy.graph_artifact_id.as_deref().unwrap();
            let cached = |graph_id: &str, semantic: &SemanticProfile| {
                cached_decompilation_for_profile(
                    &fixture.root,
                    &fixture.binary_id,
                    native.address,
                    graph_id,
                    semantic,
                )
                .unwrap()
                .map(|saved| saved.artifact_id)
            };
            assert_eq!(
                cached(native_graph_id, semantic_profiles::native()),
                native.decompilation_artifact_id
            );
            assert_eq!(
                cached(
                    graph_id,
                    semantic_profiles::legacy_for_ir(IR_SCHEMA_VERSION)
                ),
                legacy.decompilation_artifact_id
            );
            // The resumed v45 row pins exactly what the three legacy calls
            // produce for the pinned graph, saved by the legacy entry point
            // into a store of its own: the artifact ID is the digest of a
            // manifest that holds the digest of every stored byte.
            let (graph, graph_id) = crate::store::load_function_graph(
                &fixture.root,
                &fixture.binary_id,
                legacy.address,
                Some(graph_id),
                65_536,
                4_096,
            )
            .unwrap();
            let ir = crate::ir::lift_function_for_schema(&graph, 32);
            let ssa = crate::ssa::build_ssa(&ir);
            let rendered = crate::decompile::render(&ir, &ssa);
            let direct = crate::decomp_store::save_decompilation(
                &fixture.root.join("direct"),
                &fixture.binary_id,
                &graph_id,
                &ir,
                &ssa,
                &rendered,
            )
            .unwrap();
            assert_eq!(Some(direct.artifact_id), legacy.decompilation_artifact_id);
        }
        assert_eq!(counted_zero, zero);
    }
}
