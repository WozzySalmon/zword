//! Semantic profile table.
//!
//! A semantic profile freezes everything that decides the bytes of a saved
//! decompilation: the IR schema, the SSA document schema, the pseudocode
//! schema and the set of passes. Profiles up to 35 are the legacy pipeline,
//! one per IR schema, and are described here without changing what they
//! produce. Later profiles share an IR schema with a legacy profile, so a
//! profile can no longer be derived from the IR schema alone.

use serde::{Deserialize, Serialize};

use crate::decomp_store::semantic_profile_for_ir;
use crate::decompile::DECOMPILATION_SCHEMA_VERSION;
use crate::ir::{
    AARCH64_AES_IR_SCHEMA_VERSION, AARCH64_DIT_IR_SCHEMA_VERSION, AARCH64_PAC_LR_IR_SCHEMA_VERSION,
    AARCH64_PE_GAPS_IR_SCHEMA_VERSION, AARCH64_SYSTEM_IR_SCHEMA_VERSION,
    AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION, I386_ABI_IR_SCHEMA_VERSION, IR_SCHEMA_VERSION,
    LEGACY_IR_SCHEMA_VERSION, MIPS_HI_LO_IR_SCHEMA_VERSION, MIPS_I_IR_SCHEMA_VERSION,
    MIPS_O32_IR_SCHEMA_VERSION, NATIVE_COVERAGE_IR_SCHEMA_VERSION, POWER_FLOAT_IR_SCHEMA_VERSION,
    PPU_CONDITION_IR_SCHEMA_VERSION, R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION,
    R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
    SPU_LOCAL_STORE_IR_SCHEMA_VERSION, X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
    X86_VEX_EXTRACT_IR_SCHEMA_VERSION, decode_hex_into, graph_has_aarch64_aes,
    graph_has_aarch64_pe_gaps, graph_has_aarch64_system, graph_has_aarch64_vector_compare_add,
    graph_has_mips_hi_lo, graph_has_modeled_dit, graph_has_x86_packed_convert,
    graph_has_x86_vex_extract, graph_has_x86_xmm_argument_write, supports_schema,
};
use crate::ssa::SSA_SCHEMA_VERSION;

/// Pass bits frozen per profile id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassSet(pub u64);

impl PassSet {
    /// `ssa::build_ssa` followed by `decompile::render`.
    pub const LEGACY: Self = Self(1);
    /// Pruned SSA and HIR construction (`ssa_build`).
    pub const PRUNED_SSA: Self = Self(1 << 1);
    /// The flat HIR listing used until the C-like emitter lands.
    pub const FLAT_LISTING: Self = Self(1 << 2);
    /// Constant propagation, algebraic simplification, value numbering and
    /// dead-code elimination (`simplify`).
    pub const SIMPLIFY: Self = Self(1 << 3);
    /// Branch conditions recovered from flag rules (`conditions`).
    pub const CONDITIONS: Self = Self(1 << 4);
    /// Call results named, tail calls and arguments recovered (`calls`),
    /// and the function's own interface summarised (`summary`).
    pub const CALLS: Self = Self(1 << 5);
    /// The C-like emitter with per-token provenance (`emit`).
    pub const EMIT: Self = Self(1 << 6);
    /// The readability layer (`docs`: batch 10b, track `readable`): the
    /// structurer joins paths that only meet inside a cycle with more than
    /// one entry or whose every exit leaves the function. The text stays
    /// a translation of the same tree; only the layout changes.
    pub const READABLE: Self = Self(1 << 7);
    /// Unknown call operands and heuristic arity are visible in the pseudocode.
    pub const EXPLICIT_CALL_ARGUMENTS: Self = Self(1 << 8);
    /// Recover signed AArch64 comparisons from flag-setting addition by a constant.
    pub const AARCH64_SIGNED_ADD: Self = Self(1 << 9);
    /// Give a call with no recorded fallthrough its own synthetic terminator.
    pub const PRECISE_NORETURN: Self = Self(1 << 10);
    /// Fixed ARC runtime signatures from an exact libobjc import binding.
    pub const OBJC_ARC_CONTRACTS: Self = Self(1 << 11);
    /// Discharge the unused ABI state of a terminal, verified zero-argument
    /// no-return import call.
    pub const TERMINAL_NORETURN_ABI: Self = Self(1 << 12);
    /// Print only the calls whose ABI assumption remains after qualification
    /// in the pseudocode header. Archived profiles keep their old text.
    pub const QUALIFIED_ABI_HEADER: Self = Self(1 << 13);
    /// Print each Objective-C message send with its selector and what is
    /// known of the receiver's class as a comment on the call's line, and
    /// the method a function implements above its definition
    /// (`objc_messages`). Archived profiles keep their old text.
    pub const OBJC_MESSAGES: Self = Self(1 << 14);
    /// Print a constant address read as a pointer as the read-only string
    /// or the named data it points at (`literals`).
    pub const CONSTANT_LITERALS: Self = Self(1 << 15);
    /// Print the types known prototypes give the values that flow into and
    /// out of their calls (`library_types`). Archived profiles keep their
    /// old text.
    pub const LIBRARY_TYPES: Self = Self(1 << 16);
    /// Shorter text over library types (`readable_text`): the function's
    /// own parameters joined to the typed values they flow into, its return
    /// type from the typed values it returns, named stack buffers, implicit
    /// conversions and exact idioms printed as plain C. Archived profiles
    /// keep their old text.
    pub const READABLE_TEXT: Self = Self(1 << 17);
    /// Types inferred from use over the readable-text layer
    /// (`inferred_types`): casts C makes implicit are not printed,
    /// variables and parameters read only at a narrower width are declared
    /// at it, and pointers read at one width are declared as pointers to
    /// it. Archived profiles keep their old text.
    pub const INFERRED_TYPES: Self = Self(1 << 18);
    /// Shorter control flow (`readable_structure`): a tail that several
    /// places would print again is printed once and jumped to, the arms of a
    /// copied tail meet again where they do, known function starts print as
    /// their names, and exact flag tests as C comparisons. Archived profiles
    /// keep their old text. Applied over `INFERRED_TYPES`.
    pub const READABLE_STRUCTURE: Self = Self(1 << 19);
    /// Fewer and typed declarations (`readable_declarations`): a value
    /// read once is printed at its reader where nothing between can change
    /// it, a function whose every exit leaves no value or what a `void`
    /// callee left is declared `void`, and the function's own documented
    /// prototype, found by its symbol, types its parameters. Archived
    /// profiles keep their old text. Applied over `READABLE_STRUCTURE`.
    pub const READABLE_DECLARATIONS: Self = Self(1 << 20);
    /// Library type names wherever they are exact (`library_types`): a
    /// signed type a documented prototype gives (`LRESULT`, `BOOL`,
    /// `HRESULT`) types a value every reader of which reads its bits alike
    /// as signed or unsigned, and a parameter the inferred-types layer
    /// declares narrower is spelled with the unsigned library type of that
    /// width its reads are given (`DWORD rcx`). Archived profiles keep
    /// their old text. Applied over `READABLE_DECLARATIONS`.
    pub const NAMED_TYPES: Self = Self(1 << 21);
    /// Casts C makes implicit printed only where they change a value
    /// (`exact casts`): a frame slot reused at several widths is named per
    /// width when every load reads the store of its own width, and a cast
    /// that C's implicit conversions (integer promotions, the usual
    /// arithmetic conversions, assignment, argument and return conversion)
    /// make exact is not printed. Archived profiles keep their old text.
    /// Applied over `NAMED_TYPES`.
    pub const EXACT_CASTS: Self = Self(1 << 22);
    /// Structures recovered from use (`struct_types`): a pointer accessed
    /// at several constant offsets with one width each, and read otherwise
    /// only as a pointer, is declared a pointer to a structure of the
    /// function laid out from those accesses (`struct s_<entry>_<n>`), and
    /// its accesses print as fields (`p->field_10`). Archived profiles keep
    /// their old text. Applied last, over `EXACT_CASTS` and any layer
    /// between.
    pub const STRUCT_TYPES: Self = Self(1 << 23);
    /// Types propagated to what holds a value (`propagated_types`): a frame
    /// slot reused at several widths whose narrower loads are only given to
    /// destinations of their own width is one declaration of the widest; a
    /// variable or a frame slot given only strings and read only as a
    /// pointer is `const char *`; a frame slot or a global that only holds
    /// values of one library type is declared with it; and a choice between
    /// two strings passed to a call is passed as the strings. Archived
    /// profiles keep their old text. Applied last, over `STRUCT_TYPES`.
    pub const PROPAGATED_TYPES: Self = Self(1 << 24);
    /// Types read from the image's own callees (`library_types`, callee
    /// bodies): a direct call to a function of the image that no prototype
    /// types takes the library types that function's own text gives its
    /// parameters and its result, and a callee whose own text is declared
    /// `void` leaves no result. Each callee is read under the profile
    /// without this layer, so the reading is bounded and no answer depends
    /// on another's. Archived profiles keep their old text. Applied last,
    /// over `PROPAGATED_TYPES`.
    pub const CALLEE_TYPES: Self = Self(1 << 25);
    /// Arrays and documented layouts (`array_types`): an access at a
    /// pointer plus an index scaled by exactly the access's width prints as
    /// `p[i]`, and a fixed address only so indexed is an array global
    /// (`g_<address>[i]`); a pointer a documented prototype gives as a
    /// pointer to a libc or Win32 structure whose layout zword holds for
    /// the target prints its fields by name; an internal function's
    /// parameter takes the type every one of its call sites agrees on; and
    /// a size whose every use is signed is no unsigned `size_t`. Archived
    /// profiles keep their old text. Applied last, over `CALLEE_TYPES`.
    pub const ARRAY_TYPES: Self = Self(1 << 26);
    /// Types that make casts exact (`cast_types`): a zero extension an
    /// idiom spells (`(0 & m) | field`) reads as the value it extends; an
    /// inserted field keeps no cast C's conversions make; the sign
    /// extension idiom given to an unsigned destination is the narrower
    /// signed value; a narrow unsigned operand of a signed comparison is
    /// compared as the `int` C promotes it to; a 64-bit variable read as a
    /// signed number is `int64_t`; and a named frame slot or global that
    /// holds only one inferred pointer type is declared with it. Archived
    /// profiles keep their old text. Applied last, over `ARRAY_TYPES`.
    pub const CAST_TYPES: Self = Self(1 << 27);
    /// Names for addresses (`names`): a constant address the code reads as
    /// a pointer prints as what the image says is there when no earlier
    /// rule names it: an import thunk as the import's name, a code address
    /// whose bytes are an indirect-branch landing (`endbr64`, `bti c`) as
    /// `sub_<address>` marked inferred, a Mach-O constant `CFString` as
    /// `CFSTR("...")`, a one-character or empty string a prototype's
    /// `char *` parameter takes as its literal, and an address of a mapped
    /// data section as `&g_<address>`. Archived profiles keep their old
    /// text. Applied last, over `CAST_TYPES`.
    pub const NAMES: Self = Self(1 << 28);
    /// Return types read from the callers (`return_uses`): a function every
    /// caller of which in the image overwrites the result registers before
    /// reading them, whose address nothing in the image may take and to
    /// whose entry nothing but its own code jumps, is declared `void` and
    /// its returns show no value. Archived profiles keep their old text.
    /// Applied last, over `NAMES` (profile bit 36).
    pub const RETURN_TYPES: Self = Self(1 << 29);
    /// Types read from how values are used (`use_types`): a parameter
    /// whose every read is signed is `int32_t` (`int64_t`), and a bit
    /// field or arithmetic shift the text prints with an unsigned cast is
    /// of that type, so an unsigned widening of it prints no second cast;
    /// an arithmetic shift is a signed read, a pointer may point to 128-bit
    /// elements, a named datum's address is a pointer as it is, and a
    /// double negation, a repeated constant lane, a cut of an extension
    /// and a shifted 64-bit literal print folded.
    /// Archived profiles keep their old text. Applied last, over
    /// `RETURN_TYPES` (profile bit 37).
    pub const USE_TYPES: Self = Self(1 << 30);
    /// Mixed Boolean-arithmetic in the simplifier: `(x & y) + (x | y)`
    /// is `x + y` when both bitwise operations read the same two values
    /// at the addition's width. Archived profiles keep their old text.
    /// Applied last, over `USE_TYPES` (profile bit 38).
    pub const MBA_ADD: Self = Self(1 << 31);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// A semantic profile id.
///
/// Ids were `u32` until every bit from 0x200000 to 0x80000000 became a lazy
/// twin offset (the propagated-types layer took the last one). The id is
/// now a `u64` whose low 32 bits mean exactly what they meant before, so
/// every id ever written is the same number with the same profile. Each
/// persisted form of an id is a decimal number, never a fixed-width field:
/// the decompilation manifest's `semantic_profile` (JSON), the sweep
/// profile key's `semantic_profile` (JSON, and the `serde_json` bytes its
/// sweep id digests), the semantic cache file name (`{id}`) and the stale
/// artifact message. `serde_json` writes a `u64` and a `u32` of the same
/// value as the same digits, so manifests, sweep ids, cache names and pins
/// written before the change load and replay byte for byte. Later layers
/// take bits 32 and up (`NEXT_LAYER_OFFSETS`), one per layer, the same
/// way as the lazy offsets below them: 32 more layers before the next
/// change of scheme. This was chosen over freezing `u32` ids and moving new
/// profiles to a layer list or version number because it keeps one lookup
/// (`profile`), one twin rule and one persisted form for every profile.
pub type ProfileId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticProfile {
    pub id: ProfileId,
    pub ir_schema: u32,
    pub ssa_schema: u32,
    pub decompilation_schema: u32,
    pub passes: PassSet,
    /// Digest of the embedded prototype database, once a profile uses one.
    pub proto_db: Option<[u8; 32]>,
}

impl SemanticProfile {
    /// Whether this profile runs exactly the legacy lift, SSA and render calls.
    pub const fn is_legacy(&self) -> bool {
        self.passes.contains(PassSet::LEGACY)
    }

    pub const fn has_call_site_evidence(&self) -> bool {
        self.decompilation_schema == CALL_SITE_DECOMPILATION_SCHEMA_VERSION
    }

    /// Whether this profile reports a floating-point return value or call
    /// argument that its pseudocode does not show (`xmm_results`): rows 72
    /// to 75 and 81, and row 83, for the conventions each selects.
    pub const fn reports_unrendered_xmm_results(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            X86_PACKED_CONVERT_PROFILE
                | PE_CATCH_CONTINUATION_PROFILE
                | X86_FLOAT_VALUES_PROFILE
                | X86_CARRIED_LOAD_PROFILE
                | X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
                | SYSTEM_FLOAT_VALUES_PROFILE
        )
    }

    /// Whether this profile shows the floating-point values a Microsoft
    /// x64 function passes in XMM0 to XMM3 and returns in XMM0, and reports
    /// only those its text still leaves out: rows 74 and 75 and their twins
    /// (row 75 is layered over row 74).
    pub const fn renders_xmm_values(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            X86_FLOAT_VALUES_PROFILE
                | X86_CARRIED_LOAD_PROFILE
                | X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
        )
    }

    /// Whether this profile shows the floating-point value a function of
    /// the System V AMD64 or AAPCS64 convention leaves in its return
    /// register (`xmm_results`): row 83, and the Microsoft x64 rows, which
    /// also show arguments.
    pub const fn renders_float_returns(&self) -> bool {
        self.renders_xmm_values() || base_profile_id(self.id) == SYSTEM_FLOAT_VALUES_PROFILE
    }

    /// Whether this profile lists a floating-point parameter, read from an
    /// argument register the body does not also read as the integer
    /// register of its position.
    pub const fn renders_float_parameters(&self) -> bool {
        self.renders_float_returns()
            || base_profile_id(self.id) == R5900_QUADWORD_MEMORY_PROFILE
            || has_power_float(self.id)
    }

    /// Whether the library-types layer may type a pointer the text steps
    /// by a constant, with the emitter printing the step in the pointer's
    /// elements (or through `char*`) because C scales it: row 83 and the
    /// rows after it. An earlier row leaves such a pointer an integer, so
    /// an artifact stored under it keeps its text.
    pub const fn scales_typed_pointer_steps(&self) -> bool {
        base_profile_id(self.id) >= SYSTEM_FLOAT_VALUES_PROFILE
    }

    /// Whether this profile shows a direct call of a PE32 i386 import thunk
    /// under the import's name and prototype (`pe32_thunks`): row 84 and
    /// its twins, which only PE32 i386 graphs select.
    pub const fn names_pe32_import_thunks(&self) -> bool {
        base_profile_id(self.id) == PE_I386_IMPORT_THUNKS_PROFILE
    }

    /// Whether this profile renders the continuations of a PE32+ x86-64
    /// function that only an exception reaches (a catch continuation, an
    /// `__except` body) as routines after the ordinary body (`pe_catch`):
    /// rows 73 to 75 and their twins (74 is layered over 73, 75 over 74).
    pub const fn renders_pe_catch_continuations(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            PE_CATCH_CONTINUATION_PROFILE
                | X86_FLOAT_VALUES_PROFILE
                | X86_CARRIED_LOAD_PROFILE
                | X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
        )
    }

    /// Whether this profile shows the return register a call finds set for
    /// it alone (`rax=` at a control-flow guard dispatch) however long the
    /// history of the memory its loads read (`calls::carry_return_registers`):
    /// row 75 and its twins, which only PE32+ x86-64 graphs select.
    pub const fn carries_registers_through_loads(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            X86_CARRIED_LOAD_PROFILE | X86_GUARD_DISPATCH_PROFILE | PE_RESOURCE_CALLS_PROFILE
        )
    }

    /// Whether this profile shows a Control Flow Guard dispatch whose
    /// target no table names as a call through that target, recognises a
    /// dispatch the load configuration does not name by its `jmp rax`
    /// routine, and shows `_guard_check_icall` with its one argument
    /// (`calls::describe`): row 81 and its twins, which only PE32+ x86-64
    /// graphs select. Such a dispatch is then not also shown with its
    /// carried `rax=` (row 75's rendering).
    pub const fn dispatches_guard_targets(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            X86_GUARD_DISPATCH_PROFILE | PE_RESOURCE_CALLS_PROFILE
        )
    }

    /// Whether this profile names the image resource a resource-loading
    /// call with constant arguments loads, in a comment on the call's line
    /// (`resource_calls`): row 82 and its twins.
    pub const fn annotates_pe_resource_calls(&self) -> bool {
        base_profile_id(self.id) == PE_RESOURCE_CALLS_PROFILE
    }

    /// Whether this profile runs the readability layer.
    pub const fn is_readable(&self) -> bool {
        self.passes.contains(PassSet::READABLE)
    }

    pub const fn has_explicit_call_arguments(&self) -> bool {
        self.passes.contains(PassSet::EXPLICIT_CALL_ARGUMENTS)
    }

    pub const fn has_aarch64_signed_add(&self) -> bool {
        self.passes.contains(PassSet::AARCH64_SIGNED_ADD)
    }

    pub(crate) const fn has_precise_noreturn(&self) -> bool {
        self.passes.contains(PassSet::PRECISE_NORETURN)
    }

    pub(crate) const fn has_objc_arc_contracts(&self) -> bool {
        self.passes.contains(PassSet::OBJC_ARC_CONTRACTS)
    }

    pub(crate) const fn has_terminal_noreturn_abi(&self) -> bool {
        self.passes.contains(PassSet::TERMINAL_NORETURN_ABI)
    }

    pub(crate) const fn has_qualified_abi_header(&self) -> bool {
        self.passes.contains(PassSet::QUALIFIED_ABI_HEADER)
    }

    /// Whether Objective-C message sends are annotated: the Objective-C
    /// message twin (offset 0x200000) of a native row.
    pub(crate) const fn renders_objc_messages(&self) -> bool {
        self.passes.contains(PassSet::OBJC_MESSAGES)
    }

    /// Whether constant addresses print as the strings and data names they
    /// point at: the constant-literal twin (offset 0x400000) of a native row.
    pub const fn renders_constant_literals(&self) -> bool {
        self.passes.contains(PassSet::CONSTANT_LITERALS)
    }

    /// Whether this profile prints library types (`library_types`): the
    /// library-types twins (offset 0x800000).
    pub const fn has_library_types(&self) -> bool {
        self.passes.contains(PassSet::LIBRARY_TYPES)
    }

    /// Whether this profile prints the readable-text layer
    /// (`readable_text`): the readable-text twins (offset 0x1000000).
    pub const fn has_readable_text(&self) -> bool {
        self.passes.contains(PassSet::READABLE_TEXT)
    }

    /// Whether this profile prints types inferred from use
    /// (`inferred_types`): the inferred-types twins (offset 0x2000000).
    pub const fn has_inferred_types(&self) -> bool {
        self.passes.contains(PassSet::INFERRED_TYPES)
    }

    /// Whether this profile prints the readable-structure layer
    /// (`readable_structure`): the readable-structure twins (offset
    /// 0x4000000).
    pub const fn has_readable_structure(&self) -> bool {
        self.passes.contains(PassSet::READABLE_STRUCTURE)
    }

    /// Whether this profile prints the readable-declarations layer
    /// (`readable_declarations`): the readable-declarations twins (offset
    /// 0x8000000).
    pub const fn has_readable_declarations(&self) -> bool {
        self.passes.contains(PassSet::READABLE_DECLARATIONS)
    }

    /// Whether this profile prints the named-types layer: the named-types
    /// twins (offset 0x10000000).
    pub const fn has_named_types(&self) -> bool {
        self.passes.contains(PassSet::NAMED_TYPES)
    }

    /// Whether this profile prints the exact-casts layer: the exact-casts
    /// twins (offset 0x20000000).
    pub const fn has_exact_casts(&self) -> bool {
        self.passes.contains(PassSet::EXACT_CASTS)
    }

    /// Whether this profile prints the struct-types layer: the
    /// struct-types twins (offset 0x40000000).
    pub const fn has_struct_types(&self) -> bool {
        self.passes.contains(PassSet::STRUCT_TYPES)
    }

    /// Whether this profile prints the propagated-types layer: the
    /// propagated-types twins (offset 0x80000000).
    pub const fn has_propagated_types(&self) -> bool {
        self.passes.contains(PassSet::PROPAGATED_TYPES)
    }

    /// Whether this profile prints the callee-types layer: the
    /// callee-types twins (offset `1 << 32`, the first layer above the
    /// former `u32` id).
    pub const fn has_callee_types(&self) -> bool {
        self.passes.contains(PassSet::CALLEE_TYPES)
    }

    /// Whether this profile prints the array-types layer: the array-types
    /// twins (offset `1 << 33`).
    pub const fn has_array_types(&self) -> bool {
        self.passes.contains(PassSet::ARRAY_TYPES)
    }

    /// Whether this profile prints the cast-types layer: the cast-types
    /// twins (offset `1 << 34`).
    pub const fn has_cast_types(&self) -> bool {
        self.passes.contains(PassSet::CAST_TYPES)
    }

    /// Whether this profile prints the names layer: the names twins
    /// (offset `1 << 35`).
    pub const fn has_names(&self) -> bool {
        self.passes.contains(PassSet::NAMES)
    }

    /// Whether this profile prints the return-types layer: the
    /// return-types twins (offset `1 << 36`).
    pub const fn has_return_types(&self) -> bool {
        self.passes.contains(PassSet::RETURN_TYPES)
    }

    /// Whether this profile prints the use-types layer: the use-types
    /// twins (offset `1 << 37`).
    pub const fn has_use_types(&self) -> bool {
        self.passes.contains(PassSet::USE_TYPES)
    }

    /// Whether this profile recovers additions from mixed
    /// Boolean-arithmetic: the twins at offset `1 << 38`.
    pub(crate) const fn has_mba_add(&self) -> bool {
        self.passes.contains(PassSet::MBA_ADD)
    }
}

/// Pruned SSA document schema stored in the manifest's `ssa` slot.
pub const PRUNED_SSA_SCHEMA_VERSION: u32 = 9;
/// Pseudocode schema of the native pipeline's listing.
pub const NATIVE_DECOMPILATION_SCHEMA_VERSION: u32 = 11;
pub const CALL_SITE_DECOMPILATION_SCHEMA_VERSION: u32 = 12;
/// First profile served by the native pipeline. Before its release it
/// shared IR schema 32 with legacy profile 35; it lifts with IR schema 33,
/// which no legacy profile uses.
pub const NATIVE_HIR_PROFILE: ProfileId = 36;
pub const AARCH64_PAC_LR_PROFILE: ProfileId = 37;
pub const MIPS_I_PROFILE: ProfileId = 38;
pub const MIPS_O32_PROFILE: ProfileId = 39;
pub const GO_PANIC_RECOVERY_PROFILE: ProfileId = 40;
pub const AARCH64_DIT_PROFILE: ProfileId = 41;
pub const MACHO_CLEANUP_PROFILE: ProfileId = 42;
pub const MACHO_CLEANUP_DIT_PROFILE: ProfileId = 43;
pub const MACHO_CLEANUP_MEMORY_PROFILE: ProfileId = 44;
pub const MACHO_CLEANUP_MEMORY_DIT_PROFILE: ProfileId = 45;
pub const MACHO_CLEANUP_BRANCH_PROFILE: ProfileId = 46;
pub const MACHO_CLEANUP_BRANCH_DIT_PROFILE: ProfileId = 47;
pub const MIPS_HI_LO_PROFILE: ProfileId = 48;
pub const PPU_CONDITION_PROFILE: ProfileId = 49;
pub const SPU_LOCAL_STORE_PROFILE: ProfileId = 50;
pub const R5900_CONDITIONAL_MOVE_PROFILE: ProfileId = 51;
pub const R5900_FLOAT_MEMORY_PROFILE: ProfileId = 52;
pub const R5900_QUADWORD_MEMORY_PROFILE: ProfileId = 53;
const MACHO_ARC_PROFILE: ProfileId = 54;
const MACHO_ARC_DIT_PROFILE: ProfileId = 55;
const MACHO_ARC_CLEANUP_PROFILE: ProfileId = 56;
const MACHO_ARC_CLEANUP_DIT_PROFILE: ProfileId = 57;
pub const AARCH64_VECTOR_COMPARE_ADD_PROFILE: ProfileId = 58;
pub const MACHO_VECTOR_COMPARE_ADD_PROFILE: ProfileId = 59;
pub const MACHO_DARWIN_STACK_CHECK_PROFILE: ProfileId = 60;
const MACHO_ARC_DARWIN_STACK_CHECK_PROFILE: ProfileId = 61;
pub const MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE: ProfileId = 62;
const MACHO_DARWIN_STACK_CHECK_X12_PROFILE: ProfileId = 63;
const MACHO_ARC_DARWIN_STACK_CHECK_X12_PROFILE: ProfileId = 64;
pub const MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE: ProfileId = 65;
pub const AARCH64_AES_PROFILE: ProfileId = 66;
pub const MACHO_AARCH64_AES_PROFILE: ProfileId = 67;
pub const AARCH64_AES_DISPATCH_PROFILE: ProfileId = 68;
pub const X86_VEX_EXTRACT_PROFILE: ProfileId = 69;
/// The dispatcher of `current()` (readable, call-site evidence) from IR
/// schema 47: the profile the x86 VEX dispatcher selects, or its system twin
/// when the graph has an A64 instruction schema 47 lifts.
pub const AARCH64_SYSTEM_DISPATCH_PROFILE: ProfileId = 70;
/// The same over the Mach-O dispatcher of sweep profile v93 (sweep v96).
pub const MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE: ProfileId = 71;
/// The dispatcher of `current()` from IR schema 48, and the profile it
/// selects for a PE32+ x86-64 graph with an SSE2 packed conversion that
/// schema 48 lifts: the selection of row 70 otherwise.
pub const X86_PACKED_CONVERT_PROFILE: ProfileId = 72;
/// The dispatcher of `current()` for sweep profile v114, and the profile
/// it selects for a PE32+ x86-64 graph with a continuation that only an
/// exception reaches (`pe_catch::has_continuations`): the selection of row
/// 72 otherwise. It lifts with IR schema 48 and reports floating-point
/// results like row 72.
pub const PE_CATCH_CONTINUATION_PROFILE: ProfileId = 73;
/// The dispatcher of sweep profile v115, and the profile it selects for the
/// PE32+ x86-64 graphs that row 72's rule picks (a packed conversion, or an
/// instruction that names XMM0 to XMM3 first) and that selected the plain
/// native row, the VEX row, row 72 or row 73: the selection of row 73
/// otherwise. It renders everything row 73 does, and shows the
/// floating-point arguments and return values (XMM0 to XMM3) a Microsoft
/// x64 function passes; only what is still left out is reported. Same IR
/// schema (48) as row 72.
pub const X86_FLOAT_VALUES_PROFILE: ProfileId = 74;
/// The dispatcher of `current()` from sweep profile v116, and the profile
/// it selects for a PE32+ x86-64 graph with a call (`graph_has_pe_x64_call`):
/// the selection of row 74 otherwise. It renders everything row 74 does
/// (exception continuations and floating-point values included), and a
/// carried return register whose value is a load is shown whatever came
/// before the load in memory. It lifts with IR schema 48.
pub const X86_CARRIED_LOAD_PROFILE: ProfileId = 75;
/// Ids 76 to 78 were never assigned: no landing claimed them. No profile
/// has them, and `twin_slot` refuses them and their twins.
const UNASSIGNED_ROWS: (ProfileId, ProfileId) = (76, 78);
/// The dispatcher of `current()` from sweep profile v120, and the profile
/// it selects for a PE32 i386 graph whose selection is the plain native
/// row: 32-bit x86 calls modeled under their conventions (IR schema 49,
/// `crate::x86_32_abi`). Every other graph keeps row 80's selection (rows
/// 73 to 75 and 80 never select an i386 graph).
pub const I386_ABI_PROFILE: ProfileId = 79;
/// The dispatcher of `current()` from sweep profile v121, and the profile
/// it selects for a PE or ELF AArch64 graph with an instruction IR schema 60
/// lifts (`crate::ir::graph_has_aarch64_pe_gaps`): row 75's selection
/// otherwise (rows 73 to 75 select only PE32+ x86-64 graphs, so an AArch64
/// graph's selection under them is row 72's).
pub const AARCH64_PE_GAPS_PROFILE: ProfileId = 80;
/// The dispatcher of `current()` from sweep profile v122, and the profile
/// it selects where row 75 is selected (a PE32+ x86-64 graph with a call):
/// row 79's selection otherwise. It renders everything row 75 does
/// (exception continuations, floating-point values, carried loads), and
/// shows a Control Flow Guard dispatch whose target no table names as a
/// call through the target, `(*target)(args)` with a note naming the
/// dispatcher, instead of a call of the dispatcher with `rax=target`. It
/// lifts with IR schema 48 like row 75.
pub const X86_GUARD_DISPATCH_PROFILE: ProfileId = 81;
/// The dispatcher of `current()` from sweep profile v123, and the profile
/// it selects for a PE32+ x86-64 graph that calls a resource loader through
/// an import slot (`resource_calls::graph_calls_resource_loader`): row 81's
/// selection otherwise. It does what rows 73 to 75 and 81 do and names the
/// resource a call with constant arguments loads.
pub const PE_RESOURCE_CALLS_PROFILE: ProfileId = 82;
/// The dispatcher of `current()` after row 82, and the profile it selects
/// for a System V AMD64 or AAPCS64 graph whose selection is a plain row of
/// its format and architecture: the selection of row 82 otherwise. It does
/// everything row 82 does (IR schema 60, which lifts everything the rows it
/// layers over do), shows the floating-point value such a function leaves
/// in its return register, and reports the floating-point call arguments it
/// does not place. The conventions number their floating-point argument
/// registers by value class, not by argument position, so the positional
/// argument rule of row 74 does not hold for them.
pub const SYSTEM_FLOAT_VALUES_PROFILE: ProfileId = 83;
/// The dispatcher of `current()` after row 83, and the profile it selects
/// for a PE32 i386 graph with a direct call whose selection is row 79: the
/// selection of row 83 otherwise. It does everything row 79 does (IR schema
/// 60 lifts a 32-bit x86 graph as schema 49 does) and shows a direct call of
/// an import thunk, a function that is one `jmp dword ptr [slot]` through a
/// slot of the image's 4-byte import address table, under the import's name
/// and with its declared prototype (`pe32_thunks`, tester report H6).
pub const PE_I386_IMPORT_THUNKS_PROFILE: ProfileId = 84;
/// The dispatcher of `current()` after row 84, and the profile it selects
/// for a PowerPC graph (32-bit and 64-bit ELF, GameCube/Wii DOL): the
/// selection of row 84 otherwise. It lifts with IR schema 61
/// (`POWER_FLOAT_IR_SCHEMA_VERSION`: scalar floating point, `stmw` as one
/// store, quantized paired-single memory) and turns on the PowerPC
/// decompiler rules that came with it: `f14`-`f31` callee-saved saves
/// hidden (`stfd`, `psq_st`), the `f1` floating-point return value, the
/// small-data bases `r13` and `r2` of a DOL, and switch tables. Sweep
/// profile v129.
pub const POWER_FLOAT_PROFILE: ProfileId = 85;
/// Native ids are below 0x1000; a twin's id is its native row's id plus the
/// offsets of what it adds. Call-site evidence (0x1000), readability
/// (0x2000), and explicit call arguments (0x8000) apply to all native rows.
/// System twins (0x4000) are available for rows 36 to 68. Signed AArch64
/// addition condition recovery (0x10000) excludes the x86-only row 69.
/// Precise no-return labels (0x20000) apply to all native rows.
const CALL_SITE_PROFILE_OFFSET: ProfileId = 0x1000;
const READABLE_PROFILE_OFFSET: ProfileId = 0x2000;
const SYSTEM_PROFILE_OFFSET: ProfileId = 0x4000;
const EXPLICIT_CALL_ARGUMENTS_PROFILE_OFFSET: ProfileId = 0x8000;
const AARCH64_SIGNED_ADD_PROFILE_OFFSET: ProfileId = 0x10000;
const PRECISE_NORETURN_PROFILE_OFFSET: ProfileId = 0x20000;
const OBJC_ARC_CONTRACTS_PROFILE_OFFSET: ProfileId = 0x40000;
const TERMINAL_NORETURN_ABI_PROFILE_OFFSET: ProfileId = 0x80000;
const QUALIFIED_ABI_HEADER_PROFILE_OFFSET: ProfileId = 0x100000;
/// Objective-C message annotations (`objc_messages`, sweep profile v117):
/// a twin of every row `TWINS` holds. `current()` adds it, and the
/// selection keeps it only for a Mach-O graph.
const OBJC_MESSAGES_PROFILE_OFFSET: ProfileId = 0x200000;
/// Constant addresses printed as strings and data names (`literals`), from
/// the sweep semantic key after the qualified-header key: a twin of every
/// row, for every format.
const CONSTANT_LITERALS_PROFILE_OFFSET: ProfileId = 0x400000;
/// Library types (`library_types`), from the sweep semantic key after the
/// constant-literal key: a twin of every row, for every format.
const LIBRARY_TYPES_PROFILE_OFFSET: ProfileId = 0x800000;
/// The readable-text layer (`readable_text`), from the sweep semantic key
/// after the library-types key: a twin of every row, for every format.
const READABLE_TEXT_PROFILE_OFFSET: ProfileId = 0x1000000;
/// Types inferred from use (`inferred_types`), from the sweep semantic key
/// after the readable-text key: a twin of every row, for every format.
const INFERRED_TYPES_PROFILE_OFFSET: ProfileId = 0x2000000;
/// The readable-structure layer (`readable_structure`), from the sweep
/// semantic key after the inferred-types key: a twin of every row, for every
/// format, applied over the inferred-types layer.
const READABLE_STRUCTURE_PROFILE_OFFSET: ProfileId = 0x4000000;
/// The readable-declarations layer (`readable_declarations`), from the
/// sweep semantic key after the readable-structure key: a twin of every
/// row, for every format, applied over the readable-structure layer.
const READABLE_DECLARATIONS_PROFILE_OFFSET: ProfileId = 0x8000000;
/// The named-types layer (`PassSet::NAMED_TYPES`), from the sweep semantic
/// key after the readable-declarations key: a twin of every row, for every
/// format, applied over the readable-declarations layer.
const NAMED_TYPES_PROFILE_OFFSET: ProfileId = 0x10000000;
/// The exact-casts layer (`PassSet::EXACT_CASTS`), from the sweep semantic
/// key after the named-types key: a twin of every row, for every format,
/// applied over the named-types layer.
const EXACT_CASTS_PROFILE_OFFSET: ProfileId = 0x20000000;
/// The struct-types layer (`PassSet::STRUCT_TYPES`), from the sweep semantic
/// key after the exact-casts key: a twin of every row, for every format,
/// applied last, over the exact-casts layer.
const STRUCT_TYPES_PROFILE_OFFSET: ProfileId = 0x40000000;
/// The propagated-types layer (`PassSet::PROPAGATED_TYPES`), from the sweep
/// semantic key after the struct-types key: a twin of every row, for every
/// format, applied last, over the struct-types layer.
///
/// This was the last free bit of the former `u32` id. Layers after it take
/// bits 32 and up of the `u64` id (`ProfileId`, `NEXT_LAYER_OFFSETS`).
const PROPAGATED_TYPES_PROFILE_OFFSET: ProfileId = 0x80000000;
/// The callee-types layer (`PassSet::CALLEE_TYPES`), from the sweep
/// semantic key after the propagated-types key: a twin of every row, for
/// every format, applied last, over the propagated-types layer. The first
/// layer above the former `u32` id (bit 32).
const CALLEE_TYPES_PROFILE_OFFSET: ProfileId = 1 << 32;
/// The array-types layer (`PassSet::ARRAY_TYPES`), from the sweep semantic
/// key after the callee-types key: a twin of every row, for every format,
/// applied last, over the callee-types layer (bit 33).
const ARRAY_TYPES_PROFILE_OFFSET: ProfileId = 1 << 33;
/// The cast-types layer (`PassSet::CAST_TYPES`), from the sweep semantic
/// key after the array-types key: a twin of every row, for every format,
/// applied last, over the array-types layer (bit 34).
const CAST_TYPES_PROFILE_OFFSET: ProfileId = 1 << 34;
/// The names layer (`PassSet::NAMES`), from the sweep semantic key after
/// the cast-types key: a twin of every row, for every format, applied
/// last, over the cast-types layer (bit 35).
const NAMES_PROFILE_OFFSET: ProfileId = 1 << 35;
/// The return-types layer (`PassSet::RETURN_TYPES`), from the sweep
/// semantic key after the names key: a twin of every row, for every
/// format, applied last, over the names layer (bit 36).
const RETURN_TYPES_PROFILE_OFFSET: ProfileId = 1 << 36;
/// The use-types layer (`PassSet::USE_TYPES`), from the sweep semantic
/// key after the return-types key: a twin of every row, for every format,
/// applied last, over the return-types layer (bit 37).
const USE_TYPES_PROFILE_OFFSET: ProfileId = 1 << 37;
/// The mixed Boolean-arithmetic layer (`PassSet::MBA_ADD`), from the sweep
/// semantic key after the use-types key: a twin of every row, for every
/// format, applied last, over the use-types layer (bit 38).
const MBA_ADD_PROFILE_OFFSET: ProfileId = 1 << 38;
/// The lazy offsets above the former `u32` id. A new layer adds its bit
/// (`1 << 39`, then `1 << 40`, ...) here and its pass in `lazy_twin`.
const NEXT_LAYER_OFFSETS: ProfileId = CALLEE_TYPES_PROFILE_OFFSET
    | ARRAY_TYPES_PROFILE_OFFSET
    | CAST_TYPES_PROFILE_OFFSET
    | NAMES_PROFILE_OFFSET
    | RETURN_TYPES_PROFILE_OFFSET
    | USE_TYPES_PROFILE_OFFSET
    | MBA_ADD_PROFILE_OFFSET;
/// The twin offsets whose rows are made on first use (`lazy_twin`) rather
/// than stored in `TWINS`, which each of them would double. Each applies to
/// every row of the table, in any combination, and its bit is the id's own:
/// a lazy twin's id is its table row's id plus its lazy offsets.
const LAZY_OFFSETS: ProfileId = OBJC_MESSAGES_PROFILE_OFFSET
    | CONSTANT_LITERALS_PROFILE_OFFSET
    | LIBRARY_TYPES_PROFILE_OFFSET
    | READABLE_TEXT_PROFILE_OFFSET
    | INFERRED_TYPES_PROFILE_OFFSET
    | READABLE_STRUCTURE_PROFILE_OFFSET
    | READABLE_DECLARATIONS_PROFILE_OFFSET
    | NAMED_TYPES_PROFILE_OFFSET
    | EXACT_CASTS_PROFILE_OFFSET
    | STRUCT_TYPES_PROFILE_OFFSET
    | PROPAGATED_TYPES_PROFILE_OFFSET
    | NEXT_LAYER_OFFSETS;
/// Every twin offset.
const TWIN_OFFSETS: ProfileId = TABLE_OFFSETS | LAZY_OFFSETS;
/// The offsets `TWINS` holds every combination of.
const TABLE_OFFSETS: ProfileId = CALL_SITE_PROFILE_OFFSET
    | READABLE_PROFILE_OFFSET
    | SYSTEM_PROFILE_OFFSET
    | EXPLICIT_CALL_ARGUMENTS_PROFILE_OFFSET
    | AARCH64_SIGNED_ADD_PROFILE_OFFSET
    | PRECISE_NORETURN_PROFILE_OFFSET
    | OBJC_ARC_CONTRACTS_PROFILE_OFFSET
    | TERMINAL_NORETURN_ABI_PROFILE_OFFSET
    | QUALIFIED_ABI_HEADER_PROFILE_OFFSET;
const TWIN_COMBINATIONS: usize = (TABLE_OFFSETS >> 12) as usize + 1;
/// The highest native row with twins.
const LAST_TWIN_ROW: ProfileId = POWER_FLOAT_PROFILE;
/// Native rows with twins: 36 to `LAST_TWIN_ROW`, without the unassigned
/// ids.
const TWIN_ROWS: usize = (LAST_TWIN_ROW - NATIVE_HIR_PROFILE + 1) as usize;

/// Whether `base` (an id without twin offsets) is a native row with twins.
const fn is_twin_row(base: ProfileId) -> bool {
    base >= NATIVE_HIR_PROFILE
        && base <= LAST_TWIN_ROW
        && !(base >= UNASSIGNED_ROWS.0 && base <= UNASSIGNED_ROWS.1)
}

const LEGACY_COUNT: usize = (IR_SCHEMA_VERSION - LEGACY_IR_SCHEMA_VERSION + 1) as usize;

const fn legacy_row(ir_schema: u32) -> SemanticProfile {
    SemanticProfile {
        id: semantic_profile_for_ir(ir_schema),
        ir_schema,
        ssa_schema: SSA_SCHEMA_VERSION,
        decompilation_schema: DECOMPILATION_SCHEMA_VERSION,
        passes: PassSet::LEGACY,
        proto_db: None,
    }
}

/// One row per supported IR schema, in IR schema order.
static LEGACY: [SemanticProfile; LEGACY_COUNT] = {
    let mut rows = [legacy_row(LEGACY_IR_SCHEMA_VERSION); LEGACY_COUNT];
    let mut index = 0;
    while index < LEGACY_COUNT {
        rows[index] = legacy_row(LEGACY_IR_SCHEMA_VERSION + index as u32);
        index += 1;
    }
    rows
};

/// Profiles of the native pipeline, in id order. One row is added per
/// landing; a shipped row is never edited.
///
/// Profile 36: pruned SSA, simplification, branch conditions, call
/// recovery and the C-like emitter. Its `ssa` slot holds the provenance
/// document (SSA schema 9), not the SSA values.
static NATIVE: [SemanticProfile; 33] = [
    native_row(NATIVE_HIR_PROFILE, NATIVE_COVERAGE_IR_SCHEMA_VERSION),
    native_row(AARCH64_PAC_LR_PROFILE, AARCH64_PAC_LR_IR_SCHEMA_VERSION),
    native_row(MIPS_I_PROFILE, MIPS_I_IR_SCHEMA_VERSION),
    native_row(MIPS_O32_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(GO_PANIC_RECOVERY_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(AARCH64_DIT_PROFILE, AARCH64_DIT_IR_SCHEMA_VERSION),
    native_row(MACHO_CLEANUP_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(MACHO_CLEANUP_DIT_PROFILE, AARCH64_DIT_IR_SCHEMA_VERSION),
    native_row(MACHO_CLEANUP_MEMORY_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(
        MACHO_CLEANUP_MEMORY_DIT_PROFILE,
        AARCH64_DIT_IR_SCHEMA_VERSION,
    ),
    native_row(MACHO_CLEANUP_BRANCH_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(
        MACHO_CLEANUP_BRANCH_DIT_PROFILE,
        AARCH64_DIT_IR_SCHEMA_VERSION,
    ),
    native_row(MIPS_HI_LO_PROFILE, MIPS_HI_LO_IR_SCHEMA_VERSION),
    native_row(PPU_CONDITION_PROFILE, PPU_CONDITION_IR_SCHEMA_VERSION),
    native_row(SPU_LOCAL_STORE_PROFILE, SPU_LOCAL_STORE_IR_SCHEMA_VERSION),
    native_row(
        R5900_CONDITIONAL_MOVE_PROFILE,
        R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION,
    ),
    native_row(
        R5900_FLOAT_MEMORY_PROFILE,
        R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION,
    ),
    native_row(
        R5900_QUADWORD_MEMORY_PROFILE,
        R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
    ),
    native_row(MACHO_ARC_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(MACHO_ARC_DIT_PROFILE, AARCH64_DIT_IR_SCHEMA_VERSION),
    native_row(MACHO_ARC_CLEANUP_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(MACHO_ARC_CLEANUP_DIT_PROFILE, AARCH64_DIT_IR_SCHEMA_VERSION),
    native_row(
        AARCH64_VECTOR_COMPARE_ADD_PROFILE,
        AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_VECTOR_COMPARE_ADD_PROFILE,
        AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION,
    ),
    native_row(MACHO_DARWIN_STACK_CHECK_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(
        MACHO_ARC_DARWIN_STACK_CHECK_PROFILE,
        MIPS_O32_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE,
        AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_DARWIN_STACK_CHECK_X12_PROFILE,
        MIPS_O32_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_ARC_DARWIN_STACK_CHECK_X12_PROFILE,
        MIPS_O32_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE,
        AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION,
    ),
    native_row(AARCH64_AES_PROFILE, AARCH64_AES_IR_SCHEMA_VERSION),
    native_row(MACHO_AARCH64_AES_PROFILE, AARCH64_AES_IR_SCHEMA_VERSION),
    native_row(AARCH64_AES_DISPATCH_PROFILE, AARCH64_AES_IR_SCHEMA_VERSION),
];

const fn native_row(id: ProfileId, ir_schema: u32) -> SemanticProfile {
    SemanticProfile {
        id,
        ir_schema,
        ssa_schema: PRUNED_SSA_SCHEMA_VERSION,
        decompilation_schema: NATIVE_DECOMPILATION_SCHEMA_VERSION,
        passes: PassSet::PRUNED_SSA
            .union(PassSet::SIMPLIFY)
            .union(PassSet::CONDITIONS)
            .union(PassSet::CALLS)
            .union(PassSet::EMIT),
        proto_db: None,
    }
}

static X86_VEX_EXTRACT: SemanticProfile =
    native_row(X86_VEX_EXTRACT_PROFILE, X86_VEX_EXTRACT_IR_SCHEMA_VERSION);

/// Dispatch rows after the x86 VEX dispatcher, in id order.
static SYSTEM_DISPATCH: [SemanticProfile; 2] = [
    native_row(
        AARCH64_SYSTEM_DISPATCH_PROFILE,
        AARCH64_SYSTEM_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE,
        AARCH64_SYSTEM_IR_SCHEMA_VERSION,
    ),
];

static X86_PACKED_CONVERT: SemanticProfile = native_row(
    X86_PACKED_CONVERT_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static PE_CATCH_CONTINUATION: SemanticProfile = native_row(
    PE_CATCH_CONTINUATION_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static X86_FLOAT_VALUES: SemanticProfile = native_row(
    X86_FLOAT_VALUES_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static X86_CARRIED_LOAD: SemanticProfile = native_row(
    X86_CARRIED_LOAD_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static I386_ABI: SemanticProfile = native_row(I386_ABI_PROFILE, I386_ABI_IR_SCHEMA_VERSION);

static X86_GUARD_DISPATCH: SemanticProfile = native_row(
    X86_GUARD_DISPATCH_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static PE_RESOURCE_CALLS: SemanticProfile = native_row(
    PE_RESOURCE_CALLS_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static SYSTEM_FLOAT_VALUES: SemanticProfile = native_row(
    SYSTEM_FLOAT_VALUES_PROFILE,
    AARCH64_PE_GAPS_IR_SCHEMA_VERSION,
);

static PE_I386_IMPORT_THUNKS: SemanticProfile = native_row(
    PE_I386_IMPORT_THUNKS_PROFILE,
    AARCH64_PE_GAPS_IR_SCHEMA_VERSION,
);

static POWER_FLOAT: SemanticProfile =
    native_row(POWER_FLOAT_PROFILE, POWER_FLOAT_IR_SCHEMA_VERSION);

static AARCH64_PE_GAPS: SemanticProfile =
    native_row(AARCH64_PE_GAPS_PROFILE, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);

/// The native row of an id below 0x1000 with twins: 36 to `LAST_TWIN_ROW`.
/// The slots of the unassigned ids hold row 75 and are never served.
const fn twin_base(index: usize) -> SemanticProfile {
    if index == (POWER_FLOAT_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return POWER_FLOAT;
    }
    if index == (PE_I386_IMPORT_THUNKS_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return PE_I386_IMPORT_THUNKS;
    }
    if index == (SYSTEM_FLOAT_VALUES_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return SYSTEM_FLOAT_VALUES;
    }
    if index == (AARCH64_PE_GAPS_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return AARCH64_PE_GAPS;
    }
    if index == (I386_ABI_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return I386_ABI;
    }
    if index == (X86_GUARD_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return X86_GUARD_DISPATCH;
    }
    if index == (PE_RESOURCE_CALLS_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return PE_RESOURCE_CALLS;
    }
    if index < NATIVE.len() {
        NATIVE[index]
    } else if index == NATIVE.len() {
        X86_VEX_EXTRACT
    } else if index <= NATIVE.len() + SYSTEM_DISPATCH.len() {
        SYSTEM_DISPATCH[index - NATIVE.len() - 1]
    } else if index == NATIVE.len() + SYSTEM_DISPATCH.len() + 1 {
        X86_PACKED_CONVERT
    } else if index == NATIVE.len() + SYSTEM_DISPATCH.len() + 2 {
        PE_CATCH_CONTINUATION
    } else if index == NATIVE.len() + SYSTEM_DISPATCH.len() + 3 {
        X86_FLOAT_VALUES
    } else {
        X86_CARRIED_LOAD
    }
}

/// A native row with the twin offsets in `flags` (a multiple of 0x1000)
/// applied: call-site evidence changes the pseudocode schema, readable changes
/// the layout, system lifts with IR schema 47, and explicit arguments mark
/// uncertainty at calls. The signed-add twin adds an AArch64 condition rewrite.
const fn twin_row(base: SemanticProfile, flags: ProfileId) -> SemanticProfile {
    let mut row = base;
    row.id = base.id + flags;
    if flags & CALL_SITE_PROFILE_OFFSET != 0 {
        row.decompilation_schema = CALL_SITE_DECOMPILATION_SCHEMA_VERSION;
    }
    if flags & READABLE_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::READABLE);
    }
    if flags & SYSTEM_PROFILE_OFFSET != 0 {
        row.ir_schema = AARCH64_SYSTEM_IR_SCHEMA_VERSION;
    }
    if flags & EXPLICIT_CALL_ARGUMENTS_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::EXPLICIT_CALL_ARGUMENTS);
    }
    if flags & AARCH64_SIGNED_ADD_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::AARCH64_SIGNED_ADD);
    }
    if flags & PRECISE_NORETURN_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::PRECISE_NORETURN);
    }
    if flags & OBJC_ARC_CONTRACTS_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::OBJC_ARC_CONTRACTS);
    }
    if flags & TERMINAL_NORETURN_ABI_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::TERMINAL_NORETURN_ABI);
    }
    if flags & QUALIFIED_ABI_HEADER_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::QUALIFIED_ABI_HEADER);
    }
    row
}

/// Every combination of the twin offsets for each native row 36 to 75, in
/// that order. Rows 69 to 75 have no system twin (69 is x86-only, 70 and
/// 71 are system dispatchers already, 72 dispatches over 70, 73 over 72, 74
/// over 73 and 75 over 74).
/// Row 69 also has no signed-add twin.
static TWINS: [[SemanticProfile; TWIN_ROWS]; TWIN_COMBINATIONS] = {
    let mut table = [[twin_base(0); TWIN_ROWS]; TWIN_COMBINATIONS];
    let mut flags = 0;
    while flags < TWIN_COMBINATIONS {
        let mut index = 0;
        while index < TWIN_ROWS {
            table[flags][index] = twin_row(twin_base(index), (flags as ProfileId) << 12);
            index += 1;
        }
        flags += 1;
    }
    table
};

fn twin_slot(id: ProfileId) -> Option<&'static SemanticProfile> {
    if id & LAZY_OFFSETS != 0 {
        return twin_slot(id & !LAZY_OFFSETS).map(|row| lazy_twin(row, id & LAZY_OFFSETS));
    }
    let base = id & !TABLE_OFFSETS;
    let flags = id & TABLE_OFFSETS;
    if !is_twin_row(base)
        || id & !(TABLE_OFFSETS | 0xfff) != 0
        || (flags & SYSTEM_PROFILE_OFFSET != 0 && base > AARCH64_AES_DISPATCH_PROFILE)
        || (flags & AARCH64_SIGNED_ADD_PROFILE_OFFSET != 0 && base == X86_VEX_EXTRACT_PROFILE)
    {
        return None;
    }
    Some(&TWINS[(flags >> 12) as usize][(base - NATIVE_HIR_PROFILE) as usize])
}

/// The twin of the table row `row` with the lazy offsets `lazy` added (a
/// nonzero subset of `LAZY_OFFSETS`): the row with each offset's pass. Made
/// once per id and kept for the process, so at most one per table row and
/// combination.
fn lazy_twin(row: &'static SemanticProfile, lazy: ProfileId) -> &'static SemanticProfile {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static MADE: OnceLock<Mutex<HashMap<ProfileId, &'static SemanticProfile>>> = OnceLock::new();
    debug_assert!(lazy != 0 && lazy & !LAZY_OFFSETS == 0 && row.id & LAZY_OFFSETS == 0);
    let id = row.id | lazy;
    // A function asks for some twenty twins as its profile is put together:
    // each thread remembers the ones it was given, and takes the lock only
    // for one it has not seen. The twin is the same reference either way.
    const MAX_REMEMBERED: usize = 4096;
    thread_local! {
        static SEEN: std::cell::RefCell<super::id_hash::IdMap<ProfileId, &'static SemanticProfile>> =
            std::cell::RefCell::default();
    }
    if let Some(twin) = SEEN.with(|seen| seen.borrow().get(&id).copied()) {
        return twin;
    }
    let twin = lazy_twin_shared(row, lazy, id, &MADE);
    SEEN.with(|seen| {
        let mut seen = seen.borrow_mut();
        if seen.len() < MAX_REMEMBERED {
            seen.insert(id, twin);
        }
    });
    twin
}

/// [`lazy_twin`]'s twin from the table every thread shares, made on first
/// use.
fn lazy_twin_shared(
    row: &'static SemanticProfile,
    lazy: ProfileId,
    id: ProfileId,
    made: &std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<ProfileId, &'static SemanticProfile>>,
    >,
) -> &'static SemanticProfile {
    let mut made = made
        .get_or_init(std::sync::Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *made.entry(id).or_insert_with(|| {
        let mut twin = *row;
        twin.id = id;
        if lazy & OBJC_MESSAGES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::OBJC_MESSAGES);
        }
        if lazy & CONSTANT_LITERALS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CONSTANT_LITERALS);
        }
        if lazy & LIBRARY_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::LIBRARY_TYPES);
        }
        if lazy & READABLE_TEXT_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::READABLE_TEXT);
        }
        if lazy & INFERRED_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::INFERRED_TYPES);
        }
        if lazy & READABLE_STRUCTURE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::READABLE_STRUCTURE);
        }
        if lazy & READABLE_DECLARATIONS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::READABLE_DECLARATIONS);
        }
        if lazy & NAMED_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::NAMED_TYPES);
        }
        if lazy & EXACT_CASTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::EXACT_CASTS);
        }
        if lazy & STRUCT_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::STRUCT_TYPES);
        }
        if lazy & PROPAGATED_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::PROPAGATED_TYPES);
        }
        if lazy & CALLEE_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALLEE_TYPES);
        }
        if lazy & ARRAY_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARRAY_TYPES);
        }
        if lazy & CAST_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CAST_TYPES);
        }
        if lazy & NAMES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::NAMES);
        }
        if lazy & RETURN_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::RETURN_TYPES);
        }
        if lazy & USE_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::USE_TYPES);
        }
        if lazy & MBA_ADD_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::MBA_ADD);
        }
        Box::leak(Box::new(twin))
    })
}

/// The profile with twin offsets added or removed, when that profile exists;
/// otherwise the profile as it is.
fn with_offsets(
    profile_: &'static SemanticProfile,
    add: ProfileId,
    remove: ProfileId,
) -> &'static SemanticProfile {
    if twin_slot(profile_.id).is_none() {
        return profile_;
    }
    twin_slot((profile_.id | add) & !remove).unwrap_or(profile_)
}

/// The id with every twin offset removed: the native row whose lift and
/// passes decide which features a profile has.
pub(crate) const fn base_profile_id(id: ProfileId) -> ProfileId {
    let base = id & !TWIN_OFFSETS;
    if id <= (TWIN_OFFSETS | 0xfff) && is_twin_row(base) {
        base
    } else {
        id
    }
}

/// The id with only the call-site-evidence offset removed.
pub(crate) const fn evidence_base_id(id: ProfileId) -> ProfileId {
    if base_profile_id(id) != id || (id >= NATIVE_HIR_PROFILE && id <= 0xfff) {
        id & !CALL_SITE_PROFILE_OFFSET
    } else {
        id
    }
}

/// Whether the profile is a system twin (IR schema 47) of a native row.
pub(crate) const fn is_system_twin(id: ProfileId) -> bool {
    base_profile_id(id) != id && id & SYSTEM_PROFILE_OFFSET != 0
}

pub(crate) fn with_call_site_evidence(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CALL_SITE_PROFILE_OFFSET, 0)
}

/// The readable twin of a native profile; any other profile as it is.
pub(crate) fn with_readable(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, READABLE_PROFILE_OFFSET, 0)
}

/// The profile a readable twin was made from.
pub(crate) fn without_readable(profile_: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(profile_, 0, READABLE_PROFILE_OFFSET)
}

/// The twin for current call-argument presentation.
pub(crate) fn with_explicit_call_arguments(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, EXPLICIT_CALL_ARGUMENTS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_explicit_call_arguments(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, EXPLICIT_CALL_ARGUMENTS_PROFILE_OFFSET)
}

/// Enable signed-add recovery on a dispatcher or a selected native profile.
pub(crate) fn with_aarch64_signed_add(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, AARCH64_SIGNED_ADD_PROFILE_OFFSET, 0)
}

pub(crate) fn with_precise_noreturn(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, PRECISE_NORETURN_PROFILE_OFFSET, 0)
}

/// A separately keyed version of ARC import signatures. Older profile IDs
/// retain their saved output and callee-source digest.
pub(crate) fn with_objc_arc_contracts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, OBJC_ARC_CONTRACTS_PROFILE_OFFSET, 0)
}

fn without_objc_arc_contracts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, OBJC_ARC_CONTRACTS_PROFILE_OFFSET)
}

pub(crate) fn with_terminal_noreturn_abi(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, TERMINAL_NORETURN_ABI_PROFILE_OFFSET, 0)
}

fn without_terminal_noreturn_abi(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, TERMINAL_NORETURN_ABI_PROFILE_OFFSET)
}

pub(crate) fn with_qualified_abi_header(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, QUALIFIED_ABI_HEADER_PROFILE_OFFSET, 0)
}

fn without_qualified_abi_header(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, QUALIFIED_ABI_HEADER_PROFILE_OFFSET)
}

/// The Objective-C message twin of a native profile (sweep profile v117).
pub(crate) fn with_objc_messages(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, OBJC_MESSAGES_PROFILE_OFFSET, 0)
}

fn without_objc_messages(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, OBJC_MESSAGES_PROFILE_OFFSET)
}

/// The constant-literal twin of a native profile (`literals`); any other
/// profile as it is.
pub(crate) fn with_constant_literals(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CONSTANT_LITERALS_PROFILE_OFFSET, 0)
}

/// The profile a constant-literal twin was made from.
pub(crate) fn without_constant_literals(
    profile_: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(profile_, 0, CONSTANT_LITERALS_PROFILE_OFFSET)
}

/// The library-types twin of a native profile; any other profile as it is.
pub(crate) fn with_library_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, LIBRARY_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_library_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, LIBRARY_TYPES_PROFILE_OFFSET)
}

/// The readable-text twin of a native profile; any other profile as it is.
pub(crate) fn with_readable_text(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, READABLE_TEXT_PROFILE_OFFSET, 0)
}

pub(crate) fn without_readable_text(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, READABLE_TEXT_PROFILE_OFFSET)
}

/// The inferred-types twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_inferred_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, INFERRED_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_inferred_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, INFERRED_TYPES_PROFILE_OFFSET)
}

/// The readable-structure twin of a native profile; any other profile as
/// it is.
pub(crate) fn with_readable_structure(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, READABLE_STRUCTURE_PROFILE_OFFSET, 0)
}

pub(crate) fn without_readable_structure(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, READABLE_STRUCTURE_PROFILE_OFFSET)
}

/// The readable-declarations twin of a native profile; any other profile
/// as it is.
pub(crate) fn with_readable_declarations(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, READABLE_DECLARATIONS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_readable_declarations(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, READABLE_DECLARATIONS_PROFILE_OFFSET)
}

/// The named-types twin of a native profile; any other profile as it is.
pub(crate) fn with_named_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, NAMED_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_named_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, NAMED_TYPES_PROFILE_OFFSET)
}

/// The exact-casts twin of a native profile; any other profile as it is.
pub(crate) fn with_exact_casts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, EXACT_CASTS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_exact_casts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, EXACT_CASTS_PROFILE_OFFSET)
}

/// The struct-types twin of a native profile; any other profile as it is.
pub(crate) fn with_struct_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, STRUCT_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_struct_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, STRUCT_TYPES_PROFILE_OFFSET)
}

/// The propagated-types twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_propagated_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, PROPAGATED_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_propagated_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, PROPAGATED_TYPES_PROFILE_OFFSET)
}

/// The callee-types twin of a native profile; any other profile as it is.
pub(crate) fn with_callee_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CALLEE_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_callee_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, CALLEE_TYPES_PROFILE_OFFSET)
}

/// The array-types twin of a native profile; any other profile as it is.
pub(crate) fn with_array_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, ARRAY_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_array_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, ARRAY_TYPES_PROFILE_OFFSET)
}

/// The cast-types twin of a native profile; any other profile as it is.
pub(crate) fn with_cast_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CAST_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_cast_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, CAST_TYPES_PROFILE_OFFSET)
}

/// The names twin of a native profile; any other profile as it is.
pub(crate) fn with_names(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, NAMES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_names(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, NAMES_PROFILE_OFFSET)
}

/// The return-types twin of a native profile; any other profile as it is.
pub(crate) fn with_return_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, RETURN_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_return_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, RETURN_TYPES_PROFILE_OFFSET)
}

/// The use-types twin of a native profile; any other profile as it is.
pub(crate) fn with_use_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, USE_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_use_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, USE_TYPES_PROFILE_OFFSET)
}

/// The mixed Boolean-arithmetic twin of a native profile; any other
/// profile as it is.
pub(crate) fn with_mba_add(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, MBA_ADD_PROFILE_OFFSET, 0)
}

pub(crate) fn without_mba_add(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, MBA_ADD_PROFILE_OFFSET)
}

/// The Objective-C message twin of a selection for a Mach-O graph, the
/// only format whose calls the annotation reads; any other graph keeps the
/// selection, and so the bytes, of its earlier profile.
pub(crate) fn with_objc_messages_for_graph(
    selected: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if graph.format == "macho" {
        with_objc_messages(selected)
    } else {
        selected
    }
}

pub(crate) fn graph_has_terminal_call(graph: &crate::analysis::FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.successors.is_empty()
            && block.instructions.last().is_some_and(|instruction| {
                // MIPS call effects may be lifted alongside the delay
                // slot. The emitter checks the actual effect in both cases.
                matches!(
                    instruction.flow.as_str(),
                    "call" | "indirect_call" | crate::analysis::MIPS_SLOT_END
                )
            })
    })
}

fn without_precise_noreturn(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, PRECISE_NORETURN_PROFILE_OFFSET)
}

pub(crate) fn with_precise_noreturn_for_graph(
    selected: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if graph_has_terminal_call(graph) {
        with_precise_noreturn(selected)
    } else {
        selected
    }
}

/// Only the current dispatch rows choose a base at query time. All other
/// signed-add rows describe a concrete selection and replay it as saved.
fn signed_add_dispatch_base(
    requested: &'static SemanticProfile,
) -> Option<&'static SemanticProfile> {
    matches!(
        base_profile_id(requested.id),
        AARCH64_SYSTEM_DISPATCH_PROFILE
            | MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE
            | X86_PACKED_CONVERT_PROFILE
            | PE_CATCH_CONTINUATION_PROFILE
            | X86_FLOAT_VALUES_PROFILE
            | X86_CARRIED_LOAD_PROFILE
            | AARCH64_PE_GAPS_PROFILE
            | I386_ABI_PROFILE
            | X86_GUARD_DISPATCH_PROFILE
            | PE_RESOURCE_CALLS_PROFILE
            | SYSTEM_FLOAT_VALUES_PROFILE
            | PE_I386_IMPORT_THUNKS_PROFILE
            | POWER_FLOAT_PROFILE
    )
    .then(|| with_offsets(requested, 0, AARCH64_SIGNED_ADD_PROFILE_OFFSET))
}

/// The same profile without call-site evidence.
fn without_call_site_evidence(
    requested: &'static SemanticProfile,
) -> Option<&'static SemanticProfile> {
    profile(evidence_base_id(requested.id))
}

/// Look a profile up by id.
pub fn profile(id: ProfileId) -> Option<&'static SemanticProfile> {
    if let Some(row) = twin_slot(id) {
        return Some(row);
    }
    LEGACY.iter().find(|profile| profile.id == id)
}

/// `current()`'s dispatcher without call-site evidence or readability (IR
/// schema 48, sweep profile v116).
pub(crate) fn x86_carried_load() -> &'static SemanticProfile {
    &TWINS[0][(X86_CARRIED_LOAD_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// The dispatcher of `current()` for sweep profile v114, without call-site
/// evidence or readability (IR schema 48).
pub(crate) fn pe_catch_continuation() -> &'static SemanticProfile {
    &TWINS[0][(PE_CATCH_CONTINUATION_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 73 for a PE32+ x86-64 graph that selected the plain native row, the
/// VEX extraction row or row 72 and has a continuation that only an
/// exception reaches; otherwise the profile itself, so any other function
/// keeps the bytes of its earlier profile. Row 73 lifts with IR schema 48,
/// which lifts everything the schemas of those rows do, and reports
/// floating-point results as row 72 does.
pub(crate) fn with_pe_catch_continuation(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native() || base == x86_vex_extract() || base == x86_packed_convert())
        && super::pe_catch::has_continuations(graph)
    {
        pe_catch_continuation()
    } else {
        base
    }
}

/// Whether a PE32+ x86-64 graph has a call: a call instruction, or a block
/// that leaves the function by a jump (a tail call). Only a call can find
/// a carried return register. The detached blocks of a continuation that
/// only an exception reaches count when it is rendered
/// (`pe_catch::has_continuations`): its routine is decompiled under the
/// function's profile, so a call there is shown as row 75 shows it.
pub(crate) fn graph_has_pe_x64_call(graph: &crate::analysis::FunctionGraph) -> bool {
    let has_call = |block: &crate::analysis::Block| {
        block
            .instructions
            .iter()
            .any(|record| matches!(record.flow.as_str(), "call" | "indirect_call"))
            || (block.successors.is_empty()
                && block.instructions.last().is_some_and(|record| {
                    matches!(record.flow.as_str(), "branch" | "indirect_branch")
                }))
    };
    graph.architecture == "x86_64"
        && graph.format == "pe"
        && (graph.blocks.iter().any(has_call)
            || (super::pe_catch::has_continuations(graph)
                && graph
                    .exception_cleanup
                    .iter()
                    .flat_map(|cleanup| &cleanup.blocks)
                    .any(has_call)))
}

/// `current()`'s dispatcher without call-site evidence or readability (IR
/// schema 48, sweep profile v123).
pub(crate) fn pe_resource_calls() -> &'static SemanticProfile {
    &TWINS[0][(PE_RESOURCE_CALLS_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 82 for a PE32+ x86-64 graph that selected the plain native row, the
/// VEX extraction row or one of rows 72 to 75 and 81, and calls a resource
/// loader through an import slot; otherwise the profile itself, so any
/// other function keeps the bytes of its earlier profile. Row 82 does what
/// those rows do (IR schema 48) and adds the resource notes.
pub(crate) fn with_pe_resource_calls(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native()
        || base == x86_vex_extract()
        || base == x86_packed_convert()
        || base == pe_catch_continuation()
        || base == x86_float_values()
        || base == x86_carried_load()
        || base == x86_guard_dispatch())
        && super::resource_calls::graph_calls_resource_loader(graph)
    {
        pe_resource_calls()
    } else {
        base
    }
}

/// The dispatcher of sweep profile v122 without call-site evidence or
/// readability (IR schema 48).
pub(crate) fn x86_guard_dispatch() -> &'static SemanticProfile {
    &TWINS[0][(X86_GUARD_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// `current()`'s dispatcher after row 82, without call-site evidence or
/// readability (IR schema 60, floating-point return values of the System V
/// AMD64 and AAPCS64 conventions rendered).
pub(crate) fn system_float_values() -> &'static SemanticProfile {
    &TWINS[0][(SYSTEM_FLOAT_VALUES_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// `current()`'s dispatcher after row 83, without call-site evidence or
/// readability (IR schema 60, PE32 i386 import thunks named).
pub(crate) fn pe_i386_import_thunks() -> &'static SemanticProfile {
    &TWINS[0][(PE_I386_IMPORT_THUNKS_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// `current()`'s dispatcher after row 84, without call-site evidence or
/// readability (IR schema 61, PowerPC floating point and the PowerPC rules
/// that came with it).
pub(crate) fn power_float() -> &'static SemanticProfile {
    &TWINS[0][(POWER_FLOAT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Whether row 85 decides a graph: a PowerPC graph (ELF or DOL).
pub(crate) fn graph_is_power(graph: &crate::analysis::FunctionGraph) -> bool {
    crate::power::Variant::for_architecture(&graph.architecture).is_some()
        && (graph.format == "elf" || graph.format == crate::dol::FORMAT)
}

/// Row 85 for a PowerPC graph; otherwise the profile itself, so any other
/// function keeps the bytes of its earlier profile.
pub(crate) fn with_power_float(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if graph_is_power(graph) {
        power_float()
    } else {
        base
    }
}

/// Whether a profile has the PowerPC rules of row 85 (its own row and its
/// twins).
pub(crate) const fn has_power_float(id: ProfileId) -> bool {
    base_profile_id(id) == POWER_FLOAT_PROFILE
}

/// Row 84 for a PE32 i386 graph with a direct call whose earlier selection
/// is row 79 (the 32-bit x86 call model); otherwise the profile itself, so
/// any other function keeps the bytes of its earlier profile. Only a direct
/// call can reach a thunk, so a graph without one keeps row 79.
pub(crate) fn with_pe_i386_import_thunks(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    let direct_call = || {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|record| record.flow == "call")
    };
    if base == i386_abi() && graph.format == "pe" && graph.architecture == "i386" && direct_call() {
        pe_i386_import_thunks()
    } else {
        base
    }
}

/// Row 83 for a System V AMD64 or AAPCS64 graph whose earlier selection is
/// a plain row of its format and architecture; otherwise the profile
/// itself, so any other function keeps the bytes of its earlier profile.
/// The rows the earlier selection can be are those whose lift and passes
/// row 83's schema 60 includes. PE32+ x86-64 graphs keep their Microsoft
/// x64 selection (rows 72 to 82), and a Mach-O AArch64 graph keeps an ARC
/// or cleanup row's selection and its document.
pub(crate) fn with_system_float_values(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    let base_id = base_profile_id(base.id);
    let plain = if graph.architecture == "x86_64" {
        // Not PE: a PE32+ x86-64 graph is Microsoft x64 and rows 72 to 82
        // already render or report its floating-point values.
        graph.format != "pe" && base_id == MIPS_O32_PROFILE
    } else if crate::aarch64::is_aarch64(&graph.architecture) {
        // A Go panic-recovery function keeps row 40: its document is stored
        // only under that row (`decomp_store`), so replacing it would lose
        // the recovery document.
        matches!(
            base_id,
            MIPS_O32_PROFILE
                | AARCH64_DIT_PROFILE
                | AARCH64_VECTOR_COMPARE_ADD_PROFILE
                | AARCH64_AES_PROFILE
                | AARCH64_PE_GAPS_PROFILE
        )
    } else {
        false
    };
    if plain { system_float_values() } else { base }
}

/// Row 81 where row 75 was selected (a PE32+ x86-64 graph with a call);
/// otherwise the profile itself, so any other function keeps the bytes of
/// its earlier profile.
pub(crate) fn with_x86_guard_dispatch(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base == x86_carried_load() && graph_has_pe_x64_call(graph) {
        x86_guard_dispatch()
    } else {
        base
    }
}

/// The dispatcher of sweep profile v120 without call-site evidence or
/// readability (IR schema 49).
pub(crate) fn i386_abi() -> &'static SemanticProfile {
    &TWINS[0][(I386_ABI_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 79 for a PE i386 graph that selected the plain native row;
/// otherwise the profile itself, so any other function keeps the bytes of
/// its earlier profile. IR schema 49 lifts everything the native row's
/// schema does, and models the calls of PE i386 graphs only.
pub(crate) fn with_i386_abi(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base == native() && graph.format == "pe" && graph.architecture == "i386" {
        i386_abi()
    } else {
        base
    }
}

/// The dispatcher of sweep profile v121 without call-site evidence or
/// readability (IR schema 60).
pub(crate) fn aarch64_pe_gaps() -> &'static SemanticProfile {
    &TWINS[0][(AARCH64_PE_GAPS_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 80 for a PE or ELF AArch64 graph whose selection is the plain native
/// row, the AdvSIMD compare-add or AES row, or a system twin of one, and
/// that has an instruction IR schema 60 lifts and that selection leaves
/// opaque; otherwise the selection itself, so every other function keeps the
/// bytes of its earlier profile. Schema 60 lifts everything those rows do.
/// Mach-O graphs keep their selection.
pub(crate) fn with_aarch64_pe_gaps(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    let plain = matches!(
        base_profile_id(base.id),
        MIPS_O32_PROFILE | AARCH64_VECTOR_COMPARE_ADD_PROFILE | AARCH64_AES_PROFILE
    ) && base.id & !(SYSTEM_PROFILE_OFFSET | 0xfff) == 0;
    if plain && graph.format != "macho" && graph_has_aarch64_pe_gaps(graph, base.ir_schema) {
        aarch64_pe_gaps()
    } else {
        base
    }
}

/// The dispatcher of sweep profile v115 without call-site evidence or
/// readability (IR schema 48, floating-point arguments and return values
/// rendered).
pub(crate) fn x86_float_values() -> &'static SemanticProfile {
    &TWINS[0][(X86_FLOAT_VALUES_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 74 for a PE32+ x86-64 graph that selected the plain native row, the
/// VEX extraction row, row 72 or row 73 and that row 72's rule picks (a
/// packed conversion, or an instruction that names XMM0 to XMM3 first);
/// otherwise the profile itself, so any other function keeps the bytes of
/// its earlier profile. Row 74 renders exception continuations as row 73
/// does.
pub(crate) fn with_x86_float_values(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native()
        || base == x86_vex_extract()
        || base == x86_packed_convert()
        || base == pe_catch_continuation())
        && with_x86_packed_convert(native(), graph) == x86_packed_convert()
    {
        x86_float_values()
    } else {
        base
    }
}

/// Row 75 for a PE32+ x86-64 graph that selected the plain native row, the
/// VEX extraction row or rows 72 to 74 and has a call; otherwise the
/// profile itself, so any other function keeps the bytes of its earlier
/// profile. Row 75 lifts with IR schema 48, which lifts everything the
/// schemas of those rows do, renders exception continuations as row 73
/// does and floating-point values as row 74 does.
pub(crate) fn with_x86_carried_load(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native()
        || base == x86_vex_extract()
        || base == x86_packed_convert()
        || base == pe_catch_continuation()
        || base == x86_float_values())
        && graph_has_pe_x64_call(graph)
    {
        x86_carried_load()
    } else {
        base
    }
}

/// The dispatcher of `current()` before sweep profile v114, without
/// call-site evidence or readability (IR schema 48).
pub(crate) fn x86_packed_convert() -> &'static SemanticProfile {
    &TWINS[0][(X86_PACKED_CONVERT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 72 for a PE32+ x86-64 graph that selected the plain native row or
/// the VEX extraction row and has a packed conversion IR schema 48 lifts,
/// or an instruction that names XMM0 to XMM3 first (the row reports a
/// floating-point return value or call argument its text does not show);
/// otherwise the profile itself, so any other function keeps the bytes of
/// its earlier profile. Schema 48 lifts everything schema 46 does.
pub(crate) fn with_x86_packed_convert(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native() || base == x86_vex_extract())
        && (graph_has_x86_packed_convert(graph) || graph_has_x86_xmm_argument_write(graph))
    {
        x86_packed_convert()
    } else {
        base
    }
}

/// The dispatcher of `current()` before IR schema 48, without call-site
/// evidence or readability.
pub(crate) fn aarch64_system_dispatch() -> &'static SemanticProfile {
    &TWINS[0][(AARCH64_SYSTEM_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// The Mach-O dispatcher of sweep profile v96, without readability.
pub(crate) fn macho_aarch64_system_dispatch() -> &'static SemanticProfile {
    &TWINS[0][(MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// The system twin of a selected native profile when the graph has an A64
/// instruction that IR schema 47 lifts and the profile's own schema leaves
/// opaque; otherwise the profile itself, so a function without one keeps
/// the bytes of its earlier profile. Call-site evidence and readability
/// carry over.
pub(crate) fn with_aarch64_system(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if is_system_twin(base.id)
        || base_profile_id(base.id) > AARCH64_AES_DISPATCH_PROFILE
        || !graph_has_aarch64_system(graph, base.ir_schema)
    {
        return base;
    }
    with_offsets(base, SYSTEM_PROFILE_OFFSET, 0)
}

/// The legacy profile of an IR schema. An unsupported schema maps to the
/// row of the current IR schema, as `semantic_profile_for_ir` does; callers
/// reject unsupported schemas before any artifact is matched.
pub fn legacy_for_ir(ir_schema: u32) -> &'static SemanticProfile {
    let index = if supports_schema(ir_schema) && ir_schema <= IR_SCHEMA_VERSION {
        (ir_schema - LEGACY_IR_SCHEMA_VERSION) as usize
    } else {
        LEGACY_COUNT - 1
    };
    &LEGACY[index]
}

/// The dispatcher for new semantic artifacts, with call-site evidence,
/// explicit call argument uncertainty, signed AArch64 addition conditions,
/// and synthetic no-fallthrough labels.
pub fn current() -> &'static SemanticProfile {
    with_mba_add(before_mba_add())
}

/// The dispatcher of `current()` before the mixed Boolean-arithmetic
/// layer: the use-types twin of the one before.
pub(crate) fn before_mba_add() -> &'static SemanticProfile {
    with_use_types(before_use_types())
}

/// The dispatcher of `current()` before the use-types layer: the
/// return-types twin of the one before.
pub(crate) fn before_use_types() -> &'static SemanticProfile {
    with_return_types(before_return_types())
}

/// The dispatcher of `current()` before the return-types layer: the names
/// twin of the one before.
pub(crate) fn before_return_types() -> &'static SemanticProfile {
    with_names(before_names())
}

/// The dispatcher of `current()` before the names layer: the cast-types
/// twin of the one before.
pub(crate) fn before_names() -> &'static SemanticProfile {
    with_cast_types(before_cast_types())
}

/// The dispatcher of `current()` before the cast-types layer: the
/// array-types twin of the one before.
pub(crate) fn before_cast_types() -> &'static SemanticProfile {
    with_array_types(before_array_types())
}

/// The dispatcher of `current()` before the array-types layer: the
/// callee-types twin of the one before, the first id above 32 bits.
pub(crate) fn before_array_types() -> &'static SemanticProfile {
    with_callee_types(before_callee_types())
}

/// The dispatcher of `current()` before the callee-types layer: the
/// propagated-types twin of the one before. The last id of the former
/// `u32` scheme.
pub(crate) fn before_callee_types() -> &'static SemanticProfile {
    with_propagated_types(before_propagated_types())
}

/// The dispatcher of `current()` before the propagated-types layer: the
/// struct-types twin of the one before.
pub(crate) fn before_propagated_types() -> &'static SemanticProfile {
    with_struct_types(before_struct_types())
}

/// The dispatcher of `current()` before the struct-types layer: the
/// exact-casts twin of the one before.
pub(crate) fn before_struct_types() -> &'static SemanticProfile {
    with_exact_casts(before_exact_casts())
}

/// The dispatcher of `current()` before the exact-casts layer: the
/// named-types twin of the one before.
pub(crate) fn before_exact_casts() -> &'static SemanticProfile {
    with_named_types(before_named_types())
}

/// The dispatcher of `current()` before the named-types layer: the
/// readable-declarations twin of the one before.
pub(crate) fn before_named_types() -> &'static SemanticProfile {
    with_readable_declarations(before_readable_declarations())
}

/// The dispatcher of `current()` before the readable-declarations layer:
/// the readable-structure twin of the one before.
pub(crate) fn before_readable_declarations() -> &'static SemanticProfile {
    with_readable_structure(before_readable_structure())
}

/// The dispatcher of `current()` before the readable-structure layer: the
/// inferred-types twin of the one before.
pub(crate) fn before_readable_structure() -> &'static SemanticProfile {
    with_inferred_types(before_inferred_types())
}

/// The dispatcher of `current()` before types inferred from use: the
/// readable-text twin of the one before.
pub(crate) fn before_inferred_types() -> &'static SemanticProfile {
    with_readable_text(before_readable_text())
}

/// The dispatcher of `current()` before the readable-text layer: the
/// library-types twin of the one before.
pub(crate) fn before_readable_text() -> &'static SemanticProfile {
    with_library_types(before_library_types())
}

/// The dispatcher of `current()` before library types: the constant-literal
/// twin of the one before.
pub(crate) fn before_library_types() -> &'static SemanticProfile {
    with_constant_literals(before_constant_literals())
}

/// The dispatcher of `current()` before constant literals: the Objective-C
/// message twin of the one before.
pub fn before_constant_literals() -> &'static SemanticProfile {
    with_objc_messages(before_objc_messages())
}

/// The dispatcher of `current()` before Objective-C message annotations.
pub(crate) fn before_objc_messages() -> &'static SemanticProfile {
    with_qualified_abi_header(with_terminal_noreturn_abi(with_objc_arc_contracts(
        with_precise_noreturn(with_aarch64_signed_add(with_explicit_call_arguments(
            with_readable(with_call_site_evidence(power_float())),
        ))),
    )))
}

/// The dispatcher new artifacts were generated under before the
/// readability layer: the call-site-evidence twin of `X86_VEX_EXTRACT`.
pub fn before_readable() -> &'static SemanticProfile {
    with_call_site_evidence(x86_vex_extract())
}

pub(crate) fn x86_vex_extract() -> &'static SemanticProfile {
    &X86_VEX_EXTRACT
}

pub(crate) fn with_x86_vex_extract(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base == native() && graph_has_x86_vex_extract(graph) {
        x86_vex_extract()
    } else {
        base
    }
}

/// The requested sweep profile chooses the inherited IR44 branches or
/// one of two verified IR36 call contracts. Its key stores IR44.
pub(crate) fn macho_darwin_stack_check_dispatch() -> &'static SemanticProfile {
    &NATIVE[(MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn macho_darwin_stack_check_x12_dispatch() -> &'static SemanticProfile {
    &NATIVE[(MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn aarch64_aes_dispatch() -> &'static SemanticProfile {
    &NATIVE[(AARCH64_AES_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

fn with_aarch64_aes(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if let Some(variant) = aarch64_aes_variant(base)
        && graph_has_aarch64_aes(graph)
    {
        return variant;
    }
    base
}

fn aarch64_aes_variant(base: &'static SemanticProfile) -> Option<&'static SemanticProfile> {
    let id = match base.id {
        AARCH64_VECTOR_COMPARE_ADD_PROFILE => AARCH64_AES_PROFILE,
        MACHO_VECTOR_COMPARE_ADD_PROFILE => MACHO_AARCH64_AES_PROFILE,
        _ => return None,
    };
    profile(id)
}

/// Reuse the established AES eligibility rules without switching other previews
/// to newer profiles. The graph is already bounded by the preview instruction limit.
pub(crate) fn with_preview_aarch64_aes(
    prior: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
    callees: &dyn super::calls::CalleeSource,
) -> &'static SemanticProfile {
    if prior == native() && graph_has_aarch64_aes(graph) {
        let base = for_graph_with_callees(macho_darwin_stack_check_x12_dispatch(), graph, callees);
        if let Some(variant) = aarch64_aes_variant(base) {
            return variant;
        }
    }
    prior
}

pub(crate) fn macho_vector_compare_add() -> &'static SemanticProfile {
    &NATIVE[(MACHO_VECTOR_COMPARE_ADD_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn aarch64_vector_compare_add() -> &'static SemanticProfile {
    &NATIVE[(AARCH64_VECTOR_COMPARE_ADD_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn r5900_conditional_move() -> &'static SemanticProfile {
    &NATIVE[(R5900_CONDITIONAL_MOVE_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn r5900_float_memory() -> &'static SemanticProfile {
    &NATIVE[(R5900_FLOAT_MEMORY_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn r5900_quadword_memory() -> &'static SemanticProfile {
    &NATIVE[(R5900_QUADWORD_MEMORY_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn spu_local_store() -> &'static SemanticProfile {
    &NATIVE[(SPU_LOCAL_STORE_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn ppu_condition() -> &'static SemanticProfile {
    &NATIVE[(PPU_CONDITION_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn pre_ppu_condition() -> &'static SemanticProfile {
    &NATIVE[(MIPS_HI_LO_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// The native pipeline without detached recovery documents.
pub fn native() -> &'static SemanticProfile {
    &NATIVE[(MIPS_O32_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn go_recovery() -> &'static SemanticProfile {
    &NATIVE[(GO_PANIC_RECOVERY_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn aarch64_dit() -> &'static SemanticProfile {
    &NATIVE[(AARCH64_DIT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

#[cfg(test)]
pub(crate) fn macho_cleanup() -> &'static SemanticProfile {
    &NATIVE[(MACHO_CLEANUP_BRANCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn macho_cleanup_branch_dit() -> &'static SemanticProfile {
    &NATIVE[(MACHO_CLEANUP_BRANCH_DIT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn macho_arc() -> &'static SemanticProfile {
    &NATIVE[(MACHO_ARC_CLEANUP_DIT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) const fn has_objc_arc_register_profile(id: ProfileId) -> bool {
    matches!(
        base_profile_id(id),
        MACHO_ARC_PROFILE
            | MACHO_ARC_DIT_PROFILE
            | MACHO_ARC_CLEANUP_PROFILE
            | MACHO_ARC_CLEANUP_DIT_PROFILE
            | MACHO_ARC_DARWIN_STACK_CHECK_PROFILE
            | MACHO_ARC_DARWIN_STACK_CHECK_X12_PROFILE
    )
}

/// The four ARC profiles retain the ordinary graph's DIT and cleanup behavior.
pub(crate) fn arc_variant(profile: &'static SemanticProfile) -> Option<&'static SemanticProfile> {
    let id = match profile.id {
        MIPS_O32_PROFILE => MACHO_ARC_PROFILE,
        AARCH64_DIT_PROFILE => MACHO_ARC_DIT_PROFILE,
        MACHO_CLEANUP_BRANCH_PROFILE => MACHO_ARC_CLEANUP_PROFILE,
        MACHO_CLEANUP_BRANCH_DIT_PROFILE => MACHO_ARC_CLEANUP_DIT_PROFILE,
        _ => return None,
    };
    Some(&NATIVE[(id - NATIVE_HIR_PROFILE) as usize])
}

pub(crate) const fn has_darwin_stack_check(id: ProfileId) -> bool {
    matches!(
        base_profile_id(id),
        MACHO_DARWIN_STACK_CHECK_PROFILE | MACHO_ARC_DARWIN_STACK_CHECK_PROFILE
    ) || keeps_darwin_stack_check_x12(id)
}

pub(crate) const fn keeps_darwin_stack_check_x12(id: ProfileId) -> bool {
    matches!(
        base_profile_id(id),
        MACHO_DARWIN_STACK_CHECK_X12_PROFILE | MACHO_ARC_DARWIN_STACK_CHECK_X12_PROFILE
    )
}

pub(crate) const fn uses_darwin_stack_check_sources(id: ProfileId) -> bool {
    has_darwin_stack_check(id)
        || matches!(
            base_profile_id(id),
            MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE
                | MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE
                | AARCH64_AES_DISPATCH_PROFILE
                | X86_VEX_EXTRACT_PROFILE
                | AARCH64_SYSTEM_DISPATCH_PROFILE
                | MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE
                | X86_PACKED_CONVERT_PROFILE
                | PE_CATCH_CONTINUATION_PROFILE
                | X86_FLOAT_VALUES_PROFILE
                | X86_CARRIED_LOAD_PROFILE
                | AARCH64_PE_GAPS_PROFILE
                | I386_ABI_PROFILE
                | X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
                | SYSTEM_FLOAT_VALUES_PROFILE
                | PE_I386_IMPORT_THUNKS_PROFILE
                | POWER_FLOAT_PROFILE
        )
}

pub(crate) fn darwin_stack_check_variant(
    requested: &'static SemanticProfile,
    base: &'static SemanticProfile,
) -> Option<&'static SemanticProfile> {
    let id = match (base_profile_id(requested.id), base_profile_id(base.id)) {
        (MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE, MIPS_O32_PROFILE) => {
            MACHO_DARWIN_STACK_CHECK_PROFILE
        }
        (MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE, MACHO_ARC_PROFILE) => {
            MACHO_ARC_DARWIN_STACK_CHECK_PROFILE
        }
        (
            MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE
            | AARCH64_AES_DISPATCH_PROFILE
            | AARCH64_SYSTEM_DISPATCH_PROFILE
            | MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE
            | X86_PACKED_CONVERT_PROFILE
            | PE_CATCH_CONTINUATION_PROFILE
            | X86_FLOAT_VALUES_PROFILE
            | X86_CARRIED_LOAD_PROFILE
            | AARCH64_PE_GAPS_PROFILE
            | I386_ABI_PROFILE
            | X86_GUARD_DISPATCH_PROFILE
            | PE_RESOURCE_CALLS_PROFILE
            | X86_VEX_EXTRACT_PROFILE,
            MIPS_O32_PROFILE,
        ) => MACHO_DARWIN_STACK_CHECK_X12_PROFILE,
        (
            MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE
            | AARCH64_AES_DISPATCH_PROFILE
            | AARCH64_SYSTEM_DISPATCH_PROFILE
            | MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE
            | X86_PACKED_CONVERT_PROFILE
            | PE_CATCH_CONTINUATION_PROFILE
            | X86_FLOAT_VALUES_PROFILE
            | X86_CARRIED_LOAD_PROFILE
            | AARCH64_PE_GAPS_PROFILE
            | I386_ABI_PROFILE
            | X86_GUARD_DISPATCH_PROFILE
            | PE_RESOURCE_CALLS_PROFILE
            | X86_VEX_EXTRACT_PROFILE,
            MACHO_ARC_PROFILE,
        ) => MACHO_ARC_DARWIN_STACK_CHECK_X12_PROFILE,
        _ => return None,
    };
    let variant = profile(id)?;
    let variant = if requested.has_call_site_evidence() || base.has_call_site_evidence() {
        with_call_site_evidence(variant)
    } else {
        variant
    };
    Some(if requested.is_readable() || base.is_readable() {
        with_readable(variant)
    } else {
        variant
    })
}

pub(crate) fn has_darwin_stack_check_candidates(graph: &crate::analysis::FunctionGraph) -> bool {
    super::darwin_stack_check::candidates(graph)
        .next()
        .is_some()
}

pub(crate) fn has_macho_callee_candidates(graph: &crate::analysis::FunctionGraph) -> bool {
    has_macho_arc_call_candidates(graph) || has_darwin_stack_check_candidates(graph)
}

fn with_darwin_stack_check(
    requested: &'static SemanticProfile,
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
    callees: &dyn super::calls::CalleeSource,
) -> &'static SemanticProfile {
    if let Some(variant) = darwin_stack_check_variant(requested, base)
        && super::darwin_stack_check::candidates(graph)
            .any(|(_, slot)| callees.darwin_stack_check_slot(slot))
    {
        variant
    } else {
        base
    }
}

pub(crate) fn for_graph_with_callees(
    requested: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
    callees: &dyn super::calls::CalleeSource,
) -> &'static SemanticProfile {
    if requested.has_mba_add() {
        return with_mba_add(for_graph_with_callees(
            without_mba_add(requested),
            graph,
            callees,
        ));
    }
    if requested.has_use_types() {
        return with_use_types(for_graph_with_callees(
            without_use_types(requested),
            graph,
            callees,
        ));
    }
    if requested.has_return_types() {
        return with_return_types(for_graph_with_callees(
            without_return_types(requested),
            graph,
            callees,
        ));
    }
    if requested.has_names() {
        return with_names(for_graph_with_callees(
            without_names(requested),
            graph,
            callees,
        ));
    }
    if requested.has_cast_types() {
        return with_cast_types(for_graph_with_callees(
            without_cast_types(requested),
            graph,
            callees,
        ));
    }
    if requested.has_array_types() {
        return with_array_types(for_graph_with_callees(
            without_array_types(requested),
            graph,
            callees,
        ));
    }
    if requested.has_callee_types() {
        return with_callee_types(for_graph_with_callees(
            without_callee_types(requested),
            graph,
            callees,
        ));
    }
    if requested.has_propagated_types() {
        return with_propagated_types(for_graph_with_callees(
            without_propagated_types(requested),
            graph,
            callees,
        ));
    }
    if requested.has_struct_types() {
        return with_struct_types(for_graph_with_callees(
            without_struct_types(requested),
            graph,
            callees,
        ));
    }
    if requested.has_exact_casts() {
        return with_exact_casts(for_graph_with_callees(
            without_exact_casts(requested),
            graph,
            callees,
        ));
    }
    if requested.has_named_types() {
        return with_named_types(for_graph_with_callees(
            without_named_types(requested),
            graph,
            callees,
        ));
    }
    if requested.has_readable_declarations() {
        return with_readable_declarations(for_graph_with_callees(
            without_readable_declarations(requested),
            graph,
            callees,
        ));
    }
    if requested.has_readable_structure() {
        return with_readable_structure(for_graph_with_callees(
            without_readable_structure(requested),
            graph,
            callees,
        ));
    }
    if requested.has_inferred_types() {
        return with_inferred_types(for_graph_with_callees(
            without_inferred_types(requested),
            graph,
            callees,
        ));
    }
    if requested.has_readable_text() {
        return with_readable_text(for_graph_with_callees(
            without_readable_text(requested),
            graph,
            callees,
        ));
    }
    if requested.has_library_types() {
        return with_library_types(for_graph_with_callees(
            without_library_types(requested),
            graph,
            callees,
        ));
    }
    if requested.renders_constant_literals() {
        return with_constant_literals(for_graph_with_callees(
            without_constant_literals(requested),
            graph,
            callees,
        ));
    }
    if requested.renders_objc_messages() {
        let base = for_graph_with_callees(without_objc_messages(requested), graph, callees);
        return with_objc_messages_for_graph(base, graph);
    }
    if requested.has_qualified_abi_header() {
        return with_qualified_abi_header(for_graph_with_callees(
            without_qualified_abi_header(requested),
            graph,
            callees,
        ));
    }
    if requested.has_terminal_noreturn_abi() {
        return with_terminal_noreturn_abi(for_graph_with_callees(
            without_terminal_noreturn_abi(requested),
            graph,
            callees,
        ));
    }
    if requested.has_objc_arc_contracts() {
        return with_objc_arc_contracts(for_graph_with_callees(
            without_objc_arc_contracts(requested),
            graph,
            callees,
        ));
    }
    if requested.has_precise_noreturn() {
        let base = for_graph_with_callees(without_precise_noreturn(requested), graph, callees);
        return with_precise_noreturn_for_graph(base, graph);
    }
    if requested.has_aarch64_signed_add() {
        return signed_add_dispatch_base(requested).map_or(requested, |prior| {
            with_aarch64_signed_add_for_graph(for_graph_with_callees(prior, graph, callees), graph)
        });
    }
    if requested.has_explicit_call_arguments() {
        return with_explicit_call_arguments(for_graph_with_callees(
            without_explicit_call_arguments(requested),
            graph,
            callees,
        ));
    }
    if requested.is_readable() {
        return with_readable(for_graph_with_callees(
            without_readable(requested),
            graph,
            callees,
        ));
    }
    if requested.has_call_site_evidence() {
        if let Some(base) = without_call_site_evidence(requested) {
            return with_call_site_evidence(for_graph_with_callees(base, graph, callees));
        }
        return requested;
    }
    if requested == power_float() {
        let base = for_graph_with_callees(pe_i386_import_thunks(), graph, callees);
        return with_power_float(base, graph);
    }
    if requested == pe_i386_import_thunks() {
        let base = for_graph_with_callees(system_float_values(), graph, callees);
        return with_pe_i386_import_thunks(base, graph);
    }
    if requested == system_float_values() {
        let base = for_graph_with_callees(pe_resource_calls(), graph, callees);
        return with_system_float_values(base, graph);
    }
    if requested == pe_resource_calls() {
        let base = for_graph_with_callees(x86_guard_dispatch(), graph, callees);
        return with_pe_resource_calls(base, graph);
    }
    if requested == x86_guard_dispatch() {
        let base = for_graph_with_callees(i386_abi(), graph, callees);
        return with_x86_guard_dispatch(base, graph);
    }
    if requested == i386_abi() {
        let base = for_graph_with_callees(aarch64_pe_gaps(), graph, callees);
        return with_i386_abi(base, graph);
    }
    if requested == aarch64_pe_gaps() {
        let base = for_graph_with_callees(x86_carried_load(), graph, callees);
        return with_aarch64_pe_gaps(base, graph);
    }
    if requested == x86_carried_load() {
        let base = for_graph_with_callees(x86_float_values(), graph, callees);
        return with_x86_carried_load(base, graph);
    }
    if requested == x86_float_values() {
        let base = for_graph_with_callees(pe_catch_continuation(), graph, callees);
        return with_x86_float_values(base, graph);
    }
    if requested == pe_catch_continuation() {
        let base = for_graph_with_callees(x86_packed_convert(), graph, callees);
        return with_pe_catch_continuation(base, graph);
    }
    if requested == x86_packed_convert() {
        let base = for_graph_with_callees(aarch64_system_dispatch(), graph, callees);
        return with_x86_packed_convert(base, graph);
    }
    if requested == aarch64_system_dispatch() {
        let base = for_graph_with_callees(x86_vex_extract(), graph, callees);
        return with_aarch64_system(base, graph);
    }
    if requested == macho_aarch64_system_dispatch() {
        let base = for_graph_with_callees(macho_darwin_stack_check_x12_dispatch(), graph, callees);
        return with_aarch64_system(base, graph);
    }
    if requested == x86_vex_extract() {
        let base = for_graph_with_callees(aarch64_aes_dispatch(), graph, callees);
        return with_x86_vex_extract(base, graph);
    }
    if requested == aarch64_aes_dispatch() {
        let base = for_graph_with_callees(macho_darwin_stack_check_x12_dispatch(), graph, callees);
        return with_aarch64_aes(base, graph);
    }
    if matches!(
        requested.id,
        MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE | MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE
    ) {
        let base = for_graph_with_callees(macho_vector_compare_add(), graph, callees);
        return with_darwin_stack_check(requested, base, graph, callees);
    }
    let base = if requested.id == MACHO_ARC_CLEANUP_DIT_PROFILE {
        for_graph(pre_ppu_condition(), graph)
    } else {
        for_graph(requested, graph)
    };
    if matches!(
        requested.id,
        R5900_QUADWORD_MEMORY_PROFILE
            | MACHO_ARC_CLEANUP_DIT_PROFILE
            | AARCH64_VECTOR_COMPARE_ADD_PROFILE
            | MACHO_VECTOR_COMPARE_ADD_PROFILE
    ) {
        return with_macho_arc(base, graph, callees);
    }
    base
}

pub(crate) fn with_macho_arc(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
    callees: &dyn super::calls::CalleeSource,
) -> &'static SemanticProfile {
    if has_macho_arc_call_candidates(graph)
        && let Some(variant) = arc_variant(base)
        && graph
            .call_targets
            .iter()
            .any(|&target| callees.objc_arc_register(target).is_some())
    {
        variant
    } else {
        base
    }
}

pub(crate) fn has_macho_arc_call_candidates(graph: &crate::analysis::FunctionGraph) -> bool {
    graph.format == "macho" && graph.architecture == "aarch64" && !graph.call_targets.is_empty()
}

pub(crate) const fn has_macho_cleanup_profile(id: ProfileId) -> bool {
    macho_cleanup_schema(id).is_some()
}

pub(crate) const fn macho_cleanup_schema(id: ProfileId) -> Option<u32> {
    match base_profile_id(id) {
        MACHO_CLEANUP_PROFILE | MACHO_CLEANUP_DIT_PROFILE => Some(1),
        MACHO_CLEANUP_MEMORY_PROFILE | MACHO_CLEANUP_MEMORY_DIT_PROFILE => Some(2),
        MACHO_CLEANUP_BRANCH_PROFILE
        | MACHO_CLEANUP_BRANCH_DIT_PROFILE
        | MACHO_ARC_CLEANUP_PROFILE
        | MACHO_ARC_CLEANUP_DIT_PROFILE => Some(3),
        _ => None,
    }
}

pub(crate) fn ordinary_for_macho_cleanup(id: ProfileId) -> Option<&'static SemanticProfile> {
    let ordinary = match base_profile_id(id) {
        MACHO_CLEANUP_PROFILE | MACHO_CLEANUP_MEMORY_PROFILE | MACHO_CLEANUP_BRANCH_PROFILE => {
            Some(native())
        }
        MACHO_CLEANUP_DIT_PROFILE
        | MACHO_CLEANUP_MEMORY_DIT_PROFILE
        | MACHO_CLEANUP_BRANCH_DIT_PROFILE => Some(aarch64_dit()),
        MACHO_ARC_CLEANUP_PROFILE => profile(MACHO_ARC_PROFILE),
        MACHO_ARC_CLEANUP_DIT_PROFILE => profile(MACHO_ARC_DIT_PROFILE),
        _ => None,
    }?;
    Some(if id & AARCH64_SIGNED_ADD_PROFILE_OFFSET != 0 {
        with_offsets(
            ordinary,
            id & (AARCH64_SIGNED_ADD_PROFILE_OFFSET | SYSTEM_PROFILE_OFFSET),
            0,
        )
    } else {
        ordinary
    })
}

pub(crate) fn graph_has_macho_cleanup(graph: &crate::analysis::FunctionGraph) -> bool {
    graph.architecture == "aarch64"
        && graph.format == "macho"
        && graph.status == crate::analysis::AnalysisStatus::Partial
        && graph.exception_cleanup.as_ref().is_some_and(|cleanup| {
            let evidence = &cleanup.evidence;
            evidence.lsda_address.is_some()
                && evidence.lsda_file_offset.is_some()
                && evidence.pe_scope_table.is_none()
                && evidence.go_recovery.is_none()
                && evidence
                    .call_sites
                    .iter()
                    .any(|row| row.action.is_none() && row.landing_pad.is_some())
        })
}

pub(crate) const fn has_go_recovery_profile(id: ProfileId) -> bool {
    matches!(
        base_profile_id(id),
        GO_PANIC_RECOVERY_PROFILE | AARCH64_DIT_PROFILE
    )
}

pub(crate) fn graph_has_go_recovery(graph: &crate::analysis::FunctionGraph) -> bool {
    graph
        .exception_cleanup
        .as_ref()
        .is_some_and(|cleanup| cleanup.evidence.go_recovery.is_some())
}

/// Use the new profile only for graphs whose original bytes include both a
/// flag-setting ADD immediate and a signed NZCV consumer. The rewrite still
/// requires the HIR def-use chain to connect the pair.
pub(crate) fn with_aarch64_signed_add_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if !crate::aarch64::is_aarch64(&graph.architecture) {
        return base;
    }
    let mut add = false;
    let mut condition = false;
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        if record.size != 4
            || !record.address.is_multiple_of(4)
            || record.flow == "invalid"
            || record.bytes.len() != 8
            || !matches!(
                record.bytes.as_bytes()[7],
                b'1' | b'4' | b'a' | b'A' | b'e' | b'E'
            )
        {
            continue;
        }
        let mut bytes = [0; 4];
        if decode_hex_into(&record.bytes, &mut bytes) != Some(4) {
            continue;
        }
        let word = u32::from_le_bytes(bytes);
        add |= word & 0x7f80_0000 == 0x3100_0000;
        condition |= if word & 0xff00_0010 == 0x5400_0000 {
            matches!(word & 15, 10..=13) // B.cond
        } else {
            (word & 0x3fe0_0800 == 0x1a80_0000 // CSEL family
                || word & 0xff20_0c00 == 0x1e20_0c00) // FCSEL
                && matches!((word >> 12) & 15, 10..=13)
        };
        if add && condition {
            return with_aarch64_signed_add(base);
        }
    }
    base
}

pub(crate) fn for_graph(
    requested: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if requested.has_mba_add() {
        return with_mba_add(for_graph(without_mba_add(requested), graph));
    }
    if requested.has_use_types() {
        return with_use_types(for_graph(without_use_types(requested), graph));
    }
    if requested.has_return_types() {
        return with_return_types(for_graph(without_return_types(requested), graph));
    }
    if requested.has_names() {
        return with_names(for_graph(without_names(requested), graph));
    }
    if requested.has_cast_types() {
        return with_cast_types(for_graph(without_cast_types(requested), graph));
    }
    if requested.has_array_types() {
        return with_array_types(for_graph(without_array_types(requested), graph));
    }
    if requested.has_callee_types() {
        return with_callee_types(for_graph(without_callee_types(requested), graph));
    }
    if requested.has_propagated_types() {
        return with_propagated_types(for_graph(without_propagated_types(requested), graph));
    }
    if requested.has_struct_types() {
        return with_struct_types(for_graph(without_struct_types(requested), graph));
    }
    if requested.has_exact_casts() {
        return with_exact_casts(for_graph(without_exact_casts(requested), graph));
    }
    if requested.has_named_types() {
        return with_named_types(for_graph(without_named_types(requested), graph));
    }
    if requested.has_readable_declarations() {
        return with_readable_declarations(for_graph(
            without_readable_declarations(requested),
            graph,
        ));
    }
    if requested.has_readable_structure() {
        return with_readable_structure(for_graph(without_readable_structure(requested), graph));
    }
    if requested.has_inferred_types() {
        return with_inferred_types(for_graph(without_inferred_types(requested), graph));
    }
    if requested.has_readable_text() {
        return with_readable_text(for_graph(without_readable_text(requested), graph));
    }
    if requested.has_library_types() {
        return with_library_types(for_graph(without_library_types(requested), graph));
    }
    if requested.renders_constant_literals() {
        return with_constant_literals(for_graph(without_constant_literals(requested), graph));
    }
    if requested.renders_objc_messages() {
        let base = for_graph(without_objc_messages(requested), graph);
        return with_objc_messages_for_graph(base, graph);
    }
    if requested.has_qualified_abi_header() {
        return with_qualified_abi_header(for_graph(
            without_qualified_abi_header(requested),
            graph,
        ));
    }
    if requested.has_terminal_noreturn_abi() {
        return with_terminal_noreturn_abi(for_graph(
            without_terminal_noreturn_abi(requested),
            graph,
        ));
    }
    if requested.has_objc_arc_contracts() {
        return with_objc_arc_contracts(for_graph(without_objc_arc_contracts(requested), graph));
    }
    if requested.has_precise_noreturn() {
        let base = for_graph(without_precise_noreturn(requested), graph);
        return with_precise_noreturn_for_graph(base, graph);
    }
    if requested.has_aarch64_signed_add() {
        return signed_add_dispatch_base(requested).map_or(requested, |prior| {
            with_aarch64_signed_add_for_graph(for_graph(prior, graph), graph)
        });
    }
    if requested.has_explicit_call_arguments() {
        return with_explicit_call_arguments(for_graph(
            without_explicit_call_arguments(requested),
            graph,
        ));
    }
    if requested.is_readable() {
        return with_readable(for_graph(without_readable(requested), graph));
    }
    if requested.has_call_site_evidence() {
        if let Some(base) = without_call_site_evidence(requested) {
            return with_call_site_evidence(for_graph(base, graph));
        }
        return requested;
    }
    match requested.id {
        POWER_FLOAT_PROFILE => {
            let base = for_graph(pe_i386_import_thunks(), graph);
            with_power_float(base, graph)
        }
        PE_I386_IMPORT_THUNKS_PROFILE => {
            let base = for_graph(system_float_values(), graph);
            with_pe_i386_import_thunks(base, graph)
        }
        SYSTEM_FLOAT_VALUES_PROFILE => {
            let base = for_graph(pe_resource_calls(), graph);
            with_system_float_values(base, graph)
        }
        PE_RESOURCE_CALLS_PROFILE => {
            let base = for_graph(x86_guard_dispatch(), graph);
            with_pe_resource_calls(base, graph)
        }
        X86_GUARD_DISPATCH_PROFILE => {
            let base = for_graph(i386_abi(), graph);
            with_x86_guard_dispatch(base, graph)
        }
        I386_ABI_PROFILE => {
            let base = for_graph(aarch64_pe_gaps(), graph);
            with_i386_abi(base, graph)
        }
        AARCH64_PE_GAPS_PROFILE => {
            let base = for_graph(x86_carried_load(), graph);
            with_aarch64_pe_gaps(base, graph)
        }
        X86_CARRIED_LOAD_PROFILE => {
            let base = for_graph(x86_float_values(), graph);
            with_x86_carried_load(base, graph)
        }
        X86_FLOAT_VALUES_PROFILE => {
            let base = for_graph(pe_catch_continuation(), graph);
            with_x86_float_values(base, graph)
        }
        PE_CATCH_CONTINUATION_PROFILE => {
            let base = for_graph(x86_packed_convert(), graph);
            with_pe_catch_continuation(base, graph)
        }
        X86_PACKED_CONVERT_PROFILE => {
            let base = for_graph(aarch64_system_dispatch(), graph);
            with_x86_packed_convert(base, graph)
        }
        AARCH64_SYSTEM_DISPATCH_PROFILE => {
            let base = for_graph(x86_vex_extract(), graph);
            with_aarch64_system(base, graph)
        }
        MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE => {
            let base = for_graph(macho_darwin_stack_check_x12_dispatch(), graph);
            with_aarch64_system(base, graph)
        }
        X86_VEX_EXTRACT_PROFILE => {
            let base = for_graph(aarch64_aes_dispatch(), graph);
            with_x86_vex_extract(base, graph)
        }
        AARCH64_AES_DISPATCH_PROFILE => {
            let base = for_graph(macho_darwin_stack_check_x12_dispatch(), graph);
            with_aarch64_aes(base, graph)
        }
        MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE
        | MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE => {
            for_graph(macho_vector_compare_add(), graph)
        }
        MACHO_VECTOR_COMPARE_ADD_PROFILE => {
            let prior = for_graph(aarch64_vector_compare_add(), graph);
            // Call-bearing Mach-O graphs keep their ARC-aware profile
            // selection, even when this reader has no callee witness.
            if prior == native()
                && graph.format == "macho"
                && graph.call_targets.is_empty()
                && graph.exception_cleanup.is_none()
                && graph_has_aarch64_vector_compare_add(graph)
                && graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.instructions)
                    .all(|instruction| {
                        !matches!(instruction.flow.as_str(), "call" | "indirect_call")
                    })
            {
                return requested;
            }
            prior
        }
        AARCH64_VECTOR_COMPARE_ADD_PROFILE => {
            let prior = for_graph(r5900_quadword_memory(), graph);
            if prior == native()
                && graph.format == "elf"
                && graph_has_aarch64_vector_compare_add(graph)
            {
                return requested;
            }
            prior
        }
        R5900_CONDITIONAL_MOVE_PROFILE
        | R5900_FLOAT_MEMORY_PROFILE
        | R5900_QUADWORD_MEMORY_PROFILE
            if graph.architecture == crate::mips::R5900_ARCHITECTURE =>
        {
            requested
        }
        R5900_CONDITIONAL_MOVE_PROFILE
        | R5900_FLOAT_MEMORY_PROFILE
        | R5900_QUADWORD_MEMORY_PROFILE => for_graph(spu_local_store(), graph),
        SPU_LOCAL_STORE_PROFILE if graph.architecture == "cell_spu" => requested,
        SPU_LOCAL_STORE_PROFILE => for_graph(ppu_condition(), graph),
        PPU_CONDITION_PROFILE if graph.architecture == "cell_ppu" => requested,
        PPU_CONDITION_PROFILE => for_graph(pre_ppu_condition(), graph),
        MIPS_HI_LO_PROFILE if graph_has_mips_hi_lo(graph) => requested,
        MIPS_HI_LO_PROFILE => for_graph(macho_cleanup_branch_dit(), graph),
        MACHO_CLEANUP_DIT_PROFILE
        | MACHO_CLEANUP_MEMORY_DIT_PROFILE
        | MACHO_CLEANUP_BRANCH_DIT_PROFILE => {
            if !graph_has_macho_cleanup(graph) {
                return for_graph(aarch64_dit(), graph);
            }
            if graph_has_modeled_dit(graph) {
                return requested;
            }
            // Each cleanup schema ships a pair of adjacent profile IDs.
            &NATIVE[(requested.id - 1 - NATIVE_HIR_PROFILE) as usize]
        }
        AARCH64_DIT_PROFILE if graph_has_modeled_dit(graph) => requested,
        AARCH64_DIT_PROFILE | GO_PANIC_RECOVERY_PROFILE if graph_has_go_recovery(graph) => {
            go_recovery()
        }
        AARCH64_DIT_PROFILE | GO_PANIC_RECOVERY_PROFILE => native(),
        _ => requested,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomp_store::SEMANTIC_PROFILE;

    /// The lazy offsets of the former `u32` id: every bit from 0x200000 to
    /// 0x80000000.
    const U32_LAZY_OFFSETS: ProfileId = 0xffe0_0000;

    /// The id `current()` served when the id was a `u32`. Saved pins, sweep
    /// keys and cache names carry it; widening the id must not move it.
    const CURRENT_U32_ID: ProfileId = 0xffff_b052;

    #[test]
    fn every_u32_id_keeps_its_profile_and_its_persisted_digits() {
        assert_eq!(LAZY_OFFSETS & 0xffff_ffff, U32_LAZY_OFFSETS);
        // The id current() served when the id was a u32 still names the
        // same row and the same lazy layers; the row current() serves has
        // since moved to the next dispatcher.
        assert_eq!(
            profile(CURRENT_U32_ID).map(|row| row.id),
            Some(CURRENT_U32_ID)
        );
        assert_eq!(base_profile_id(CURRENT_U32_ID), PE_RESOURCE_CALLS_PROFILE);
        assert_eq!(
            before_callee_types().id & LAZY_OFFSETS,
            CURRENT_U32_ID & LAZY_OFFSETS
        );
        assert_eq!(
            base_profile_id(before_callee_types().id),
            POWER_FLOAT_PROFILE
        );
        let mut ids: Vec<ProfileId> = LEGACY.iter().map(|row| row.id).collect();
        let lazy_bits: Vec<ProfileId> = (21..32).map(|bit| 1 << bit).collect();
        let current_lazy = before_callee_types().id & LAZY_OFFSETS;
        for base in 0..=0xfff {
            for flags in 0..TWIN_COMBINATIONS as ProfileId {
                let table = base + (flags << 12);
                if twin_slot(table).is_none() {
                    continue;
                }
                ids.push(table);
                ids.push(table | U32_LAZY_OFFSETS);
                ids.push(table | current_lazy);
                ids.extend(lazy_bits.iter().map(|bit| table | bit));
            }
        }
        assert!(ids.len() > 100_000, "{}", ids.len());
        for id in ids {
            let narrow = u32::try_from(id).expect("every former id fits in 32 bits");
            let profile_ = profile(id).unwrap_or_else(|| panic!("{id:#x}"));
            assert_eq!(profile_.id, id);
            // The manifest, the sweep key, its digest and the cache name
            // write the id as decimal digits: the same for both widths.
            assert_eq!(
                serde_json::to_string(&id).unwrap(),
                serde_json::to_string(&narrow).unwrap()
            );
            assert_eq!(
                serde_json::from_str::<ProfileId>(&narrow.to_string()).unwrap(),
                id
            );
            assert_eq!(format!("{id}"), format!("{narrow}"));
            // Stripping the twin offsets reads only the low 32 bits.
            let base = base_profile_id(id);
            assert!(base <= 0xfff, "{id:#x}");
            assert_eq!(profile(base).map(|row| row.id), Some(base));
            // No id of the former scheme has a layer above 32 bits.
            assert_eq!(profile_.id & !0xffff_ffff, 0);
        }
    }

    #[test]
    fn a_layer_above_32_bits_is_a_twin_like_the_layers_below() {
        // The callee-types layer is the first above the former `u32` id.
        let current = before_callee_types();
        let probe = with_callee_types(current);
        assert_eq!(probe, before_array_types());
        assert_eq!(
            super::current(),
            with_mba_add(with_use_types(with_return_types(with_names(
                with_cast_types(with_array_types(probe))
            ))))
        );
        assert_eq!(probe.id, current.id | CALLEE_TYPES_PROFILE_OFFSET);
        assert!(probe.id > ProfileId::from(u32::MAX));
        // The layer adds its pass and nothing else.
        assert_eq!(
            (
                probe.ir_schema,
                probe.ssa_schema,
                probe.decompilation_schema
            ),
            (
                current.ir_schema,
                current.ssa_schema,
                current.decompilation_schema
            )
        );
        assert_eq!(probe.passes, current.passes.union(PassSet::CALLEE_TYPES));
        assert!(probe.has_callee_types() && !current.has_callee_types());
        assert_eq!(profile(probe.id), Some(probe));
        assert_eq!(base_profile_id(probe.id), base_profile_id(current.id));
        assert_eq!(
            evidence_base_id(probe.id),
            evidence_base_id(current.id) | CALLEE_TYPES_PROFILE_OFFSET
        );
        assert_eq!(without_callee_types(probe), current);
        // It composes with every other twin offset of the row.
        assert_eq!(
            without_propagated_types(probe).id,
            without_propagated_types(current).id | CALLEE_TYPES_PROFILE_OFFSET
        );
        // Its id is written and read back as plain digits.
        let text = serde_json::to_string(&probe.id).unwrap();
        assert_eq!(text, (current.id + (1 << 32)).to_string());
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(probe));
        // Bits above the layers that exist are not a profile.
        assert_eq!(profile(current.id | (1 << 39)), None);
        assert_eq!(profile(1 << 32), None);
        assert_eq!(profile(1 << 33), None);
        assert_eq!(profile(1 << 34), None);
        assert_eq!(profile(1 << 35), None);
        assert_eq!(profile(1 << 36), None);
        assert_eq!(profile(1 << 37), None);
        assert_eq!(profile(1 << 38), None);
    }

    #[test]
    fn the_names_layer_is_bit_35_over_cast_types() {
        let before = before_names();
        let now = with_names(before);
        assert_eq!(now, before_return_types());
        assert_eq!(
            current(),
            with_mba_add(with_use_types(with_return_types(now)))
        );
        assert_eq!(now.id, before.id | NAMES_PROFILE_OFFSET);
        assert_eq!(before.id, 0x7_ffff_b055);
        assert_eq!(now.id, 0xf_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::NAMES));
        assert!(now.has_names() && !before.has_names());
        assert!(now.has_cast_types() && now.has_array_types() && now.has_callee_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_names(now), before);
        // It composes with the layers below it, and leaves their ids.
        assert_eq!(
            without_cast_types(now).id,
            before_cast_types().id | NAMES_PROFILE_OFFSET
        );
        assert!(without_cast_types(now).has_names());
        assert!(!without_cast_types(now).has_cast_types());
        assert_eq!(
            without_array_types(now).id,
            before_array_types().id | CAST_TYPES_PROFILE_OFFSET | NAMES_PROFILE_OFFSET
        );
        assert!(without_array_types(now).has_names());
        assert!(!without_array_types(now).has_array_types());
        assert_eq!(with_array_types(before_array_types()).id, 0x3_ffff_b055);
        // The names twin over array types alone keeps its id.
        let names_over_arrays = with_names(before_cast_types());
        assert_eq!(names_over_arrays.id, 0xb_ffff_b055);
        assert_eq!(profile(0xb_ffff_b055), Some(names_over_arrays));
        assert!(names_over_arrays.has_names() && !names_over_arrays.has_cast_types());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(text, "68719456341");
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_return_types_layer_is_bit_36_over_names() {
        let before = before_return_types();
        let now = with_return_types(before);
        assert_eq!(now, before_use_types());
        assert_eq!(before_mba_add(), with_use_types(now));
        assert_eq!(current(), with_mba_add(with_use_types(now)));
        assert_eq!(now.id, before.id | RETURN_TYPES_PROFILE_OFFSET);
        assert_eq!(before.id, 0xf_ffff_b055);
        assert_eq!(now.id, 0x1f_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::RETURN_TYPES));
        assert!(now.has_return_types() && !before.has_return_types());
        assert!(now.has_names() && now.has_cast_types() && now.has_array_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_return_types(now), before);
        // It composes with the layers below it, and leaves their ids.
        assert_eq!(
            without_names(now).id,
            before_names().id | RETURN_TYPES_PROFILE_OFFSET
        );
        assert!(without_names(now).has_return_types());
        assert!(!without_names(now).has_names());
        // The return-types twin over array types alone keeps its id.
        let returns_over_arrays = with_return_types(before_cast_types());
        assert_eq!(returns_over_arrays.id, 0x13_ffff_b055);
        assert_eq!(profile(0x13_ffff_b055), Some(returns_over_arrays));
        assert!(!returns_over_arrays.has_names() && !returns_over_arrays.has_cast_types());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(text, "137438933077");
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_array_types_layer_is_bit_33_over_callee_types() {
        let before = before_array_types();
        let now = with_array_types(before);
        assert_eq!(now, before_cast_types());
        assert_eq!(now.id, before.id | ARRAY_TYPES_PROFILE_OFFSET);
        assert_eq!(now.id, 0x3_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::ARRAY_TYPES));
        assert!(now.has_array_types() && !before.has_array_types());
        assert!(now.has_callee_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_array_types(now), before);
        // It composes with the callee-types layer below it.
        assert_eq!(
            without_callee_types(now).id,
            before_callee_types().id | ARRAY_TYPES_PROFILE_OFFSET
        );
        assert!(!without_callee_types(now).has_callee_types());
        assert!(without_callee_types(now).has_array_types());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_cast_types_layer_is_bit_34_over_array_types() {
        let before = before_cast_types();
        let now = with_cast_types(before);
        assert_eq!(now, before_names());
        assert_eq!(
            current(),
            with_mba_add(with_use_types(with_return_types(with_names(now))))
        );
        assert_eq!(now.id, before.id | CAST_TYPES_PROFILE_OFFSET);
        assert_eq!(now.id, 0x7_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::CAST_TYPES));
        assert!(now.has_cast_types() && !before.has_cast_types());
        assert!(now.has_array_types() && now.has_callee_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_cast_types(now), before);
        // The ids below it keep their numbers and their passes.
        assert_eq!(before.id, 0x3_ffff_b055);
        assert!(!before_array_types().has_cast_types());
        // It composes with the array-types layer below it.
        assert_eq!(
            without_array_types(now).id,
            before_array_types().id | CAST_TYPES_PROFILE_OFFSET
        );
        assert!(!without_array_types(now).has_array_types());
        assert!(without_array_types(now).has_cast_types());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn legacy_rows_wrap_the_one_to_one_map_unchanged() {
        // The numbers below are the published v18..v45 pairs: IR schema 7 is
        // semantic profile 10 and every later schema adds one.
        let mut seen = 0;
        for ir_schema in 0..=IR_SCHEMA_VERSION + 4 {
            // Schema 33 is lifted by the native profile only.
            if !supports_schema(ir_schema) || ir_schema > IR_SCHEMA_VERSION {
                continue;
            }
            seen += 1;
            let row = legacy_for_ir(ir_schema);
            assert_eq!(row.ir_schema, ir_schema);
            assert_eq!(row.id, u64::from(ir_schema) + 3);
            assert_eq!(row.id, semantic_profile_for_ir(ir_schema));
            assert_eq!(row.ssa_schema, 8);
            assert_eq!(row.decompilation_schema, 10);
            assert!(row.is_legacy());
            assert_eq!(row.proto_db, None);
            assert_eq!(profile(row.id), Some(row));
        }
        assert_eq!(seen, LEGACY_COUNT);
        assert_eq!(seen, 26);
        // The legacy profile of the current IR schema is still 35; it is
        // no longer the profile new artifacts are generated under.
        assert_eq!(legacy_for_ir(IR_SCHEMA_VERSION).id, SEMANTIC_PROFILE);
        assert_eq!(legacy_for_ir(IR_SCHEMA_VERSION).id, 35);
        assert_eq!(legacy_for_ir(IR_SCHEMA_VERSION).ir_schema, 32);
    }

    #[test]
    fn native_profiles_share_the_ir_schema() {
        let native = native();
        assert_eq!(native.id, MIPS_O32_PROFILE);
        assert_eq!(native.ir_schema, 36);
        let historical = profile(NATIVE_HIR_PROFILE).expect("historical native profile");
        assert_eq!(historical.ir_schema, 33);
        assert_eq!(historical.ssa_schema, 9);
        assert_eq!(historical.decompilation_schema, 11);
        assert!(supports_schema(33));
        assert!(supports_schema(34));
        assert_eq!(legacy_for_ir(33).ir_schema, 32);
        assert_eq!(native.ssa_schema, 9);
        assert_eq!(native.decompilation_schema, 11);
        assert!(!native.is_legacy());
        assert!(native.passes.contains(PassSet::PRUNED_SSA));
        assert!(native.passes.contains(PassSet::SIMPLIFY));
        assert!(native.passes.contains(PassSet::CONDITIONS));
        assert!(native.passes.contains(PassSet::CALLS));
        assert!(native.passes.contains(PassSet::EMIT));
        let pac_lr = profile(AARCH64_PAC_LR_PROFILE).expect("historical PAC-LR profile");
        assert_eq!(pac_lr.ir_schema, 34);
        assert_eq!(profile(MIPS_I_PROFILE).unwrap().ir_schema, 35);
        assert_eq!(profile(MIPS_O32_PROFILE), Some(native));
        assert_eq!(profile(9), None);
        assert_eq!(
            base_profile_id(before_readable().id),
            X86_VEX_EXTRACT_PROFILE
        );
        assert_eq!(base_profile_id(current().id), POWER_FLOAT_PROFILE);
        assert!(current().is_readable() && current().has_call_site_evidence());
        assert_eq!(profile(74), Some(x86_float_values()));
        let arc = arc_variant(native).unwrap();
        let old_stack_arc = darwin_stack_check_variant(macho_darwin_stack_check_dispatch(), arc)
            .expect("historical ARC stack-check variant");
        let new_stack_arc = darwin_stack_check_variant(before_readable(), arc)
            .expect("current ARC stack-check variant");
        assert_eq!(old_stack_arc.id, 61);
        assert_eq!(new_stack_arc, with_call_site_evidence(profile(64).unwrap()));
        assert_eq!(old_stack_arc.ir_schema, new_stack_arc.ir_schema);
        assert!(has_objc_arc_register_profile(new_stack_arc.id));
        assert!(!keeps_darwin_stack_check_x12(old_stack_arc.id));
        assert!(keeps_darwin_stack_check_x12(new_stack_arc.id));
        assert_eq!(profile(58), Some(aarch64_vector_compare_add()));
        assert_eq!(profile(57), Some(macho_arc()));
        assert_eq!(macho_arc().ir_schema, 37);
        assert_eq!(profile(53), Some(r5900_quadword_memory()));
        assert_eq!(r5900_quadword_memory().ir_schema, 43);
        assert_eq!(ppu_condition().id, PPU_CONDITION_PROFILE);
        assert_eq!(ppu_condition().ir_schema, 39);
        assert_eq!(pre_ppu_condition().id, MIPS_HI_LO_PROFILE);
        assert_eq!(profile(AARCH64_DIT_PROFILE), Some(aarch64_dit()));
        assert_eq!(
            profile(MACHO_CLEANUP_BRANCH_DIT_PROFILE),
            Some(macho_cleanup_branch_dit())
        );
        assert_eq!(profile(MACHO_CLEANUP_BRANCH_PROFILE), Some(macho_cleanup()));
        assert_eq!(macho_cleanup().ir_schema, native.ir_schema);
        assert_eq!(profile(GO_PANIC_RECOVERY_PROFILE), Some(go_recovery()));
        assert_eq!(macho_cleanup_branch_dit().ir_schema, 37);
        assert_eq!(macho_darwin_stack_check_x12_dispatch().ir_schema, 44);
        assert_eq!(aarch64_aes_dispatch().ir_schema, 45);
        assert_eq!(before_readable().ir_schema, 46);
        assert_eq!(current().ir_schema, POWER_FLOAT_IR_SCHEMA_VERSION);
        assert_eq!(go_recovery().ir_schema, native.ir_schema);
        assert_eq!(before_readable().ssa_schema, native.ssa_schema);
        assert_eq!(
            before_readable().decompilation_schema,
            CALL_SITE_DECOMPILATION_SCHEMA_VERSION
        );
        assert_eq!(profile(before_readable().id), Some(before_readable()));
        // Profile ids are unique across both tables.
        let mut ids: Vec<_> = LEGACY
            .iter()
            .chain(NATIVE.iter())
            .chain(std::iter::once(x86_vex_extract()))
            .chain(SYSTEM_DISPATCH.iter())
            .chain(std::iter::once(x86_packed_convert()))
            .chain(std::iter::once(pe_catch_continuation()))
            .chain(std::iter::once(x86_float_values()))
            .chain(std::iter::once(x86_carried_load()))
            .chain(std::iter::once(aarch64_pe_gaps()))
            .chain(std::iter::once(i386_abi()))
            .chain(std::iter::once(x86_guard_dispatch()))
            .chain(std::iter::once(pe_resource_calls()))
            .chain(std::iter::once(system_float_values()))
            .chain(std::iter::once(pe_i386_import_thunks()))
            .chain(std::iter::once(power_float()))
            .map(|p| p.id)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), LEGACY_COUNT + NATIVE.len() + 14);
    }

    #[test]
    fn readable_twins_keep_their_bases_and_dispatch_like_them() {
        let before = before_readable();
        assert!(!before.is_readable());
        assert_eq!(
            before.id,
            CALL_SITE_PROFILE_OFFSET + X86_VEX_EXTRACT_PROFILE
        );
        // The readable twin of the evidence dispatcher keeps its published
        // id 0x3045, as do the older twins of row 70.
        let now = with_readable(before);
        assert!(now.is_readable() && now.has_call_site_evidence());
        assert_eq!(now.id, READABLE_PROFILE_OFFSET + before.id);
        assert_eq!(now.id, 0x3045);
        let previous = without_precise_noreturn(without_objc_arc_contracts(
            without_terminal_noreturn_abi(without_qualified_abi_header(before_objc_messages())),
        ));
        let prior = signed_add_dispatch_base(previous).unwrap();
        assert_eq!(without_explicit_call_arguments(prior).id, 0x3055);
        assert_eq!(prior.id, 0xb055);
        assert_eq!(previous.id, 0x1b055);
        // The twins of row 70, the dispatcher before IR schema 48, keep
        // their published ids, and so do those of row 72, the dispatcher
        // before sweep profile v114, and of row 73, the dispatcher of v114.
        for id in [0x3049, 0xb049, 0x1b049] {
            let row = profile(id).expect("published twin of row 73");
            assert_eq!(base_profile_id(row.id), PE_CATCH_CONTINUATION_PROFILE);
            assert_eq!(row.ir_schema, 48);
            assert!(row.renders_pe_catch_continuations());
            assert!(row.reports_unrendered_xmm_results());
            assert!(!row.carries_registers_through_loads());
        }
        for id in [0x304b, 0xb04b, 0x1b04b] {
            let row = profile(id).expect("twin of row 75");
            assert_eq!(base_profile_id(row.id), X86_CARRIED_LOAD_PROFILE);
            assert!(row.renders_pe_catch_continuations());
            assert!(row.carries_registers_through_loads());
        }
        for id in [0x3046, 0xb046, 0x1b046] {
            let row = profile(id).expect("published twin of row 70");
            assert_eq!(base_profile_id(row.id), AARCH64_SYSTEM_DISPATCH_PROFILE);
            assert_eq!(row.ir_schema, 47);
        }
        for id in [0x3048, 0xb048, 0x1b048] {
            let row = profile(id).expect("twin of row 72");
            assert_eq!(base_profile_id(row.id), X86_PACKED_CONVERT_PROFILE);
            assert_eq!(row.ir_schema, 48);
            assert!(!row.renders_pe_catch_continuations());
            assert!(!row.carries_registers_through_loads());
        }
        // The published dispatcher before the lazy twins keeps its id.
        assert_eq!(before_objc_messages().id, 0x1f_b055);
        assert_eq!(
            current().id,
            MBA_ADD_PROFILE_OFFSET
                + USE_TYPES_PROFILE_OFFSET
                + RETURN_TYPES_PROFILE_OFFSET
                + NAMES_PROFILE_OFFSET
                + CAST_TYPES_PROFILE_OFFSET
                + ARRAY_TYPES_PROFILE_OFFSET
                + CALLEE_TYPES_PROFILE_OFFSET
                + PROPAGATED_TYPES_PROFILE_OFFSET
                + STRUCT_TYPES_PROFILE_OFFSET
                + EXACT_CASTS_PROFILE_OFFSET
                + NAMED_TYPES_PROFILE_OFFSET
                + READABLE_DECLARATIONS_PROFILE_OFFSET
                + READABLE_STRUCTURE_PROFILE_OFFSET
                + INFERRED_TYPES_PROFILE_OFFSET
                + READABLE_TEXT_PROFILE_OFFSET
                + LIBRARY_TYPES_PROFILE_OFFSET
                + CONSTANT_LITERALS_PROFILE_OFFSET
                + OBJC_MESSAGES_PROFILE_OFFSET
                + QUALIFIED_ABI_HEADER_PROFILE_OFFSET
                + TERMINAL_NORETURN_ABI_PROFILE_OFFSET
                + OBJC_ARC_CONTRACTS_PROFILE_OFFSET
                + PRECISE_NORETURN_PROFILE_OFFSET
                + previous.id
        );
        assert!(current().has_qualified_abi_header());
        assert!(current().has_objc_arc_contracts());
        assert!(current().has_terminal_noreturn_abi());
        assert!(current().has_explicit_call_arguments());
        assert!(current().has_precise_noreturn());
        assert_eq!(without_readable(now), before);
        assert_eq!(base_profile_id(now.id), X86_VEX_EXTRACT_PROFILE);
        assert_eq!(
            evidence_base_id(now.id),
            READABLE_PROFILE_OFFSET + X86_VEX_EXTRACT_PROFILE
        );
        for base in NATIVE
            .iter()
            .chain(std::iter::once(x86_vex_extract()))
            .chain(TWINS[1][..NATIVE.len() + 1].iter())
        {
            let twin = with_readable(base);
            assert!(twin.is_readable());
            assert_eq!(profile(twin.id), Some(twin));
            assert_eq!(without_readable(twin), base);
            assert_eq!(base_profile_id(twin.id), base_profile_id(base.id));
            assert_eq!(
                (twin.ir_schema, twin.ssa_schema, twin.decompilation_schema),
                (base.ir_schema, base.ssa_schema, base.decompilation_schema)
            );
            assert_eq!(twin.passes, base.passes.union(PassSet::READABLE));
            assert!(!base.is_readable());
        }
        // Legacy profiles have no twin.
        assert_eq!(with_readable(legacy_for_ir(32)), legacy_for_ir(32));
        // A twin dispatches as its base does, per graph.
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.architecture = "x86_64".to_owned();
        graph.format = "pe".to_owned();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        assert_eq!(
            for_graph(now, &graph),
            with_readable(for_graph(before, &graph))
        );
        graph.format = "elf".to_owned();
        assert_eq!(
            for_graph(now, &graph),
            with_readable(for_graph(before, &graph))
        );
    }

    #[test]
    fn aarch64_signed_add_dispatch_requires_original_add_and_condition_bytes() {
        use super::super::calls::NoCallees;

        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        let add = &mut graph.blocks[0].instructions[0];
        add.bytes = "1F1C00B1".to_owned(); // cmn x0, #7 (ADDS XZR, X0, #7)
        add.flow = "next".to_owned();
        add.text = "unrelated disassembly".to_owned();
        let mut cond = add.clone();
        cond.address += 4;
        cond.bytes = "20b18a9a".to_owned(); // csel x0, x9, x10, lt

        for request in [
            current(),
            with_aarch64_signed_add(macho_aarch64_system_dispatch()),
        ] {
            let prior = signed_add_dispatch_base(request).unwrap();
            let old = for_graph(prior, &graph);
            assert_eq!(for_graph(request, &graph), old);
            graph.blocks[0].instructions.push(cond.clone());
            let selected = for_graph(request, &graph);
            assert_eq!(
                for_graph_with_callees(request, &graph, &NoCallees),
                selected
            );
            assert_eq!(selected, with_aarch64_signed_add(old));
            assert_eq!(selected.id, old.id + AARCH64_SIGNED_ADD_PROFILE_OFFSET);
            assert_eq!(profile(selected.id), Some(selected));
            assert_eq!(for_graph(prior, &graph), old);

            let last = graph.blocks[0].instructions.last_mut().unwrap();
            last.bytes = "0b000054".to_owned(); // b.lt with an immediate target
            assert_eq!(for_graph(request, &graph), selected);
            graph.blocks[0].instructions.last_mut().unwrap().flow = "invalid".to_owned();
            assert_eq!(for_graph(request, &graph), old);
            let last = graph.blocks[0].instructions.last_mut().unwrap();
            last.flow = "next".to_owned();
            last.bytes = "20218a9a".to_owned(); // csel x0, x9, x10, hs
            assert_eq!(for_graph(request, &graph), old);
            graph.blocks[0].instructions.last_mut().unwrap().bytes = "zzb18a9a".to_owned();
            assert_eq!(for_graph(request, &graph), old);
            *graph.blocks[0].instructions.last_mut().unwrap() = cond.clone();
            graph.architecture = "x86_64".to_owned();
            assert_eq!(for_graph(request, &graph), for_graph(prior, &graph));
            graph.architecture = "aarch64".to_owned();
            graph.blocks[0].instructions.pop();
            // A twin whose base is a dispatcher is re-evaluated from the
            // graph: without the original condition bytes the signed-add
            // pass is dropped (row 83's selection, which current() names).
            // A twin of an already-selected native row is returned as it
            // is; its base is outside the dispatchers this pass revisits.
            let expected = if signed_add_dispatch_base(selected).is_some() {
                old
            } else {
                selected
            };
            assert_eq!(for_graph(selected, &graph), expected);
            assert_eq!(
                for_graph_with_callees(selected, &graph, &NoCallees),
                expected
            );
        }
        assert_eq!(
            with_aarch64_signed_add(x86_vex_extract()),
            x86_vex_extract()
        );
        assert_eq!(
            with_aarch64_signed_add(legacy_for_ir(32)),
            legacy_for_ir(32)
        );
    }

    #[test]
    fn vex_extract_dispatch_keeps_frozen_profiles_and_checks_original_bytes() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.architecture = "x86_64".to_owned();
        graph.format = "pe".to_owned();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        let instructions = &mut graph.blocks[0].instructions;
        instructions.truncate(1);
        instructions[0].size = 4;
        instructions[0].bytes = "C5F97EC0".to_owned();
        instructions[0].flow = "next".to_owned();
        instructions[0].text = "unrelated disassembly".to_owned();
        assert_eq!(
            for_graph(before_readable(), &graph),
            with_call_site_evidence(x86_vex_extract())
        );
        assert_eq!(for_graph(pre_ppu_condition(), &graph), native());

        graph.blocks[0].instructions[0].bytes = "c5f97e00".to_owned(); // memory destination
        assert_eq!(
            for_graph(before_readable(), &graph),
            with_call_site_evidence(native())
        );
        graph.blocks[0].instructions[0].bytes = "c5f97ec0".to_owned();
        graph.format = "elf".to_owned();
        assert_eq!(
            for_graph(before_readable(), &graph),
            with_call_site_evidence(native())
        );
    }

    #[test]
    fn carried_load_dispatch_takes_pe_x64_graphs_with_a_call_and_keeps_earlier_rows() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.architecture = "x86_64".to_owned();
        graph.format = "pe".to_owned();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        let instructions = &mut graph.blocks[0].instructions;
        instructions.truncate(1);
        instructions[0].size = 5;
        instructions[0].bytes = "E800000000".to_owned(); // call rel32
        instructions[0].flow = "call".to_owned();
        graph.blocks[0].successors.clear();

        let row = x86_carried_load();
        assert_eq!(row.id, 75);
        assert_eq!(row.ir_schema, 48);
        assert!(row.carries_registers_through_loads());
        assert!(row.reports_unrendered_xmm_results());
        assert_eq!(profile(75), Some(row));
        assert!(graph_has_pe_x64_call(&graph));
        let selected = for_graph(current(), &graph);
        // Today's dispatcher gives row 81, which keeps row 75's rendering.
        assert_eq!(base_profile_id(selected.id), X86_GUARD_DISPATCH_PROFILE);
        assert!(selected.carries_registers_through_loads() && selected.dispatches_guard_targets());
        assert_eq!(for_graph(x86_carried_load(), &graph), x86_carried_load());
        assert!(!x86_carried_load().dispatches_guard_targets());
        assert!(selected.is_readable() && selected.has_call_site_evidence());
        assert_eq!(profile(selected.id), Some(selected));
        assert_eq!(for_graph(selected, &graph), selected);
        let callees = super::super::calls::NoCallees;
        assert_eq!(
            base_profile_id(for_graph_with_callees(current(), &graph, &callees).id),
            X86_GUARD_DISPATCH_PROFILE
        );
        assert_eq!(
            for_graph_with_callees(x86_carried_load(), &graph, &callees),
            x86_carried_load()
        );
        // Rows 73 and 72 and every earlier dispatcher keep what they
        // selected.
        for earlier in [
            pe_catch_continuation(),
            x86_packed_convert(),
            aarch64_system_dispatch(),
            x86_vex_extract(),
        ] {
            assert_eq!(for_graph(earlier, &graph), native(), "{}", earlier.id);
            assert!(!for_graph(earlier, &graph).carries_registers_through_loads());
        }
        // Without a call, or outside PE32+ x86-64, row 73's selection.
        let mut leaf = graph.clone();
        leaf.blocks[0].instructions[0].flow = "next".to_owned();
        assert!(!graph_has_pe_x64_call(&leaf));
        assert_eq!(for_graph(x86_carried_load(), &leaf), native());
        let mut elf = graph.clone();
        elf.format = "elf".to_owned();
        assert!(!graph_has_pe_x64_call(&elf));
        assert_eq!(for_graph(x86_carried_load(), &elf), native());
    }

    #[test]
    fn float_values_dispatch_selects_row_74_where_row_72_was_selected() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.architecture = "x86_64".to_owned();
        graph.format = "pe".to_owned();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        let instructions = &mut graph.blocks[0].instructions;
        instructions.truncate(1);
        instructions[0].size = 4;
        instructions[0].flow = "next".to_owned();
        instructions[0].text = String::new();

        let row = x86_float_values();
        assert_eq!(row.id, 74);
        assert_eq!(profile(74), Some(row));
        // The lift, the SSA document and the pseudocode schema of row 72:
        // what differs is what the pipeline observes and shows.
        let before = x86_packed_convert();
        assert_eq!(
            (
                row.ir_schema,
                row.ssa_schema,
                row.decompilation_schema,
                row.passes
            ),
            (
                before.ir_schema,
                before.ssa_schema,
                before.decompilation_schema,
                before.passes
            )
        );
        assert!(row.renders_xmm_values() && row.reports_unrendered_xmm_results());
        assert!(row.renders_pe_catch_continuations());
        assert!(!row.carries_registers_through_loads());
        assert!(before.reports_unrendered_xmm_results() && !before.renders_xmm_values());
        assert!(!pe_catch_continuation().renders_xmm_values());
        assert!(x86_carried_load().renders_xmm_values());
        assert!(!native().renders_xmm_values());
        assert!(!aarch64_system_dispatch().renders_xmm_values());
        assert!(with_readable(with_call_site_evidence(row)).renders_xmm_values());
        // Row 74 has the twins row 72 has, and no system twin.
        assert_eq!(with_readable(row).id, READABLE_PROFILE_OFFSET + 74);
        assert_eq!(profile(SYSTEM_PROFILE_OFFSET + 74), None);

        let callees = super::super::calls::NoCallees;
        for (bytes, selected) in [
            ("f30fe6c8", true),  // cvtdq2pd xmm1, xmm0
            ("f20f2ac1", true),  // cvtsi2sd xmm0, ecx
            ("f30f5ac8", true),  // cvtss2sd xmm1, xmm0
            ("f20f2ae1", false), // cvtsi2sd xmm4, ecx
            ("f30f1101", false), // movss [rcx], xmm0
            ("8d041190", false), // lea eax, [rcx+rdx]; nop
        ] {
            graph.blocks[0].instructions[0].bytes = bytes.to_owned();
            // Row 74 exactly where the earlier dispatcher gives row 72.
            assert_eq!(for_graph(before, &graph) == before, selected, "{bytes}");
            let expected = if selected { row } else { native() };
            assert_eq!(for_graph(row, &graph), expected, "{bytes}");
            assert_eq!(for_graph_with_callees(row, &graph, &callees), expected);
            assert_eq!(with_x86_float_values(native(), &graph), expected);
            assert_eq!(
                for_graph(with_readable(row), &graph),
                with_readable(expected),
                "{bytes}"
            );
            // Without a call, row 75 (today's dispatcher) selects row 74.
            let chosen = for_graph(current(), &graph);
            assert_eq!(chosen.renders_xmm_values(), selected, "{bytes}");
            assert_eq!(base_profile_id(chosen.id) == 74, selected, "{bytes}");
            assert_eq!(profile(chosen.id), Some(chosen));
            assert_eq!(for_graph(chosen, &graph), chosen);
            // The dispatchers of sweep profiles v113 and v114 keep their
            // selection.
            for earlier in [before, pe_catch_continuation()] {
                let earlier = for_graph(with_readable(with_call_site_evidence(earlier)), &graph);
                assert!(!earlier.renders_xmm_values(), "{bytes}");
                assert_eq!(earlier.reports_unrendered_xmm_results(), selected);
            }
        }
        // Other formats keep their earlier profile.
        graph.blocks[0].instructions[0].bytes = "f20f2ac1".to_owned();
        graph.format = "elf".to_owned();
        assert_eq!(for_graph(row, &graph), native());
        assert!(!for_graph(current(), &graph).renders_xmm_values());
    }

    #[test]
    fn constant_literal_twins_select_like_their_base_and_keep_its_bytes() {
        let earlier = before_constant_literals();
        let literal = before_library_types();
        assert!(!earlier.renders_constant_literals());
        assert!(literal.renders_constant_literals() && current().renders_constant_literals());
        assert_eq!(literal.id, earlier.id | CONSTANT_LITERALS_PROFILE_OFFSET);
        assert_eq!(without_constant_literals(literal), earlier);
        assert_eq!(profile(literal.id), Some(literal));
        assert_eq!(base_profile_id(literal.id), base_profile_id(earlier.id));
        // The other offsets apply under the twin as they do without it.
        assert_eq!(
            without_readable(literal),
            with_constant_literals(without_readable(earlier))
        );
        // Every selection is the earlier one with the twin added.
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        for (format, architecture) in [("elf", "x86_64"), ("pe", "x86_64"), ("macho", "aarch64")] {
            graph.format = format.to_owned();
            graph.architecture = architecture.to_owned();
            let selected = for_graph(literal, &graph);
            assert_eq!(selected, with_constant_literals(for_graph(earlier, &graph)));
            assert!(selected.renders_constant_literals());
            assert_eq!(profile(selected.id), Some(selected));
            // And the library-types twin of that, then today's readable
            // text over it.
            let typed = for_graph(before_readable_text(), &graph);
            assert_eq!(typed, with_library_types(selected));
            assert!(typed.has_library_types() && typed.renders_constant_literals());
            assert_eq!(profile(typed.id), Some(typed));
            let readable = for_graph(before_inferred_types(), &graph);
            assert_eq!(readable, with_readable_text(typed));
            assert!(readable.has_readable_text() && !typed.has_readable_text());
            assert_eq!(profile(readable.id), Some(readable));
            // Types inferred from use over the readable text.
            let inferred = for_graph(before_readable_structure(), &graph);
            assert_eq!(inferred, with_inferred_types(readable));
            assert!(inferred.has_inferred_types() && !readable.has_inferred_types());
            assert_eq!(profile(inferred.id), Some(inferred));
            // The readable-structure twin of that.
            let structured = for_graph(before_readable_declarations(), &graph);
            assert_eq!(structured, with_readable_structure(inferred));
            assert!(structured.has_readable_structure() && !inferred.has_readable_structure());
            assert!(structured.has_inferred_types());
            assert_eq!(profile(structured.id), Some(structured));
            // The readable-declarations twin of that.
            let declared = for_graph(before_named_types(), &graph);
            assert_eq!(declared, with_readable_declarations(structured));
            assert!(
                declared.has_readable_declarations() && !structured.has_readable_declarations()
            );
            assert!(declared.has_readable_structure() && declared.has_inferred_types());
            assert_eq!(profile(declared.id), Some(declared));
            // The named-types twin of that.
            let named = for_graph(before_exact_casts(), &graph);
            assert_eq!(named, with_named_types(declared));
            assert!(named.has_named_types() && !declared.has_named_types());
            assert!(named.has_readable_declarations() && named.has_readable_structure());
            assert_eq!(profile(named.id), Some(named));
            // The exact-casts twin of that.
            let cast = for_graph(before_struct_types(), &graph);
            assert_eq!(cast, with_exact_casts(named));
            assert!(cast.has_exact_casts() && !named.has_exact_casts());
            assert!(cast.has_named_types() && cast.has_readable_declarations());
            assert_eq!(profile(cast.id), Some(cast));
            // The struct-types twin of that.
            let structs = for_graph(before_propagated_types(), &graph);
            assert_eq!(structs, with_struct_types(cast));
            assert!(structs.has_struct_types() && !cast.has_struct_types());
            assert!(structs.has_exact_casts() && structs.has_named_types());
            assert_eq!(profile(structs.id), Some(structs));
            // The propagated-types twin of that.
            let propagated = for_graph(before_callee_types(), &graph);
            assert_eq!(propagated, with_propagated_types(structs));
            assert!(propagated.has_propagated_types() && !structs.has_propagated_types());
            assert!(propagated.has_struct_types() && propagated.has_exact_casts());
            assert_eq!(profile(propagated.id), Some(propagated));
            // The callee-types twin of that.
            let callee = for_graph(before_array_types(), &graph);
            assert_eq!(callee, with_callee_types(propagated));
            assert!(callee.has_callee_types() && !propagated.has_callee_types());
            assert!(callee.has_propagated_types() && callee.has_struct_types());
            assert_eq!(profile(callee.id), Some(callee));
            // The array-types twin of that.
            let arrays = for_graph(before_cast_types(), &graph);
            assert_eq!(arrays, with_array_types(callee));
            assert!(arrays.has_array_types() && !callee.has_array_types());
            assert_eq!(profile(arrays.id), Some(arrays));
            // The cast-types twin of that.
            let casts = for_graph(before_names(), &graph);
            assert_eq!(casts, with_cast_types(arrays));
            assert!(casts.has_cast_types() && !arrays.has_cast_types());
            assert_eq!(profile(casts.id), Some(casts));
            // The names twin of that.
            let names = for_graph(before_return_types(), &graph);
            assert_eq!(names, with_names(casts));
            assert!(names.has_names() && !casts.has_names());
            assert_eq!(profile(names.id), Some(names));
            // The return-types twin of that.
            let returns = for_graph(before_use_types(), &graph);
            assert_eq!(returns, with_return_types(names));
            assert!(returns.has_return_types() && !names.has_return_types());
            assert_eq!(profile(returns.id), Some(returns));
            // The use-types twin of that.
            let uses = for_graph(before_mba_add(), &graph);
            assert_eq!(uses, with_use_types(returns));
            assert!(uses.has_use_types() && !returns.has_use_types());
            assert_eq!(profile(uses.id), Some(uses));
            // And today's: the mixed Boolean-arithmetic twin of that.
            let now = for_graph(current(), &graph);
            assert_eq!(now, with_mba_add(uses));
            assert!(now.has_mba_add() && !uses.has_mba_add());
            assert_eq!(profile(now.id), Some(now));
        }
        // Legacy rows have no twin; an unknown id stays unknown.
        assert_eq!(with_constant_literals(legacy_for_ir(32)), legacy_for_ir(32));
        assert_eq!(profile(CONSTANT_LITERALS_PROFILE_OFFSET | 0x20), None);
    }

    /// The lazy twins (Objective-C messages, constant literals, ...) each
    /// have their own id bit above the table's, compose in any order, keep
    /// every table row's id and bytes when absent, and are found by id.
    #[test]
    fn lazy_twin_offsets_are_distinct_and_compose_over_every_table_row() {
        let offsets = [
            OBJC_MESSAGES_PROFILE_OFFSET,
            CONSTANT_LITERALS_PROFILE_OFFSET,
            LIBRARY_TYPES_PROFILE_OFFSET,
            READABLE_TEXT_PROFILE_OFFSET,
            INFERRED_TYPES_PROFILE_OFFSET,
            READABLE_STRUCTURE_PROFILE_OFFSET,
            READABLE_DECLARATIONS_PROFILE_OFFSET,
            NAMED_TYPES_PROFILE_OFFSET,
            EXACT_CASTS_PROFILE_OFFSET,
            STRUCT_TYPES_PROFILE_OFFSET,
            PROPAGATED_TYPES_PROFILE_OFFSET,
            // The first layer above the former 32-bit id.
            CALLEE_TYPES_PROFILE_OFFSET,
            ARRAY_TYPES_PROFILE_OFFSET,
            CAST_TYPES_PROFILE_OFFSET,
            NAMES_PROFILE_OFFSET,
            RETURN_TYPES_PROFILE_OFFSET,
            USE_TYPES_PROFILE_OFFSET,
            MBA_ADD_PROFILE_OFFSET,
        ];
        let mut seen = 0;
        for offset in offsets {
            assert_eq!(offset.count_ones(), 1);
            assert_eq!(offset & (TABLE_OFFSETS | 0xfff), 0);
            assert_eq!(seen & offset, 0);
            seen |= offset;
        }
        assert_eq!(seen, LAZY_OFFSETS);
        for row in TWINS[0].iter().chain(TWINS[TWIN_COMBINATIONS - 1].iter()) {
            if twin_slot(row.id) != Some(row) {
                continue;
            }
            for lazy in 1..=(LAZY_OFFSETS >> 21) {
                let lazy = lazy << 21;
                // Only combinations of assigned offsets.
                if lazy & !LAZY_OFFSETS != 0 {
                    continue;
                }
                let twin = profile(row.id | lazy).expect("lazy twin");
                assert_eq!(twin.id, row.id | lazy);
                assert_eq!(base_profile_id(twin.id), base_profile_id(row.id));
                assert_eq!(
                    (twin.ir_schema, twin.ssa_schema, twin.decompilation_schema),
                    (row.ir_schema, row.ssa_schema, row.decompilation_schema)
                );
                assert_eq!(
                    twin.renders_objc_messages(),
                    lazy & OBJC_MESSAGES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.renders_constant_literals(),
                    lazy & CONSTANT_LITERALS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_library_types(),
                    lazy & LIBRARY_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_readable_text(),
                    lazy & READABLE_TEXT_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_inferred_types(),
                    lazy & INFERRED_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_readable_structure(),
                    lazy & READABLE_STRUCTURE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_readable_declarations(),
                    lazy & READABLE_DECLARATIONS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_named_types(),
                    lazy & NAMED_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_exact_casts(),
                    lazy & EXACT_CASTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_struct_types(),
                    lazy & STRUCT_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_propagated_types(),
                    lazy & PROPAGATED_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_callee_types(),
                    lazy & CALLEE_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_array_types(),
                    lazy & ARRAY_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_cast_types(), lazy & CAST_TYPES_PROFILE_OFFSET != 0);
                assert_eq!(twin.has_names(), lazy & NAMES_PROFILE_OFFSET != 0);
                assert_eq!(
                    twin.has_return_types(),
                    lazy & RETURN_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_use_types(), lazy & USE_TYPES_PROFILE_OFFSET != 0);
                assert_eq!(twin.has_mba_add(), lazy & MBA_ADD_PROFILE_OFFSET != 0);
                assert_eq!(
                    twin.passes.contains(PassSet::MBA_ADD),
                    lazy & MBA_ADD_PROFILE_OFFSET != 0
                );
                assert_eq!(with_offsets(twin, 0, lazy), row);
                assert_eq!(with_offsets(row, lazy, 0), twin);
            }
        }
        // Fixed order in current(): mixed Boolean-arithmetic over use types
        // over return types over names over cast types
        // over array types over callee types over
        // propagated types over struct types over
        // exact casts over named types over readable declarations over
        // readable structure over inferred types over readable text over
        // library types over literals over Objective-C messages; the ids do
        // not depend on the order.
        assert_eq!(
            current(),
            with_mba_add(with_use_types(with_return_types(with_names(
                with_cast_types(with_array_types(with_callee_types(with_propagated_types(
                    with_struct_types(with_exact_casts(with_named_types(
                        with_readable_declarations(with_readable_structure(with_inferred_types(
                            with_readable_text(with_library_types(with_constant_literals(
                                with_objc_messages(before_objc_messages())
                            )))
                        )))
                    )))
                ))))
            ))))
        );
        assert_eq!(
            with_objc_messages(with_constant_literals(with_library_types(
                with_readable_text(with_inferred_types(with_readable_structure(
                    with_readable_declarations(with_named_types(with_exact_casts(
                        with_struct_types(with_propagated_types(with_callee_types(
                            with_array_types(with_cast_types(with_names(with_return_types(
                                with_use_types(with_mba_add(before_objc_messages()))
                            ))))
                        )))
                    )))
                )))
            ))),
            current()
        );
        assert_eq!(before_objc_messages().id, 0x1f_b055);
        assert_eq!(before_readable_text().id, 0xff_b055);
        assert_eq!(before_inferred_types().id, 0x1ff_b055);
        assert_eq!(before_readable_structure().id, 0x3ff_b055);
        assert_eq!(before_readable_declarations().id, 0x7ff_b055);
        assert_eq!(before_named_types().id, 0xfff_b055);
        assert_eq!(before_exact_casts().id, 0x1fff_b055);
        assert_eq!(before_struct_types().id, 0x3fff_b055);
        assert_eq!(before_propagated_types().id, 0x7fff_b055);
        assert_eq!(before_callee_types().id, 0xffff_b055);
        assert_eq!(before_array_types().id, 0x1_ffff_b055);
        assert_eq!(before_cast_types().id, 0x3_ffff_b055);
        assert_eq!(before_names().id, 0x7_ffff_b055);
        assert_eq!(before_return_types().id, 0xf_ffff_b055);
        // The use-types layer (bit 37) over return types, derived so a new
        // dispatcher row below it changes no assertion here.
        assert_eq!(
            before_use_types().id,
            before_return_types().id | RETURN_TYPES_PROFILE_OFFSET
        );
        assert_eq!(
            before_mba_add().id,
            before_use_types().id | USE_TYPES_PROFILE_OFFSET
        );
        assert_eq!(before_use_types().id, 0x1f_ffff_b055);
        assert_eq!(before_mba_add().id, 0x3f_ffff_b055);
        // The mixed Boolean-arithmetic layer (bit 38) over use types.
        assert_eq!(current().id, before_mba_add().id | MBA_ADD_PROFILE_OFFSET);
        assert_eq!(current().id, 0x7f_ffff_b055);
        assert_eq!(profile(current().id), Some(current()));
        assert_eq!(
            current().passes,
            before_mba_add().passes.union(PassSet::MBA_ADD)
        );
        assert!(current().has_mba_add() && !before_mba_add().has_mba_add());
        assert_eq!(
            without_readable_text(before_inferred_types()),
            before_readable_text()
        );
        assert_eq!(
            without_inferred_types(before_readable_structure()),
            before_inferred_types()
        );
        assert_eq!(
            without_readable_structure(before_readable_declarations()),
            before_readable_structure()
        );
        assert_eq!(
            without_readable_declarations(before_named_types()),
            before_readable_declarations()
        );
        assert_eq!(
            without_named_types(before_exact_casts()),
            before_named_types()
        );
        assert_eq!(
            without_exact_casts(before_struct_types()),
            before_exact_casts()
        );
        assert_eq!(
            without_struct_types(before_propagated_types()),
            before_struct_types()
        );
        assert_eq!(
            without_propagated_types(before_callee_types()),
            before_propagated_types()
        );
        assert_eq!(
            without_callee_types(before_array_types()),
            before_callee_types()
        );
        assert_eq!(
            without_array_types(before_cast_types()),
            before_array_types()
        );
        assert_eq!(without_cast_types(before_names()), before_cast_types());
        assert_eq!(without_names(before_return_types()), before_names());
        assert_eq!(
            without_return_types(before_use_types()),
            before_return_types()
        );
        assert_eq!(without_use_types(before_mba_add()), before_use_types());
        assert_eq!(without_mba_add(current()), before_mba_add());
    }

    #[test]
    fn i386_dispatch_selects_row_79_for_pe_i386_graphs_only() {
        let mut graph = crate::x86_32_abi::tests::graph(vec![crate::x86_32_abi::tests::block(
            0x401000,
            &[0xc3],
            &[],
        )]);
        let row = i386_abi();
        assert_eq!(row.id, I386_ABI_PROFILE);
        assert_eq!(row.ir_schema, 49);
        assert_eq!(profile(I386_ABI_PROFILE), Some(row));
        assert_eq!(for_graph(row, &graph), row);
        let selected = for_graph(current(), &graph);
        assert_eq!(base_profile_id(selected.id), I386_ABI_PROFILE);
        assert_eq!(profile(selected.id), Some(selected));
        assert_eq!(for_graph(selected, &graph), selected);
        let callees = super::super::calls::NoCallees;
        assert_eq!(for_graph_with_callees(row, &graph, &callees), row);
        // Every earlier dispatcher keeps the selection it made before: rows
        // 73 to 75 and 80 never select an i386 graph.
        for earlier in [
            aarch64_pe_gaps(),
            x86_carried_load(),
            x86_float_values(),
            pe_catch_continuation(),
            x86_packed_convert(),
            native(),
        ] {
            assert_eq!(for_graph(earlier, &graph), native(), "{}", earlier.id);
        }
        // Other formats and architectures keep row 80's selection.
        graph.format = "elf".to_owned();
        assert_eq!(for_graph(row, &graph), for_graph(aarch64_pe_gaps(), &graph));
        graph.format = "pe".to_owned();
        graph.architecture = "x86_64".to_owned();
        assert_eq!(for_graph(row, &graph), for_graph(aarch64_pe_gaps(), &graph));
    }

    /// Row 85 is selected only for a 32-bit PowerPC graph (ELF or DOL);
    /// every other graph keeps row 84's selection.
    #[test]
    fn row_85_selects_powerpc_graphs() {
        use crate::x86_32_abi::tests::{block, graph};
        let row = power_float();
        assert_eq!(row.id, POWER_FLOAT_PROFILE);
        assert_eq!(row.ir_schema, crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION);
        assert_eq!(profile(POWER_FLOAT_PROFILE), Some(row));
        assert!(has_power_float(current().id));
        assert!(has_power_float(with_readable(row).id));
        assert!(!has_power_float(pe_i386_import_thunks().id));
        let mut power = graph(vec![block(0x1000, &[0x4e, 0x80, 0x00, 0x20], &[])]);
        power.architecture = crate::power::PPC32_ARCHITECTURE.to_owned();
        for format in ["elf", crate::dol::FORMAT] {
            power.format = format.to_owned();
            let selected = for_graph(current(), &power);
            assert!(has_power_float(selected.id), "{format}");
            assert!(!has_power_float(
                for_graph(pe_i386_import_thunks(), &power).id
            ));
        }
        // call 0x401010; ret in PE i386: row 84, as before.
        let calls = graph(vec![block(0x401000, &[0xe8, 0x0b, 0, 0, 0, 0xc3], &[])]);
        assert_eq!(
            base_profile_id(for_graph(current(), &calls).id),
            PE_I386_IMPORT_THUNKS_PROFILE
        );
    }

    /// Row 84 is selected only for a PE32 i386 graph with a direct call
    /// whose selection is row 79; every other graph keeps row 83's
    /// selection, and row 83 and earlier never name a PE32 import thunk.
    #[test]
    fn row_84_selects_pe_i386_graphs_with_a_direct_call() {
        use crate::x86_32_abi::tests::{block, graph};
        let row = pe_i386_import_thunks();
        assert_eq!(row.id, PE_I386_IMPORT_THUNKS_PROFILE);
        assert_eq!(row.ir_schema, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
        assert_eq!(profile(PE_I386_IMPORT_THUNKS_PROFILE), Some(row));
        assert!(row.names_pe32_import_thunks());
        assert!(with_readable(with_call_site_evidence(row)).names_pe32_import_thunks());
        // Row 85 (current) selects row 84 for these graphs (below).
        assert!(!current().names_pe32_import_thunks());
        for earlier in [
            system_float_values(),
            pe_resource_calls(),
            i386_abi(),
            native(),
        ] {
            assert!(!earlier.names_pe32_import_thunks(), "{}", earlier.id);
        }
        // call 0x401010; ret
        let mut calls = graph(vec![block(0x401000, &[0xe8, 0x0b, 0, 0, 0, 0xc3], &[])]);
        let selected = for_graph(current(), &calls);
        assert_eq!(base_profile_id(selected.id), PE_I386_IMPORT_THUNKS_PROFILE);
        assert_eq!(profile(selected.id), Some(selected));
        assert_eq!(for_graph(selected, &calls), selected);
        assert_eq!(for_graph(row, &calls), row);
        let callees = super::super::calls::NoCallees;
        assert_eq!(for_graph_with_callees(row, &calls, &callees), row);
        // Row 83 and earlier keep row 79 for it.
        assert_eq!(for_graph(system_float_values(), &calls), i386_abi());
        // A graph without a direct call keeps row 79.
        let ret = graph(vec![block(0x401000, &[0xc3], &[])]);
        assert_eq!(for_graph(row, &ret), i386_abi());
        // Another format or architecture keeps row 83's selection.
        calls.format = "elf".to_owned();
        assert_eq!(
            for_graph(row, &calls),
            for_graph(system_float_values(), &calls)
        );
        calls.format = "pe".to_owned();
        calls.architecture = "x86_64".to_owned();
        assert_eq!(
            for_graph(row, &calls),
            for_graph(system_float_values(), &calls)
        );
    }

    /// Row 80 layers over row 75: a graph without an instruction schema 60
    /// lifts gets row 75's selection, whatever its format; ids 76 to 79
    /// name no profile.
    #[test]
    fn row_80_dispatches_over_row_75_and_unassigned_ids_have_no_profile() {
        for id in UNASSIGNED_ROWS.0..=UNASSIGNED_ROWS.1 {
            for flags in [0, READABLE_PROFILE_OFFSET, 0x1fb000, LAZY_OFFSETS] {
                assert_eq!(profile(id | flags), None, "{:#x}", id | flags);
                assert_eq!(base_profile_id(id | flags), id | flags);
            }
        }
        let row = aarch64_pe_gaps();
        assert_eq!((row.id, row.ir_schema), (80, 60));
        assert_eq!(profile(80), Some(row));
        assert_eq!(profile(SYSTEM_PROFILE_OFFSET + 80), None);
        assert!(!row.renders_xmm_values() && !row.carries_registers_through_loads());
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        for (format, architecture, bytes, flow) in [
            ("pe", "x86_64", "E800000000", "call"),
            ("pe", "x86_64", "f20f2ac1", "next"),
            ("pe", "aarch64", "1f2003d5", "next"),
            ("elf", "aarch64", "238c206e", "next"),
            ("macho", "aarch64", "238c206e", "next"),
        ] {
            graph.format = format.to_owned();
            graph.architecture = architecture.to_owned();
            graph.blocks.truncate(1);
            graph.blocks[0].instructions.truncate(1);
            let instruction = &mut graph.blocks[0].instructions[0];
            instruction.size = (bytes.len() / 2) as u32;
            instruction.bytes = bytes.to_owned();
            instruction.flow = flow.to_owned();
            let callees = super::super::calls::NoCallees;
            assert_eq!(
                for_graph(row, &graph),
                for_graph(x86_carried_load(), &graph),
                "{format} {bytes}"
            );
            assert_eq!(
                for_graph_with_callees(row, &graph, &callees),
                for_graph_with_callees(x86_carried_load(), &graph, &callees),
            );
            let chosen = for_graph(current(), &graph);
            assert_eq!(profile(chosen.id), Some(chosen));
            assert_ne!(base_profile_id(chosen.id), AARCH64_PE_GAPS_PROFILE);
        }
    }

    #[test]
    fn rows_73_to_75_have_every_twin_and_layer_in_order() {
        assert_eq!(with_readable(pe_catch_continuation()).id, 0x2049);
        assert_eq!(with_readable(x86_float_values()).id, 0x204a);
        // Rows 73 to 75 resolve in every twin slot they have: every
        // combination of offsets but the system twin.
        for (row, catch, xmm, carried) in [
            (PE_CATCH_CONTINUATION_PROFILE, true, false, false),
            (X86_FLOAT_VALUES_PROFILE, true, true, false),
            (X86_CARRIED_LOAD_PROFILE, true, true, true),
        ] {
            for flags in 0..TWIN_COMBINATIONS as ProfileId {
                let id = row + (flags << 12);
                let slot = twin_slot(id);
                if id & SYSTEM_PROFILE_OFFSET != 0 {
                    assert_eq!(slot, None, "{id:#x}");
                    continue;
                }
                let slot = slot.unwrap_or_else(|| panic!("twin {id:#x}"));
                assert_eq!(slot.id, id);
                assert_eq!(profile(id), Some(slot));
                assert_eq!(base_profile_id(id), row);
                assert_eq!(slot.ir_schema, 48);
                assert_eq!(slot.renders_pe_catch_continuations(), catch, "{id:#x}");
                assert_eq!(slot.renders_xmm_values(), xmm, "{id:#x}");
                assert_eq!(slot.carries_registers_through_loads(), carried, "{id:#x}");
                assert!(slot.reports_unrendered_xmm_results());
                assert!(uses_darwin_stack_check_sources(id));
            }
        }
        // The predicates that held for rows 72 and 73 hold for 74 and 75.
        for row in [
            pe_catch_continuation(),
            x86_float_values(),
            x86_carried_load(),
        ] {
            assert!(signed_add_dispatch_base(with_aarch64_signed_add(row)).is_some());
            assert_eq!(
                darwin_stack_check_variant(row, native()).map(|p| p.id),
                darwin_stack_check_variant(x86_packed_convert(), native()).map(|p| p.id)
            );
            assert_eq!(
                darwin_stack_check_variant(row, macho_arc()).map(|p| p.id),
                darwin_stack_check_variant(x86_packed_convert(), macho_arc()).map(|p| p.id)
            );
        }
    }

    #[test]
    fn packed_convert_dispatch_keeps_frozen_profiles_and_checks_original_bytes() {
        use crate::ir::{Effect, LiftStatus, X86FloatOp, lift_function_for_schema};
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.architecture = "x86_64".to_owned();
        graph.format = "pe".to_owned();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        let instructions = &mut graph.blocks[0].instructions;
        instructions.truncate(1);
        instructions[0].size = 4;
        instructions[0].bytes = "F30FE6C8".to_owned(); // cvtdq2pd xmm1, xmm0
        instructions[0].flow = "next".to_owned();
        instructions[0].text = "unrelated disassembly".to_owned();

        // The dispatcher of sweep profile v113 selects row 72 and today's
        // row 74; every earlier dispatcher keeps the profile it selected
        // before.
        let row = x86_packed_convert();
        assert_eq!(row.id, 72);
        assert_eq!(row.ir_schema, 48);
        assert_eq!(profile(72), Some(row));
        assert_eq!(for_graph(row, &graph), row);
        let selected = for_graph(current(), &graph);
        assert_eq!(base_profile_id(selected.id), X86_FLOAT_VALUES_PROFILE);
        assert_eq!(selected.ir_schema, 48);
        assert!(selected.is_readable() && selected.has_call_site_evidence());
        assert!(!selected.has_aarch64_signed_add());
        assert_eq!(profile(selected.id), Some(selected));
        assert_eq!(for_graph(selected, &graph), selected);
        assert_eq!(for_graph(with_readable(row), &graph), with_readable(row));
        for earlier in [
            aarch64_system_dispatch(),
            x86_vex_extract(),
            aarch64_aes_dispatch(),
            pre_ppu_condition(),
        ] {
            assert_eq!(for_graph(earlier, &graph), native(), "{}", earlier.id);
            assert_eq!(
                for_graph(with_readable(earlier), &graph),
                with_readable(native()),
                "{}",
                earlier.id
            );
        }
        assert_eq!(
            for_graph(before_readable(), &graph),
            with_call_site_evidence(native())
        );
        let callees = super::super::calls::NoCallees;
        assert_eq!(for_graph_with_callees(row, &graph, &callees), row);
        assert_eq!(
            for_graph_with_callees(aarch64_system_dispatch(), &graph, &callees),
            native()
        );

        // The lift: opaque under every earlier schema, exact under 48.
        let lifted = |schema| {
            let ir = lift_function_for_schema(&graph, schema);
            let instruction = ir.blocks[0].instructions[0].clone();
            (instruction.status, instruction.effects)
        };
        for schema in [native().ir_schema, 46, 47] {
            let (status, effects) = lifted(schema);
            assert_eq!(status, LiftStatus::Opaque, "schema {schema}");
            assert!(
                matches!(effects.as_slice(), [Effect::BoundedOpaque { registers, .. }]
                    if registers.len() == 1 && registers[0] == "xmm1"),
                "schema {schema}: {effects:?}"
            );
        }
        let (status, effects) = lifted(48);
        assert_eq!(status, LiftStatus::Exact);
        assert!(matches!(
            effects.as_slice(),
            [Effect::X86Float {
                op: X86FloatOp::PackedFromSigned,
                bits: 64,
                integer_bits: Some(32),
                ..
            }]
        ));

        // A graph with a VEX extraction and a packed conversion moves from
        // row 69 to row 72, which lifts both.
        let mut both = graph.clone();
        let mut extract = both.blocks[0].instructions[0].clone();
        extract.address += 4;
        extract.bytes = "c5f97ec0".to_owned(); // vmovd eax, xmm0
        both.blocks[0].instructions.push(extract);
        assert_eq!(for_graph(x86_vex_extract(), &both), x86_vex_extract());
        assert_eq!(for_graph(row, &both), row);
        let ir = lift_function_for_schema(&both, 48);
        assert!(
            ir.blocks[0]
                .instructions
                .iter()
                .all(|instruction| instruction.status == LiftStatus::Exact)
        );

        // No packed conversion: the earlier selection, unchanged.
        for bytes in [
            "f30f5ae5", // cvtss2sd xmm4, xmm5: lifted since schema 33
            "c5fae6e5", // vcvtdq2pd xmm4, xmm5: VEX, not lifted
            "0f2ac800", // cvtpi2ps xmm1, mm0 and a stray byte: does not decode whole
            "0f58c890", // addps xmm1, xmm0; the record is one byte too long
        ] {
            graph.blocks[0].instructions[0].bytes = bytes.to_owned();
            assert_eq!(for_graph(row, &graph), native(), "{bytes}");
            assert_eq!(
                for_graph(with_readable(row), &graph),
                for_graph(with_readable(aarch64_system_dispatch()), &graph),
                "{bytes}"
            );
        }
        // An instruction that names XMM0 to XMM3 first selects the row
        // too: it reports a floating-point result the text does not show.
        for (bytes, selected) in [
            ("f20f2ac1", true),  // cvtsi2sd xmm0, ecx
            ("f30f5ac8", true),  // cvtss2sd xmm1, xmm0
            ("c5fae6c8", true),  // vcvtdq2pd xmm1, xmm0
            ("c5fc28d9", true),  // vmovaps ymm3, ymm1
            ("f20f2ae1", false), // cvtsi2sd xmm4, ecx
            ("f20f2cc8", false), // cvttsd2si ecx, xmm0
            ("f30f1101", false), // movss [rcx], xmm0
        ] {
            graph.blocks[0].instructions[0].bytes = bytes.to_owned();
            let expected = if selected { row } else { native() };
            assert_eq!(for_graph(row, &graph), expected, "{bytes}");
            assert_eq!(for_graph(aarch64_system_dispatch(), &graph), native());
            let chosen = for_graph(current(), &graph);
            assert_eq!(chosen.reports_unrendered_xmm_results(), selected, "{bytes}");
        }
        assert!(!native().reports_unrendered_xmm_results());
        assert!(!x86_vex_extract().reports_unrendered_xmm_results());
        assert!(!aarch64_system_dispatch().reports_unrendered_xmm_results());
        assert!(with_readable(row).reports_unrendered_xmm_results());
        assert!(!with_readable(row).renders_xmm_values());
        // Other formats and architectures keep their earlier profile.
        graph.blocks[0].instructions[0].bytes = "f30fe6c8".to_owned();
        assert_eq!(for_graph(row, &graph), row);
        graph.format = "elf".to_owned();
        assert_eq!(for_graph(row, &graph), native());
        graph.format = "pe".to_owned();
        graph.blocks[0].instructions[0].flow = "invalid".to_owned();
        assert_eq!(for_graph(row, &graph), native());
    }

    #[test]
    fn aarch64_vector_dispatch_requires_ordinary_elf_and_valid_original_bytes() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.blocks.truncate(1);
        graph.blocks[0].instructions.truncate(1);
        graph.format = "elf".to_owned();
        let select =
            |graph: &crate::analysis::FunctionGraph| for_graph(aarch64_vector_compare_add(), graph);
        let instruction = &mut graph.blocks[0].instructions[0];
        instruction.address = 0x1000;
        instruction.size = 4;
        instruction.flow = "next".to_owned();
        instruction.text = "unrelated disassembly".to_owned();
        instruction.bytes = "238c206E".to_owned(); // register CMEQ
        assert_eq!(select(&graph), aarch64_vector_compare_add());
        assert_eq!(for_graph(pre_ppu_condition(), &graph), native());

        graph.format = "macho".to_owned();
        assert_eq!(select(&graph), native());
        graph.format = "elf".to_owned();
        graph.architecture = "aarch64_ilp32".to_owned();
        assert_eq!(select(&graph), native());
        graph.architecture = "aarch64".to_owned();

        graph.blocks[0].instructions[0].flow = "invalid".to_owned();
        assert_eq!(select(&graph), native());
        graph.blocks[0].instructions[0].flow = "next".to_owned();
        graph.blocks[0].instructions[0].address = 0x1001;
        assert_eq!(select(&graph), native());
        graph.blocks[0].instructions[0].address = 0x1000;
        graph.blocks[0].instructions[0].bytes = "c58ce72e".to_owned(); // reserved 1D
        assert_eq!(select(&graph), native());
        graph.blocks[0].instructions[0].bytes = "a0423bd5".to_owned(); // DIT
        assert_eq!(select(&graph), aarch64_dit());
    }

    #[test]
    fn aarch64_aes_dispatch_keeps_older_profile_selection() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        graph.blocks[0].instructions.truncate(1);
        let instruction = &mut graph.blocks[0].instructions[0];
        instruction.address = 0x1000;
        instruction.size = 4;
        instruction.flow = "next".to_owned();
        instruction.bytes = "238c206e".to_owned();
        let mut aes = instruction.clone();
        aes.address = 0x1004;
        aes.bytes = "4048284e".to_owned();
        graph.blocks[0].instructions.push(aes);
        for (format, old_id, new_id) in [
            (
                "elf",
                AARCH64_VECTOR_COMPARE_ADD_PROFILE,
                AARCH64_AES_PROFILE,
            ),
            (
                "macho",
                MACHO_VECTOR_COMPARE_ADD_PROFILE,
                MACHO_AARCH64_AES_PROFILE,
            ),
        ] {
            graph.format = format.to_owned();
            assert_eq!(
                for_graph(macho_darwin_stack_check_x12_dispatch(), &graph).id,
                old_id
            );
            let selected = for_graph(before_readable(), &graph);
            assert_eq!(base_profile_id(selected.id), new_id);
            assert!(selected.has_call_site_evidence());
            assert_eq!(selected.ir_schema, AARCH64_AES_IR_SCHEMA_VERSION);
        }
        graph.call_targets.push(0x2000);
        assert_eq!(
            for_graph(aarch64_aes_dispatch(), &graph),
            for_graph(macho_darwin_stack_check_x12_dispatch(), &graph)
        );
        graph.call_targets.clear();
        graph.blocks[0].instructions[1].flow = "invalid".to_owned();
        assert_eq!(
            for_graph(aarch64_aes_dispatch(), &graph).id,
            MACHO_VECTOR_COMPARE_ADD_PROFILE
        );
    }

    #[test]
    fn macho_vector_dispatch_preserves_call_dit_and_cleanup_profiles() {
        use crate::decompile::calls::{CalleeSource, ObjcArcRegister};

        struct ArcImport;
        impl CalleeSource for ArcImport {
            fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
                (address == 0x9000)
                    .then(|| ObjcArcRegister::from_symbol("_objc_retain_x2"))
                    .flatten()
            }
        }

        let mut graph = super::super::macho_cleanup::tests::fixture();
        let cleanup = graph.exception_cleanup.take();
        graph.call_targets.clear();
        let instruction = &mut graph.blocks[0].instructions[0];
        instruction.bytes = "238c206e".to_owned(); // register CMEQ
        instruction.flow = "next".to_owned();
        // The dispatcher `current()` used before IR schema 47; `current()`
        // selects the same profile, or its system twin when schema 47 lifts
        // an instruction the selected profile's schema leaves opaque.
        let selected = |graph: &crate::analysis::FunctionGraph| {
            let earlier = for_graph_with_callees(before_readable(), graph, &ArcImport);
            let now = without_readable(for_graph_with_callees(current(), graph, &ArcImport));
            // current() selects row 83 over a plain AArch64 selection (the
            // native row, the DIT row, the vector compare-add row); its
            // schema 60 includes the earlier lift. Every other selection,
            // such as an ARC or cleanup row, is kept.
            let plain = matches!(
                base_profile_id(earlier.id),
                MIPS_O32_PROFILE
                    | AARCH64_DIT_PROFILE
                    | AARCH64_VECTOR_COMPARE_ADD_PROFILE
                    | AARCH64_AES_PROFILE
                    | AARCH64_PE_GAPS_PROFILE
            );
            if plain {
                assert_eq!(
                    base_profile_id(now.id),
                    SYSTEM_FLOAT_VALUES_PROFILE,
                    "{}",
                    graph.format
                );
                assert_eq!(now.ir_schema, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
            } else {
                assert_eq!(base_profile_id(now.id), base_profile_id(earlier.id));
                assert_eq!(
                    is_system_twin(now.id),
                    earlier.ir_schema < AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION
                );
            }
            earlier
        };
        let archived = |graph: &crate::analysis::FunctionGraph| {
            for_graph_with_callees(macho_arc(), graph, &ArcImport)
        };
        assert_eq!(
            selected(&graph),
            with_call_site_evidence(macho_vector_compare_add())
        );
        assert_eq!(archived(&graph), native());

        let mut indirect_call = graph.blocks[0].instructions[0].clone();
        indirect_call.address += 4;
        indirect_call.bytes = "00003fd6".to_owned(); // blr x0
        indirect_call.flow = "indirect_call".to_owned();
        graph.blocks[0].instructions.push(indirect_call);
        assert_eq!(selected(&graph), with_call_site_evidence(native()));
        graph.blocks[0].instructions.pop();

        graph.call_targets.push(0x9000);
        assert_eq!(archived(&graph).id, MACHO_ARC_PROFILE);
        assert_eq!(selected(&graph), with_call_site_evidence(archived(&graph)));
        graph.exception_cleanup = cleanup;
        assert_eq!(archived(&graph).id, MACHO_ARC_CLEANUP_PROFILE);
        assert_eq!(selected(&graph), with_call_site_evidence(archived(&graph)));

        let mut dit = graph.blocks[0].instructions[0].clone();
        dit.address += 4;
        dit.bytes = "a0423bd5".to_owned(); // MRS X0, DIT
        graph.blocks[0].instructions.push(dit);
        assert_eq!(archived(&graph), macho_arc());
        assert_eq!(selected(&graph), with_call_site_evidence(archived(&graph)));

        graph.call_targets.clear();
        graph.exception_cleanup = None;
        assert_eq!(archived(&graph), aarch64_dit());
        // current() selects row 83 over the plain AArch64 DIT row (its
        // schema 60 lifts the DIT read), so the system twin of the earlier
        // selection is not what it keeps.
        let now = without_readable(for_graph_with_callees(current(), &graph, &ArcImport));
        assert_eq!(base_profile_id(now.id), SYSTEM_FLOAT_VALUES_PROFILE);
        assert_eq!(now.ir_schema, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
        assert!(now.has_call_site_evidence());
    }

    #[test]
    fn macho_cleanup_dispatch_preserves_the_requested_document_schema() {
        assert_eq!(macho_cleanup_schema(native().id), None);
        for (schema, without_dit, with_dit) in [
            (1, MACHO_CLEANUP_PROFILE, MACHO_CLEANUP_DIT_PROFILE),
            (
                2,
                MACHO_CLEANUP_MEMORY_PROFILE,
                MACHO_CLEANUP_MEMORY_DIT_PROFILE,
            ),
            (
                3,
                MACHO_CLEANUP_BRANCH_PROFILE,
                MACHO_CLEANUP_BRANCH_DIT_PROFILE,
            ),
        ] {
            let without_dit = profile(without_dit).unwrap();
            let with_dit = profile(with_dit).unwrap();
            assert_eq!(macho_cleanup_schema(without_dit.id), Some(schema));
            assert_eq!(macho_cleanup_schema(with_dit.id), Some(schema));
            assert_eq!(ordinary_for_macho_cleanup(without_dit.id), Some(native()));
            assert_eq!(ordinary_for_macho_cleanup(with_dit.id), Some(aarch64_dit()));
            assert_eq!(without_dit.ir_schema, native().ir_schema);
            assert_eq!(with_dit.ir_schema, aarch64_dit().ir_schema);

            let mut graph = super::super::macho_cleanup::tests::fixture();
            assert_eq!(for_graph(with_dit, &graph), without_dit);
            assert_eq!(for_graph(without_dit, &graph), without_dit);

            let cleanup = graph.exception_cleanup.take();
            assert_eq!(for_graph(with_dit, &graph), native());
            let instruction = &mut graph.blocks[0].instructions[0];
            instruction.bytes = "a0423bd5".to_owned(); // MRS X0, DIT
            instruction.flow = "next".to_owned();
            assert_eq!(for_graph(with_dit, &graph), aarch64_dit());

            graph.exception_cleanup = cleanup;
            assert_eq!(for_graph(with_dit, &graph), with_dit);
        }
    }

    #[test]
    fn aarch64_system_twins_keep_the_base_behaviour_and_lift_with_schema_47() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        graph.blocks[0].instructions.truncate(1);
        let instruction = &mut graph.blocks[0].instructions[0];
        instruction.address = 0x1000;
        instruction.size = 4;
        instruction.flow = "next".to_owned();
        instruction.bytes = "238c206e".to_owned(); // register CMEQ
        for format in ["elf", "macho"] {
            graph.format = format.to_owned();
            let selected = without_readable(for_graph(before_objc_messages(), &graph));
            if format == "elf" {
                // Row 83 supersedes the dispatcher's earlier selection for a
                // plain AArch64 ELF graph; its schema 60 lifts the system
                // instruction the earlier row left opaque.
                assert_eq!(base_profile_id(selected.id), SYSTEM_FLOAT_VALUES_PROFILE);
                assert_eq!(selected.ir_schema, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
            } else {
                // Without a system instruction: the earlier selection,
                // unchanged.
                assert_eq!(
                    selected,
                    with_qualified_abi_header(with_terminal_noreturn_abi(with_objc_arc_contracts(
                        with_explicit_call_arguments(for_graph(
                            with_call_site_evidence(x86_vex_extract()),
                            &graph,
                        ))
                    )))
                );
            }
            assert_eq!(
                for_graph(macho_aarch64_system_dispatch(), &graph),
                for_graph(macho_darwin_stack_check_x12_dispatch(), &graph)
            );
        }
        let mut mrs = graph.blocks[0].instructions[0].clone();
        mrs.address = 0x1004;
        mrs.bytes = "81d038d5".to_owned(); // mrs x1, tpidr_el1
        graph.blocks[0].instructions.push(mrs);
        for format in ["elf", "macho"] {
            graph.format = format.to_owned();
            let earlier = for_graph(with_call_site_evidence(x86_vex_extract()), &graph);
            let selected = without_readable(for_graph(before_objc_messages(), &graph));
            assert_ne!(selected, earlier);
            assert!(selected.has_call_site_evidence());
            assert_eq!(
                selected.passes,
                earlier
                    .passes
                    .union(PassSet::EXPLICIT_CALL_ARGUMENTS)
                    .union(PassSet::OBJC_ARC_CONTRACTS)
                    .union(PassSet::TERMINAL_NORETURN_ABI)
                    .union(PassSet::QUALIFIED_ABI_HEADER)
            );
            assert_eq!(profile(selected.id), Some(selected));
            assert_eq!(with_call_site_evidence(selected), selected);
            let plain = without_call_site_evidence(selected).expect("plain twin");
            assert!(!plain.has_call_site_evidence());
            assert_eq!(with_call_site_evidence(plain), selected);
            // A twin is terminal: selecting again keeps it.
            assert_eq!(for_graph(selected, &graph), selected);
            if format == "elf" {
                // Row 83 supersedes the system twin and lifts the system
                // instruction with schema 60.
                assert_eq!(selected.ir_schema, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
                assert_eq!(base_profile_id(selected.id), SYSTEM_FLOAT_VALUES_PROFILE);
                assert!(!is_system_twin(plain.id));
            } else {
                // The Mach-O graph keeps its cleanup selection and its
                // schema 47 system twin.
                assert_eq!(selected.ir_schema, AARCH64_SYSTEM_IR_SCHEMA_VERSION);
                assert_eq!(base_profile_id(selected.id), base_profile_id(earlier.id));
                assert!(is_system_twin(plain.id));
            }
            let macho = for_graph(macho_aarch64_system_dispatch(), &graph);
            assert_eq!(
                base_profile_id(macho.id),
                for_graph(macho_darwin_stack_check_x12_dispatch(), &graph).id
            );
            assert_eq!(macho.ir_schema, AARCH64_SYSTEM_IR_SCHEMA_VERSION);
        }
        // An undecodable record, or another architecture, keeps the base.
        graph.blocks[0].instructions[1].flow = "invalid".to_owned();
        assert_eq!(
            without_readable(for_graph(before_objc_messages(), &graph)),
            with_qualified_abi_header(with_terminal_noreturn_abi(with_objc_arc_contracts(
                with_explicit_call_arguments(for_graph(
                    with_call_site_evidence(x86_vex_extract()),
                    &graph,
                ))
            )))
        );
        graph.blocks[0].instructions[1].flow = "next".to_owned();
        graph.architecture = "x86_64".to_owned();
        assert!(!is_system_twin(
            without_readable(for_graph(before_objc_messages(), &graph)).id
        ));
        // Every twin id is unique and round-trips.
        for row in NATIVE.iter() {
            let twin = &TWINS[4][(row.id - NATIVE_HIR_PROFILE) as usize];
            assert_eq!(twin.id, row.id + 0x4000);
            let readable = with_readable(with_call_site_evidence(twin));
            assert_eq!(readable.id, row.id + 0x7000);
            assert!(readable.is_readable() && is_system_twin(readable.id));
            assert_eq!(without_readable(readable), with_call_site_evidence(twin));
            assert_eq!(base_profile_id(twin.id), row.id);
            assert_eq!(profile(twin.id), Some(twin));
            let evidence = with_call_site_evidence(twin);
            assert_eq!(base_profile_id(evidence.id), row.id);
            assert_eq!(profile(evidence.id), Some(evidence));
            assert_eq!(evidence.ir_schema, AARCH64_SYSTEM_IR_SCHEMA_VERSION);
        }
    }
}
