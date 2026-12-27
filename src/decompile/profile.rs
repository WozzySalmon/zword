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
    AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION, ARM32_INDIRECT_IR_SCHEMA_VERSION,
    I386_ABI_IR_SCHEMA_VERSION, IR_SCHEMA_VERSION, LEGACY_IR_SCHEMA_VERSION,
    MIPS_HI_LO_IR_SCHEMA_VERSION, MIPS_I_IR_SCHEMA_VERSION, MIPS_O32_IR_SCHEMA_VERSION,
    NATIVE_COVERAGE_IR_SCHEMA_VERSION, POWER_FLOAT_IR_SCHEMA_VERSION,
    PPU_CONDITION_IR_SCHEMA_VERSION, R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION,
    R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION, R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
    SPU_LOCAL_STORE_IR_SCHEMA_VERSION, X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
    X86_VEX_EXTRACT_IR_SCHEMA_VERSION, decode_hex_into, graph_has_aarch64_aes,
    graph_has_aarch64_pe_gaps, graph_has_aarch64_system, graph_has_aarch64_vector_compare_add,
    graph_has_mips_hi_lo, graph_has_modeled_dit, graph_has_x86_packed_convert,
    graph_has_x86_vex_extract, graph_has_x86_xmm_argument_write, supports_schema,
};
use crate::ssa::SSA_SCHEMA_VERSION;

/// Pass bits frozen per profile id. Pass bits are not stored or printed
/// (a profile is written as its id), so the set widens as layers need bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassSet(pub u128);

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
    /// The second integer return register (X1 under AAPCS64, RDX under
    /// System V AMD64): a function that leaves a value it wrote there at a
    /// return shows it as the second half of a pair result where the
    /// evidence says it is returned, and is partial otherwise
    /// (`pair_results`). Archived profiles keep their old text. Applied
    /// last, over `MBA_ADD` (profile bit 39).
    pub const PAIR_RESULTS: Self = Self(1 << 32);
    /// Valid C where the meaning is known (`valid_c`): a call shows the
    /// argument count the callee's own body or a format string gives it, an
    /// argument list nothing gives prints a comment instead of `?`, an x86
    /// division, wide multiplication or arithmetic shift whose C form is
    /// exact prints as `/`, `%`, `*` or `>>`, another multi-register
    /// intrinsic prints as a call without member access, a call through an
    /// integer is cast to a function pointer, and the x87 clearing sequence
    /// is modeled. Archived profiles keep their old text. Applied last, over
    /// `PAIR_RESULTS` (profile bit 40).
    pub const VALID_C: Self = Self(1 << 33);
    /// Control flow as source code writes it (`emit`, `structure_loops`,
    /// docs/pseudocode-semantics.md "Source structure"): a loop whose guard
    /// before it and test at its end are one condition is a `while`, an
    /// error path that ends in a call that does not return is nested under
    /// its test while the path that returns goes on after it, a loop left
    /// through a block that only jumps on is left by `break`, a joined
    /// return value is returned where it is set, and a result a caller
    /// only hands on to callers that ignore it is no result
    /// (`return_uses`). Archived profiles keep their old text. Applied last,
    /// over `VALID_C` (profile bit 41).
    pub const SOURCE_STRUCTURE: Self = Self(1 << 34);
    /// Returns where the binary has them in a frame built without
    /// optimization (`emit::source_returns`): only the bare epilogue is
    /// printed again at each return, a block that sets the return value or
    /// a void return's `nop` block is a `return`, a block with statements
    /// is never copied, and a branch nests the arm it falls through to.
    /// Archived profiles keep their old text. Applied last, over
    /// `SOURCE_STRUCTURE` (profile bit 42).
    pub const SOURCE_RETURNS: Self = Self(1 << 35);
    /// `switch` statements of unoptimized code (`switch`,
    /// docs/pseudocode-semantics.md "Switch statements"): a jump table whose
    /// dispatch reads its selector again from the memory the guard compared
    /// is a `switch` on that selector. Archived profiles keep their old
    /// text. Applied last, over `SOURCE_RETURNS` (profile bit 43).
    pub const UNOPTIMIZED_SWITCHES: Self = Self(1 << 36);
    /// Addition recovered from XOR and carry terms in the simplifier:
    /// `(x ^ y) + 2 * (x & y)` is `x + y` when the XOR and the AND read the
    /// same two values and every value has the addition's width, with the
    /// doubling written `<< 1`, `* 2` or as the AND added to itself. The
    /// XOR is the sum without carries and the doubled AND the carries.
    /// Archived profiles keep their old text. Applied last, over
    /// `UNOPTIMIZED_SWITCHES` (profile bit 44).
    pub const MBA_CARRY_ADD: Self = Self(1 << 37);
    /// A load is read once (`condense_loads`, issue #46): a load whose
    /// reader is written out to a temporary before a memory write keeps a
    /// variable of its own when the text would read it again at another
    /// reader. Archived profiles keep their old text. Applied last, over
    /// `MBA_CARRY_ADD` (profile bit 45).
    pub const LOADS_READ_ONCE: Self = Self(1 << 38);
    /// The explicit operand of an x86 one-operand multiply or divide (MUL,
    /// IMUL, DIV, IDIV) is printed as `src=`, the value it reads, and the
    /// registers the instruction reads implicitly by name (issue #15):
    /// `__x86_wide_multiply_bits64(rax=v1, src=rdx)`, where the text
    /// before named every register the instruction reads, so that `mul rdx`
    /// and `mul qword ptr [rdx]` printed alike. Archived profiles keep their
    /// old text. Applied last, over `LOADS_READ_ONCE` (profile bit 46).
    pub const EXPLICIT_OPERANDS: Self = Self(1 << 39);
    /// Starts that a direct call enters (`tailcall`, `arm32_calls`): an
    /// ARM32 function's jump to a start no table names, that a `BL` or
    /// `BLX` of the image enters in the function's own instruction set, is
    /// a tail call where it is in tail position, as a jump to a named start
    /// is. Archived profiles keep their old text. Applied last, over
    /// `EXPLICIT_OPERANDS` (profile bit 47).
    pub const CALLED_STARTS: Self = Self(1 << 40);
    /// Types through the spill slots of unoptimized code
    /// (`library_types`, `entry_spill_types`): a frame slot whose one store
    /// at entry holds the entry value of an argument register, and that
    /// nothing else may write, joins its reloads to that value, so the
    /// parameter takes the type a prototype gives a reload (`const char
    /// *rdi` for a reload passed to `fopen`); and the argument of a `%s`
    /// conversion of a printf-style call's constant format string is a
    /// `char *` where nothing documented types it. Archived profiles keep
    /// their old text. Applied last, over `CALLED_STARTS` (profile bit 48).
    pub const ENTRY_SPILL_TYPES: Self = Self(1 << 41);
    /// Expressions as source code writes them (`emit_text`): an `if`/`else`
    /// whose arms only set one join variable prints as one assignment from
    /// a conditional expression (`v = (c) ? a : b;`, `v = (c);` when the
    /// arms set 1 and 0), and the System V x86-64 variadic prologue's save
    /// of xmm0-xmm7 under its `al` test prints as one statement. Archived
    /// profiles keep their old text. Applied over `ENTRY_SPILL_TYPES`
    /// (profile bit 50), below `UNWIND_PARTS`.
    pub const SOURCE_EXPRESSIONS: Self = Self(1 << 43);
    /// Parts the unwind tables describe (`unwind_parts`): an x86-64 ELF
    /// function whose exception table names landing pads the text does not
    /// show, and a part of another function (a GCC or LLVM `.cold` part, an
    /// x64 PE chained unwind part) decompiled from its own start, are
    /// partial, with the reason and the observed unwind evidence in the
    /// text; landing pads print after the body as routines of their own,
    /// and an x86-64 ELF function that returns a `long double` in st(0) says
    /// so. Archived profiles keep their old text. Applied over
    /// `SOURCE_EXPRESSIONS` (profile bit 49, although its bit is below that
    /// layer's), below `CALL_BOUNDARIES`.
    pub const UNWIND_PARTS: Self = Self(1 << 42);
    /// What crosses a call (`stack_arguments`): a function a table the
    /// loader reads exports to other modules keeps its result, since
    /// callers outside the image may read it; an x86-64 call whose callee
    /// reads stack parameters shows the stores the caller made to its
    /// outgoing-argument area right before the call as those arguments;
    /// and an x86-64 function reads its incoming stack parameters under the
    /// names and the width its header declares. Archived profiles keep
    /// their old text. Applied over `UNWIND_PARTS` (profile bit 52), below
    /// `CURRENT_SIGNATURE_READS`.
    pub const CALL_BOUNDARIES: Self = Self(1 << 45);
    /// Callee signatures read as new plans analyze their own functions
    /// (`callee_reads`): the callee-types layer reads a callee from its
    /// graph under the sweep plan's own analyzer (`Current` for one-function
    /// commands), which is the graph the plan makes of it, so a swept callee
    /// answers the read from its own run. Archived
    /// profiles keep their old text. Applied over `CALL_BOUNDARIES` (profile
    /// bit 51, although its bit is below that layer's), below
    /// `FLOATS_AND_SAVES`.
    pub const CURRENT_SIGNATURE_READS: Self = Self(1 << 44);
    /// Floating-point values at calls and the saves a frame only keeps
    /// (`float_calls`): a System V AMD64 call shows the XMM arguments its
    /// callee's evidence (a prototype, or its own reads of XMM0-XMM7) says
    /// it takes where the caller set them before the call; a push whose
    /// slot nothing reads back, which only realigns the stack, prints no
    /// store; and a Microsoft x64 save of XMM6-XMM15 in the prologue is
    /// hidden like the saves of the integer preserved registers. Archived
    /// profiles keep their old text. Applied over `CURRENT_SIGNATURE_READS`
    /// (profile bit 55), below `SOURCE_CONDITIONS`.
    pub const FLOATS_AND_SAVES: Self = Self(1 << 48);
    /// Tests as source code writes them (`structure_loops::entry_tests`,
    /// `emit_text`): a `do`/`while` loop of an optimized frame whose test
    /// holds where the loop is entered (a counted loop from a constant
    /// start) prints as the `while` it runs as, and an `if` nested in the
    /// arm of another whose statement before its test only computes a value
    /// that test reads joins the outer test by `&&` or `||`. Archived
    /// profiles keep their old text. Applied over `FLOATS_AND_SAVES`
    /// (profile bit 54, although its bit is below that layer's), below
    /// `SAME_CALLEE_ANSWERS`.
    pub const SOURCE_CONDITIONS: Self = Self(1 << 47);
    /// The callee answers of one-function commands in recorded runs
    /// (`decomp_store::Recording`): a sweep's run is told what a
    /// one-function command is told of its callees, so the two make the
    /// same text of a function: the documented `void` result of a Mach-O
    /// `objc_release` stub (`CalleeSource::returns_void`), the string or
    /// data object a call argument points at (`CalleeSource::string_at`,
    /// `CalleeSource::data_name`), a result callers ignore where one hands
    /// it on (`CalleeSource::unread_result_handed_on`) and an ARM32 image's
    /// hard-float AAPCS32 (`CalleeSource::arm32_vfp_arguments`), which a
    /// recorded run was never told. Archived profiles keep their old text.
    /// Applied over `SOURCE_CONDITIONS` (profile bit 56).
    pub const SAME_CALLEE_ANSWERS: Self = Self(1 << 49);
    /// ARM32 ELF tail jumps can use an entry from reachable discovery or
    /// from the link spill of a separate frame. Profile bit 57.
    pub const ARM32_TAIL_ENTRIES: Self = Self(1 << 50);
    /// Print a final shared bare ARM32 void return once (profile bit 58).
    pub const ARM_SHARED_VOID_EXIT: Self = Self(1 << 51);
    /// Fold complementary integer predicated writes in ARM32 ELF. Profile bit 61.
    pub const ARM_PREDICATED_SELECTS: Self = Self(1 << 54);
    /// Resolve an ARM32 ELF integer subtraction proven zero by an equality
    /// comparison of its own operand with its own constant. Profile bit 62.
    pub const ARM_SUBTRACT_ZERO_SELECTS: Self = Self(1 << 65);
    /// The 16-bit x86 LEAVE operand. Profile bit 53.
    pub const LEAVEW: Self = Self(1 << 46);
    /// A Linux system call the graph ends as a call that does not return
    /// (`analysis::LINUX_EXIT_WARNING_PREFIX`: `exit`, `exit_group`,
    /// `rt_sigreturn` in ELF AArch64) is lifted as `linux_<name>` and ends
    /// its block without a continuation. Profile bit 59, applied over the
    /// ARM32 subtract-to-zero layer although its bit is lower.
    pub const LINUX_EXIT: Self = Self(1 << 64);
    /// Lift the arm64e.x1 instructions of `crate::aarch64_ext` (FEAT_CSSC,
    /// FEAT_CPA, FEAT_CMPBR) and the FEAT_PAuth_LR register, no-branch and
    /// X17 forms. Profile bit 63.
    pub const ARM64E_X1: Self = Self(1 << 57);
    /// A Darwin `exit` system call the graph ends as a call that does not
    /// return (`analysis::DARWIN_EXIT_WARNING_PREFIX`) is lifted as
    /// `darwin_exit` and ends its block without a continuation. Profile
    /// bit 64.
    pub const DARWIN_EXIT: Self = Self(1 << 58);
    /// A TCHANGEF or TCHANGEB record the graph continues after
    /// (`ir::graph_has_tindex_changes`) is lifted as a read and a write of
    /// TIndex (`aarch64_system_ir::tindex_change`), not left opaque.
    /// Profile bit 65.
    pub const TINDEX_CHANGES: Self = Self(1 << 59);
    /// An A64 scalar floating-point operation demands only the operand
    /// slices of its source registers, and of the register its result
    /// merges into only the bits above its width that the result's readers
    /// demand (`condense_demand`). Selected only by a Mach-O arm64 graph
    /// with such an instruction (`ir::graph_has_aarch64_scalar_floats`).
    /// Profile bit 66.
    pub const FLOAT_SLICES: Self = Self(1 << 60);
    /// A read of X1 by a caller past the conditional branches after its
    /// `bl` (`pair_results::SecondResult::ReadPastBranch`) is evidence of a
    /// two-register result where every return of the function holds an X1
    /// it wrote (`pair_results::every_return_written`). Selected only by a
    /// Mach-O arm64 graph that may write X1 (`ir::graph_may_write_aarch64_x1`).
    /// Profile bit 67.
    pub const X1_PAST_BRANCHES: Self = Self(1 << 61);
    /// A Mach-O arm64 call through a pointer slot whose chained fixup
    /// rebases it to the image's own code (the graph's `slot call:`
    /// evidence, `analysis::slot_targets`) is a direct call of that code,
    /// with that callee's summary. Selected only by a graph with such a
    /// call (`slot_calls_of`). Profile bit 68.
    pub const SLOT_CALLS: Self = Self(1 << 62);
    /// A64 gaps of Mach-O arm64 code: FCCMP and FCCMPE are lifted
    /// (`ir::graph_has_aarch64_conditional_compares`), and the AArch64
    /// caller index reads FEAT_CPA's `addpt`, `subpt`, `maddpt` and
    /// `msubpt` (`pair_results::SecondResult::ReadThroughExtension`).
    /// Selected by a graph with an FCCMP or FCCMPE, or one that may write
    /// X1. Profile bit 69.
    pub const A64_GAPS: Self = Self(1 << 63);
    /// Indirect tail jumps of Mach-O arm64 code through loaded pointers
    /// (`structure_tail::IndexWalk`): a target is no table entry for a
    /// call's result, an object's method slot or a join no loop steps,
    /// and the stack pointer may reach the jump through a join of paths at
    /// one offset. Selected by a graph with an indirect branch that has no
    /// table (`ir::graph_has_aarch64_open_jumps`). Profile bit 70; the
    /// pass bit is one the former table-dispatch layers left unused.
    pub const TAIL_POINTERS: Self = Self(1 << 52);
    /// Cleanup landing pads of Mach-O arm64 code rendered as routines after
    /// the body (`pe_catch::pad_sections`), entered with the registers the
    /// Itanium C++ ABI and libunwind define there. Selected by a graph whose
    /// LSDA names cleanup pads (`pe_catch::has_landing_pads`). Profile bit
    /// 71.
    pub const LANDING_PADS: Self = Self(1 << 53);
    /// AArch64 callers' later calls and overwrites as evidence about X1 at
    /// a return (`pair_results::SecondResult::CallReaches` and
    /// `SecondResult::Overwritten`). Selected by an AArch64 graph that may
    /// write X1 (`ir::graph_may_write_aarch64_x1`). Profile bit 72.
    pub const CALL_READS: Self = Self(1 << 55);
    /// A guarded AArch64 jump table whose dispatch also clamps its row
    /// (`cmp x16, #N; csel x16, x16, xzr, ls` after the guard) is shown as
    /// a switch, the clamp evaluated for each value the guard admits
    /// (`switch::recover_with`). Selected by an AArch64 graph with a jump
    /// table that has a default destination. Profile bit 73.
    pub const GUARDED_CLAMPS: Self = Self(1 << 56);
    /// Mach-O AArch64 SIMD scalar and vector SCVTF, UCVTF, FCVTZS and
    /// FCVTZU (vector, integer) and FABD lift exactly
    /// (`aarch64_ir::lift_simd_conversion`). Selected by a graph with such
    /// an instruction. Profile bit 74.
    pub const SIMD_CONVERSIONS: Self = Self(1 << 66);
    /// Bit 75. Exclude incoming x86-64 argument slots covered by the
    /// interior of a wide store from direct and forwarded callee reads.
    pub const STACK_STORE_COVERAGE: Self = Self(1 << 67);
    /// Bit 76. Use stack argument widths and the revised ELF unwind
    /// evidence for x86-64 calls and their exception paths.
    pub const X64_CALL_EVIDENCE: Self = Self(1 << 68);
    /// Keep the value of a named code address independent of its display name.
    pub const CODE_ADDRESSES: Self = Self(1 << 69);
    /// A typed reload and its stores use the same frame slot.
    pub const FRAME_POINTER_LOADS: Self = Self(1 << 70);
    /// Emit width-correct AArch64 division with ordered operands.
    pub const EXACT_DIVISION: Self = Self(1 << 71);
    /// Bit 80. Name x86-64 frame locals by established RBP displacement.
    pub const FRAME_TYPES: Self = Self(1 << 72);
    /// Bit 81. Infer x86-64 pointer parameters through frame spills.
    pub const SPILL_POINTERS: Self = Self(1 << 73);
    /// Print the operands of an AArch64 floating-point comparison in the
    /// instruction's order, at its precision, with a zero operand shown.
    pub const FLOAT_COMPARE_OPERANDS: Self = Self(1 << 74);
    /// Treat an AArch64 vector lane load as the memory read it is when folding expressions and hiding overwritten stores.
    pub const LANE_LOADS: Self = Self(1 << 75);
    /// Print the operands of an ARM effect whose roles the registers read do not show by role, in the instruction's order.
    pub const OPERAND_ROLES: Self = Self(1 << 76);
    /// Lift a Thumb coprocessor transfer as the coprocessor effect it is, and no coprocessor or Advanced SIMD word as a shifted-register operation.
    pub const THUMB_COPROCESSORS: Self = Self(1 << 77);
    /// Take an ARM32 supervisor call to read R4 to R7 and R12 as well as R0 to R3: the registers a Linux, Darwin or RTOS handler takes its number and arguments from.
    pub const SVC_REGISTERS: Self = Self(1 << 78);
    /// Show an AArch64 or ARM32 return whose target provably is not the caller's link as the indirect jump it is, with partial status.
    pub const RETURN_TARGETS: Self = Self(1 << 79);
    /// Bit 90. A frame address plus an index may reach any byte of the frame.
    pub const FRAME_INDEX_ALIASES: Self = Self(1 << 82);
    /// Bit 91. A result register that reaches a later call may be its argument.
    pub const FLOAT_RESULT_CALLS: Self = Self(1 << 83);
    /// Bit 92. RDX that reaches a later call may be its third argument.
    pub const PAIR_RESULT_CALLS: Self = Self(1 << 84);
    /// Bit 100. Judge every tail jump of a function against the function as built.
    pub const REPEATED_TAIL_JUMPS: Self = Self(1 << 92);
    /// Bit 101. Judge an indirect tail jump against the function as built, after a direct one was converted.
    pub const MIXED_TAIL_JUMPS: Self = Self(1 << 93);
    /// Bit 102. A floating-point argument register a tail call passes on as received is no value of the function's.
    pub const FORWARDED_FLOATS: Self = Self(1 << 94);
    /// Bit 110. Who owns an x86-64 ELF unwind part: a jump to the first
    /// instruction of another unwind row is a tail call and names no
    /// owner, the one function whose direct jumps enter the part does, and
    /// the lazy-binding header of a procedure linkage table is a part of
    /// no function.
    pub const UNWIND_OWNERS: Self = Self(1 << 102);
    /// Bit 120. Infer the element type of a byte cursor advanced in a frame slot.
    pub const FRAME_CURSORS: Self = Self(1 << 112);
    /// Bit 121. Use fixed prototype parameters as evidence of an integer's width.
    pub const PROTOTYPE_WIDTHS: Self = Self(1 << 113);
    /// Bit 122. ARM32 pointers read as consecutive unsigned bytes.
    pub const BYTE_RUNS: Self = Self(1 << 114);
    /// Bit 114. The incoming stack arguments of PE i386 and ARM32
    /// functions: each is declared at the width its uses take and read
    /// and written under its name.
    pub const ARGUMENT_SLOTS: Self = Self(1 << 106);
    /// Bit 115. A frame object whose address known prototypes take as one
    /// structure is declared with that type.
    pub const NAMED_OBJECTS: Self = Self(1 << 107);
    /// Bit 123. Pointer argument evidence across x86-64 calls.
    pub const CALL_POINTERS: Self = Self(1 << 115);
    /// Bit 124. The width an x86-64 callee reads of a register it is
    /// handed unchanged bounds the parameter that arrived in it.
    pub const CALL_WIDTHS: Self = Self(1 << 116);
    /// Bit 125. x86-64 stack buffers and reused slots named in the frame
    /// locals' own convention.
    pub const FRAME_LOCAL_NAMES: Self = Self(1 << 117);
    /// Bit 126. The memory operand of an x86-64 divide, one-operand
    /// multiply or SSE scalar operation at a frame offset reads the named
    /// frame slot there.
    pub const FRAME_EFFECT_OPERANDS: Self = Self(1 << 118);
    /// Bit 127. The width of an x86-64 argument register's entry spill
    /// bounds its type when every other whole read is a stale register
    /// that a call with an inferred argument list was given.
    pub const SPILL_WIDTHS: Self = Self(1 << 119);
    /// Bit 111. Prototype pointer types of the values a frame slot holds,
    /// for the slot, its loads and the parameter spilled to it alike, and
    /// through byte steps of a `char *`.
    pub const SLOT_TYPES: Self = Self(1 << 120);
    /// Bit 112. `uint8_t *` for a slot or parameter every access through
    /// which reads or writes one byte.
    pub const BYTE_ACCESS: Self = Self(1 << 121);
    /// Bit 116. What the functions an ARM32 parameter is handed to do with
    /// it types the parameter, as bits 123 and 124 do on x86-64.
    pub const ARM32_CALL_ARGUMENTS: Self = Self(1 << 122);
    /// Bit 117. The same of AArch64 parameters.
    pub const AARCH64_CALL_ARGUMENTS: Self = Self(1 << 123);
    /// Bit 118. Scalar XMM arguments and arithmetic in an x86-64 leaf.
    pub const SCALAR_FLOATS: Self = Self(1 << 124);
    /// Bit 119. Exclude self-zeroed PE x64 registers from closed callee reads.
    pub const PE_ZEROED_ARGUMENTS: Self = Self(1 << 125);
    /// Semantic bit 113. An argument that holds a byte-string pointer.
    pub const STRING_SLOTS: Self = Self(1 << 126);
    /// Bit 103. Agreed arguments of an ELF export jumping to the PLT.
    pub const PLT_ARGUMENTS: Self = Self(1 << 127);
    /// Bit 104. Incoming words read from the entry stack of an ELF i386 leaf.
    pub const ELF_I386_STACK_WORDS: Self = Self(1 << 96);
    /// Bit 105. Propagate uncertain parameter order to SSA provenance and
    /// retain literal answers on selected ELF, PE and Mach-O profiles.
    pub const SSA_PROVENANCE: Self = Self(1 << 97);
    /// Bit 106. Declare each inferred ELF x86-64 scalar frame slot on its own line.
    pub const INDIVIDUAL_FRAME_DECLARATIONS: Self = Self(1 << 98);
    /// AArch64 allocation-tag reads in a Mach-O graph, semantic bit 109.
    pub const AARCH64_LDG: Self = Self(1 << 101);
    /// Bit 107. A callee's own signature keeps a parameter or result typed
    /// as a pointer to a built-in structure layout (`struct timespec *`),
    /// so the callers of an ELF x86-64 wrapper receive it as they receive
    /// an opaque `FILE *` (`library_types::SharedType`).
    pub const WRAPPER_STRUCT_POINTERS: Self = Self(1 << 99);
    /// Bit 108. Type an ELF x86-64 register parameter as a pointer to the
    /// structure its uses or all of its callers agree on.
    pub const CALLER_STRUCTS: Self = Self(1 << 100);
    /// Bit 93. Name the counters of ELF x86-64 counting loops `i`, `j`, `k`.
    pub const LOOP_COUNTER_NAMES: Self = Self(1 << 103);
    /// Bit 94. Pointer types an ELF x86-64 value takes from a comparison
    /// with a typed pointer and from the `%s` conversions of a format
    /// string handed to a call no prototype types (PassSet bit 104).
    pub const POINTER_EVIDENCE: Self = Self(1 << 104);
    /// Bit 95. Type an ARM32 Thumb parameter as the byte or halfword every
    /// direct caller of an executable's function extends to a word.
    pub const ARM32_CALLER_WIDTHS: Self = Self(1 << 105);
    /// Bit 96. Type an ELF x86-64 register parameter as the pointer the
    /// prototypes it is handed on to take it as, through any number of local
    /// functions, or as every possible caller hands it.
    pub const FORWARDED_POINTERS: Self = Self(1 << 108);
    /// Bit 97. Lift the frame words of the ARM Procedure Call Standard in
    /// A32 code (a `PUSH` with the PC, the frame return `LDM sp, {..., fp,
    /// sp, pc}` and its `LDMDB fp` form, the frame restore before a tail
    /// call) and the profiling call of `-pg` (`arm32_apcs_ir`). Selected by
    /// an ARM32 ELF graph with such a word or call.
    pub const ARM32_APCS_FRAMES: Self = Self(1 << 109);
    /// Bit 98. Print the Itanium C++ names the name-only decoder leaves
    /// mangled (templates, operators, substitutions, ABI tags, special
    /// names) as identifiers of their decoded qualified names (PassSet bit
    /// 110).
    pub const ITANIUM_NAMES: Self = Self(1 << 110);
    /// Bit 99. Every return of a function declared with a result states
    /// what the integer return register holds: the parameter it still
    /// holds, the entry register, or the unknown (`explicit_returns`).
    /// Selected, over bit 105, by a graph with two return instructions.
    pub const EXPLICIT_RETURNS: Self = Self(1 << 111);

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
///
/// Bit 63 (arm64e.x1) was the last bit of the `u64` id, so the id is now a
/// `u128` whose low 64 bits mean exactly what they meant before; layers
/// after it take bits 64 and up (`NEXT_LAYER_OFFSETS`). An id below 2^64
/// is written exactly as before, as a JSON number, so every manifest,
/// sweep key, sweep id, cache name and pin keeps its bytes. A wider id is
/// written as a JSON string of its decimal digits ([`id_serde`]): a
/// `serde_json::Value`, which every MCP reply passes through, holds no
/// number above `u64::MAX`, and neither does a JavaScript number. A build
/// that reads ids as `u64` refuses such a string ("invalid type: string")
/// instead of reading part of the id, and a wide id never names a cache
/// file, sweep or pin an older build computes for itself.
pub type ProfileId = u128;

/// The serde form of a persisted or reported [`ProfileId`]: a JSON number
/// below 2^64, as a `u64` was written, and above it a string of decimal
/// digits. Reading accepts exactly these two forms, so each id has one
/// form and a digest over it one value: a narrow id written as a string,
/// a wide id written as a number, a sign, a leading zero or anything that
/// is not an integer is refused.
pub mod id_serde {
    use super::ProfileId;
    use serde::de::{self, Visitor};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(id: &ProfileId, serializer: S) -> Result<S::Ok, S::Error> {
        match u64::try_from(*id) {
            Ok(narrow) => serializer.serialize_u64(narrow),
            Err(_) => serializer.collect_str(id),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<ProfileId, D::Error> {
        deserializer.deserialize_any(IdVisitor)
    }

    /// `id` as its serde form, for a key whose bytes are digested.
    pub struct Json(pub ProfileId);

    impl serde::Serialize for Json {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serialize(&self.0, serializer)
        }
    }

    struct IdVisitor;

    impl<'de> Visitor<'de> for IdVisitor {
        type Value = ProfileId;

        fn expecting(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            out.write_str(
                "a semantic profile id: a number below 2^64 or a string of the decimal \
                 digits of a larger one",
            )
        }

        fn visit_u64<E: de::Error>(self, id: u64) -> Result<ProfileId, E> {
            Ok(ProfileId::from(id))
        }

        fn visit_i64<E: de::Error>(self, id: i64) -> Result<ProfileId, E> {
            u64::try_from(id)
                .map(ProfileId::from)
                .map_err(|_| E::invalid_value(de::Unexpected::Signed(id), &self))
        }

        fn visit_str<E: de::Error>(self, digits: &str) -> Result<ProfileId, E> {
            let canonical = !digits.is_empty()
                && !digits.starts_with('0')
                && digits.bytes().all(|byte| byte.is_ascii_digit());
            match digits.parse::<ProfileId>() {
                Ok(id) if canonical && id > ProfileId::from(u64::MAX) => Ok(id),
                _ => Err(E::invalid_value(de::Unexpected::Str(digits), &self)),
            }
        }
    }
}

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
        self.renders_float_returns() || has_console_rules(self.id)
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

    /// Whether this profile names the frame slots of an ARM32 function by
    /// their offset from the stack pointer at entry (`arm_r13`), as the
    /// frame of an x86 or AArch64 function is named: row 85 and its twins,
    /// which only ARM32 graphs select.
    pub const fn names_arm32_frame(&self) -> bool {
        base_profile_id(self.id) == ARM32_INDIRECT_PROFILE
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

    /// Whether this profile shows a value left in the second integer
    /// return register as the second half of a pair result: the twins at
    /// offset `1 << 39`.
    pub(crate) const fn has_pair_results(&self) -> bool {
        self.passes.contains(PassSet::PAIR_RESULTS)
    }

    /// Whether this profile prints valid C where the meaning is known: the
    /// twins at offset `1 << 40`.
    pub(crate) const fn has_valid_c(&self) -> bool {
        self.passes.contains(PassSet::VALID_C)
    }

    /// Whether this profile lays control flow out as source code writes it:
    /// the twins at offset `1 << 41`.
    pub(crate) const fn has_source_structure(&self) -> bool {
        self.passes.contains(PassSet::SOURCE_STRUCTURE)
    }

    /// Whether this profile prints returns where an unoptimized frame has
    /// them: the twins at offset `1 << 42`.
    pub(crate) const fn has_source_returns(&self) -> bool {
        self.passes.contains(PassSet::SOURCE_RETURNS)
    }

    /// Whether this profile prints the switches of unoptimized code: the
    /// twins at offset `1 << 43`.
    pub(crate) const fn has_unoptimized_switches(&self) -> bool {
        self.passes.contains(PassSet::UNOPTIMIZED_SWITCHES)
    }

    /// Whether this profile recovers additions from XOR and carry terms:
    /// the twins at offset `1 << 44`.
    pub(crate) const fn has_mba_carry_add(&self) -> bool {
        self.passes.contains(PassSet::MBA_CARRY_ADD)
    }

    /// Whether this profile reads a load once where a reader is written
    /// out to a temporary: the twins at offset `1 << 45`.
    pub(crate) const fn has_loads_read_once(&self) -> bool {
        self.passes.contains(PassSet::LOADS_READ_ONCE)
    }

    /// Whether this profile prints the explicit operand of an x86 wide
    /// multiply or divide as `src=`: the twins at offset `1 << 46`.
    pub(crate) const fn has_explicit_operands(&self) -> bool {
        self.passes.contains(PassSet::EXPLICIT_OPERANDS)
    }

    /// Whether an ARM32 function of this profile leaves a jump for a start
    /// a direct call of the image enters: the twins at offset `1 << 47`.
    pub(crate) const fn has_called_starts(&self) -> bool {
        self.passes.contains(PassSet::CALLED_STARTS)
    }

    /// Whether this profile types parameters through their spill slots and
    /// `%s` arguments through format strings: the twins at offset
    /// `1 << 48`.
    pub(crate) const fn has_entry_spill_types(&self) -> bool {
        self.passes.contains(PassSet::ENTRY_SPILL_TYPES)
    }

    /// Whether this profile prints expressions as source code writes them
    /// (a conditional expression for an `if`/`else` that only sets one
    /// variable): the twins at offset `1 << 50`.
    pub(crate) const fn has_source_expressions(&self) -> bool {
        self.passes.contains(PassSet::SOURCE_EXPRESSIONS)
    }

    /// Whether this profile reports the landing pads and unwind parts the
    /// text does not show: the twins at offset `1 << 49`.
    pub(crate) const fn has_unwind_parts(&self) -> bool {
        self.passes.contains(PassSet::UNWIND_PARTS)
    }

    /// Whether this profile keeps an exported function's result, takes the
    /// stack arguments a callee reads and names incoming stack parameters:
    /// the twins at offset `1 << 52`.
    pub(crate) const fn has_call_boundaries(&self) -> bool {
        self.passes.contains(PassSet::CALL_BOUNDARIES)
    }

    /// Whether the callee-types layer of this profile reads callee
    /// signatures from the graphs of the analyzer the read runs under (a
    /// sweep plan's own, `Current` for one-function commands; see
    /// `callee_reads::signature_analysis_profile`): the twins at offset
    /// `1 << 51`.
    pub(crate) const fn has_current_signature_reads(&self) -> bool {
        self.passes.contains(PassSet::CURRENT_SIGNATURE_READS)
    }

    /// Whether this profile shows System V floating-point call arguments,
    /// hides alignment pushes and hides Microsoft x64 XMM6-XMM15 saves:
    /// the twins at offset `1 << 55`.
    pub(crate) const fn has_floats_and_saves(&self) -> bool {
        self.passes.contains(PassSet::FLOATS_AND_SAVES)
    }

    /// Whether this profile prints tests as source code writes them (a
    /// `while` for a rotated loop whose test holds on entry, `&&` and `||`
    /// over a value computed for the inner test): the twins at offset
    /// `1 << 54`.
    pub(crate) const fn has_source_conditions(&self) -> bool {
        self.passes.contains(PassSet::SOURCE_CONDITIONS)
    }

    /// Whether a recorded run of this profile is told what a one-function
    /// command is told of its callees (`objc_release`'s documented `void`
    /// result, the strings and data objects call arguments point at, results
    /// handed on to callers that ignore them, the hard-float AAPCS32): the
    /// twins at offset `1 << 56`.
    pub(crate) const fn has_same_callee_answers(&self) -> bool {
        self.passes.contains(PassSet::SAME_CALLEE_ANSWERS)
    }

    pub(crate) const fn has_arm32_tail_entries(&self) -> bool {
        self.passes.contains(PassSet::ARM32_TAIL_ENTRIES)
    }

    pub(crate) const fn has_arm_shared_void_exit(&self) -> bool {
        self.passes.contains(PassSet::ARM_SHARED_VOID_EXIT)
    }

    pub(crate) const fn has_arm_predicated_selects(&self) -> bool {
        self.passes.contains(PassSet::ARM_PREDICATED_SELECTS)
    }

    pub(crate) const fn has_arm_subtract_zero_selects(&self) -> bool {
        self.passes.contains(PassSet::ARM_SUBTRACT_ZERO_SELECTS)
    }

    pub(crate) const fn has_leavew(&self) -> bool {
        self.passes.contains(PassSet::LEAVEW)
    }

    pub(crate) const fn has_linux_exit(&self) -> bool {
        self.passes.contains(PassSet::LINUX_EXIT)
    }

    pub(crate) const fn has_arm64e_x1(&self) -> bool {
        self.passes.contains(PassSet::ARM64E_X1)
    }

    pub(crate) const fn has_darwin_exit(&self) -> bool {
        self.passes.contains(PassSet::DARWIN_EXIT)
    }

    pub(crate) const fn has_tindex_changes(&self) -> bool {
        self.passes.contains(PassSet::TINDEX_CHANGES)
    }

    pub(crate) const fn has_float_slices(&self) -> bool {
        self.passes.contains(PassSet::FLOAT_SLICES)
    }

    pub(crate) const fn has_x1_past_branches(&self) -> bool {
        self.passes.contains(PassSet::X1_PAST_BRANCHES)
    }

    pub(crate) const fn has_slot_calls(&self) -> bool {
        self.passes.contains(PassSet::SLOT_CALLS)
    }

    pub(crate) const fn has_a64_gaps(&self) -> bool {
        self.passes.contains(PassSet::A64_GAPS)
    }

    pub(crate) const fn has_tail_pointers(&self) -> bool {
        self.passes.contains(PassSet::TAIL_POINTERS)
    }

    pub(crate) const fn has_landing_pads(&self) -> bool {
        self.passes.contains(PassSet::LANDING_PADS)
    }

    pub(crate) const fn has_call_reads(&self) -> bool {
        self.passes.contains(PassSet::CALL_READS)
    }

    pub(crate) const fn has_guarded_clamps(&self) -> bool {
        self.passes.contains(PassSet::GUARDED_CLAMPS)
    }

    pub(crate) const fn has_stack_store_coverage(&self) -> bool {
        self.passes.contains(PassSet::STACK_STORE_COVERAGE)
    }

    pub(crate) const fn has_frame_pointer_loads(&self) -> bool {
        self.passes.contains(PassSet::FRAME_POINTER_LOADS)
    }

    pub(crate) const fn has_exact_division(&self) -> bool {
        self.passes.contains(PassSet::EXACT_DIVISION)
    }

    pub(crate) const fn has_frame_types(&self) -> bool {
        self.passes.contains(PassSet::FRAME_TYPES)
    }

    pub(crate) const fn has_spill_pointers(&self) -> bool {
        self.passes.contains(PassSet::SPILL_POINTERS)
    }

    pub(crate) const fn has_frame_index_aliases(&self) -> bool {
        self.passes.contains(PassSet::FRAME_INDEX_ALIASES)
    }

    pub(crate) const fn has_float_result_calls(&self) -> bool {
        self.passes.contains(PassSet::FLOAT_RESULT_CALLS)
    }

    pub(crate) const fn has_pair_result_calls(&self) -> bool {
        self.passes.contains(PassSet::PAIR_RESULT_CALLS)
    }

    /// What the profile reads of the callers' unread-result evidence
    /// (`return_uses::UnreadView`).
    pub(crate) const fn unread_view(&self) -> super::return_uses::UnreadView {
        super::return_uses::UnreadView {
            float_calls: self.has_float_result_calls(),
            second_calls: self.has_pair_result_calls(),
        }
    }

    pub(crate) const fn has_float_compare_operands(&self) -> bool {
        self.passes.contains(PassSet::FLOAT_COMPARE_OPERANDS)
    }

    pub(crate) const fn has_lane_loads(&self) -> bool {
        self.passes.contains(PassSet::LANE_LOADS)
    }

    pub(crate) const fn has_operand_roles(&self) -> bool {
        self.passes.contains(PassSet::OPERAND_ROLES)
    }

    pub(crate) const fn has_thumb_coprocessors(&self) -> bool {
        self.passes.contains(PassSet::THUMB_COPROCESSORS)
    }

    pub(crate) const fn has_svc_registers(&self) -> bool {
        self.passes.contains(PassSet::SVC_REGISTERS)
    }

    pub(crate) const fn has_return_targets(&self) -> bool {
        self.passes.contains(PassSet::RETURN_TARGETS)
    }

    pub(crate) const fn has_repeated_tail_jumps(&self) -> bool {
        self.passes.contains(PassSet::REPEATED_TAIL_JUMPS)
    }

    pub(crate) const fn has_mixed_tail_jumps(&self) -> bool {
        self.passes.contains(PassSet::MIXED_TAIL_JUMPS)
    }

    pub(crate) const fn has_forwarded_floats(&self) -> bool {
        self.passes.contains(PassSet::FORWARDED_FLOATS)
    }

    pub(crate) const fn has_unwind_owners(&self) -> bool {
        self.passes.contains(PassSet::UNWIND_OWNERS)
    }

    pub(crate) const fn infers_frame_cursors(&self) -> bool {
        self.passes.contains(PassSet::FRAME_CURSORS)
    }

    pub(crate) const fn has_prototype_widths(&self) -> bool {
        self.passes.contains(PassSet::PROTOTYPE_WIDTHS)
    }

    pub(crate) const fn has_byte_runs(&self) -> bool {
        self.passes.contains(PassSet::BYTE_RUNS)
    }

    pub(crate) const fn has_argument_slots(&self) -> bool {
        self.passes.contains(PassSet::ARGUMENT_SLOTS)
    }

    pub(crate) const fn has_pe_zeroed_arguments(&self) -> bool {
        self.passes.contains(PassSet::PE_ZEROED_ARGUMENTS)
    }

    pub(crate) const fn has_string_slots(&self) -> bool {
        self.passes.contains(PassSet::STRING_SLOTS)
    }

    pub(crate) const fn has_plt_arguments(&self) -> bool {
        self.passes.contains(PassSet::PLT_ARGUMENTS)
    }

    pub(crate) const fn has_elf_i386_stack_words(&self) -> bool {
        self.passes.contains(PassSet::ELF_I386_STACK_WORDS)
    }

    pub(crate) const fn has_ssa_provenance(&self) -> bool {
        self.passes.contains(PassSet::SSA_PROVENANCE)
    }

    pub(crate) const fn has_individual_frame_declarations(&self) -> bool {
        self.passes.contains(PassSet::INDIVIDUAL_FRAME_DECLARATIONS)
    }

    pub(crate) const fn has_aarch64_ldg(&self) -> bool {
        self.passes.contains(PassSet::AARCH64_LDG)
    }

    /// A supplied LDG request must agree with its registered row, even if
    /// its document happens to use the same schema as the supplied lift.
    pub(crate) fn valid_ldg_profile(&self) -> bool {
        (self.id & AARCH64_LDG_PROFILE_OFFSET == 0 && !self.has_aarch64_ldg())
            || profile(self.id) == Some(self)
    }

    fn rendering_request(&self) -> ProfileId {
        if self.valid_ldg_profile() {
            self.id
        } else {
            self.id & !AARCH64_LDG_PROFILE_OFFSET
        }
    }

    /// The profile's original IR schema is still the instruction selection
    /// rule. Only the new V2 tag overlay needs a newer document to carry
    /// its additional effect. Reject a mismatched or synthetic row.
    pub(crate) fn document_ir_schema(&self) -> u32 {
        if fileset_ldg_overlay(self.id) && profile(self.id) == Some(self) {
            AARCH64_PE_GAPS_IR_SCHEMA_VERSION
        } else {
            self.ir_schema
        }
    }

    pub(crate) const fn has_wrapper_struct_pointers(&self) -> bool {
        self.passes.contains(PassSet::WRAPPER_STRUCT_POINTERS)
    }

    pub(crate) const fn has_arm32_caller_widths(&self) -> bool {
        self.passes.contains(PassSet::ARM32_CALLER_WIDTHS)
    }

    pub(crate) const fn has_caller_structs(&self) -> bool {
        self.passes.contains(PassSet::CALLER_STRUCTS)
    }

    pub(crate) const fn has_loop_counter_names(&self) -> bool {
        self.passes.contains(PassSet::LOOP_COUNTER_NAMES)
    }

    pub(crate) const fn has_pointer_evidence(&self) -> bool {
        self.passes.contains(PassSet::POINTER_EVIDENCE)
    }

    pub(crate) const fn has_forwarded_pointers(&self) -> bool {
        self.passes.contains(PassSet::FORWARDED_POINTERS)
    }

    pub(crate) const fn has_arm32_apcs_frames(&self) -> bool {
        self.passes.contains(PassSet::ARM32_APCS_FRAMES)
    }

    pub(crate) const fn has_itanium_names(&self) -> bool {
        self.passes.contains(PassSet::ITANIUM_NAMES)
    }

    pub(crate) const fn has_explicit_returns(&self) -> bool {
        self.passes.contains(PassSet::EXPLICIT_RETURNS)
    }

    pub(crate) const fn has_scalar_floats(&self) -> bool {
        self.passes.contains(PassSet::SCALAR_FLOATS)
    }

    pub(crate) const fn has_named_objects(&self) -> bool {
        self.passes.contains(PassSet::NAMED_OBJECTS)
    }

    pub(crate) const fn has_call_pointers(&self) -> bool {
        self.passes.contains(PassSet::CALL_POINTERS) || self.has_arm_call_arguments()
    }

    pub(crate) const fn has_call_widths(&self) -> bool {
        self.passes.contains(PassSet::CALL_WIDTHS) || self.has_arm_call_arguments()
    }

    /// Both answers of the calls, made from ARM32 or AArch64 code.
    pub(crate) const fn has_arm_call_arguments(&self) -> bool {
        self.passes.contains(PassSet::ARM32_CALL_ARGUMENTS)
            || self.passes.contains(PassSet::AARCH64_CALL_ARGUMENTS)
    }

    pub(crate) const fn has_frame_local_names(&self) -> bool {
        self.passes.contains(PassSet::FRAME_LOCAL_NAMES)
    }

    pub(crate) const fn has_frame_effect_operands(&self) -> bool {
        self.passes.contains(PassSet::FRAME_EFFECT_OPERANDS)
    }

    pub(crate) const fn has_spill_widths(&self) -> bool {
        self.passes.contains(PassSet::SPILL_WIDTHS)
    }

    pub(crate) const fn has_slot_types(&self) -> bool {
        self.passes.contains(PassSet::SLOT_TYPES)
    }

    pub(crate) const fn has_byte_access(&self) -> bool {
        self.passes.contains(PassSet::BYTE_ACCESS)
    }

    pub(crate) const fn has_code_addresses(&self) -> bool {
        self.passes.contains(PassSet::CODE_ADDRESSES)
    }

    pub(crate) const fn has_x64_call_evidence(&self) -> bool {
        self.passes.contains(PassSet::X64_CALL_EVIDENCE)
    }

    pub(crate) const fn has_simd_conversions(&self) -> bool {
        self.passes.contains(PassSet::SIMD_CONVERSIONS)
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
/// for an ARM32 graph whose selection is the plain native row: the
/// selection of row 84 otherwise. IR schema 61 lifts ARM32 register calls
/// and branches and Thumb table branches (`arm32_indirect_ir`), and the
/// frame slots of the function are named by their offset from the stack
/// pointer at entry (`local_8`) as on x86 and AArch64. Every other
/// architecture lifts under schema 61 as under schema 60.
pub const ARM32_INDIRECT_PROFILE: ProfileId = 85;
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
/// a twin of every row `twins` holds. `current()` adds it, and the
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
/// The pair-results layer (`PassSet::PAIR_RESULTS`), from the sweep
/// semantic key after the mixed Boolean-arithmetic key: a twin of every
/// row, for every format, applied last, over the mixed Boolean-arithmetic
/// layer (bit 39).
const PAIR_RESULTS_PROFILE_OFFSET: ProfileId = 1 << 39;
/// The valid-C layer (`PassSet::VALID_C`), from the sweep semantic key
/// after the pair-results key: a twin of every row, for every format,
/// applied last, over the pair-results layer (bit 40).
const VALID_C_PROFILE_OFFSET: ProfileId = 1 << 40;
/// The source-structure layer (`PassSet::SOURCE_STRUCTURE`), from the
/// sweep semantic key after the valid-C key: a twin of every row, for
/// every format, applied last, over the valid-C layer (bit 41).
const SOURCE_STRUCTURE_PROFILE_OFFSET: ProfileId = 1 << 41;
/// The source-returns layer (`PassSet::SOURCE_RETURNS`), from the sweep
/// semantic key after the source-structure key: a twin of every row, for
/// every format, applied last, over the source-structure layer (bit 42).
const SOURCE_RETURNS_PROFILE_OFFSET: ProfileId = 1 << 42;
/// The unoptimized-switches layer (`PassSet::UNOPTIMIZED_SWITCHES`), from
/// the sweep semantic key after the source-returns key: a twin of every
/// row, for every format, applied last, over the source-returns layer (bit
/// 43).
const UNOPTIMIZED_SWITCHES_PROFILE_OFFSET: ProfileId = 1 << 43;
/// The XOR-and-carry addition layer (`PassSet::MBA_CARRY_ADD`), from the
/// sweep semantic key after the unoptimized-switches key: a twin of every
/// row, for every format, applied last, over the unoptimized-switches layer
/// (bit 44).
const MBA_CARRY_ADD_PROFILE_OFFSET: ProfileId = 1 << 44;
/// The loads-read-once layer (`PassSet::LOADS_READ_ONCE`), from the sweep
/// semantic key after the XOR-and-carry addition key: a twin of every row,
/// for every format, applied last, over the XOR-and-carry addition layer
/// (bit 45).
const LOADS_READ_ONCE_PROFILE_OFFSET: ProfileId = 1 << 45;
/// The explicit-operands layer (`PassSet::EXPLICIT_OPERANDS`), from the
/// sweep semantic key after the loads-read-once key: a twin of every row,
/// for every format, applied last, over the loads-read-once layer (bit 46).
const EXPLICIT_OPERANDS_PROFILE_OFFSET: ProfileId = 1 << 46;
/// The called-starts layer (`PassSet::CALLED_STARTS`), from the sweep
/// semantic key after the explicit-operands key: a twin of every row, for
/// every format, applied last, over the explicit-operands layer (bit 47).
const CALLED_STARTS_PROFILE_OFFSET: ProfileId = 1 << 47;
/// The entry-spill-types layer (`PassSet::ENTRY_SPILL_TYPES`), from the
/// sweep semantic key after the called-starts key: a twin of every row,
/// for every format, applied last, over the called-starts layer (bit 48).
const ENTRY_SPILL_TYPES_PROFILE_OFFSET: ProfileId = 1 << 48;
/// The source-expressions layer (`PassSet::SOURCE_EXPRESSIONS`), from the
/// sweep semantic key after the entry-spill-types key: a twin of every row,
/// for every format, applied over the entry-spill-types layer (bit 50).
const SOURCE_EXPRESSIONS_PROFILE_OFFSET: ProfileId = 1 << 50;
/// The unwind-parts layer (`PassSet::UNWIND_PARTS`), from the sweep
/// semantic key after the source-expressions key: a twin of every row, for
/// every format, applied over the source-expressions layer (bit 49, kept
/// for it while bit 50 was taken first).
const UNWIND_PARTS_PROFILE_OFFSET: ProfileId = 1 << 49;
/// The call-boundaries layer (`PassSet::CALL_BOUNDARIES`), from the sweep
/// semantic key after the unwind-parts key: a twin of every row, for every
/// format, applied over the unwind-parts layer (bit 52).
const CALL_BOUNDARIES_PROFILE_OFFSET: ProfileId = 1 << 52;
/// The current-signature-reads layer (`PassSet::CURRENT_SIGNATURE_READS`),
/// from the sweep semantic key after the call-boundaries key: a twin of
/// every row, for every format, applied over the call-boundaries layer
/// (bit 51, kept for it while bit 52 was taken first), below the
/// floats-and-saves layer.
const CURRENT_SIGNATURE_READS_PROFILE_OFFSET: ProfileId = 1 << 51;
/// The floats-and-saves layer (`PassSet::FLOATS_AND_SAVES`), from the
/// sweep semantic key after the current-signature-reads key: a twin of
/// every row, for every format, applied over the current-signature-reads
/// layer (bit 55), below the source-conditions layer.
const FLOATS_AND_SAVES_PROFILE_OFFSET: ProfileId = 1 << 55;
/// The source-conditions layer (`PassSet::SOURCE_CONDITIONS`), from the
/// sweep semantic key after the floats-and-saves key: a twin of every row,
/// for every format, applied over the floats-and-saves layer and below
/// the same-answers layer (bit 54).
const SOURCE_CONDITIONS_PROFILE_OFFSET: ProfileId = 1 << 54;
/// The same-answers layer (`PassSet::SAME_CALLEE_ANSWERS`), from the sweep
/// semantic key after the source-conditions key: a twin of every row, for
/// every format, applied over the source-conditions layer (bit 56).
const SAME_CALLEE_ANSWERS_PROFILE_OFFSET: ProfileId = 1 << 56;
/// The ARM32 tail-entry layer over the same-answers layer.
const ARM32_TAIL_ENTRIES_PROFILE_OFFSET: ProfileId = 1 << 57;
/// The shared ARM32 void-return layer over the tail-entry layer.
const ARM_SHARED_VOID_EXIT_PROFILE_OFFSET: ProfileId = 1 << 58;
/// The ARM32 ELF integer select layer over the shared void-return layer.
const ARM_PREDICATED_SELECTS_PROFILE_OFFSET: ProfileId = 1 << 61;
/// The ARM32 ELF conditional subtract-to-zero layer over the integer
/// select layer.
const ARM_SUBTRACT_ZERO_SELECTS_PROFILE_OFFSET: ProfileId = 1 << 62;
/// The instruction-local x86 LEAVEW layer.
const LEAVEW_PROFILE_OFFSET: ProfileId = 1 << 53;
/// The Linux `exit` layer, applied over ARM32 subtract-to-zero (62)
/// and guarded clamps (73), below SIMD conversions (74).
const LINUX_EXIT_PROFILE_OFFSET: ProfileId = 1 << 59;
/// The instruction-local arm64e.x1 layer, the last bit of the former `u64`
/// id. Layers after it take bits 64 and up (`ProfileId`).
const ARM64E_X1_PROFILE_OFFSET: ProfileId = 1 << 63;
/// The Darwin `exit` layer, the first bit above the former `u64` id.
const DARWIN_EXIT_PROFILE_OFFSET: ProfileId = 1 << 64;
/// The TCHANGEF and TCHANGEB layer over the Darwin `exit` layer.
const TINDEX_CHANGES_PROFILE_OFFSET: ProfileId = 1 << 65;
/// The A64 floating-point operand slice layer over the TCHANGE layer.
const FLOAT_SLICES_PROFILE_OFFSET: ProfileId = 1 << 66;
/// The layer of X1 reads past a caller's branches over the floating-point
/// operand slice layer.
const X1_PAST_BRANCHES_PROFILE_OFFSET: ProfileId = 1 << 67;
/// The layer of calls through rebased pointer slots over the layer of X1
/// reads past a caller's branches.
const SLOT_CALLS_PROFILE_OFFSET: ProfileId = 1 << 68;
/// The layer of A64 gaps (FCCMP, FEAT_CPA caller reads) over the layer of
/// calls through rebased pointer slots.
const A64_GAPS_PROFILE_OFFSET: ProfileId = 1 << 69;
/// The layer of indirect tail jumps through loaded pointers over the A64
/// gaps layer.
const TAIL_POINTERS_PROFILE_OFFSET: ProfileId = 1 << 70;
/// The layer of Mach-O landing pads over the tail-pointer layer.
const LANDING_PADS_PROFILE_OFFSET: ProfileId = 1 << 71;
/// The layer of callers' later calls and overwrites of X1 over the landing
/// pad layer.
const CALL_READS_PROFILE_OFFSET: ProfileId = 1 << 72;
/// The layer of guarded jump tables with a clamped row over the call-read
/// layer.
const GUARDED_CLAMPS_PROFILE_OFFSET: ProfileId = 1 << 73;
/// The SIMD conversion and FABD layer over the Linux exit dispatcher.
const SIMD_CONVERSIONS_PROFILE_OFFSET: ProfileId = 1 << 74;
const STACK_STORE_COVERAGE_PROFILE_OFFSET: ProfileId = 1 << 75;
const X64_CALL_EVIDENCE_PROFILE_OFFSET: ProfileId = 1 << 76;
const CODE_ADDRESSES_PROFILE_OFFSET: ProfileId = 1 << 77;
const FRAME_POINTER_LOADS_PROFILE_OFFSET: ProfileId = 1 << 78;
const EXACT_DIVISION_PROFILE_OFFSET: ProfileId = 1 << 79;
const FRAME_TYPES_PROFILE_OFFSET: ProfileId = 1 << 80;
const SPILL_POINTERS_PROFILE_OFFSET: ProfileId = 1 << 81;
const FLOAT_COMPARE_OPERANDS_PROFILE_OFFSET: ProfileId = 1 << 82;
const LANE_LOADS_PROFILE_OFFSET: ProfileId = 1 << 83;
const OPERAND_ROLES_PROFILE_OFFSET: ProfileId = 1 << 84;
const THUMB_COPROCESSORS_PROFILE_OFFSET: ProfileId = 1 << 85;
const SVC_REGISTERS_PROFILE_OFFSET: ProfileId = 1 << 86;
const RETURN_TARGETS_PROFILE_OFFSET: ProfileId = 1 << 87;
const FRAME_INDEX_ALIASES_PROFILE_OFFSET: ProfileId = 1 << 90;
const FLOAT_RESULT_CALLS_PROFILE_OFFSET: ProfileId = 1 << 91;
const PAIR_RESULT_CALLS_PROFILE_OFFSET: ProfileId = 1 << 92;
const REPEATED_TAIL_JUMPS_PROFILE_OFFSET: ProfileId = 1 << 100;
const MIXED_TAIL_JUMPS_PROFILE_OFFSET: ProfileId = 1 << 101;
const FORWARDED_FLOATS_PROFILE_OFFSET: ProfileId = 1 << 102;
const FRAME_CURSORS_PROFILE_OFFSET: ProfileId = 1 << 120;
const PROTOTYPE_WIDTHS_PROFILE_OFFSET: ProfileId = 1 << 121;
const BYTE_RUNS_PROFILE_OFFSET: ProfileId = 1 << 122;
/// Bit 123: pointer arguments across x86-64 calls.
const POINTER_USES_PROFILE_OFFSET: ProfileId = 1 << 123;
/// Bit 124: the width a callee reads of a forwarded x86-64 argument.
const CALL_WIDTHS_PROFILE_OFFSET: ProfileId = 1 << 124;
/// What x86-64 calls say of the parameters they are given. Both bits stand
/// over the local type layers below, and a sweep takes them as one key.
pub(crate) const CALL_POINTERS_PROFILE_OFFSET: ProfileId =
    POINTER_USES_PROFILE_OFFSET | CALL_WIDTHS_PROFILE_OFFSET;
/// Bit 125: the names of x86-64 frame locals.
const FRAME_LOCAL_NAMES_PROFILE_OFFSET: ProfileId = 1 << 125;
/// Bit 126: x86-64 frame slots read by an effect's memory operand.
const FRAME_EFFECT_OPERANDS_PROFILE_OFFSET: ProfileId = 1 << 126;
const SPILL_WIDTHS_PROFILE_OFFSET: ProfileId = 1 << 127;
const SLOT_TYPES_PROFILE_OFFSET: ProfileId = 1 << 111;
const BYTE_ACCESS_PROFILE_OFFSET: ProfileId = 1 << 112;
/// Bits 111 and 112: the types of frame slots and parameters. They stand
/// with the x86-64 type layers below and apply to AArch64, ARM32 and i386
/// graphs as well.
const POINTER_SLOT_OFFSETS: ProfileId = SLOT_TYPES_PROFILE_OFFSET | BYTE_ACCESS_PROFILE_OFFSET;
/// Bits 114 and 115 stand over the layers above, whatever their numbers.
const ARGUMENT_SLOTS_PROFILE_OFFSET: ProfileId = 1 << 114;
const NAMED_OBJECTS_PROFILE_OFFSET: ProfileId = 1 << 115;
/// Rendering only. Scalar arithmetic uses the same HIR and callee answers.
pub(crate) const SCALAR_FLOATS_PROFILE_OFFSET: ProfileId = 1 << 118;
/// PE x64 callee reads under the low-register zeroing rule.
pub(crate) const PE_ZEROED_ARGUMENTS_PROFILE_OFFSET: ProfileId = 1 << 119;
/// The inferred pointer stored in a SysV x86-64 register argument's slot.
pub(crate) const STRING_SLOTS_PROFILE_OFFSET: ProfileId = 1 << 113;
pub(crate) const PLT_ARGUMENTS_PROFILE_OFFSET: ProfileId = 1 << 103;
const ELF_I386_STACK_WORDS_PROFILE_OFFSET: ProfileId = 1 << 104;
pub(crate) const SSA_PROVENANCE_PROFILE_OFFSET: ProfileId = 1 << 105;
pub(crate) const INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET: ProfileId = 1 << 106;
pub(crate) const AARCH64_LDG_PROFILE_OFFSET: ProfileId = 1 << 109;
/// Bit 107: callee signatures that keep built-in structure pointers.
pub(crate) const WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET: ProfileId = 1 << 107;
/// Bit 108: parameter structures that uses or callers agree on.
pub(crate) const CALLER_STRUCTS_PROFILE_OFFSET: ProfileId = 1 << 108;
/// Bit 93: names of the counters of ELF x86-64 counting loops.
pub(crate) const LOOP_COUNTER_NAMES_PROFILE_OFFSET: ProfileId = 1 << 93;
/// Bit 94: pointer types from comparisons and wrapped format strings.
pub(crate) const POINTER_EVIDENCE_PROFILE_OFFSET: ProfileId = 1 << 94;
/// Bit 95: the widths the direct callers of ARM32 ELF functions give their
/// arguments. It stands over bit 116, whose answers it adds to.
pub(crate) const ARM32_CALLER_WIDTHS_PROFILE_OFFSET: ProfileId = 1 << 95;
/// Bit 96: the pointer types ELF x86-64 parameters take across forwarding
/// calls. It stands over bits 123 and 108, whose index it reads.
pub(crate) const FORWARDED_POINTERS_PROFILE_OFFSET: ProfileId = 1 << 96;
/// Bit 97: the APCS frames and profiling calls of ARM32 ELF code. It
/// changes the lift of a graph that has them, which only the APCS analyzer
/// (`store::ARM32_ELF_APCS_ANALYZER`) makes whole.
pub(crate) const ARM32_APCS_FRAMES_PROFILE_OFFSET: ProfileId = 1 << 97;
/// Bit 98: Itanium C++ callee and data names decoded in full. It applies to
/// ELF x86-64 graphs and asks the callee source one new question,
/// `CalleeSource::itanium_name`, whose answers the callee log records. Each
/// decoded name belongs to one distinct table spelling (`itanium_names`).
pub(crate) const ITANIUM_NAMES_PROFILE_OFFSET: ProfileId = 1 << 98;
/// Bit 99: no `return;` in a function declared with a result. It stands
/// over bit 105 on the rows that take it, and changes only the text of a
/// function some of whose returns show a value and some none.
pub(crate) const EXPLICIT_RETURNS_PROFILE_OFFSET: ProfileId = 1 << 99;
const SLOT_TYPE_OFFSETS: ProfileId = ARGUMENT_SLOTS_PROFILE_OFFSET | NAMED_OBJECTS_PROFILE_OFFSET;
/// Bit 116: argument evidence across ARM32 calls, over every layer of an
/// ARM32 graph.
pub(crate) const ARM32_CALL_ARGUMENTS_PROFILE_OFFSET: ProfileId = 1 << 116;
/// Bit 117: the same across AArch64 calls, of ELF and Mach-O images.
pub(crate) const AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET: ProfileId = 1 << 117;
pub(crate) const ARM_CALL_ARGUMENT_OFFSETS: ProfileId =
    ARM32_CALL_ARGUMENTS_PROFILE_OFFSET | AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET;
/// The x86-64 type layers above the ARM32 byte runs. A sweep takes them as
/// one key.
pub(crate) const X64_LOCAL_TYPE_OFFSETS: ProfileId = FRAME_LOCAL_NAMES_PROFILE_OFFSET
    | FRAME_EFFECT_OPERANDS_PROFILE_OFFSET
    | SPILL_WIDTHS_PROFILE_OFFSET
    | POINTER_SLOT_OFFSETS;
const X64_ARGUMENT_OFFSETS: ProfileId =
    FRAME_CURSORS_PROFILE_OFFSET | PROTOTYPE_WIDTHS_PROFILE_OFFSET | CALL_POINTERS_PROFILE_OFFSET;

/// Bit 89, of this fork: the console rules. A request with it asks for them;
/// a graph's own profile has it only for PlayStation 2 R5900 code and for
/// PowerPC code (ELF, and GameCube/Wii DOL), so every other graph keeps the
/// profile it has without this bit.
const CONSOLE_PROFILE_OFFSET: ProfileId = 1 << 89;
/// Bit 60, of this fork: the PowerPC part of the console rules, on PowerPC
/// graphs only. It lifts with `POWER_FLOAT_IR_SCHEMA_VERSION` (scalar
/// floating point, `stmw` as one store, quantized paired-single memory) and
/// turns on the PowerPC rules that came with it: `f14`-`f31` callee-saved
/// saves hidden (`stfd`, `psq_st`), the `f1` floating-point return value, the
/// small-data bases `r13` and `r2` of a DOL, and switch tables.
const POWER_FLOAT_PROFILE_OFFSET: ProfileId = 1 << 60;
const CONSOLE_OFFSETS: ProfileId = CONSOLE_PROFILE_OFFSET | POWER_FLOAT_PROFILE_OFFSET;

/// The rendering layers before the ARM operand layers, bits 77 to 79.
const EXPRESSION_OFFSETS: ProfileId = CODE_ADDRESSES_PROFILE_OFFSET
    | FRAME_POINTER_LOADS_PROFILE_OFFSET
    | EXACT_DIVISION_PROFILE_OFFSET;
const X64_TYPE_OFFSETS: ProfileId = FRAME_TYPES_PROFILE_OFFSET | SPILL_POINTERS_PROFILE_OFFSET;
/// The ARM operand layers in the order they were added, bit 82 and up.
const ARM_OPERAND_LAYERS: [ProfileId; 6] = [
    FLOAT_COMPARE_OPERANDS_PROFILE_OFFSET,
    LANE_LOADS_PROFILE_OFFSET,
    OPERAND_ROLES_PROFILE_OFFSET,
    THUMB_COPROCESSORS_PROFILE_OFFSET,
    SVC_REGISTERS_PROFILE_OFFSET,
    RETURN_TARGETS_PROFILE_OFFSET,
];
const ARM_OPERAND_OFFSETS: ProfileId = {
    let mut layers = 0;
    let mut index = 0;
    while index < ARM_OPERAND_LAYERS.len() {
        layers |= ARM_OPERAND_LAYERS[index];
        index += 1;
    }
    layers
};
/// Bits 90 to 92: what x86-64 code may reach through an indexed frame
/// address, and what a caller's next call may take of a result. They
/// apply to x86-64 graphs.
const X64_REACH_OFFSETS: ProfileId = FRAME_INDEX_ALIASES_PROFILE_OFFSET
    | FLOAT_RESULT_CALLS_PROFILE_OFFSET
    | PAIR_RESULT_CALLS_PROFILE_OFFSET;
// Bits 100 to 102 apply to every graph, as the expression bits do. No
// published plan carries them.
const TAIL_JUMP_OFFSETS: ProfileId = REPEATED_TAIL_JUMPS_PROFILE_OFFSET
    | MIXED_TAIL_JUMPS_PROFILE_OFFSET
    | FORWARDED_FLOATS_PROFILE_OFFSET;
/// Bit 110: the owner of an x86-64 ELF unwind part. It changes only the
/// header of a part and applies to ELF x86-64 graphs.
const UNWIND_OWNERS_PROFILE_OFFSET: ProfileId = 1 << 110;
const RENDERING_OFFSETS: ProfileId = EXPRESSION_OFFSETS
    | X64_TYPE_OFFSETS
    | ARM_OPERAND_OFFSETS
    | X64_REACH_OFFSETS
    | TAIL_JUMP_OFFSETS
    | UNWIND_OWNERS_PROFILE_OFFSET
    | X64_ARGUMENT_OFFSETS
    | BYTE_RUNS_PROFILE_OFFSET
    | X64_LOCAL_TYPE_OFFSETS
    | SLOT_TYPE_OFFSETS
    | ARM_CALL_ARGUMENT_OFFSETS
    | SCALAR_FLOATS_PROFILE_OFFSET
    | PE_ZEROED_ARGUMENTS_PROFILE_OFFSET
    | STRING_SLOTS_PROFILE_OFFSET
    | PLT_ARGUMENTS_PROFILE_OFFSET
    | ELF_I386_STACK_WORDS_PROFILE_OFFSET
    | SSA_PROVENANCE_PROFILE_OFFSET
    | INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
    | AARCH64_LDG_PROFILE_OFFSET
    | WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET
    | CALLER_STRUCTS_PROFILE_OFFSET
    | LOOP_COUNTER_NAMES_PROFILE_OFFSET
    | POINTER_EVIDENCE_PROFILE_OFFSET
    | ARM32_CALLER_WIDTHS_PROFILE_OFFSET
    | FORWARDED_POINTERS_PROFILE_OFFSET
    | ARM32_APCS_FRAMES_PROFILE_OFFSET
    | ITANIUM_NAMES_PROFILE_OFFSET
    | EXPLICIT_RETURNS_PROFILE_OFFSET;
/// The lazy offsets above the former `u32` id. A new layer adds its bit
/// here and its pass in `lazy_twin`.
const NEXT_LAYER_OFFSETS: ProfileId = CALLEE_TYPES_PROFILE_OFFSET
    | ARRAY_TYPES_PROFILE_OFFSET
    | CAST_TYPES_PROFILE_OFFSET
    | NAMES_PROFILE_OFFSET
    | RETURN_TYPES_PROFILE_OFFSET
    | USE_TYPES_PROFILE_OFFSET
    | MBA_ADD_PROFILE_OFFSET
    | PAIR_RESULTS_PROFILE_OFFSET
    | VALID_C_PROFILE_OFFSET
    | SOURCE_STRUCTURE_PROFILE_OFFSET
    | SOURCE_RETURNS_PROFILE_OFFSET
    | UNOPTIMIZED_SWITCHES_PROFILE_OFFSET
    | MBA_CARRY_ADD_PROFILE_OFFSET
    | LOADS_READ_ONCE_PROFILE_OFFSET
    | EXPLICIT_OPERANDS_PROFILE_OFFSET
    | CALLED_STARTS_PROFILE_OFFSET
    | ENTRY_SPILL_TYPES_PROFILE_OFFSET
    | SOURCE_EXPRESSIONS_PROFILE_OFFSET
    | UNWIND_PARTS_PROFILE_OFFSET
    | CALL_BOUNDARIES_PROFILE_OFFSET
    | CURRENT_SIGNATURE_READS_PROFILE_OFFSET
    | FLOATS_AND_SAVES_PROFILE_OFFSET
    | SOURCE_CONDITIONS_PROFILE_OFFSET
    | SAME_CALLEE_ANSWERS_PROFILE_OFFSET
    | ARM32_TAIL_ENTRIES_PROFILE_OFFSET
    | ARM_SHARED_VOID_EXIT_PROFILE_OFFSET
    | ARM_PREDICATED_SELECTS_PROFILE_OFFSET
    | ARM_SUBTRACT_ZERO_SELECTS_PROFILE_OFFSET
    | LEAVEW_PROFILE_OFFSET
    | ARM64E_X1_PROFILE_OFFSET
    | DARWIN_EXIT_PROFILE_OFFSET
    | TINDEX_CHANGES_PROFILE_OFFSET
    | FLOAT_SLICES_PROFILE_OFFSET
    | X1_PAST_BRANCHES_PROFILE_OFFSET
    | SLOT_CALLS_PROFILE_OFFSET
    | A64_GAPS_PROFILE_OFFSET
    | TAIL_POINTERS_PROFILE_OFFSET
    | LANDING_PADS_PROFILE_OFFSET
    | CALL_READS_PROFILE_OFFSET
    | GUARDED_CLAMPS_PROFILE_OFFSET
    | LINUX_EXIT_PROFILE_OFFSET
    | SIMD_CONVERSIONS_PROFILE_OFFSET
    | STACK_STORE_COVERAGE_PROFILE_OFFSET
    | X64_CALL_EVIDENCE_PROFILE_OFFSET
    | CONSOLE_OFFSETS
    | RENDERING_OFFSETS;
/// The twin offsets whose rows are made individually by `lazy_twin`.
/// Each would double the number of combinations in `twins`. Each applies to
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
/// The offsets that index the fixed slots in `twins`.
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
const LAST_TWIN_ROW: ProfileId = ARM32_INDIRECT_PROFILE;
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

static AARCH64_PE_GAPS: SemanticProfile =
    native_row(AARCH64_PE_GAPS_PROFILE, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);

static ARM32_INDIRECT: SemanticProfile =
    native_row(ARM32_INDIRECT_PROFILE, ARM32_INDIRECT_IR_SCHEMA_VERSION);

/// The native row of an id below 0x1000 with twins: 36 to `LAST_TWIN_ROW`.
/// The slots of the unassigned ids hold row 75 and are never served.
const fn twin_base(index: usize) -> SemanticProfile {
    if index == (ARM32_INDIRECT_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return ARM32_INDIRECT;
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

/// Keep the base rows together. Each combination of offsets has the same
/// layout, including the unused slots, so an id still indexes a fixed row.
static BASE_ROWS: [SemanticProfile; TWIN_ROWS] = {
    let mut rows = [twin_base(0); TWIN_ROWS];
    let mut index = 0;
    while index < TWIN_ROWS {
        rows[index] = twin_base(index);
        index += 1;
    }
    rows
};

/// A sweep uses only a few of the 512 combinations. Materialize their
/// rows once per process instead of mapping the whole table from the
/// executable. Old profiles and concurrent readers get stable references.
fn twins(combination: usize) -> &'static [SemanticProfile; TWIN_ROWS] {
    use std::sync::OnceLock;
    static TWINS: [OnceLock<Box<[SemanticProfile; TWIN_ROWS]>>; TWIN_COMBINATIONS] =
        [const { OnceLock::new() }; TWIN_COMBINATIONS];
    if combination == 0 {
        return &BASE_ROWS;
    }
    TWINS[combination].get_or_init(|| {
        let flags = (combination as ProfileId) << 12;
        Box::new(std::array::from_fn(|i| twin_row(BASE_ROWS[i], flags)))
    })
}

/// Validate the fixed part of an id without interning a lazy profile.
/// Every combination of lazy offsets is valid on every admitted row.
fn twin_indices(id: ProfileId) -> Option<(usize, usize)> {
    let base = id & !TWIN_OFFSETS;
    let flags = id & TABLE_OFFSETS;
    if !is_twin_row(base)
        || id & !(TWIN_OFFSETS | 0xfff) != 0
        || (flags & SYSTEM_PROFILE_OFFSET != 0 && base > AARCH64_AES_DISPATCH_PROFILE)
        || (flags & AARCH64_SIGNED_ADD_PROFILE_OFFSET != 0 && base == X86_VEX_EXTRACT_PROFILE)
    {
        return None;
    }
    Some(((flags >> 12) as usize, (base - NATIVE_HIR_PROFILE) as usize))
}

fn twin_slot(id: ProfileId) -> Option<&'static SemanticProfile> {
    // Selecting the profile of one function asks for a hundred twins, and
    // nearly every function for the same ones. Each thread keeps the last
    // twin of every place here. There is one twin of an id, so one that has
    // the id is the answer.
    const PLACES: usize = 256;
    type Place = std::cell::Cell<Option<&'static SemanticProfile>>;
    thread_local! {
        static LAST: [Place; PLACES] = const { [const { Place::new(None) }; PLACES] };
    }
    let mixed = (id as u64 ^ (id >> 64) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let place = (mixed >> 56) as usize;
    if let Some(twin) = LAST.with(|last| last[place].get())
        && twin.id == id
    {
        return Some(twin);
    }
    let (combination, index) = twin_indices(id)?;
    let row = &twins(combination)[index];
    let twin = match id & LAZY_OFFSETS {
        0 => row,
        lazy => lazy_twin(row, lazy),
    };
    LAST.with(|last| last[place].set(Some(twin)));
    Some(twin)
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
        if lazy & POWER_FLOAT_PROFILE_OFFSET != 0 {
            twin.ir_schema = POWER_FLOAT_IR_SCHEMA_VERSION;
        }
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
        if lazy & PAIR_RESULTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::PAIR_RESULTS);
        }
        if lazy & VALID_C_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::VALID_C);
        }
        if lazy & SOURCE_STRUCTURE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SOURCE_STRUCTURE);
        }
        if lazy & SOURCE_RETURNS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SOURCE_RETURNS);
        }
        if lazy & UNOPTIMIZED_SWITCHES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::UNOPTIMIZED_SWITCHES);
        }
        if lazy & MBA_CARRY_ADD_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::MBA_CARRY_ADD);
        }
        if lazy & LOADS_READ_ONCE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::LOADS_READ_ONCE);
        }
        if lazy & EXPLICIT_OPERANDS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::EXPLICIT_OPERANDS);
        }
        if lazy & CALLED_STARTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALLED_STARTS);
        }
        if lazy & ENTRY_SPILL_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ENTRY_SPILL_TYPES);
        }
        if lazy & SOURCE_EXPRESSIONS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SOURCE_EXPRESSIONS);
        }
        if lazy & UNWIND_PARTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::UNWIND_PARTS);
        }
        if lazy & CALL_BOUNDARIES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALL_BOUNDARIES);
        }
        if lazy & CURRENT_SIGNATURE_READS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CURRENT_SIGNATURE_READS);
        }
        if lazy & FLOATS_AND_SAVES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FLOATS_AND_SAVES);
        }
        if lazy & SOURCE_CONDITIONS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SOURCE_CONDITIONS);
        }
        if lazy & SAME_CALLEE_ANSWERS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SAME_CALLEE_ANSWERS);
        }
        if lazy & ARM32_TAIL_ENTRIES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARM32_TAIL_ENTRIES);
        }
        if lazy & ARM_SHARED_VOID_EXIT_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARM_SHARED_VOID_EXIT);
        }
        if lazy & ARM_PREDICATED_SELECTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARM_PREDICATED_SELECTS);
        }
        if lazy & ARM_SUBTRACT_ZERO_SELECTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARM_SUBTRACT_ZERO_SELECTS);
        }
        if lazy & LEAVEW_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::LEAVEW);
        }
        if lazy & LINUX_EXIT_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::LINUX_EXIT);
        }
        if lazy & ARM64E_X1_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARM64E_X1);
        }
        if lazy & DARWIN_EXIT_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::DARWIN_EXIT);
        }
        if lazy & TINDEX_CHANGES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::TINDEX_CHANGES);
        }
        if lazy & FLOAT_SLICES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FLOAT_SLICES);
        }
        if lazy & X1_PAST_BRANCHES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::X1_PAST_BRANCHES);
        }
        if lazy & SLOT_CALLS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SLOT_CALLS);
        }
        if lazy & A64_GAPS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::A64_GAPS);
        }
        if lazy & TAIL_POINTERS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::TAIL_POINTERS);
        }
        if lazy & LANDING_PADS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::LANDING_PADS);
        }
        if lazy & CALL_READS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALL_READS);
        }
        if lazy & GUARDED_CLAMPS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::GUARDED_CLAMPS);
        }
        if lazy & STACK_STORE_COVERAGE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::STACK_STORE_COVERAGE);
        }
        if lazy & FRAME_POINTER_LOADS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FRAME_POINTER_LOADS);
        }
        if lazy & EXACT_DIVISION_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::EXACT_DIVISION);
        }
        if lazy & FRAME_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FRAME_TYPES);
        }
        if lazy & SPILL_POINTERS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SPILL_POINTERS);
        }
        if lazy & FLOAT_COMPARE_OPERANDS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FLOAT_COMPARE_OPERANDS);
        }
        if lazy & LANE_LOADS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::LANE_LOADS);
        }
        if lazy & OPERAND_ROLES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::OPERAND_ROLES);
        }
        if lazy & THUMB_COPROCESSORS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::THUMB_COPROCESSORS);
        }
        if lazy & SVC_REGISTERS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SVC_REGISTERS);
        }
        if lazy & RETURN_TARGETS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::RETURN_TARGETS);
        }
        if lazy & FRAME_INDEX_ALIASES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FRAME_INDEX_ALIASES);
        }
        if lazy & FLOAT_RESULT_CALLS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FLOAT_RESULT_CALLS);
        }
        if lazy & PAIR_RESULT_CALLS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::PAIR_RESULT_CALLS);
        }
        if lazy & REPEATED_TAIL_JUMPS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::REPEATED_TAIL_JUMPS);
        }
        if lazy & MIXED_TAIL_JUMPS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::MIXED_TAIL_JUMPS);
        }
        if lazy & FORWARDED_FLOATS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FORWARDED_FLOATS);
        }
        if lazy & UNWIND_OWNERS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::UNWIND_OWNERS);
        }
        if lazy & FRAME_CURSORS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FRAME_CURSORS);
        }
        if lazy & PROTOTYPE_WIDTHS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::PROTOTYPE_WIDTHS);
        }
        if lazy & BYTE_RUNS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::BYTE_RUNS);
        }
        if lazy & POINTER_USES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALL_POINTERS);
        }
        if lazy & CALL_WIDTHS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALL_WIDTHS);
        }
        if lazy & FRAME_LOCAL_NAMES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FRAME_LOCAL_NAMES);
        }
        if lazy & FRAME_EFFECT_OPERANDS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FRAME_EFFECT_OPERANDS);
        }
        if lazy & SPILL_WIDTHS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SPILL_WIDTHS);
        }
        if lazy & SLOT_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SLOT_TYPES);
        }
        if lazy & BYTE_ACCESS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::BYTE_ACCESS);
        }
        if lazy & ARGUMENT_SLOTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARGUMENT_SLOTS);
        }
        if lazy & PE_ZEROED_ARGUMENTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::PE_ZEROED_ARGUMENTS);
        }
        if lazy & STRING_SLOTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::STRING_SLOTS);
        }
        if lazy & PLT_ARGUMENTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::PLT_ARGUMENTS);
        }
        if lazy & ELF_I386_STACK_WORDS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ELF_I386_STACK_WORDS);
        }
        if lazy & SSA_PROVENANCE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SSA_PROVENANCE);
        }
        if lazy & INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::INDIVIDUAL_FRAME_DECLARATIONS);
        }
        if lazy & AARCH64_LDG_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::AARCH64_LDG);
        }
        if lazy & WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::WRAPPER_STRUCT_POINTERS);
        }
        if lazy & CALLER_STRUCTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALLER_STRUCTS);
        }
        if lazy & LOOP_COUNTER_NAMES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::LOOP_COUNTER_NAMES);
        }
        if lazy & POINTER_EVIDENCE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::POINTER_EVIDENCE);
        }
        if lazy & ARM32_CALLER_WIDTHS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARM32_CALLER_WIDTHS);
        }
        if lazy & FORWARDED_POINTERS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FORWARDED_POINTERS);
        }
        if lazy & ARM32_APCS_FRAMES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARM32_APCS_FRAMES);
        }
        if lazy & ITANIUM_NAMES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ITANIUM_NAMES);
        }
        if lazy & EXPLICIT_RETURNS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::EXPLICIT_RETURNS);
        }
        if lazy & SCALAR_FLOATS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SCALAR_FLOATS);
        }
        if lazy & NAMED_OBJECTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::NAMED_OBJECTS);
        }
        if lazy & ARM32_CALL_ARGUMENTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARM32_CALL_ARGUMENTS);
        }
        if lazy & AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::AARCH64_CALL_ARGUMENTS);
        }
        if lazy & CODE_ADDRESSES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CODE_ADDRESSES);
        }
        if lazy & X64_CALL_EVIDENCE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::X64_CALL_EVIDENCE);
        }
        if lazy & SIMD_CONVERSIONS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SIMD_CONVERSIONS);
        }
        Box::leak(Box::new(twin))
    })
}

/// The profile with twin offsets added or removed, when that profile exists;
/// otherwise the profile as it is.
/// Keep the lookup shared. Building and selecting one profile calls it
/// for dozens of layers with different masks.
#[inline(never)]
fn with_offsets(
    profile_: &'static SemanticProfile,
    add: ProfileId,
    remove: ProfileId,
) -> &'static SemanticProfile {
    if twin_indices(profile_.id).is_none() {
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

/// `base` without the explicit-returns layer (bit 99): the profile of the
/// same function before the layer.
#[cfg(test)]
pub(crate) fn without_explicit_returns(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, EXPLICIT_RETURNS_PROFILE_OFFSET)
}

/// The profile a function's callees are read under by the callee-types
/// layer: `base` without that layer and without the explicit-returns
/// layer (bit 99). A read of a signature does not apply bit 99
/// (`explicit_returns`), and a function takes the bit by its own graph,
/// so two callers of one callee may differ in it: without the bit both
/// ask the same question and share one read. A profile without bit 99
/// gives [`without_callee_types`].
pub(crate) fn callee_reader(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(
        base,
        0,
        CALLEE_TYPES_PROFILE_OFFSET | EXPLICIT_RETURNS_PROFILE_OFFSET,
    )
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

/// The pair-results twin of a native profile; any other profile as it is.
pub(crate) fn with_pair_results(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, PAIR_RESULTS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_pair_results(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, PAIR_RESULTS_PROFILE_OFFSET)
}

/// The valid-C twin of a native profile; any other profile as it is.
pub(crate) fn with_valid_c(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, VALID_C_PROFILE_OFFSET, 0)
}

pub(crate) fn without_valid_c(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, VALID_C_PROFILE_OFFSET)
}

/// The source-structure twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_source_structure(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SOURCE_STRUCTURE_PROFILE_OFFSET, 0)
}

pub(crate) fn without_source_structure(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, SOURCE_STRUCTURE_PROFILE_OFFSET)
}

/// The source-returns twin of a native profile; any other profile as it is.
pub(crate) fn with_source_returns(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SOURCE_RETURNS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_source_returns(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, SOURCE_RETURNS_PROFILE_OFFSET)
}

/// The unoptimized-switches twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_unoptimized_switches(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, UNOPTIMIZED_SWITCHES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_unoptimized_switches(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, UNOPTIMIZED_SWITCHES_PROFILE_OFFSET)
}

/// The XOR-and-carry addition twin of a native profile; any other profile
/// as it is.
pub(crate) fn with_mba_carry_add(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, MBA_CARRY_ADD_PROFILE_OFFSET, 0)
}

pub(crate) fn without_mba_carry_add(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, MBA_CARRY_ADD_PROFILE_OFFSET)
}

/// The loads-read-once twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_loads_read_once(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, LOADS_READ_ONCE_PROFILE_OFFSET, 0)
}

pub(crate) fn without_loads_read_once(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, LOADS_READ_ONCE_PROFILE_OFFSET)
}

/// The explicit-operands twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_explicit_operands(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, EXPLICIT_OPERANDS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_explicit_operands(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, EXPLICIT_OPERANDS_PROFILE_OFFSET)
}

/// The called-starts twin of a native profile; any other profile as it is.
pub(crate) fn with_called_starts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CALLED_STARTS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_called_starts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, CALLED_STARTS_PROFILE_OFFSET)
}

/// The entry-spill-types twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_entry_spill_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, ENTRY_SPILL_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_entry_spill_types(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, ENTRY_SPILL_TYPES_PROFILE_OFFSET)
}

/// The source-expressions twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_source_expressions(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SOURCE_EXPRESSIONS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_source_expressions(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, SOURCE_EXPRESSIONS_PROFILE_OFFSET)
}

/// The unwind-parts twin of a native profile; any other profile as it is.
pub(crate) fn with_unwind_parts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, UNWIND_PARTS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_unwind_parts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, UNWIND_PARTS_PROFILE_OFFSET)
}

/// The call-boundaries twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_call_boundaries(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CALL_BOUNDARIES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_call_boundaries(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, CALL_BOUNDARIES_PROFILE_OFFSET)
}

/// The current-signature-reads twin of a native profile; any other profile
/// as it is.
pub(crate) fn with_current_signature_reads(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, CURRENT_SIGNATURE_READS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_current_signature_reads(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, CURRENT_SIGNATURE_READS_PROFILE_OFFSET)
}

/// The floats-and-saves twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_floats_and_saves(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, FLOATS_AND_SAVES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_floats_and_saves(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, FLOATS_AND_SAVES_PROFILE_OFFSET)
}

/// The source-conditions twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_source_conditions(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SOURCE_CONDITIONS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_source_conditions(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, SOURCE_CONDITIONS_PROFILE_OFFSET)
}

/// The same-answers twin of a native profile; any other profile as it is.
pub(crate) fn with_same_callee_answers(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SAME_CALLEE_ANSWERS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_same_callee_answers(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, SAME_CALLEE_ANSWERS_PROFILE_OFFSET)
}

pub(crate) fn with_arm32_tail_entries(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, ARM32_TAIL_ENTRIES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_arm32_tail_entries(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, ARM32_TAIL_ENTRIES_PROFILE_OFFSET)
}

pub(crate) fn with_arm_shared_void_exit(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, ARM_SHARED_VOID_EXIT_PROFILE_OFFSET, 0)
}

pub(crate) fn without_arm_shared_void_exit(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, ARM_SHARED_VOID_EXIT_PROFILE_OFFSET)
}

pub(crate) fn with_arm_shared_void_exit_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if is_arm32_graph(graph) {
        with_arm_shared_void_exit(base)
    } else {
        base
    }
}

pub(crate) fn with_leavew(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, LEAVEW_PROFILE_OFFSET, 0)
}

pub(crate) fn with_arm_predicated_selects(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, ARM_PREDICATED_SELECTS_PROFILE_OFFSET, 0)
}

fn without_arm_predicated_selects(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, ARM_PREDICATED_SELECTS_PROFILE_OFFSET)
}

pub(crate) fn with_arm_predicated_selects_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if is_arm32_graph(graph) && graph.format == "elf" {
        with_arm_predicated_selects(base)
    } else {
        base
    }
}

pub(crate) fn with_arm_subtract_zero_selects(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, ARM_SUBTRACT_ZERO_SELECTS_PROFILE_OFFSET, 0)
}

fn without_arm_subtract_zero_selects(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, ARM_SUBTRACT_ZERO_SELECTS_PROFILE_OFFSET)
}

pub(crate) fn with_arm_subtract_zero_selects_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if is_arm32_graph(graph) && graph.format == "elf" {
        with_arm_subtract_zero_selects(base)
    } else {
        base
    }
}

pub(crate) fn with_linux_exit(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, LINUX_EXIT_PROFILE_OFFSET, 0)
}

pub(crate) fn without_linux_exit(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, LINUX_EXIT_PROFILE_OFFSET)
}

/// Bit 59 where it changes the lift of `graph`: an ELF AArch64 graph that
/// ends a path at an `exit`, `exit_group` or `rt_sigreturn` system call
/// (`ir::graph_has_linux_exit`), which only the analyzer of sweep v180 and
/// one-function commands does. Every other graph keeps the profile below
/// it, and its text.
pub(crate) fn with_linux_exit_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if crate::ir::graph_has_linux_exit(graph, base.ir_schema) {
        with_linux_exit(base)
    } else {
        base
    }
}

pub(crate) fn without_leavew(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, LEAVEW_PROFILE_OFFSET)
}

pub(crate) fn with_leavew_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if crate::ir::graph_has_x86_leavew(graph, base.ir_schema) {
        with_leavew(base)
    } else {
        base
    }
}

pub(crate) fn with_arm64e_x1(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, ARM64E_X1_PROFILE_OFFSET, 0)
}

pub(crate) fn without_arm64e_x1(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, ARM64E_X1_PROFILE_OFFSET)
}

/// Bit 63 where it changes the lift of `graph`: an arm64e.x1 graph with a
/// word only that layer lifts (`ir::graph_has_arm64e_x1_words`). Every
/// other graph keeps the profile below it, and its text.
pub(crate) fn with_arm64e_x1_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if crate::ir::graph_has_arm64e_x1_words(graph, base.ir_schema) {
        with_arm64e_x1(base)
    } else {
        base
    }
}

pub(crate) fn with_darwin_exit(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, DARWIN_EXIT_PROFILE_OFFSET, 0)
}

pub(crate) fn without_darwin_exit(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, DARWIN_EXIT_PROFILE_OFFSET)
}

/// Bit 64 where it changes the lift of `graph`: a Mach-O arm64 graph that
/// ends a path at an `exit` system call (`ir::graph_has_darwin_exit`), which
/// only the analyzer of sweeps v150 and v151 and one-function commands
/// does. Every other graph keeps the profile below it, and its text.
pub(crate) fn with_darwin_exit_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if crate::ir::graph_has_darwin_exit(graph, base.ir_schema) {
        with_darwin_exit(base)
    } else {
        base
    }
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
            | ARM32_INDIRECT_PROFILE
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
    &BASE_ROWS[(X86_CARRIED_LOAD_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// The dispatcher of `current()` for sweep profile v114, without call-site
/// evidence or readability (IR schema 48).
pub(crate) fn pe_catch_continuation() -> &'static SemanticProfile {
    &BASE_ROWS[(PE_CATCH_CONTINUATION_PROFILE - NATIVE_HIR_PROFILE) as usize]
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
    super::graph_facts::once(graph, super::graph_facts::Fact::PeX64Call, 0, || {
        read_graph_has_pe_x64_call(graph)
    })
}

fn read_graph_has_pe_x64_call(graph: &crate::analysis::FunctionGraph) -> bool {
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
    &BASE_ROWS[(PE_RESOURCE_CALLS_PROFILE - NATIVE_HIR_PROFILE) as usize]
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
    &BASE_ROWS[(X86_GUARD_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// `current()`'s dispatcher after row 82, without call-site evidence or
/// readability (IR schema 60, floating-point return values of the System V
/// AMD64 and AAPCS64 conventions rendered).
pub(crate) fn system_float_values() -> &'static SemanticProfile {
    &BASE_ROWS[(SYSTEM_FLOAT_VALUES_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// `current()`'s dispatcher after row 83, without call-site evidence or
/// readability (IR schema 60, PE32 i386 import thunks named).
pub(crate) fn pe_i386_import_thunks() -> &'static SemanticProfile {
    &BASE_ROWS[(PE_I386_IMPORT_THUNKS_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// `current()`'s dispatcher after row 84, without call-site evidence or
/// readability (IR schema 61, ARM32 register transfers and frame names).
pub(crate) fn arm32_indirect() -> &'static SemanticProfile {
    &BASE_ROWS[(ARM32_INDIRECT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Whether `graph` is one an ARM32 lift reads: a graph of the `arm`
/// architecture with a verified code mode, of a format `ir` lifts ARM32
/// code for (ELF, raw firmware, and a Thumb Mach-O of the ARMv7 schema).
fn is_arm32_graph(graph: &crate::analysis::FunctionGraph) -> bool {
    graph.architecture == "arm"
        && graph.arm_mode.is_some()
        && (matches!(graph.format.as_str(), "elf" | "raw_firmware")
            || graph.format == "macho"
                && graph.schema_version == crate::analysis::MACHO_ARMV7_THUMB_SCHEMA
                && graph.arm_mode == Some(crate::arm32::ArmMode::Thumb))
}

/// Row 85 for an ARM32 graph whose earlier selection is the plain native
/// row; otherwise the profile itself, so any other function keeps the
/// bytes of its earlier profile (a Go ARM32 graph keeps its recovery row).
pub(crate) fn with_arm32_indirect(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base == native() && is_arm32_graph(graph) {
        arm32_indirect()
    } else {
        base
    }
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
    &BASE_ROWS[(I386_ABI_PROFILE - NATIVE_HIR_PROFILE) as usize]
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
    &BASE_ROWS[(AARCH64_PE_GAPS_PROFILE - NATIVE_HIR_PROFILE) as usize]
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
    &BASE_ROWS[(X86_FLOAT_VALUES_PROFILE - NATIVE_HIR_PROFILE) as usize]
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
    &BASE_ROWS[(X86_PACKED_CONVERT_PROFILE - NATIVE_HIR_PROFILE) as usize]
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
    &BASE_ROWS[(AARCH64_SYSTEM_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// The Mach-O dispatcher of sweep profile v96, without readability.
pub(crate) fn macho_aarch64_system_dispatch() -> &'static SemanticProfile {
    &BASE_ROWS[(MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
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

pub(crate) fn with_tindex_changes(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, TINDEX_CHANGES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_tindex_changes(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, TINDEX_CHANGES_PROFILE_OFFSET)
}

/// Bit 65 where it changes the lift of `graph`: a Mach-O arm64 graph that
/// continues after a TCHANGEF or TCHANGEB (`ir::graph_has_tindex_changes`),
/// which only the analyzer of sweeps v156 and v157 and one-function
/// commands does. Every other graph keeps the profile below it, and its
/// text.
pub(crate) fn with_tindex_changes_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if crate::ir::graph_has_tindex_changes(graph, base.ir_schema) {
        with_tindex_changes(base)
    } else {
        base
    }
}

pub(crate) fn with_float_slices(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, FLOAT_SLICES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_float_slices(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, FLOAT_SLICES_PROFILE_OFFSET)
}

/// Bit 66 where it can change the text of `graph`: a Mach-O arm64 graph
/// with an A64 scalar floating-point instruction
/// (`ir::graph_has_aarch64_scalar_floats`), whose operands the demand of
/// unknown bits then reads in their slices. Every other graph keeps the
/// profile below it, and its text.
pub(crate) fn with_float_slices_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if crate::ir::graph_has_aarch64_scalar_floats(graph, base.ir_schema) {
        with_float_slices(base)
    } else {
        base
    }
}

pub(crate) fn with_x1_past_branches(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, X1_PAST_BRANCHES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_x1_past_branches(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, X1_PAST_BRANCHES_PROFILE_OFFSET)
}

/// Bit 67 where it can change the text of `graph`: a Mach-O arm64 graph
/// that may write X1 (`ir::graph_may_write_aarch64_x1`), whose value the pair-results
/// layer may then show as the high half of a result on the evidence of a
/// caller that reads X1 past its branches. Every other graph keeps the
/// profile below it, and its text.
#[cfg(test)]
pub(crate) fn with_x1_past_branches_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base.has_pair_results() && crate::ir::graph_may_write_aarch64_x1(graph, base.ir_schema) {
        with_x1_past_branches(base)
    } else {
        base
    }
}

pub(crate) fn with_slot_calls(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SLOT_CALLS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_slot_calls(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, SLOT_CALLS_PROFILE_OFFSET)
}

/// The calls of a Mach-O arm64 graph through a slot its chained fixup
/// rebases to the image's own code, as the graph's
/// `analysis::SLOT_CALL_WARNING_PREFIX` evidence records them:
/// `(call, target)`.
pub(crate) fn slot_calls_of(graph: &crate::analysis::FunctionGraph) -> Vec<(u64, u64)> {
    if graph.format != "macho" || !crate::aarch64::is_aarch64(&graph.architecture) {
        return Vec::new();
    }
    graph
        .warnings
        .iter()
        .filter_map(|warning| {
            let rest = warning
                .strip_prefix(crate::analysis::SLOT_CALL_WARNING_PREFIX)?
                .strip_prefix("call at 0x")?;
            let (call, rest) = rest.split_once(" to 0x")?;
            let (target, _) = rest.split_once(':')?;
            Some((
                u64::from_str_radix(call, 16).ok()?,
                u64::from_str_radix(target, 16).ok()?,
            ))
        })
        .collect()
}

/// Bit 68 where it can change the text of `graph`: a Mach-O arm64 graph
/// with a call through a rebased slot (`slot_calls_of`). Every other graph
/// keeps the profile below it, and its text.
pub(crate) fn with_slot_calls_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base.passes.contains(PassSet::CALLS) && !slot_calls_of(graph).is_empty() {
        with_slot_calls(base)
    } else {
        base
    }
}

/// The dispatcher for new semantic artifacts, with call-site evidence,
/// explicit call argument uncertainty, signed AArch64 addition conditions,
/// and synthetic no-fallthrough labels.
pub fn current() -> &'static SemanticProfile {
    with_console(before_console())
}

/// `current()` as the console sweeps ask for it (v1003, v1004). The
/// explicit-returns layer is for ARM graphs only: without it the request
/// selects the same profiles for R5900 and PowerPC graphs.
pub(crate) fn console_sweep() -> &'static SemanticProfile {
    with_offsets(current(), 0, EXPLICIT_RETURNS_PROFILE_OFFSET)
}

/// `current()` without the console rules of this fork: upstream's `current()`.
pub(crate) fn before_console() -> &'static SemanticProfile {
    static CURRENT: std::sync::OnceLock<&'static SemanticProfile> = std::sync::OnceLock::new();
    // Only v200 fileset sweep keys request bit 109. Targeted requests keep
    // their text and profile IDs.
    CURRENT.get_or_init(|| {
        with_offsets(
            before_code_addresses(),
            RENDERING_OFFSETS & !AARCH64_LDG_PROFILE_OFFSET,
            0,
        )
    })
}

pub(crate) fn before_code_addresses() -> &'static SemanticProfile {
    with_x64_call_evidence(before_x64_call_evidence())
}

#[cfg(test)]
pub(crate) fn before_frame_pointer_loads() -> &'static SemanticProfile {
    with_offsets(before_code_addresses(), CODE_ADDRESSES_PROFILE_OFFSET, 0)
}

/// The ARM operand layers (bits 82 to 87) over `base`, as a request:
/// `for_graph` keeps them for AArch64 and ARM32 graphs only.
pub(crate) fn with_arm_operands(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, ARM_OPERAND_OFFSETS, 0)
}

/// The dispatcher with every rendering layer up to bit 81 and the ARM
/// operand layers before `layer` only: bit 82 is layer 0.
#[cfg(test)]
pub(crate) fn before_arm_expression(layer: usize) -> &'static SemanticProfile {
    let layers = ARM_OPERAND_LAYERS[..layer]
        .iter()
        .fold(EXPRESSION_OFFSETS | X64_TYPE_OFFSETS, |layers, layer| {
            layers | layer
        });
    with_offsets(before_code_addresses(), layers, 0)
}

#[cfg(test)]
pub(crate) fn before_float_compare_operands() -> &'static SemanticProfile {
    before_arm_expression(0)
}

#[cfg(test)]
pub(crate) fn before_lane_loads() -> &'static SemanticProfile {
    before_arm_expression(1)
}

#[cfg(test)]
pub(crate) fn before_operand_roles() -> &'static SemanticProfile {
    before_arm_expression(2)
}

#[cfg(test)]
pub(crate) fn before_thumb_coprocessors() -> &'static SemanticProfile {
    before_arm_expression(3)
}

#[cfg(test)]
pub(crate) fn before_svc_registers() -> &'static SemanticProfile {
    before_arm_expression(4)
}

#[cfg(test)]
pub(crate) fn before_return_targets() -> &'static SemanticProfile {
    before_arm_expression(5)
}

#[cfg(test)]
pub(crate) fn before_exact_division() -> &'static SemanticProfile {
    with_offsets(
        before_code_addresses(),
        CODE_ADDRESSES_PROFILE_OFFSET | FRAME_POINTER_LOADS_PROFILE_OFFSET,
        0,
    )
}

#[cfg(test)]
pub(crate) fn before_frame_index_aliases() -> &'static SemanticProfile {
    with_offsets(
        before_code_addresses(),
        RENDERING_OFFSETS & (FRAME_INDEX_ALIASES_PROFILE_OFFSET - 1),
        0,
    )
}

/// Each semantic bit from 90 to 92: the bit, the dispatcher before it and
/// the dispatcher with it, oldest first. The tail jump bits and the
/// unwind-owners bit stand above them.
#[cfg(test)]
pub(crate) fn bits_from_90() -> Vec<(u32, &'static SemanticProfile, &'static SemanticProfile)> {
    vec![
        (
            90,
            before_frame_index_aliases(),
            before_float_result_calls(),
        ),
        (91, before_float_result_calls(), before_pair_result_calls()),
        (92, before_pair_result_calls(), before_repeated_tail_jumps()),
    ]
}

#[cfg(test)]
pub(crate) fn before_float_result_calls() -> &'static SemanticProfile {
    with_offsets(
        before_code_addresses(),
        RENDERING_OFFSETS & (FLOAT_RESULT_CALLS_PROFILE_OFFSET - 1),
        0,
    )
}

#[cfg(test)]
pub(crate) fn before_pair_result_calls() -> &'static SemanticProfile {
    with_offsets(
        before_code_addresses(),
        RENDERING_OFFSETS & (PAIR_RESULT_CALLS_PROFILE_OFFSET - 1),
        0,
    )
}

/// Bits 90 to 92 over `base`, which carries the x86-64 declarations.
pub(crate) fn with_x64_reach(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, X64_REACH_OFFSETS, 0)
}

/// The dispatcher with bits 90 to 92, before the tail jump bits.
#[cfg(test)]
pub(crate) fn before_repeated_tail_jumps() -> &'static SemanticProfile {
    with_offsets(
        before_code_addresses(),
        // Bits 93 to 99 are later layers below these bits.
        RENDERING_OFFSETS
            & (REPEATED_TAIL_JUMPS_PROFILE_OFFSET - 1)
            & !LOOP_COUNTER_NAMES_PROFILE_OFFSET
            & !POINTER_EVIDENCE_PROFILE_OFFSET
            & !ARM32_CALLER_WIDTHS_PROFILE_OFFSET
            & !FORWARDED_POINTERS_PROFILE_OFFSET
            & !ARM32_APCS_FRAMES_PROFILE_OFFSET
            & !ITANIUM_NAMES_PROFILE_OFFSET
            & !EXPLICIT_RETURNS_PROFILE_OFFSET,
        0,
    )
}

#[cfg(test)]
pub(crate) fn before_mixed_tail_jumps() -> &'static SemanticProfile {
    with_offsets(
        before_code_addresses(),
        // Bits 93 to 99 are later layers below these bits.
        RENDERING_OFFSETS
            & (MIXED_TAIL_JUMPS_PROFILE_OFFSET - 1)
            & !LOOP_COUNTER_NAMES_PROFILE_OFFSET
            & !POINTER_EVIDENCE_PROFILE_OFFSET
            & !ARM32_CALLER_WIDTHS_PROFILE_OFFSET
            & !FORWARDED_POINTERS_PROFILE_OFFSET
            & !ARM32_APCS_FRAMES_PROFILE_OFFSET
            & !ITANIUM_NAMES_PROFILE_OFFSET
            & !EXPLICIT_RETURNS_PROFILE_OFFSET,
        0,
    )
}

#[cfg(test)]
pub(crate) fn before_forwarded_floats() -> &'static SemanticProfile {
    with_offsets(
        before_code_addresses(),
        // Bits 93 to 99 are later layers below these bits.
        RENDERING_OFFSETS
            & (FORWARDED_FLOATS_PROFILE_OFFSET - 1)
            & !LOOP_COUNTER_NAMES_PROFILE_OFFSET
            & !POINTER_EVIDENCE_PROFILE_OFFSET
            & !ARM32_CALLER_WIDTHS_PROFILE_OFFSET
            & !FORWARDED_POINTERS_PROFILE_OFFSET
            & !ARM32_APCS_FRAMES_PROFILE_OFFSET
            & !ITANIUM_NAMES_PROFILE_OFFSET
            & !EXPLICIT_RETURNS_PROFILE_OFFSET,
        0,
    )
}

pub(crate) fn with_expressions(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, EXPRESSION_OFFSETS, 0)
}

#[cfg(test)]
pub(crate) fn before_frame_types() -> &'static SemanticProfile {
    with_expressions(before_code_addresses())
}

pub(crate) fn with_frame_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, FRAME_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_spill_pointers() -> &'static SemanticProfile {
    with_frame_types(before_frame_types())
}

pub(crate) fn with_spill_pointers(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SPILL_POINTERS_PROFILE_OFFSET, 0)
}

/// Bits 100 to 102, over a profile that has the expression bits.
pub(crate) fn with_tail_jumps(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, TAIL_JUMP_OFFSETS, 0)
}

/// The dispatcher with every rendering layer below bit 110: for an x86-64
/// graph the spill-pointer layer and the tail jump bits.
#[cfg(test)]
pub(crate) fn before_unwind_owners() -> &'static SemanticProfile {
    with_offsets(
        before_code_addresses(),
        RENDERING_OFFSETS
            & (UNWIND_OWNERS_PROFILE_OFFSET - 1)
            & !PLT_ARGUMENTS_PROFILE_OFFSET
            & !ELF_I386_STACK_WORDS_PROFILE_OFFSET
            & !SSA_PROVENANCE_PROFILE_OFFSET
            & !INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
            & !AARCH64_LDG_PROFILE_OFFSET
            & !WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET
            & !CALLER_STRUCTS_PROFILE_OFFSET
            & !LOOP_COUNTER_NAMES_PROFILE_OFFSET
            & !POINTER_EVIDENCE_PROFILE_OFFSET
            & !ARM32_CALLER_WIDTHS_PROFILE_OFFSET
            & !FORWARDED_POINTERS_PROFILE_OFFSET
            & !ARM32_APCS_FRAMES_PROFILE_OFFSET
            & !ITANIUM_NAMES_PROFILE_OFFSET
            & !EXPLICIT_RETURNS_PROFILE_OFFSET,
        0,
    )
}

#[cfg(test)]
pub(crate) fn before_frame_cursors() -> &'static SemanticProfile {
    with_offsets(
        before_code_addresses(),
        // Bits 111 to 119 stand over the bits from 120 on.
        RENDERING_OFFSETS
            & (FRAME_CURSORS_PROFILE_OFFSET - 1)
            & !POINTER_SLOT_OFFSETS
            & !SLOT_TYPE_OFFSETS
            & !STRING_SLOTS_PROFILE_OFFSET
            & !ARM_CALL_ARGUMENT_OFFSETS
            & !SCALAR_FLOATS_PROFILE_OFFSET
            & !PE_ZEROED_ARGUMENTS_PROFILE_OFFSET
            & !PLT_ARGUMENTS_PROFILE_OFFSET
            & !ELF_I386_STACK_WORDS_PROFILE_OFFSET
            & !SSA_PROVENANCE_PROFILE_OFFSET
            & !INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
            & !AARCH64_LDG_PROFILE_OFFSET
            & !WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET
            & !CALLER_STRUCTS_PROFILE_OFFSET
            & !LOOP_COUNTER_NAMES_PROFILE_OFFSET
            & !POINTER_EVIDENCE_PROFILE_OFFSET
            & !ARM32_CALLER_WIDTHS_PROFILE_OFFSET
            & !FORWARDED_POINTERS_PROFILE_OFFSET
            & !ARM32_APCS_FRAMES_PROFILE_OFFSET
            & !ITANIUM_NAMES_PROFILE_OFFSET
            & !EXPLICIT_RETURNS_PROFILE_OFFSET,
        0,
    )
}

pub(crate) fn with_unwind_owners(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, UNWIND_OWNERS_PROFILE_OFFSET, 0)
}

pub(crate) fn with_frame_cursors(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, FRAME_CURSORS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_prototype_widths() -> &'static SemanticProfile {
    with_frame_cursors(before_frame_cursors())
}

pub(crate) fn with_prototype_widths(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, PROTOTYPE_WIDTHS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_byte_runs() -> &'static SemanticProfile {
    with_prototype_widths(before_prototype_widths())
}

pub(crate) fn with_byte_runs(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, BYTE_RUNS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_frame_local_names() -> &'static SemanticProfile {
    with_byte_runs(before_byte_runs())
}

#[cfg(test)]
pub(crate) fn with_frame_local_names(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, FRAME_LOCAL_NAMES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_frame_effect_operands() -> &'static SemanticProfile {
    with_frame_local_names(before_frame_local_names())
}

#[cfg(test)]
pub(crate) fn with_frame_effect_operands(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, FRAME_EFFECT_OPERANDS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_spill_widths() -> &'static SemanticProfile {
    with_frame_effect_operands(before_frame_effect_operands())
}

/// All the x86-64 type layers above the ARM32 byte runs.
pub(crate) fn with_local_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, X64_LOCAL_TYPE_OFFSETS, 0)
}

#[cfg(test)]
pub(crate) fn with_spill_widths(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SPILL_WIDTHS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_slot_types() -> &'static SemanticProfile {
    with_spill_widths(before_spill_widths())
}

#[cfg(test)]
pub(crate) fn with_slot_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SLOT_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_byte_access() -> &'static SemanticProfile {
    with_slot_types(before_slot_types())
}

#[cfg(test)]
pub(crate) fn with_byte_access(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, BYTE_ACCESS_PROFILE_OFFSET, 0)
}

/// Bits 111 and 112 together, as the new plans of other architectures than
/// x86-64 take them.
pub(crate) fn with_slot_layers(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, POINTER_SLOT_OFFSETS, 0)
}

#[cfg(test)]
pub(crate) fn before_call_pointers() -> &'static SemanticProfile {
    with_local_types(before_frame_local_names())
}

/// The current profile without bit 124.
#[cfg(test)]
pub(crate) fn before_call_widths() -> &'static SemanticProfile {
    with_offsets(before_console(), 0, CALL_WIDTHS_PROFILE_OFFSET)
}

/// Both layers of argument evidence across x86-64 calls.
pub(crate) fn with_call_pointers(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CALL_POINTERS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_argument_slots() -> &'static SemanticProfile {
    with_call_pointers(before_call_pointers())
}

pub(crate) fn with_argument_slots(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, ARGUMENT_SLOTS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_named_objects() -> &'static SemanticProfile {
    with_argument_slots(before_argument_slots())
}

pub(crate) fn with_named_objects(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, NAMED_OBJECTS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_arm32_call_arguments() -> &'static SemanticProfile {
    with_named_objects(before_named_objects())
}

pub(crate) fn with_arm32_call_arguments(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, ARM32_CALL_ARGUMENTS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_aarch64_call_arguments() -> &'static SemanticProfile {
    with_arm32_call_arguments(before_arm32_call_arguments())
}

pub(crate) fn with_aarch64_call_arguments(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET, 0)
}

pub(crate) fn with_scalar_floats(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SCALAR_FLOATS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_scalar_floats() -> &'static SemanticProfile {
    with_offsets(
        before_pe_zeroed_arguments(),
        0,
        SCALAR_FLOATS_PROFILE_OFFSET,
    )
}

pub(crate) fn with_pe_zeroed_arguments(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, PE_ZEROED_ARGUMENTS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_pe_zeroed_arguments() -> &'static SemanticProfile {
    with_offsets(before_string_slots(), 0, PE_ZEROED_ARGUMENTS_PROFILE_OFFSET)
}

pub(crate) fn with_string_slots(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, STRING_SLOTS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_string_slots() -> &'static SemanticProfile {
    with_offsets(before_plt_arguments(), 0, STRING_SLOTS_PROFILE_OFFSET)
}

pub(crate) fn with_plt_arguments(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, PLT_ARGUMENTS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_plt_arguments() -> &'static SemanticProfile {
    with_offsets(
        before_elf_i386_stack_words(),
        0,
        PLT_ARGUMENTS_PROFILE_OFFSET,
    )
}

pub(crate) fn with_elf_i386_stack_words(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, ELF_I386_STACK_WORDS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn before_elf_i386_stack_words() -> &'static SemanticProfile {
    with_offsets(
        before_ssa_provenance(),
        0,
        ELF_I386_STACK_WORDS_PROFILE_OFFSET,
    )
}

#[cfg(test)]
pub(crate) fn before_ssa_provenance() -> &'static SemanticProfile {
    with_offsets(
        before_individual_frame_declarations(),
        0,
        SSA_PROVENANCE_PROFILE_OFFSET,
    )
}

#[cfg(test)]
pub(crate) fn before_individual_frame_declarations() -> &'static SemanticProfile {
    with_offsets(
        before_wrapper_struct_pointers(),
        0,
        INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET,
    )
}

#[cfg(test)]
pub(crate) fn before_wrapper_struct_pointers() -> &'static SemanticProfile {
    with_offsets(
        before_caller_structs(),
        0,
        WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET,
    )
}

#[cfg(test)]
pub(crate) fn before_caller_structs() -> &'static SemanticProfile {
    with_offsets(
        before_loop_counter_names(),
        0,
        CALLER_STRUCTS_PROFILE_OFFSET,
    )
}

#[cfg(test)]
pub(crate) fn before_loop_counter_names() -> &'static SemanticProfile {
    with_offsets(
        before_pointer_evidence(),
        0,
        LOOP_COUNTER_NAMES_PROFILE_OFFSET,
    )
}

#[cfg(test)]
pub(crate) fn before_pointer_evidence() -> &'static SemanticProfile {
    with_offsets(
        before_arm32_caller_widths(),
        0,
        POINTER_EVIDENCE_PROFILE_OFFSET,
    )
}

#[cfg(test)]
pub(crate) fn before_arm32_caller_widths() -> &'static SemanticProfile {
    with_offsets(
        before_forwarded_pointers(),
        0,
        ARM32_CALLER_WIDTHS_PROFILE_OFFSET,
    )
}

#[cfg(test)]
pub(crate) fn before_forwarded_pointers() -> &'static SemanticProfile {
    with_offsets(
        before_arm32_apcs_frames(),
        0,
        FORWARDED_POINTERS_PROFILE_OFFSET,
    )
}

/// The dispatcher before bit 97, which also lacks bit 98 above it.
#[cfg(test)]
pub(crate) fn before_arm32_apcs_frames() -> &'static SemanticProfile {
    with_offsets(before_itanium_names(), 0, ARM32_APCS_FRAMES_PROFILE_OFFSET)
}

/// The dispatcher before bit 98: callee names as the name-only decoder
/// gives them. It also lacks bit 99 above it.
#[cfg(test)]
pub(crate) fn before_itanium_names() -> &'static SemanticProfile {
    with_offsets(before_explicit_returns(), 0, ITANIUM_NAMES_PROFILE_OFFSET)
}

/// The dispatcher before bit 99: a function with a result may print
/// `return;`.
#[cfg(test)]
pub(crate) fn before_explicit_returns() -> &'static SemanticProfile {
    with_offsets(before_console(), 0, EXPLICIT_RETURNS_PROFILE_OFFSET)
}

#[cfg(test)]
pub(crate) fn assert_status_layer(prior: &SemanticProfile, fresh: &SemanticProfile) {
    assert_eq!(prior.id & (1 << 105), 0);
    assert_eq!(prior.passes.0 & (1 << 97), 0);
    let mut expected = *prior;
    expected.id |= 1 << 105;
    expected.passes = expected.passes.union(PassSet(1 << 97));
    assert_eq!(*fresh, expected);
    assert!(fresh.has_ssa_provenance());
}

fn without_rendering(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, RENDERING_OFFSETS)
}

/// The console rules over `base`, as a request: `for_graph` keeps them for
/// R5900 and PowerPC graphs only.
pub(crate) fn with_console(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CONSOLE_PROFILE_OFFSET, 0)
}

fn without_console(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, CONSOLE_OFFSETS)
}

/// Whether a graph is PowerPC code (ELF or DOL).
pub(crate) fn graph_is_power(graph: &crate::analysis::FunctionGraph) -> bool {
    crate::power::Variant::for_architecture(&graph.architecture).is_some()
        && (graph.format == "elf"
            || graph.format == crate::dol::FORMAT
            || (graph.format == "pe" && graph.architecture == crate::power::XENON_ARCHITECTURE))
}

fn with_console_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if graph_is_power(graph) {
        with_offsets(base, CONSOLE_OFFSETS, 0)
    } else if graph.architecture == crate::mips::R5900_ARCHITECTURE {
        with_console(base)
    } else {
        base
    }
}

/// Whether a profile has the console rules (`CONSOLE_PROFILE_OFFSET`).
pub(crate) const fn has_console_rules(id: ProfileId) -> bool {
    base_profile_id(id) != id && id & CONSOLE_PROFILE_OFFSET != 0
}

/// Whether a profile has the PowerPC rules (`POWER_FLOAT_PROFILE_OFFSET`).
pub(crate) const fn has_power_float(id: ProfileId) -> bool {
    base_profile_id(id) != id && id & POWER_FLOAT_PROFILE_OFFSET != 0
}

/// AArch64 and ARM32 graphs: the ones the ARM operand layers change.
fn is_arm_architecture(architecture: &str) -> bool {
    architecture == "arm" || crate::aarch64::is_aarch64(architecture)
}

/// Operand forms that can read a word in the leaf proof. CMP can take
/// memory on either side. The other forms must write a scratch register.
fn elf_i386_word_source(ins: &iced_x86::Instruction) -> bool {
    use iced_x86::{Mnemonic, OpKind, Register};

    let scratch = |reg| matches!(reg, Register::EAX | Register::ECX | Register::EDX);
    match ins.mnemonic() {
        Mnemonic::Cmp if ins.op0_kind() == OpKind::Memory => match ins.op1_kind() {
            OpKind::Register => scratch(ins.op1_register()),
            OpKind::Immediate32 | OpKind::Immediate8to32 => true,
            _ => false,
        },
        Mnemonic::Cmp
        | Mnemonic::Mov
        | Mnemonic::Add
        | Mnemonic::Sub
        | Mnemonic::Imul
        | Mnemonic::And
        | Mnemonic::Or
        | Mnemonic::Xor => {
            ins.op0_kind() == OpKind::Register
                && scratch(ins.op0_register())
                && ins.op1_kind() == OpKind::Memory
        }
        _ => false,
    }
}

/// Both selectors must choose the same key before consulting the image.
/// Require a straight-line leaf and a possible first word at entry ESP+4.
/// The image and the lifted uses still have to establish the entry and
/// the actual reads before anything is printed.
pub(crate) fn elf_i386_stack_candidate(graph: &crate::analysis::FunctionGraph) -> bool {
    use crate::analysis::{AnalysisStatus, BoundaryConfidence};

    let [block] = graph.blocks.as_slice() else {
        return false;
    };
    if graph.architecture != "i386"
        || graph.format != "elf"
        || graph.instruction_count > super::origin::MAX_ORIGIN_MEMBERS
        || graph.status != AnalysisStatus::Complete
        || graph.boundary_confidence != BoundaryConfidence::Verified
        || graph.arm_mode.is_some()
        || graph.exception_cleanup.is_some()
        || !graph.call_targets.is_empty()
        || !graph.warnings.is_empty()
        || block.start != graph.entry
        || !block.successors.is_empty()
        || block.instructions.len() != graph.instruction_count
    {
        return false;
    }
    let Ok(mut address) = u32::try_from(graph.entry) else {
        return false;
    };
    let mut first_word = false;
    for (index, record) in block.instructions.iter().enumerate() {
        let bytes = record.bytes.as_slice();
        if record.address != u64::from(address)
            || !(1..=15).contains(&record.size)
            || bytes.len() != record.size as usize
            || record.go_call.is_some()
            || record.jump_table.is_some()
            || record.pe_import.is_some()
            || record.xbe_kernel_import.is_some()
            || record.thumb_it.is_some()
        {
            return false;
        }
        let Some(next) = address.checked_add(record.size) else {
            return false;
        };
        if index + 1 == graph.instruction_count {
            return first_word
                && record.flow == "return"
                && bytes == [0xc3]
                && record.successors.is_empty();
        }
        if record.flow != "next" || record.successors.as_slice() != [u64::from(next)] {
            return false;
        }
        // The word proof excludes legacy prefixes, including explicit
        // segment overrides that the lift can drop.
        if matches!(
            bytes[0],
            0x26 | 0x2e | 0x36 | 0x3e | 0x64..=0x67 | 0xf0 | 0xf2 | 0xf3
        ) {
            return false;
        }
        // A direct ESP+4 operand needs a SIB byte with no index and ESP
        // base followed by 04 (either displacement width). Decode only
        // potential matches, since the same bytes can occur in immediates.
        if bytes
            .windows(2)
            .any(|pair| pair[0] & 0x3f == 0x24 && pair[1] == 4)
        {
            use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};
            let ins = Decoder::new(32, bytes, DecoderOptions::NONE).decode();
            if ins.mnemonic() != Mnemonic::Nop
                && ins.memory_base() == Register::ESP
                && ins.memory_displacement32() == 4
            {
                // A store or an address calculation cannot establish a read.
                if ins.len() != bytes.len()
                    || ins.memory_index() != Register::None
                    || ins.memory_size().size() != 4
                    || !elf_i386_word_source(&ins)
                {
                    return false;
                }
                first_word = true;
            }
        }
        address = next;
    }
    false
}

/// Rows selected by the PE x64 dispatcher that can read literal answers.
/// A leaf can need those answers even when it has no callee evidence.
pub(crate) const fn pe_x64_literal_row(id: ProfileId) -> bool {
    id & CONSTANT_LITERALS_PROFILE_OFFSET != 0
        && matches!(
            base_profile_id(id),
            MIPS_O32_PROFILE
                | X86_VEX_EXTRACT_PROFILE
                | PE_CATCH_CONTINUATION_PROFILE
                | X86_FLOAT_VALUES_PROFILE
                | X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
        )
}

// Row 83 also records literal answers on ELF x86-64 and AArch64,
// and on Mach-O x86-64 when the scalar dispatcher selects bit 118.
// Only row 83 can mix integer and floating-point formals under these
// conventions. Row 85 can do so on ARM ELF when the image supplies VFP
// argument evidence. The pipeline resolves the function's own convention.
fn ssa_provenance_candidate(
    base: &SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> bool {
    use crate::ir::CallConvention;

    match base_profile_id(base.id) {
        SYSTEM_FLOAT_VALUES_PROFILE => matches!(
            super::calls::convention_for_image(&graph.format, &graph.architecture),
            Some(CallConvention::SysvAmd64 | CallConvention::Aapcs64)
        ),
        ARM32_INDIRECT_PROFILE => graph.format == "elf" && is_arm32_graph(graph),
        _ => graph.format == "pe" && graph.architecture == "x86_64" && pe_x64_literal_row(base.id),
    }
}

// Resolve the underlying graph once. Replay bits 77 to 79 and tail jump
// bits 100 to 102 apply to every graph. Only x86-64 retains the requested
// frame, spill and argument bits and bits 90 to 92. Only AArch64 and
// ARM32 keep the ARM operand bits 82 to 87, only PE i386 and ARM32 the
// argument-slots bit, and only x86-64 and PE i386 the named-objects bit.
// Only ELF x86-64 keeps the unwind-owners bit, whose rules read ELF unwind
// rows. Bit 105 depends on the selected row, including when a sweep uses
// an earlier dispatcher than a single-function request.
fn select_rendering(
    base: &'static SemanticProfile,
    requested: ProfileId,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    let mut allowed = if graph.architecture == "x86_64" {
        let x64 = EXPRESSION_OFFSETS
            | X64_TYPE_OFFSETS
            | X64_REACH_OFFSETS
            | TAIL_JUMP_OFFSETS
            | X64_ARGUMENT_OFFSETS
            | X64_LOCAL_TYPE_OFFSETS
            | NAMED_OBJECTS_PROFILE_OFFSET;
        // A cheap candidate check keeps unrelated functions on their existing
        // artifact keys. Only the lifted effects and their uses can prove a lane.
        let x64 = if requested & SCALAR_FLOATS_PROFILE_OFFSET != 0
            && super::emit_text::scalar_float::candidate(graph)
        {
            x64 | SCALAR_FLOATS_PROFILE_OFFSET
        } else {
            x64
        };
        if graph.format == "elf" {
            let x64 = x64 | UNWIND_OWNERS_PROFILE_OFFSET | STRING_SLOTS_PROFILE_OFFSET;
            if requested & PLT_ARGUMENTS_PROFILE_OFFSET != 0
                && super::elf_plt_exports::tail_export(graph).is_some()
            {
                // A verified tail export has only jumps and optional landing pads.
                x64 | PLT_ARGUMENTS_PROFILE_OFFSET
            } else {
                let x64 = if requested & FRAME_LOCAL_NAMES_PROFILE_OFFSET != 0
                    && base.has_inferred_types()
                {
                    // Bit 108 also reads the image's call evidence (bit 123),
                    // and so does bit 96, over bit 108.
                    let structs = if requested & CALL_POINTERS_PROFILE_OFFSET != 0 {
                        CALLER_STRUCTS_PROFILE_OFFSET | FORWARDED_POINTERS_PROFILE_OFFSET
                    } else {
                        0
                    };
                    // Bits 93 and 94 stand over bit 106: they name the
                    // same frames' loop counters and type their
                    // parameters and slots.
                    x64 | INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
                        | LOOP_COUNTER_NAMES_PROFILE_OFFSET
                        | POINTER_EVIDENCE_PROFILE_OFFSET
                        | structs
                } else {
                    x64
                };
                // Callee signatures are read only under the propagated
                // layers (`library_types::Pass::collect_bodies`).
                if base.has_propagated_types() {
                    x64 | WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET
                } else {
                    x64
                }
            }
        } else if requested & PE_ZEROED_ARGUMENTS_PROFILE_OFFSET != 0
            && graph_has_pe_x64_call(graph)
        {
            x64 | PE_ZEROED_ARGUMENTS_PROFILE_OFFSET
        } else {
            x64
        }
    } else if is_arm32_graph(graph) && matches!(graph.format.as_str(), "elf" | "raw_firmware") {
        // The index of direct calls that the argument layer reads is one of
        // ELF images.
        // Bit 95 adds to the answers of bit 116 and needs them.
        let calls = if graph.format != "elf" {
            0
        } else if requested & ARM32_CALL_ARGUMENTS_PROFILE_OFFSET != 0 {
            ARM32_CALL_ARGUMENTS_PROFILE_OFFSET | ARM32_CALLER_WIDTHS_PROFILE_OFFSET
        } else {
            ARM32_CALL_ARGUMENTS_PROFILE_OFFSET
        };
        // Bit 97 where it changes the lift: a graph with a frame word of
        // the ARM Procedure Call Standard or a named profiling call.
        let frames = if requested & ARM32_APCS_FRAMES_PROFILE_OFFSET != 0
            && crate::ir::graph_has_arm32_apcs_frames(graph, base.ir_schema)
        {
            ARM32_APCS_FRAMES_PROFILE_OFFSET
        } else {
            0
        };
        EXPRESSION_OFFSETS
            | ARM_OPERAND_OFFSETS
            | TAIL_JUMP_OFFSETS
            | BYTE_RUNS_PROFILE_OFFSET
            | ARGUMENT_SLOTS_PROFILE_OFFSET
            | POINTER_SLOT_OFFSETS
            | calls
            | frames
    } else if is_arm_architecture(&graph.architecture) {
        let calls = if crate::aarch64::is_aarch64(&graph.architecture)
            && matches!(graph.format.as_str(), "elf" | "macho")
        {
            AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET
        } else {
            0
        };
        EXPRESSION_OFFSETS | ARM_OPERAND_OFFSETS | TAIL_JUMP_OFFSETS | POINTER_SLOT_OFFSETS | calls
    } else if graph.architecture == "i386" {
        let slots = if graph.format == "pe" {
            SLOT_TYPE_OFFSETS
        } else if requested & ELF_I386_STACK_WORDS_PROFILE_OFFSET != 0
            && elf_i386_stack_candidate(graph)
        {
            ELF_I386_STACK_WORDS_PROFILE_OFFSET
        } else {
            0
        };
        EXPRESSION_OFFSETS | TAIL_JUMP_OFFSETS | POINTER_SLOT_OFFSETS | slots
    } else {
        EXPRESSION_OFFSETS | TAIL_JUMP_OFFSETS
    };
    if requested & SSA_PROVENANCE_PROFILE_OFFSET != 0 && ssa_provenance_candidate(base, graph) {
        allowed |= SSA_PROVENANCE_PROFILE_OFFSET;
        // Bit 99 stands over bit 105 where it can change the text: a
        // graph of an ARM32 or AArch64 ELF image (the return register is
        // the first argument register there) with two return instructions.
        // No other graph is asked: it keeps its profile at no cost. Nor
        // is the graph of an image whose sweep plans a key without the
        // bit (a big-endian image, an ELF32 AArch64 one), which the
        // analysis marks: a one-function request selects what the sweep
        // of its image does.
        if requested & EXPLICIT_RETURNS_PROFILE_OFFSET != 0
            && graph.format == "elf"
            && is_arm_architecture(&graph.architecture)
            && super::explicit_returns::candidate(graph)
            && !super::explicit_returns::sweep_keeps_bare_returns(graph)
        {
            allowed |= EXPLICIT_RETURNS_PROFILE_OFFSET;
        }
    }
    // Bit 98 respells the names of an ELF x86-64 image's tables. A graph
    // takes it where its base and request give the frame-declaration
    // layers their condition (bit 106 above), with or without a tail
    // export: those are the graphs of the sweep key that carries bit 96,
    // so a one-function request selects the bit exactly where that key's
    // sweep does. The graph of an image on another ELF x86-64 key (Orbis,
    // an earlier pin) keeps its profile.
    if graph.architecture == "x86_64"
        && graph.format == "elf"
        && requested & FRAME_LOCAL_NAMES_PROFILE_OFFSET != 0
        && base.has_inferred_types()
    {
        allowed |= ITANIUM_NAMES_PROFILE_OFFSET;
    }
    let selected = with_offsets(base, requested & allowed, 0);
    if requested & AARCH64_LDG_PROFILE_OFFSET != 0
        && graph.format == "macho"
        && crate::aarch64::is_aarch64(&graph.architecture)
    {
        // A V2 request starts at v117 with the extended decoder. Replay
        // starts at its concrete row, which need not have kept bit 63.
        // Earlier selection never kept bit 109 on these rows (IR < 60).
        let request = base_profile_id(requested) == AARCH64_SYSTEM_DISPATCH_PROFILE
            && requested & ARM64E_X1_PROFILE_OFFSET != 0;
        let overlay = (request || fileset_ldg_overlay(requested))
            && graph.exception_cleanup.is_none()
            && fileset_ldg_overlay(selected.id | AARCH64_LDG_PROFILE_OFFSET);
        let schema = if overlay {
            AARCH64_PE_GAPS_IR_SCHEMA_VERSION
        } else {
            base.ir_schema
        };
        if crate::ir::graph_has_aarch64_ldg(graph, schema)
            && (!overlay || crate::ir::fileset_ldg_survives_trim(graph, selected))
        {
            return with_aarch64_ldg(selected);
        }
    }
    selected
}

/// V2 requests AArch64 argument evidence (117). Add only the tag bit
/// (109) to an eligible concrete row, including its system twin. The old
/// V2 keys lack 109. Neither the v117 dispatcher nor row 83 is an overlay.
/// Detached recovery, ARC, stack-check and cleanup rows stay unchanged.
pub(crate) const fn fileset_ldg_overlay(id: ProfileId) -> bool {
    id & AARCH64_LDG_PROFILE_OFFSET != 0
        && id & AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET != 0
        && matches!(
            base_profile_id(id),
            MIPS_O32_PROFILE
                | AARCH64_DIT_PROFILE
                | MACHO_VECTOR_COMPARE_ADD_PROFILE
                | MACHO_AARCH64_AES_PROFILE
        )
}

#[cfg(test)]
pub(crate) fn before_aarch64_ldg() -> &'static SemanticProfile {
    with_offsets(before_console(), 0, AARCH64_LDG_PROFILE_OFFSET)
}

/// Request the tag read only where the old lift left LDG unknown.
pub(crate) fn with_aarch64_ldg(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, AARCH64_LDG_PROFILE_OFFSET, 0)
}

pub(crate) fn before_x64_call_evidence() -> &'static SemanticProfile {
    with_stack_store_coverage(before_stack_store_coverage())
}

pub(crate) fn with_x64_call_evidence(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, X64_CALL_EVIDENCE_PROFILE_OFFSET, 0)
}

fn without_x64_call_evidence(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, X64_CALL_EVIDENCE_PROFILE_OFFSET)
}

/// An indirect call may have no recorded target. The unwind table can
/// also describe a split part whose graph contains no call at all.
fn with_x64_call_evidence_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if graph.architecture == "x86_64" {
        with_x64_call_evidence(base)
    } else {
        base
    }
}

pub(crate) fn before_stack_store_coverage() -> &'static SemanticProfile {
    with_simd_conversions(before_simd_conversions())
}

pub(crate) fn with_stack_store_coverage(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, STACK_STORE_COVERAGE_PROFILE_OFFSET, 0)
}

pub(crate) fn without_stack_store_coverage(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, STACK_STORE_COVERAGE_PROFILE_OFFSET)
}

/// Only a direct call in x86-64 code can consult this callee evidence.
/// Cleanup calls may live outside the main graph's call target list.
pub(crate) fn with_stack_store_coverage_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if graph.architecture == "x86_64"
        && (!graph.call_targets.is_empty() || graph.exception_cleanup.is_some())
    {
        with_stack_store_coverage(base)
    } else {
        base
    }
}

pub(crate) fn before_simd_conversions() -> &'static SemanticProfile {
    with_linux_exit(before_linux_exit())
}

pub(crate) fn before_linux_exit() -> &'static SemanticProfile {
    with_arm_subtract_zero_selects(before_arm_subtract_zero_selects())
}

fn before_arm_subtract_zero_selects() -> &'static SemanticProfile {
    with_guarded_clamps(before_guarded_clamps())
}

pub(crate) fn with_simd_conversions(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SIMD_CONVERSIONS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_simd_conversions(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, SIMD_CONVERSIONS_PROFILE_OFFSET)
}

/// Bit 74 where it can change the lift of `graph`: a Mach-O AArch64 graph
/// with an instruction `ir::graph_has_aarch64_simd_conversions` accepts.
/// Every other graph keeps the profile below it, and its text.
pub(crate) fn with_simd_conversions_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if crate::ir::graph_has_aarch64_simd_conversions(graph, base.ir_schema) {
        with_simd_conversions(base)
    } else {
        base
    }
}

pub(crate) fn before_guarded_clamps() -> &'static SemanticProfile {
    with_call_reads(before_call_reads())
}

pub(crate) fn with_guarded_clamps(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, GUARDED_CLAMPS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_guarded_clamps(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, GUARDED_CLAMPS_PROFILE_OFFSET)
}

/// Bit 73 where it can change the text of `graph`: an AArch64 graph with a
/// jump table that has a default destination, whose dispatch the switch
/// recovery may then evaluate through a clamp. Every other graph keeps the
/// profile below it, and its text.
pub(crate) fn with_guarded_clamps_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    let guarded_table = graph.architecture == "aarch64"
        && super::graph_facts::once(
            graph,
            super::graph_facts::Fact::Aarch64GuardedTable,
            0,
            || {
                graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.instructions)
                    .filter_map(|instruction| instruction.jump_table.as_ref())
                    .any(|table| table.default_address.is_some())
            },
        );
    if guarded_table {
        with_guarded_clamps(base)
    } else {
        base
    }
}

pub(crate) fn before_call_reads() -> &'static SemanticProfile {
    with_landing_pads(before_landing_pads())
}

pub(crate) fn with_call_reads(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CALL_READS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_call_reads(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, CALL_READS_PROFILE_OFFSET)
}

/// Bit 72 where it can change the text of `graph`: an AArch64 graph that
/// may write X1 (`ir::graph_may_write_aarch64_x1`), whose value the
/// pair-results layer may then show as the high half of a result, or drop,
/// on the evidence of the callers' later calls and overwrites. Every other
/// graph keeps the profile below it, and its text.
#[cfg(test)]
pub(crate) fn with_call_reads_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base.has_pair_results() && crate::ir::graph_may_write_aarch64_x1(graph, base.ir_schema) {
        with_call_reads(base)
    } else {
        base
    }
}

pub(crate) fn before_landing_pads() -> &'static SemanticProfile {
    with_tail_pointers(before_tail_pointers())
}

pub(crate) fn with_landing_pads(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, LANDING_PADS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_landing_pads(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, LANDING_PADS_PROFILE_OFFSET)
}

/// Bit 71 where it can change the text of `graph`: a Mach-O arm64 graph
/// whose cleanup landing pads are decoded (`pe_catch::has_landing_pads`).
/// Every other graph keeps the profile below it, and its text.
pub(crate) fn with_landing_pads_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if super::pe_catch::has_landing_pads(graph) {
        with_landing_pads(base)
    } else {
        base
    }
}

pub(crate) fn before_tail_pointers() -> &'static SemanticProfile {
    with_a64_gaps(before_a64_gaps())
}

pub(crate) fn with_tail_pointers(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, TAIL_POINTERS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_tail_pointers(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, TAIL_POINTERS_PROFILE_OFFSET)
}

/// Bit 70 where it can change the text of `graph`: a Mach-O arm64 graph
/// with an indirect branch that has no table
/// (`ir::graph_has_aarch64_open_jumps`). Every other graph keeps the
/// profile below it, and its text.
pub(crate) fn with_tail_pointers_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if crate::ir::graph_has_aarch64_open_jumps(graph) {
        with_tail_pointers(base)
    } else {
        base
    }
}

pub(crate) fn before_a64_gaps() -> &'static SemanticProfile {
    with_slot_calls(before_slot_calls())
}

pub(crate) fn with_a64_gaps(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, A64_GAPS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_a64_gaps(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, A64_GAPS_PROFILE_OFFSET)
}

/// Bit 69 where it can change the text of `graph`: a Mach-O arm64 graph
/// with an FCCMP or FCCMPE (`ir::graph_has_aarch64_conditional_compares`),
/// or one that may write X1 (`ir::graph_may_write_aarch64_x1`), whose
/// value a caller may read with a FEAT_CPA instruction. Every other graph
/// keeps the profile below it, and its text.
#[cfg(test)]
pub(crate) fn with_a64_gaps_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if crate::ir::graph_has_aarch64_conditional_compares(graph, base.ir_schema)
        || (base.has_pair_results() && crate::ir::graph_may_write_aarch64_x1(graph, base.ir_schema))
    {
        with_a64_gaps(base)
    } else {
        base
    }
}

// Bits 67, 69 and 72 ask the same question about the original graph.
// The intervening slot, tail and landing-pad layers neither change the IR
// schema or pair-results pass nor depend on these three bits. Select them
// first, then decode for X1 once, even when the answer is negative.
const X1_LAYERS: ProfileId =
    X1_PAST_BRANCHES_PROFILE_OFFSET | A64_GAPS_PROFILE_OFFSET | CALL_READS_PROFILE_OFFSET;

fn select_x1_layers(
    requested: ProfileId,
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base.has_pair_results() && crate::ir::graph_may_write_aarch64_x1(graph, base.ir_schema) {
        with_offsets(base, requested & X1_LAYERS, 0)
    } else if requested & A64_GAPS_PROFILE_OFFSET != 0
        && crate::ir::graph_has_aarch64_conditional_compares(graph, base.ir_schema)
    {
        with_a64_gaps(base)
    } else {
        base
    }
}

pub(crate) fn before_slot_calls() -> &'static SemanticProfile {
    with_x1_past_branches(before_x1_past_branches())
}

pub(crate) fn before_x1_past_branches() -> &'static SemanticProfile {
    with_float_slices(before_float_slices())
}

pub(crate) fn before_float_slices() -> &'static SemanticProfile {
    with_tindex_changes(before_tindex_changes())
}

pub(crate) fn before_tindex_changes() -> &'static SemanticProfile {
    with_darwin_exit(before_darwin_exit())
}

pub(crate) fn before_darwin_exit() -> &'static SemanticProfile {
    with_arm64e_x1(before_arm64e_x1())
}

pub(crate) fn before_arm64e_x1() -> &'static SemanticProfile {
    with_arm_predicated_selects(before_arm_predicated_selects())
}

fn before_arm_predicated_selects() -> &'static SemanticProfile {
    with_leavew(before_leavew())
}

pub(crate) fn before_leavew() -> &'static SemanticProfile {
    with_arm_shared_void_exit(before_arm_shared_void_exit())
}

pub(crate) fn before_arm_shared_void_exit() -> &'static SemanticProfile {
    with_arm32_tail_entries(before_arm32_tail_entries())
}

pub(crate) fn before_arm32_tail_entries() -> &'static SemanticProfile {
    with_same_callee_answers(before_same_callee_answers())
}

/// The dispatcher of `current()` before the same-answers layer: the
/// source-conditions twin of the one before.
pub(crate) fn before_same_callee_answers() -> &'static SemanticProfile {
    with_source_conditions(before_source_conditions())
}

/// The dispatcher of `current()` before the source-conditions layer: the
/// floats-and-saves twin of the one before.
pub(crate) fn before_source_conditions() -> &'static SemanticProfile {
    with_floats_and_saves(before_floats_and_saves())
}

/// The dispatcher of `current()` before the floats-and-saves layer: the
/// current-signature-reads twin of the one before.
pub(crate) fn before_floats_and_saves() -> &'static SemanticProfile {
    with_current_signature_reads(before_current_signature_reads())
}

/// The dispatcher of `current()` before the current-signature-reads layer:
/// the call-boundaries twin of the one before.
pub(crate) fn before_current_signature_reads() -> &'static SemanticProfile {
    with_call_boundaries(before_call_boundaries())
}

/// The dispatcher of `current()` before the call-boundaries layer: the
/// unwind-parts twin of the one before.
pub(crate) fn before_call_boundaries() -> &'static SemanticProfile {
    with_unwind_parts(before_unwind_parts())
}

/// The dispatcher of `current()` before the unwind-parts layer: the
/// source-expressions twin of the one before.
pub(crate) fn before_unwind_parts() -> &'static SemanticProfile {
    with_source_expressions(before_source_expressions())
}

/// The dispatcher of `current()` before the source-expressions layer: the
/// entry-spill-types twin of the one before.
pub(crate) fn before_source_expressions() -> &'static SemanticProfile {
    with_entry_spill_types(before_entry_spill_types())
}

/// The dispatcher of `current()` before the entry-spill-types layer: the
/// called-starts twin of the one before.
pub(crate) fn before_entry_spill_types() -> &'static SemanticProfile {
    with_called_starts(before_called_starts())
}

/// The dispatcher of `current()` before the called-starts layer: the
/// explicit-operands twin of the one before.
pub(crate) fn before_called_starts() -> &'static SemanticProfile {
    with_explicit_operands(before_explicit_operands())
}

/// The dispatcher of `current()` before the explicit-operands layer: the
/// loads-read-once twin of the one before.
pub(crate) fn before_explicit_operands() -> &'static SemanticProfile {
    with_loads_read_once(before_loads_read_once())
}

/// The dispatcher of `current()` before the loads-read-once layer: the
/// XOR-and-carry addition twin of the one before.
pub(crate) fn before_loads_read_once() -> &'static SemanticProfile {
    with_mba_carry_add(before_mba_carry_add())
}

/// The dispatcher of `current()` before the XOR-and-carry addition layer:
/// the unoptimized-switches twin of the one before.
pub(crate) fn before_mba_carry_add() -> &'static SemanticProfile {
    with_unoptimized_switches(before_unoptimized_switches())
}

/// The dispatcher of `current()` before the unoptimized-switches layer: the
/// source-returns twin of the one before.
pub(crate) fn before_unoptimized_switches() -> &'static SemanticProfile {
    with_source_returns(before_source_returns())
}

/// The dispatcher of `current()` before the source-returns layer: the
/// source-structure twin of the one before.
pub(crate) fn before_source_returns() -> &'static SemanticProfile {
    with_source_structure(before_source_structure())
}

/// The dispatcher of `current()` before the source-structure layer: the
/// valid-C twin of the one before.
pub(crate) fn before_source_structure() -> &'static SemanticProfile {
    with_valid_c(before_valid_c())
}

/// The dispatcher of `current()` before the valid-C layer: the pair-results
/// twin of the one before.
pub(crate) fn before_valid_c() -> &'static SemanticProfile {
    with_pair_results(before_pair_results())
}

/// The dispatcher of `current()` before the pair-results layer: the mixed
/// Boolean-arithmetic twin of the one before.
pub(crate) fn before_pair_results() -> &'static SemanticProfile {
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
            with_readable(with_call_site_evidence(arm32_indirect())),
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
                | ARM32_INDIRECT_PROFILE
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

/// The profile `graph` selects from `requested`, with `callees` answering
/// what the image's other functions are. A selection made for a graph
/// whose answers the thread holds (`graph_facts::GraphFacts`) is made
/// once for each profile it peels to, and the next selection from the same
/// graph and source that reaches one of them takes its answer.
pub(crate) fn for_graph_with_callees(
    requested: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
    callees: &dyn super::calls::CalleeSource,
) -> &'static SemanticProfile {
    super::graph_facts::selected_once(graph, callees, requested, || {
        select_with_callees(requested, graph, callees)
    })
}

fn select_with_callees(
    requested: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
    callees: &dyn super::calls::CalleeSource,
) -> &'static SemanticProfile {
    if requested.id & CONSOLE_OFFSETS != 0 {
        let base = for_graph_with_callees(without_console(requested), graph, callees);
        return with_console_for_graph(base, graph);
    }
    if requested.id & RENDERING_OFFSETS != 0 {
        let base = for_graph_with_callees(without_rendering(requested), graph, callees);
        return select_rendering(base, requested.rendering_request(), graph);
    }
    if requested.has_x64_call_evidence() {
        let base = for_graph_with_callees(without_x64_call_evidence(requested), graph, callees);
        return with_x64_call_evidence_for_graph(base, graph);
    }
    if requested.has_stack_store_coverage() {
        let base = for_graph_with_callees(without_stack_store_coverage(requested), graph, callees);
        return with_stack_store_coverage_for_graph(base, graph);
    }
    if requested.has_simd_conversions() {
        let base = for_graph_with_callees(without_simd_conversions(requested), graph, callees);
        return with_simd_conversions_for_graph(base, graph);
    }
    if requested.has_linux_exit() {
        let base = for_graph_with_callees(without_linux_exit(requested), graph, callees);
        return with_linux_exit_for_graph(base, graph);
    }
    if requested.has_arm_subtract_zero_selects() {
        let base =
            for_graph_with_callees(without_arm_subtract_zero_selects(requested), graph, callees);
        return with_arm_subtract_zero_selects_for_graph(base, graph);
    }
    if requested.has_guarded_clamps() {
        let base = for_graph_with_callees(without_guarded_clamps(requested), graph, callees);
        return with_guarded_clamps_for_graph(base, graph);
    }
    if requested.id & X1_LAYERS != 0
        && let Some(stripped) = twin_slot(requested.id & !X1_LAYERS)
    {
        let base = for_graph_with_callees(stripped, graph, callees);
        return select_x1_layers(requested.id, base, graph);
    }
    if requested.has_landing_pads() {
        let base = for_graph_with_callees(without_landing_pads(requested), graph, callees);
        return with_landing_pads_for_graph(base, graph);
    }
    if requested.has_tail_pointers() {
        let base = for_graph_with_callees(without_tail_pointers(requested), graph, callees);
        return with_tail_pointers_for_graph(base, graph);
    }
    if requested.has_slot_calls() {
        let base = for_graph_with_callees(without_slot_calls(requested), graph, callees);
        return with_slot_calls_for_graph(base, graph);
    }
    if requested.has_float_slices() {
        let base = for_graph_with_callees(without_float_slices(requested), graph, callees);
        return with_float_slices_for_graph(base, graph);
    }
    if requested.has_tindex_changes() {
        let base = for_graph_with_callees(without_tindex_changes(requested), graph, callees);
        return with_tindex_changes_for_graph(base, graph);
    }
    if requested.has_darwin_exit() {
        let base = for_graph_with_callees(without_darwin_exit(requested), graph, callees);
        return with_darwin_exit_for_graph(base, graph);
    }
    if requested.has_arm64e_x1() {
        let base = for_graph_with_callees(without_arm64e_x1(requested), graph, callees);
        return with_arm64e_x1_for_graph(base, graph);
    }
    if requested.has_arm_predicated_selects() {
        let base =
            for_graph_with_callees(without_arm_predicated_selects(requested), graph, callees);
        return with_arm_predicated_selects_for_graph(base, graph);
    }
    if requested.has_leavew() {
        let base = for_graph_with_callees(without_leavew(requested), graph, callees);
        return with_leavew_for_graph(base, graph);
    }
    if requested.has_arm_shared_void_exit() {
        let base = for_graph_with_callees(without_arm_shared_void_exit(requested), graph, callees);
        return with_arm_shared_void_exit_for_graph(base, graph);
    }
    if requested.has_arm32_tail_entries() {
        return with_arm32_tail_entries(for_graph_with_callees(
            without_arm32_tail_entries(requested),
            graph,
            callees,
        ));
    }
    if requested.has_same_callee_answers() {
        return with_same_callee_answers(for_graph_with_callees(
            without_same_callee_answers(requested),
            graph,
            callees,
        ));
    }
    if requested.has_source_conditions() {
        return with_source_conditions(for_graph_with_callees(
            without_source_conditions(requested),
            graph,
            callees,
        ));
    }
    if requested.has_floats_and_saves() {
        return with_floats_and_saves(for_graph_with_callees(
            without_floats_and_saves(requested),
            graph,
            callees,
        ));
    }
    if requested.has_current_signature_reads() {
        return with_current_signature_reads(for_graph_with_callees(
            without_current_signature_reads(requested),
            graph,
            callees,
        ));
    }
    if requested.has_call_boundaries() {
        return with_call_boundaries(for_graph_with_callees(
            without_call_boundaries(requested),
            graph,
            callees,
        ));
    }
    if requested.has_unwind_parts() {
        return with_unwind_parts(for_graph_with_callees(
            without_unwind_parts(requested),
            graph,
            callees,
        ));
    }
    if requested.has_source_expressions() {
        return with_source_expressions(for_graph_with_callees(
            without_source_expressions(requested),
            graph,
            callees,
        ));
    }
    if requested.has_entry_spill_types() {
        return with_entry_spill_types(for_graph_with_callees(
            without_entry_spill_types(requested),
            graph,
            callees,
        ));
    }
    if requested.has_called_starts() {
        return with_called_starts(for_graph_with_callees(
            without_called_starts(requested),
            graph,
            callees,
        ));
    }
    if requested.has_explicit_operands() {
        return with_explicit_operands(for_graph_with_callees(
            without_explicit_operands(requested),
            graph,
            callees,
        ));
    }
    if requested.has_loads_read_once() {
        return with_loads_read_once(for_graph_with_callees(
            without_loads_read_once(requested),
            graph,
            callees,
        ));
    }
    if requested.has_mba_carry_add() {
        return with_mba_carry_add(for_graph_with_callees(
            without_mba_carry_add(requested),
            graph,
            callees,
        ));
    }
    if requested.has_unoptimized_switches() {
        return with_unoptimized_switches(for_graph_with_callees(
            without_unoptimized_switches(requested),
            graph,
            callees,
        ));
    }
    if requested.has_source_returns() {
        return with_source_returns(for_graph_with_callees(
            without_source_returns(requested),
            graph,
            callees,
        ));
    }
    if requested.has_source_structure() {
        return with_source_structure(for_graph_with_callees(
            without_source_structure(requested),
            graph,
            callees,
        ));
    }
    if requested.has_valid_c() {
        return with_valid_c(for_graph_with_callees(
            without_valid_c(requested),
            graph,
            callees,
        ));
    }
    if requested.has_pair_results() {
        return with_pair_results(for_graph_with_callees(
            without_pair_results(requested),
            graph,
            callees,
        ));
    }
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
    if requested == arm32_indirect() {
        let base = for_graph_with_callees(pe_i386_import_thunks(), graph, callees);
        return with_arm32_indirect(base, graph);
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

/// The profile whose pipeline gave the ordinary IR, SSA and HIR documents of
/// a Go panic recovery or Mach-O cleanup artifact: its ordinary row
/// (`native()` for Go recovery, [`ordinary_for_macho_cleanup`] for a cleanup
/// row) with every twin offset of `profile_`, so a derived document is built
/// again under every layer it was written with. Any other profile as it is.
pub(crate) fn ordinary_with_layers(profile_: &'static SemanticProfile) -> &'static SemanticProfile {
    let ordinary = if base_profile_id(profile_.id) == GO_PANIC_RECOVERY_PROFILE {
        native()
    } else {
        match ordinary_for_macho_cleanup(profile_.id) {
            Some(ordinary) => ordinary,
            None => return profile_,
        }
    };
    with_offsets(ordinary, profile_.id & TWIN_OFFSETS, 0)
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
    use super::graph_facts::{Fact, once};
    if once(graph, Fact::Aarch64SignedAdd, 0, || {
        graph_has_aarch64_signed_add(graph)
    }) {
        with_aarch64_signed_add(base)
    } else {
        base
    }
}

/// Whether the original bytes of `graph` include both a flag-setting ADD
/// immediate and a signed NZCV consumer.
fn graph_has_aarch64_signed_add(graph: &crate::analysis::FunctionGraph) -> bool {
    if !crate::aarch64::is_aarch64(&graph.architecture) {
        return false;
    }
    let mut add = false;
    let mut condition = false;
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        if record.size != 4
            || !record.address.is_multiple_of(4)
            || record.flow == "invalid"
            || record.bytes.byte_len() != 4
            || !matches!(
                record.bytes.as_str().as_bytes()[7],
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
            return true;
        }
    }
    false
}

pub(crate) fn for_graph(
    requested: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if requested.id & CONSOLE_OFFSETS != 0 {
        let base = for_graph(without_console(requested), graph);
        return with_console_for_graph(base, graph);
    }
    if requested.id & RENDERING_OFFSETS != 0 {
        let base = for_graph(without_rendering(requested), graph);
        return select_rendering(base, requested.rendering_request(), graph);
    }
    if requested.has_x64_call_evidence() {
        let base = for_graph(without_x64_call_evidence(requested), graph);
        return with_x64_call_evidence_for_graph(base, graph);
    }
    if requested.has_stack_store_coverage() {
        let base = for_graph(without_stack_store_coverage(requested), graph);
        return with_stack_store_coverage_for_graph(base, graph);
    }
    if requested.has_simd_conversions() {
        let base = for_graph(without_simd_conversions(requested), graph);
        return with_simd_conversions_for_graph(base, graph);
    }
    if requested.has_linux_exit() {
        let base = for_graph(without_linux_exit(requested), graph);
        return with_linux_exit_for_graph(base, graph);
    }
    if requested.has_arm_subtract_zero_selects() {
        let base = for_graph(without_arm_subtract_zero_selects(requested), graph);
        return with_arm_subtract_zero_selects_for_graph(base, graph);
    }
    if requested.has_guarded_clamps() {
        let base = for_graph(without_guarded_clamps(requested), graph);
        return with_guarded_clamps_for_graph(base, graph);
    }
    if requested.id & X1_LAYERS != 0
        && let Some(stripped) = twin_slot(requested.id & !X1_LAYERS)
    {
        let base = for_graph(stripped, graph);
        return select_x1_layers(requested.id, base, graph);
    }
    if requested.has_landing_pads() {
        let base = for_graph(without_landing_pads(requested), graph);
        return with_landing_pads_for_graph(base, graph);
    }
    if requested.has_tail_pointers() {
        let base = for_graph(without_tail_pointers(requested), graph);
        return with_tail_pointers_for_graph(base, graph);
    }
    if requested.has_slot_calls() {
        let base = for_graph(without_slot_calls(requested), graph);
        return with_slot_calls_for_graph(base, graph);
    }
    if requested.has_float_slices() {
        let base = for_graph(without_float_slices(requested), graph);
        return with_float_slices_for_graph(base, graph);
    }
    if requested.has_tindex_changes() {
        let base = for_graph(without_tindex_changes(requested), graph);
        return with_tindex_changes_for_graph(base, graph);
    }
    if requested.has_darwin_exit() {
        let base = for_graph(without_darwin_exit(requested), graph);
        return with_darwin_exit_for_graph(base, graph);
    }
    if requested.has_arm64e_x1() {
        let base = for_graph(without_arm64e_x1(requested), graph);
        return with_arm64e_x1_for_graph(base, graph);
    }
    if requested.has_arm_predicated_selects() {
        let base = for_graph(without_arm_predicated_selects(requested), graph);
        return with_arm_predicated_selects_for_graph(base, graph);
    }
    if requested.has_leavew() {
        let base = for_graph(without_leavew(requested), graph);
        return with_leavew_for_graph(base, graph);
    }
    if requested.has_arm_shared_void_exit() {
        let base = for_graph(without_arm_shared_void_exit(requested), graph);
        return with_arm_shared_void_exit_for_graph(base, graph);
    }
    if requested.has_arm32_tail_entries() {
        return with_arm32_tail_entries(for_graph(without_arm32_tail_entries(requested), graph));
    }
    if requested.has_same_callee_answers() {
        return with_same_callee_answers(for_graph(without_same_callee_answers(requested), graph));
    }
    if requested.has_source_conditions() {
        return with_source_conditions(for_graph(without_source_conditions(requested), graph));
    }
    if requested.has_floats_and_saves() {
        return with_floats_and_saves(for_graph(without_floats_and_saves(requested), graph));
    }
    if requested.has_current_signature_reads() {
        return with_current_signature_reads(for_graph(
            without_current_signature_reads(requested),
            graph,
        ));
    }
    if requested.has_call_boundaries() {
        return with_call_boundaries(for_graph(without_call_boundaries(requested), graph));
    }
    if requested.has_unwind_parts() {
        return with_unwind_parts(for_graph(without_unwind_parts(requested), graph));
    }
    if requested.has_source_expressions() {
        return with_source_expressions(for_graph(without_source_expressions(requested), graph));
    }
    if requested.has_entry_spill_types() {
        return with_entry_spill_types(for_graph(without_entry_spill_types(requested), graph));
    }
    if requested.has_called_starts() {
        return with_called_starts(for_graph(without_called_starts(requested), graph));
    }
    if requested.has_explicit_operands() {
        return with_explicit_operands(for_graph(without_explicit_operands(requested), graph));
    }
    if requested.has_loads_read_once() {
        return with_loads_read_once(for_graph(without_loads_read_once(requested), graph));
    }
    if requested.has_mba_carry_add() {
        return with_mba_carry_add(for_graph(without_mba_carry_add(requested), graph));
    }
    if requested.has_unoptimized_switches() {
        return with_unoptimized_switches(for_graph(
            without_unoptimized_switches(requested),
            graph,
        ));
    }
    if requested.has_source_returns() {
        return with_source_returns(for_graph(without_source_returns(requested), graph));
    }
    if requested.has_source_structure() {
        return with_source_structure(for_graph(without_source_structure(requested), graph));
    }
    if requested.has_valid_c() {
        return with_valid_c(for_graph(without_valid_c(requested), graph));
    }
    if requested.has_pair_results() {
        return with_pair_results(for_graph(without_pair_results(requested), graph));
    }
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
        ARM32_INDIRECT_PROFILE => {
            let base = for_graph(pe_i386_import_thunks(), graph);
            with_arm32_indirect(base, graph)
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

    /// The console rules are kept only for R5900 and PowerPC graphs; every
    /// other graph keeps the profile upstream's dispatcher selects.
    #[test]
    fn console_rules_select_r5900_and_powerpc_graphs_only() {
        use crate::x86_32_abi::tests::{block, graph};
        assert!(has_console_rules(current().id) && !has_power_float(current().id));
        assert_eq!(current().ir_schema, before_console().ir_schema);
        let mut power = graph(vec![block(0x1000, &[0x4e, 0x80, 0x00, 0x20], &[])]);
        power.architecture = crate::power::PPC32_ARCHITECTURE.to_owned();
        for format in ["elf", crate::dol::FORMAT] {
            power.format = format.to_owned();
            let selected = for_graph(current(), &power);
            assert!(has_power_float(selected.id), "{format}");
            assert_eq!(selected.ir_schema, POWER_FLOAT_IR_SCHEMA_VERSION);
            // A saved profile selects itself again.
            assert_eq!(for_graph(selected, &power), selected);
            assert_eq!(profile(selected.id), Some(selected));
            let before = for_graph(before_console(), &power);
            assert!(!has_console_rules(before.id) && !has_power_float(before.id));
        }
        let mut ps2 = graph(vec![block(0x1000, &[0x08, 0, 0xe0, 0x03], &[])]);
        ps2.architecture = crate::mips::R5900_ARCHITECTURE.to_owned();
        ps2.format = "elf".to_owned();
        let selected = for_graph(current(), &ps2);
        assert!(has_console_rules(selected.id) && !has_power_float(selected.id));
        assert_eq!(for_graph(selected, &ps2), selected);
        // call 0x401010; ret in PE i386.
        let calls = graph(vec![block(0x401000, &[0xe8, 0x0b, 0, 0, 0, 0xc3], &[])]);
        assert_eq!(
            for_graph(current(), &calls),
            for_graph(before_console(), &calls)
        );
    }

    #[test]
    fn fileset_ldg_overlay_requires_a_tag_that_survives_tail_trimming() {
        use crate::decompile::calls::CalleeSource;
        use crate::ir::arm64e_x1_tests::graph;
        use crate::ir::{aarch64_ldg_partial, lift_function_for_profile};

        struct Starts(u64);
        impl CalleeSource for Starts {
            fn name(&self, address: u64) -> Option<String> {
                (address == self.0).then(|| "callee".to_owned())
            }
        }

        let prior = with_aarch64_call_arguments(with_arm64e_x1(aarch64_system_dispatch()));
        let request = with_aarch64_ldg(prior);
        for (word, flow, target, kept) in [
            (0x1400_0002, "branch", 0x1008, false), // B to a named start
            (0xd503_201f, "next", 0x1004, true),    // ordinary fall-through
        ] {
            let mut body = graph(word, 0x1000, flow);
            body.blocks[0].instructions[0].successors[0] = target;
            body.blocks[0].successors.push(target);
            body.blocks
                .push(graph(0xd960_0129, target, "next").blocks.remove(0));
            body.instruction_count = 2;
            let starts = Starts(target);
            let old = for_graph_with_callees(prior, &body, &starts);
            let candidate = with_aarch64_ldg(old);
            let mut unguarded = lift_function_for_profile(&body, candidate);
            assert!(aarch64_ldg_partial(&unguarded.blocks[1].instructions[0]));
            let removed = super::super::tailcall::trim(&mut unguarded, &starts);
            assert_eq!(removed.is_empty(), kept);
            assert_eq!(unguarded.blocks.len(), if kept { 2 } else { 1 });
            let selected = for_graph_with_callees(request, &body, &starts);
            assert_eq!(selected, if kept { candidate } else { old });
            assert_eq!(for_graph(request, &body), selected);
        }
    }

    #[test]
    fn fileset_ldg_overlay_retains_the_old_lifts_and_row_policies() {
        use crate::decompile::calls::NoCallees;
        use crate::ir::arm64e_x1_tests::graph;
        use crate::ir::{LiftStatus, lift_function_for_profile};

        let prior = with_aarch64_call_arguments(with_arm64e_x1(aarch64_system_dispatch()));
        let request = with_aarch64_ldg(prior);
        assert!(!fileset_ldg_overlay(request.id));
        let mut body = graph(0xd960_0129, 0x1000, "next"); // ldg x9, [x9]
        for (word, row) in [
            (0x0c40_8000, MIPS_O32_PROFILE), // ld2, only lifted by schema 60
            (0x9aca_612a, MIPS_O32_PROFILE), // smax, bit 63
            (0x6e20_8c23, MACHO_VECTOR_COMPARE_ADD_PROFILE),
            (0x4e28_4840, MACHO_AARCH64_AES_PROFILE),
        ] {
            let pc = body.entry + body.instruction_count as u64 * 4;
            body.blocks[0]
                .instructions
                .extend(graph(word, pc, "next").blocks.remove(0).instructions);
            body.instruction_count += 1;
            let old = for_graph(prior, &body);
            let new = for_graph(request, &body);
            assert_eq!(base_profile_id(old.id), row);
            assert_eq!(new.id, old.id | AARCH64_LDG_PROFILE_OFFSET);
            assert!(fileset_ldg_overlay(new.id));
            assert_eq!(profile(new.id), Some(new));
            assert_eq!(for_graph(new, &body), new);
            assert_eq!(for_graph_with_callees(request, &body, &NoCallees), new);
            assert_eq!(for_graph_with_callees(new, &body, &NoCallees), new);
            let mut expected = *old;
            expected.id |= AARCH64_LDG_PROFILE_OFFSET;
            expected.passes = old.passes.union(PassSet::AARCH64_LDG);
            assert_eq!(*new, expected);
            assert_eq!(
                new.scales_typed_pointer_steps(),
                old.scales_typed_pointer_steps()
            );
            assert_eq!(
                new.renders_float_parameters(),
                old.renders_float_parameters()
            );
            assert_eq!(new.renders_float_returns(), old.renders_float_returns());
            assert_eq!(old.document_ir_schema(), old.ir_schema);
            assert_eq!(new.document_ir_schema(), AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
            let before = lift_function_for_profile(&body, old);
            let after = lift_function_for_profile(&body, new);
            let was = &before.blocks[0].instructions;
            let now = &after.blocks[0].instructions;
            assert_eq!(before.schema_version, old.ir_schema);
            assert_eq!(after.schema_version, new.document_ir_schema());
            assert_eq!(was[0].status, LiftStatus::Opaque);
            assert!(crate::ir::aarch64_ldg_partial(&now[0]));
            assert_eq!(was[1].status, LiftStatus::Opaque);
            assert_eq!(
                serde_json::to_vec(&was[1..]).unwrap(),
                serde_json::to_vec(&now[1..]).unwrap()
            );
            assert!(!for_graph(before_itanium_names(), &body).has_aarch64_ldg());
            let mut forged = *new;
            forged.ir_schema = AARCH64_PE_GAPS_IR_SCHEMA_VERSION - 1;
            assert_eq!(forged.document_ir_schema(), forged.ir_schema);
            let invalid = lift_function_for_profile(&body, &forged);
            assert_eq!(invalid.blocks[0].instructions[0].status, LiftStatus::Opaque);
        }
        for (format, arch) in [
            ("macho", "aarch64_ilp32"),
            ("macho", "x86_64"),
            ("elf", "aarch64"),
            ("pe", "aarch64"),
        ] {
            let mut other = body.clone();
            other.format = format.into();
            other.architecture = arch.into();
            assert_eq!(for_graph(request, &other), for_graph(prior, &other));
        }
        for special in [
            go_recovery(),
            profile(MACHO_ARC_PROFILE).unwrap(),
            profile(MACHO_CLEANUP_PROFILE).unwrap(),
            profile(MACHO_DARWIN_STACK_CHECK_PROFILE).unwrap(),
        ] {
            assert_eq!(
                select_rendering(special, request.id, &body),
                select_rendering(special, prior.id, &body)
            );
        }
        let system = with_offsets(native(), SYSTEM_PROFILE_OFFSET, 0);
        let old = select_rendering(system, prior.id, &body);
        let new = select_rendering(system, request.id, &body);
        assert!(is_system_twin(new.id) && new.has_aarch64_ldg());
        assert_eq!(new.ir_schema, AARCH64_SYSTEM_IR_SCHEMA_VERSION);
        assert_eq!(new.id ^ old.id, AARCH64_LDG_PROFILE_OFFSET);
        body.blocks[0].instructions.remove(0);
        body.instruction_count -= 1;
        body.entry += 4;
        body.blocks[0].start = body.entry;
        assert_eq!(for_graph(request, &body), for_graph(prior, &body));
    }

    #[test]
    fn fileset_ldg_overlay_rejects_a_forged_lift_schema_of_60() {
        use crate::ir::arm64e_x1_tests::graph;
        use crate::ir::{LiftStatus, lift_function_for_profile};

        let prior = with_aarch64_call_arguments(with_arm64e_x1(aarch64_system_dispatch()));
        let mut body = graph(0xd960_0129, 0x1000, "next");
        body.blocks[0].instructions.extend(
            graph(0x0c40_8000, 0x1004, "next")
                .blocks
                .remove(0)
                .instructions,
        );
        body.instruction_count += 1;
        let selected = for_graph(with_aarch64_ldg(prior), &body);
        assert!(fileset_ldg_overlay(selected.id));
        let valid = lift_function_for_profile(&body, selected);
        let schema = AARCH64_PE_GAPS_IR_SCHEMA_VERSION;
        assert_eq!(valid.schema_version, schema);
        assert!(crate::ir::aarch64_ldg_partial(
            &valid.blocks[0].instructions[0]
        ));
        assert_eq!(valid.blocks[0].instructions[1].status, LiftStatus::Opaque);

        // Using the document schema as the instruction-selection rule
        // must not authorize an overlay under the same profile ID.
        let mut forged = *selected;
        forged.ir_schema = schema;
        assert_ne!(profile(forged.id), Some(&forged));
        let invalid = lift_function_for_profile(&body, &forged);
        assert_eq!(invalid.blocks[0].instructions[0].status, LiftStatus::Opaque);
    }

    #[test]
    fn allocation_tag_reads_select_their_own_layer_only_on_matching_graphs() {
        use crate::decompile::calls::NoCallees;
        use crate::ir::arm64e_x1_tests::graph;
        let prior = before_aarch64_ldg();
        let request = with_aarch64_ldg(prior);
        assert_eq!(prior.id ^ request.id, 1 << 109);
        assert_eq!(prior.passes.0 ^ request.passes.0, 1 << 101);
        assert_eq!(profile(request.id), Some(request));
        assert!(!prior.has_aarch64_ldg());
        assert_eq!(profile(prior.id), Some(prior));
        for word in [0xd960_0129, 0xd960_01ce, 0xd960_02f7, 0xd960_0024] {
            let body = graph(word, 0x1000, "next");
            let old = for_graph(prior, &body);
            let fresh = for_graph(request, &body);
            assert_eq!(fresh, with_aarch64_ldg(old));
            assert_eq!(for_graph_with_callees(request, &body, &NoCallees), fresh);
            assert!(fresh.has_aarch64_ldg());
            assert_eq!(for_graph(fresh, &body), fresh);
            assert_eq!(for_graph(prior, &body), old);
            let mut other = body.clone();
            other.format = "elf".to_owned();
            assert_eq!(for_graph(request, &other), for_graph(prior, &other));
            other = body.clone();
            other.architecture = "x86_64".to_owned();
            assert_eq!(for_graph(request, &other), for_graph(prior, &other));
        }
        for body in [
            graph(0xd960_0129, 0x1000, "return"),
            graph(0xd960_0929, 0x1000, "next"),
            graph(0x9aca_612a, 0x1000, "next"),
            graph(0x8b08_0020, 0x1000, "next"),
        ] {
            assert_eq!(for_graph(request, &body), for_graph(prior, &body));
        }
    }

    fn assert_wrapper_layer(prior: &SemanticProfile, fresh: &SemanticProfile) {
        assert_eq!(prior.id & (1 << 107), 0);
        assert_eq!(prior.passes.0 & (1 << 99), 0);
        let mut expected = *prior;
        expected.id |= 1 << 107;
        expected.passes = expected.passes.union(PassSet(1 << 99));
        assert_eq!(*fresh, expected);
        assert!(fresh.has_wrapper_struct_pointers());
    }

    #[test]
    fn wrapper_struct_pointers_need_the_propagated_layers_on_elf_x64_outside_tail_exports() {
        use super::super::{calls::NoCallees, frame_stack_tests::block};

        assert_eq!(WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET, 1 << 107);
        assert_eq!(PassSet::WRAPPER_STRUCT_POINTERS, PassSet(1 << 99));
        let prior = before_wrapper_struct_pointers();
        assert_wrapper_layer(prior, before_caller_structs());
        let body = |format| {
            block(
                format,
                &[
                    &[0x48, 0x89, 0xfe],             // mov rsi, rdi
                    &[0xbf, 0x01, 0x00, 0x00, 0x00], // mov edi, 1
                    &[0xc3],
                ],
            )
        };
        let elf = body("elf");
        for remove in [0, PROPAGATED_TYPES_PROFILE_OFFSET] {
            let old = with_offsets(prior, 0, remove);
            let request = with_offsets(before_caller_structs(), 0, remove);
            let previous = for_graph(old, &elf);
            let selected = for_graph(request, &elf);
            assert_eq!(for_graph_with_callees(old, &elf, &NoCallees), previous);
            assert_eq!(for_graph_with_callees(request, &elf, &NoCallees), selected);
            assert_eq!(for_graph(selected, &elf), selected);
            assert_eq!(profile(selected.id), Some(selected));
            if remove == 0 {
                assert_wrapper_layer(previous, selected);
            } else {
                assert_eq!(selected, previous);
            }
        }
        // The callee-types layer reads a callee under the profile without
        // it: the read keeps the layer.
        let read = for_graph(without_callee_types(before_itanium_names()), &elf);
        assert!(read.has_wrapper_struct_pointers());
        assert!(!for_graph(without_callee_types(prior), &elf).has_wrapper_struct_pointers());
        // Other formats keep their keys.
        for format in ["pe", "macho"] {
            let graph = body(format);
            assert_eq!(
                for_graph(before_itanium_names(), &graph),
                for_graph(prior, &graph)
            );
        }
        assert_eq!(profile(prior.id | 1 << 107), Some(before_caller_structs()));
    }

    fn assert_frame_declaration_layer(prior: &SemanticProfile, fresh: &SemanticProfile) {
        assert_eq!(prior.id & (1 << 106), 0);
        assert_eq!(prior.passes.0 & (1 << 98), 0);
        let mut expected = *prior;
        expected.id |= 1 << 106;
        expected.passes = expected.passes.union(PassSet(1 << 98));
        assert_eq!(*fresh, expected);
        assert!(fresh.has_individual_frame_declarations());
    }

    /// Bit 95 over `prior`, where `selected`, and nothing new elsewhere.
    fn assert_caller_width_layer(prior: &SemanticProfile, fresh: &SemanticProfile, selected: bool) {
        if !selected {
            assert_eq!(prior, fresh);
            return;
        }
        assert_eq!(prior.id & (1 << 95), 0);
        assert_eq!(prior.passes.0 & (1 << 105), 0);
        let mut expected = *prior;
        expected.id |= 1 << 95;
        expected.passes = expected.passes.union(PassSet(1 << 105));
        assert_eq!(*fresh, expected);
        assert!(fresh.has_arm32_caller_widths() && fresh.has_arm_call_arguments());
    }

    /// Bit 96 over `prior`, where `selected`, and nothing new elsewhere.
    fn assert_forwarded_pointer_layer(
        prior: &SemanticProfile,
        fresh: &SemanticProfile,
        selected: bool,
    ) {
        if !selected {
            assert_eq!(prior, fresh);
            return;
        }
        assert_eq!(prior.id & (1 << 96), 0);
        assert_eq!(prior.passes.0 & (1 << 108), 0);
        let mut expected = *prior;
        expected.id |= 1 << 96;
        expected.passes = expected.passes.union(PassSet(1 << 108));
        assert_eq!(*fresh, expected);
        assert!(fresh.has_forwarded_pointers() && fresh.has_caller_structs());
    }

    /// Bit 97 over `prior`, where `selected`, and nothing new elsewhere.
    fn assert_apcs_frame_layer(prior: &SemanticProfile, fresh: &SemanticProfile, selected: bool) {
        if !selected {
            assert_eq!(prior, fresh);
            return;
        }
        assert_eq!(prior.id & (1 << 97), 0);
        assert_eq!(prior.passes.0 & (1 << 109), 0);
        let mut expected = *prior;
        expected.id |= 1 << 97;
        expected.passes = expected.passes.union(PassSet(1 << 109));
        assert_eq!(*fresh, expected);
        assert!(fresh.has_arm32_apcs_frames());
    }

    /// Bit 99 over `prior`, where `selected`, and nothing new elsewhere.
    fn assert_explicit_return_layer(
        prior: &SemanticProfile,
        fresh: &SemanticProfile,
        selected: bool,
    ) {
        if !selected {
            assert_eq!(prior, fresh);
            return;
        }
        assert_eq!(prior.id & (1 << 99), 0);
        assert_eq!(prior.passes.0 & (1 << 111), 0);
        let mut expected = *prior;
        expected.id |= 1 << 99;
        expected.passes = expected.passes.union(PassSet(1 << 111));
        assert_eq!(*fresh, expected);
        assert!(fresh.has_explicit_returns() && fresh.has_ssa_provenance());
    }

    /// Bit 99 is chosen, over bit 105, for a graph with two return
    /// instructions: the only graphs whose text it can change. Every other
    /// graph keeps the profile it had, and so does every row without bit
    /// 105.
    #[test]
    fn explicit_returns_stand_over_apcs_frames_on_graphs_with_two_returns() {
        use super::super::{calls::NoCallees, system_float_values_tests::graph};

        let bit = EXPLICIT_RETURNS_PROFILE_OFFSET;
        assert_eq!(bit, 1 << 99);
        assert_eq!(PassSet::EXPLICIT_RETURNS, PassSet(1 << 111));
        let prior = before_explicit_returns();
        assert_eq!(before_console().id, prior.id | bit);
        assert_explicit_return_layer(prior, before_console(), true);
        // A caller that took the bit and one that did not read their
        // callees under one profile, the one the profile before read
        // them under.
        assert_eq!(callee_reader(before_console()), without_callee_types(prior));
        assert_eq!(callee_reader(prior), without_callee_types(prior));
        assert_ne!(without_callee_types(current()), without_callee_types(prior));
        assert!(!callee_reader(current()).has_explicit_returns());
        assert!(!callee_reader(current()).has_callee_types());
        assert_eq!(profile(prior.id), Some(prior));
        assert_eq!(profile(prior.id | 1 << 88), None);
        // Bit 98 stands below it.
        assert_eq!(
            prior.id,
            before_itanium_names().id | ITANIUM_NAMES_PROFILE_OFFSET
        );
        assert_eq!(
            before_arm32_apcs_frames().id | ARM32_APCS_FRAMES_PROFILE_OFFSET,
            before_itanium_names().id
        );
        // The layer asks the callee source nothing.
        assert_eq!(
            super::super::callees::source_digest_for_profile(before_console().id),
            super::super::callees::source_digest_for_profile(prior.id)
        );
        let check = |body: &crate::analysis::FunctionGraph, selected: bool| {
            let old = for_graph(prior, body);
            let chosen = for_graph(current(), body);
            assert_explicit_return_layer(old, chosen, selected);
            assert_eq!(chosen.has_explicit_returns(), selected);
            assert_eq!(profile(chosen.id), Some(chosen));
            assert_eq!(for_graph(chosen, body), chosen);
            assert_eq!(for_graph(old, body), old);
            assert_eq!(for_graph_with_callees(current(), body, &NoCallees), chosen);
            assert_eq!(for_graph_with_callees(prior, body, &NoCallees), old);
        };
        // test rdi, rdi; je +1; ret; ret.
        let x64: [&[u8]; 4] = [&[0x48, 0x85, 0xff], &[0x74, 0x01], &[0xc3], &[0xc3]];
        // cbz x0, +8; ret; ret.
        let a64: [&[u8]; 3] = [
            &[0x40, 0x00, 0x00, 0xb4],
            &[0xc0, 0x03, 0x5f, 0xd6],
            &[0xc0, 0x03, 0x5f, 0xd6],
        ];
        // cmp r0, #0; bxeq lr; bx lr.
        let a32: [&[u8]; 3] = [
            &[0x00, 0x00, 0x50, 0xe3],
            &[0x1e, 0xff, 0x2f, 0x01],
            &[0x1e, 0xff, 0x2f, 0xe1],
        ];
        for (format, architecture, words, status, taken) in [
            ("elf", "aarch64", &a64[..], true, true),
            ("elf", "arm", &a32[..], true, true),
            // Rows with bit 105 whose return register is no argument
            // register, or that are not ELF, keep their profiles.
            ("elf", "x86_64", &x64[..], true, false),
            ("macho", "x86_64", &x64[..], true, false),
            ("pe", "x86_64", &x64[..], true, false),
            ("macho", "aarch64", &a64[..], true, false),
            // So do rows without bit 105.
            ("raw_firmware", "arm", &a32[..], false, false),
            ("elf", "i386", &x64[1..], false, false),
            ("elf", "mips", &a32[..], false, false),
        ] {
            let mut body = graph(format, architecture, 0x8000, &[(words, &[])]);
            if architecture == "arm" {
                body.arm_mode = Some(crate::arm32::ArmMode::Arm);
            }
            for record in &mut body.blocks[0].instructions {
                record.flow = "next".into();
            }
            // No return, then one: nothing for the layer to change.
            check(&body, false);
            let last = words.len() - 1;
            body.blocks[0].instructions[last].flow = "return".into();
            check(&body, false);
            assert!(!super::super::explicit_returns::candidate(&body));
            // Two returns.
            body.blocks[0].instructions[last - 1].flow = "return".into();
            assert!(super::super::explicit_returns::candidate(&body));
            assert_eq!(
                for_graph(prior, &body).has_ssa_provenance(),
                status,
                "{format} {architecture}"
            );
            check(&body, taken);
        }
    }

    /// Bit 97 is chosen for an ARM32 ELF graph whose lift it changes: A32
    /// code with a frame word of the ARM Procedure Call Standard, or a call
    /// the graph names a profiling call. Every other graph keeps the
    /// profile it had.
    #[test]
    fn apcs_frames_stand_over_forwarded_pointers_on_arm32_elf_graphs_that_have_them() {
        use super::super::{calls::NoCallees, system_float_values_tests::graph};
        use crate::arm32::ArmMode::{Arm, Thumb};

        let bit = ARM32_APCS_FRAMES_PROFILE_OFFSET;
        assert_eq!(bit, 1 << 97);
        assert_eq!(PassSet::ARM32_APCS_FRAMES, PassSet(1 << 109));
        let prior = before_arm32_apcs_frames();
        assert_eq!(before_itanium_names().id, prior.id | bit);
        assert_apcs_frame_layer(prior, before_itanium_names(), true);
        assert_eq!(profile(prior.id), Some(prior));
        assert_eq!(profile(prior.id | 1 << 88), None);
        assert_eq!(
            before_forwarded_pointers().id | FORWARDED_POINTERS_PROFILE_OFFSET,
            prior.id
        );
        // The callee answers are those of the analysis before the layer.
        assert_eq!(
            super::super::callees::source_digest_for_profile(before_itanium_names().id),
            super::super::callees::source_digest_for_profile(prior.id)
        );
        // mov ip, sp; push {fp, ip, lr, pc}; sub fp, ip, #4;
        // ldm sp, {fp, sp, pc}.
        let framed: [&[u8]; 4] = [
            &[0x0d, 0xc0, 0xa0, 0xe1],
            &[0x00, 0xd8, 0x2d, 0xe9],
            &[0x04, 0xb0, 0x4c, 0xe2],
            &[0x00, 0xa8, 0x9d, 0xe8],
        ];
        // push {fp, lr}; pop {fp, pc}.
        let plain: [&[u8]; 2] = [&[0x00, 0x48, 0x2d, 0xe9], &[0x00, 0x88, 0xbd, 0xe8]];
        // bl +8; bx lr.
        let calls: [&[u8]; 2] = [&[0x00, 0x00, 0x00, 0xeb], &[0x1e, 0xff, 0x2f, 0xe1]];
        let named = "profiling call: call at 0x8000 to 0x8008 is a call to __gnu_mcount_nc, \
                     the profiling entry of code compiled with -pg";
        let check = |body: &crate::analysis::FunctionGraph, selected: bool| {
            let old = for_graph(prior, body);
            // None of these graphs has two returns: bit 99 adds nothing.
            // Bit 98 adds nothing to an ARM32 graph.
            let chosen = for_graph(before_itanium_names(), body);
            assert_eq!(
                for_graph(current(), body),
                for_graph(before_explicit_returns(), body)
            );
            if body.architecture == "arm" {
                assert_eq!(chosen, for_graph(current(), body));
            }
            assert_apcs_frame_layer(old, chosen, selected);
            assert_eq!(chosen.has_arm32_apcs_frames(), selected);
            assert_eq!(profile(chosen.id), Some(chosen));
            assert_eq!(for_graph(chosen, body), chosen);
            assert_eq!(for_graph(old, body), old);
            assert_eq!(
                for_graph_with_callees(before_itanium_names(), body, &NoCallees),
                chosen
            );
            assert_eq!(for_graph_with_callees(prior, body, &NoCallees), old);
        };
        for (format, mode, words, selected) in [
            ("elf", Arm, &framed[..], true),
            // The same bytes are no A32 frame words in Thumb code.
            ("elf", Thumb, &framed[..], false),
            ("elf", Arm, &plain[..], false),
            // The APCS analyzer is the one of ELF images.
            ("raw_firmware", Arm, &framed[..], false),
            ("macho", Arm, &framed[..], false),
        ] {
            let mut body = graph(format, "arm", 0x8000, &[(words, &[])]);
            body.arm_mode = Some(mode);
            check(&body, selected);
        }
        // A named profiling call selects the layer in either instruction
        // set; the same call without the name does not.
        for mode in [Arm, Thumb] {
            let mut body = graph("elf", "arm", 0x8000, &[(&calls[..], &[])]);
            body.arm_mode = Some(mode);
            body.blocks[0].instructions[0].flow = "call".into();
            check(&body, false);
            body.warnings.push(named.to_owned());
            check(&body, true);
            // The warning of another call site names no call of the graph.
            body.warnings[0] = named.replace("0x8000", "0x9000");
            check(&body, false);
        }
        // Other CPUs keep their profiles.
        for architecture in ["x86_64", "aarch64"] {
            let body = graph("elf", architecture, 0x8000, &[(&framed[..], &[])]);
            check(&body, false);
        }
    }

    fn assert_caller_struct_layer(prior: &SemanticProfile, fresh: &SemanticProfile) {
        assert_eq!(prior.id & (1 << 108), 0);
        assert_eq!(prior.passes.0 & (1 << 100), 0);
        let mut expected = *prior;
        expected.id |= 1 << 108;
        expected.passes = expected.passes.union(PassSet(1 << 100));
        assert_eq!(*fresh, expected);
        assert!(fresh.has_caller_structs());
    }

    #[test]
    fn caller_structs_follow_frame_declarations_and_call_pointers_on_elf_x64() {
        use super::super::{calls::NoCallees, frame_stack_tests::block};

        let bit = CALLER_STRUCTS_PROFILE_OFFSET;
        assert_eq!(bit, 1 << 108);
        assert_eq!(PassSet::CALLER_STRUCTS, PassSet(1 << 100));
        let prior = before_caller_structs();
        assert_eq!(prior.id, 0xffff_cff0_1cff_ffff_efff_ffff_ffff_b055);
        assert_caller_struct_layer(prior, before_loop_counter_names());
        assert_eq!(before_wrapper_struct_pointers().id | 1 << 107, prior.id);
        let body = block(
            "elf",
            &[
                &[0x89, 0x7c, 0x24, 0xf8], // mov [rsp-8], edi
                &[0x89, 0x74, 0x24, 0xfc], // mov [rsp-4], esi
                &[0xc3],
            ],
        );
        for remove in [
            0,
            CALL_POINTERS_PROFILE_OFFSET,
            FRAME_LOCAL_NAMES_PROFILE_OFFSET,
            INFERRED_TYPES_PROFILE_OFFSET,
            FRAME_LOCAL_NAMES_PROFILE_OFFSET | CALL_POINTERS_PROFILE_OFFSET,
        ] {
            let old = with_offsets(prior, 0, remove);
            let request = with_offsets(before_loop_counter_names(), 0, remove);
            let previous = for_graph(old, &body);
            let selected = for_graph(request, &body);
            assert_eq!(for_graph_with_callees(old, &body, &NoCallees), previous);
            assert_eq!(for_graph_with_callees(request, &body, &NoCallees), selected);
            assert_eq!(for_graph(selected, &body), selected);
            assert_eq!(profile(selected.id), Some(selected));
            if remove == 0 {
                assert_caller_struct_layer(previous, selected);
            } else {
                assert_eq!(selected, previous);
            }
        }
        // Only ELF x86-64 graphs take the layer.
        for (format, code) in [("pe", &[0xc3][..]), ("macho", &[0xc3][..])] {
            let other = block(format, &[code]);
            assert_eq!(
                for_graph(before_itanium_names(), &other),
                for_graph(prior, &other)
            );
        }
        assert_eq!(profile(bit | 35), None);
        assert_eq!(profile(before_itanium_names().id | 1 << 88), None);
    }

    #[test]
    fn individual_frame_declarations_require_both_name_and_type_layers_on_elf_x64() {
        use super::super::{calls::NoCallees, frame_stack_tests::block};

        let bit = INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET;
        assert_eq!(bit, 1 << 106);
        assert_eq!(PassSet::INDIVIDUAL_FRAME_DECLARATIONS, PassSet(1 << 98));
        let prior = before_individual_frame_declarations();
        assert_eq!(prior.id, 0xffff_c3f0_1cff_ffff_efff_ffff_ffff_b055);
        assert_frame_declaration_layer(prior, before_wrapper_struct_pointers());
        let body = block(
            "elf",
            &[
                &[0x89, 0x7c, 0x24, 0xf8], // mov [rsp-8], edi
                &[0x89, 0x74, 0x24, 0xfc], // mov [rsp-4], esi
                &[0xc3],
            ],
        );
        for remove in [
            0,
            FRAME_LOCAL_NAMES_PROFILE_OFFSET,
            INFERRED_TYPES_PROFILE_OFFSET,
            FRAME_LOCAL_NAMES_PROFILE_OFFSET | INFERRED_TYPES_PROFILE_OFFSET,
        ] {
            let old = with_offsets(prior, 0, remove);
            let request = with_offsets(before_wrapper_struct_pointers(), 0, remove);
            let previous = for_graph(old, &body);
            let selected = for_graph(request, &body);
            assert_eq!(for_graph_with_callees(old, &body, &NoCallees), previous);
            assert_eq!(for_graph_with_callees(request, &body, &NoCallees), selected);
            assert_eq!(for_graph(selected, &body), selected);
            assert_eq!(profile(selected.id), Some(selected));
            if remove == 0 {
                assert_frame_declaration_layer(previous, selected);
            } else {
                assert_eq!(selected, previous);
            }
        }
        assert_eq!(profile(bit | 35), None);
        assert_eq!(profile(before_wrapper_struct_pointers().id | 1 << 88), None);
    }

    fn assert_loop_counter_layer(prior: &SemanticProfile, fresh: &SemanticProfile) {
        assert_eq!(prior.id & (1 << 93), 0);
        assert_eq!(prior.passes.0 & (1 << 103), 0);
        let mut expected = *prior;
        expected.id |= 1 << 93;
        expected.passes = expected.passes.union(PassSet(1 << 103));
        assert_eq!(*fresh, expected);
        assert!(fresh.has_loop_counter_names());
    }

    #[test]
    fn loop_counter_names_stand_over_the_frame_declaration_layer_on_elf_x64() {
        use super::super::{calls::NoCallees, frame_stack_tests::block};

        let bit = LOOP_COUNTER_NAMES_PROFILE_OFFSET;
        assert_eq!(bit, 1 << 93);
        assert_eq!(PassSet::LOOP_COUNTER_NAMES, PassSet(1 << 103));
        let prior = before_loop_counter_names();
        assert_eq!(
            prior.id,
            0xffff_c3f0_1cff_ffff_efff_ffff_ffff_b055 | 1 << 106 | 1 << 107 | 1 << 108
        );
        assert_loop_counter_layer(prior, before_pointer_evidence());
        let body = block(
            "elf",
            &[
                &[0x89, 0x7c, 0x24, 0xf8], // mov [rsp-8], edi
                &[0xc3],
            ],
        );
        for remove in [
            0,
            FRAME_LOCAL_NAMES_PROFILE_OFFSET,
            INFERRED_TYPES_PROFILE_OFFSET,
        ] {
            let old = with_offsets(prior, 0, remove);
            let request = with_offsets(before_pointer_evidence(), 0, remove);
            let previous = for_graph(old, &body);
            let selected = for_graph(request, &body);
            assert_eq!(for_graph_with_callees(request, &body, &NoCallees), selected);
            assert_eq!(for_graph(selected, &body), selected);
            assert_eq!(profile(selected.id), Some(selected));
            if remove == 0 {
                assert!(previous.has_individual_frame_declarations());
                assert_loop_counter_layer(previous, selected);
            } else {
                assert_eq!(selected, previous);
            }
        }
        // Other images and CPUs keep their profiles.
        let mut pe = body.clone();
        pe.format = "pe".to_owned();
        assert_eq!(
            for_graph(before_itanium_names(), &pe),
            for_graph(prior, &pe)
        );
        assert!(!for_graph(before_itanium_names(), &pe).has_loop_counter_names());
        assert_eq!(profile(bit | 35), None);
    }

    fn assert_pointer_evidence_layer(prior: &SemanticProfile, fresh: &SemanticProfile) {
        assert_eq!(prior.id & (1 << 94), 0);
        assert_eq!(prior.passes.0 & (1 << 104), 0);
        let mut expected = *prior;
        expected.id |= 1 << 94;
        expected.passes = expected.passes.union(PassSet(1 << 104));
        assert_eq!(*fresh, expected);
        assert!(fresh.has_pointer_evidence());
    }

    #[test]
    fn pointer_evidence_stands_over_the_frame_declaration_layer_on_elf_x64() {
        use super::super::{calls::NoCallees, frame_stack_tests::block};

        let bit = POINTER_EVIDENCE_PROFILE_OFFSET;
        assert_eq!(bit, 1 << 94);
        assert_eq!(PassSet::POINTER_EVIDENCE, PassSet(1 << 104));
        let prior = before_pointer_evidence();
        assert_eq!(
            prior.id,
            0xffff_c3f0_1cff_ffff_efff_ffff_ffff_b055 | 1 << 93 | 1 << 106 | 1 << 107 | 1 << 108
        );
        assert_pointer_evidence_layer(prior, before_arm32_caller_widths());
        let body = block(
            "elf",
            &[
                &[0x89, 0x7c, 0x24, 0xf8], // mov [rsp-8], edi
                &[0xc3],
            ],
        );
        for remove in [
            0,
            FRAME_LOCAL_NAMES_PROFILE_OFFSET,
            INFERRED_TYPES_PROFILE_OFFSET,
        ] {
            let old = with_offsets(prior, 0, remove);
            let request = with_offsets(before_forwarded_pointers(), 0, remove);
            let previous = for_graph(old, &body);
            let selected = for_graph(request, &body);
            assert_eq!(for_graph_with_callees(request, &body, &NoCallees), selected);
            assert_eq!(for_graph(selected, &body), selected);
            assert_eq!(profile(selected.id), Some(selected));
            if remove == 0 {
                assert!(previous.has_individual_frame_declarations());
                assert_pointer_evidence_layer(previous, selected);
            } else {
                assert_eq!(selected, previous);
            }
        }
        // Other images and CPUs keep their profiles.
        let mut pe = body.clone();
        pe.format = "pe".to_owned();
        assert_eq!(
            for_graph(before_itanium_names(), &pe),
            for_graph(prior, &pe)
        );
        assert!(!for_graph(before_itanium_names(), &pe).has_pointer_evidence());
        assert_eq!(profile(bit | 35), None);
    }

    #[test]
    fn itanium_names_stand_over_every_rendering_layer_on_elf_x64() {
        use super::super::{calls::NoCallees, frame_stack_tests::block};

        let bit = ITANIUM_NAMES_PROFILE_OFFSET;
        assert_eq!(bit, 1 << 98);
        assert_eq!(PassSet::ITANIUM_NAMES, PassSet(1 << 110));
        let prior = before_itanium_names();
        // The layer adds its bit and its pass to the dispatcher, and
        // nothing else: every other flag of the dispatcher over it (the
        // one before bit 99, which stands over this layer) is `prior`'s.
        let named = before_explicit_returns();
        let mut expected = *prior;
        expected.id |= bit;
        expected.passes = expected.passes.union(PassSet::ITANIUM_NAMES);
        assert_eq!(*named, expected);
        assert!(named.has_itanium_names() && !prior.has_itanium_names());
        assert!(current().has_itanium_names());
        assert_eq!(profile(prior.id), Some(prior));
        assert_eq!(profile(named.id), Some(named));
        assert_eq!(profile(current().id), Some(current()));
        assert_eq!(prior.id, before_arm32_apcs_frames().id | (1 << 97));
        // The layer asks the callee source a question of its own.
        assert_ne!(
            super::super::callees::source_digest_for_profile(named.id),
            super::super::callees::source_digest_for_profile(prior.id)
        );
        // Bit 99 over it asks nothing more: one identity for a callee
        // whichever of its callers took bit 99.
        assert_eq!(
            super::super::callees::source_digest_for_profile(before_console().id),
            super::super::callees::source_digest_for_profile(named.id)
        );
        assert_eq!(callee_reader(before_console()), without_callee_types(named));
        assert!(callee_reader(current()).has_itanium_names());
        let body = block(
            "elf",
            &[
                &[0x89, 0x7c, 0x24, 0xf8], // mov [rsp-8], edi
                &[0xc3],
            ],
        );
        // The selection of an ELF x86-64 graph is the prior one with the
        // bit, where the request and its base give the frame-declaration
        // layers (bit 106) their condition: a one-function request then
        // selects the bit where the sweep key that carries it does. Other
        // requests, images and CPUs keep their profiles.
        for format in ["elf", "pe", "macho"] {
            for architecture in ["x86_64", "aarch64", "arm", "i386", "mips"] {
                let mut graph = body.clone();
                graph.format = format.to_owned();
                graph.architecture = architecture.to_owned();
                for remove in [
                    0,
                    FRAME_LOCAL_NAMES_PROFILE_OFFSET,
                    INFERRED_TYPES_PROFILE_OFFSET,
                    CALL_POINTERS_PROFILE_OFFSET,
                    FORWARDED_POINTERS_PROFILE_OFFSET,
                ] {
                    let old = with_offsets(prior, 0, remove);
                    let request = with_offsets(current(), 0, remove);
                    let previous = for_graph(old, &graph);
                    let selected = for_graph(request, &graph);
                    let context = format!("{format} {architecture} {remove:#x}");
                    assert_eq!(
                        for_graph_with_callees(request, &graph, &NoCallees),
                        selected,
                        "{context}"
                    );
                    assert_eq!(for_graph(selected, &graph), selected, "{context}");
                    assert_eq!(profile(selected.id), Some(selected), "{context}");
                    let framed = remove
                        & (FRAME_LOCAL_NAMES_PROFILE_OFFSET | INFERRED_TYPES_PROFILE_OFFSET)
                        == 0;
                    if previous.is_legacy()
                        || format != "elf"
                        || architecture != "x86_64"
                        || !framed
                    {
                        assert_eq!(selected, previous, "{context}");
                        assert!(!selected.has_itanium_names(), "{context}");
                        continue;
                    }
                    assert!(previous.has_individual_frame_declarations(), "{context}");
                    let mut expected = *previous;
                    expected.id |= bit;
                    expected.passes = expected.passes.union(PassSet::ITANIUM_NAMES);
                    assert_eq!(*selected, expected, "{context}");
                }
            }
        }
        assert_eq!(profile(bit | 35), None);
    }

    #[test]
    fn forwarded_pointers_stand_over_the_caller_structure_layer_on_elf_x64() {
        use super::super::{calls::NoCallees, frame_stack_tests::block};

        let bit = FORWARDED_POINTERS_PROFILE_OFFSET;
        assert_eq!(bit, 1 << 96);
        assert_eq!(PassSet::FORWARDED_POINTERS, PassSet(1 << 108));
        let prior = before_forwarded_pointers();
        assert_eq!(before_arm32_apcs_frames().id, prior.id | bit);
        assert_forwarded_pointer_layer(prior, before_arm32_apcs_frames(), true);
        assert_eq!(profile(prior.id), Some(prior));
        assert_eq!(profile(prior.id | 1 << 88), None);
        assert_ne!(
            super::super::callees::source_digest_for_profile(before_itanium_names().id),
            super::super::callees::source_digest_for_profile(prior.id)
        );
        let body = block(
            "elf",
            &[
                &[0x89, 0x7c, 0x24, 0xf8], // mov [rsp-8], edi
                &[0xc3],
            ],
        );
        // It reads the call evidence (bit 123) and stands over bit 108.
        for remove in [
            0,
            FRAME_LOCAL_NAMES_PROFILE_OFFSET,
            INFERRED_TYPES_PROFILE_OFFSET,
            CALL_POINTERS_PROFILE_OFFSET,
        ] {
            let old = with_offsets(prior, 0, remove);
            let request = with_offsets(before_itanium_names(), 0, remove);
            let previous = for_graph(old, &body);
            let selected = for_graph(request, &body);
            assert_eq!(for_graph_with_callees(request, &body, &NoCallees), selected);
            assert_eq!(for_graph(selected, &body), selected);
            assert_eq!(profile(selected.id), Some(selected));
            assert_forwarded_pointer_layer(previous, selected, remove == 0);
            assert_eq!(selected.has_caller_structs(), remove == 0);
        }
        // Other images and CPUs keep their profiles.
        for format in ["pe", "macho"] {
            let mut other = body.clone();
            other.format = format.to_owned();
            assert_eq!(
                for_graph(before_itanium_names(), &other),
                for_graph(prior, &other)
            );
            assert!(!for_graph(before_itanium_names(), &other).has_forwarded_pointers());
        }
        assert_eq!(profile(bit | 35), None);
    }

    #[test]
    fn ssa_provenance_depends_on_the_selected_row_and_image_convention() {
        use super::super::{calls::NoCallees, system_float_values_tests::graph};
        use crate::arm32::ArmMode::{Arm, Thumb};

        assert_eq!(SSA_PROVENANCE_PROFILE_OFFSET, 1 << 105);
        assert_eq!(PassSet::SSA_PROVENANCE, PassSet(1 << 97));
        let prior = before_ssa_provenance();
        assert_eq!(
            prior,
            with_elf_i386_stack_words(before_elf_i386_stack_words())
        );
        let status = before_individual_frame_declarations();
        assert_eq!(status.id ^ prior.id, 1 << 105);
        let check = |body: &crate::analysis::FunctionGraph, enabled: bool| {
            let old = for_graph(prior, body);
            assert!(!old.has_ssa_provenance());
            assert_eq!(for_graph_with_callees(prior, body, &NoCallees), old);
            let mut expected = *old;
            if enabled {
                expected.id |= 1 << 105;
                expected.passes = expected.passes.union(PassSet::SSA_PROVENANCE);
            }
            let chosen = for_graph(status, body);
            assert_eq!(*chosen, expected, "{} {}", body.format, body.architecture);
            assert_eq!(profile(chosen.id), Some(chosen));
            assert_eq!(chosen.has_ssa_provenance(), enabled);
            assert_eq!(for_graph(chosen, body), chosen);
            for request in [status, chosen] {
                assert_eq!(for_graph_with_callees(request, body, &NoCallees), chosen);
            }
            let fresh = for_graph(before_wrapper_struct_pointers(), body);
            let wrapped = for_graph(before_caller_structs(), body);
            let counted = for_graph(before_loop_counter_names(), body);
            let evidenced = for_graph(before_pointer_evidence(), body);
            let extended = for_graph(before_arm32_caller_widths(), body);
            let forwarded = for_graph(before_forwarded_pointers(), body);
            let latest = for_graph(before_itanium_names(), body);
            if body.architecture == "x86_64" && body.format == "elf" {
                assert_frame_declaration_layer(chosen, fresh);
                assert_wrapper_layer(fresh, wrapped);
                assert_caller_struct_layer(wrapped, counted);
                assert_loop_counter_layer(counted, evidenced);
                assert_pointer_evidence_layer(evidenced, extended);
            } else {
                assert_eq!(chosen, fresh);
                assert_eq!(fresh, wrapped);
                assert_eq!(fresh, counted);
                assert_eq!(fresh, evidenced);
                assert_eq!(fresh, extended);
            }
            assert_caller_width_layer(
                extended,
                forwarded,
                is_arm32_graph(body) && body.format == "elf",
            );
            assert_forwarded_pointer_layer(
                forwarded,
                latest,
                body.architecture == "x86_64" && body.format == "elf",
            );
            assert_eq!(
                for_graph_with_callees(before_wrapper_struct_pointers(), body, &NoCallees),
                fresh
            );
            assert_eq!(
                for_graph_with_callees(before_caller_structs(), body, &NoCallees),
                wrapped
            );
            assert_eq!(
                for_graph_with_callees(before_loop_counter_names(), body, &NoCallees),
                counted
            );
            assert_eq!(
                for_graph_with_callees(before_pointer_evidence(), body, &NoCallees),
                evidenced
            );
            assert_eq!(
                for_graph_with_callees(before_itanium_names(), body, &NoCallees),
                latest
            );
            // The cache fallback may drop site evidence alone.
            let without = profile(evidence_base_id(chosen.id)).unwrap();
            assert_eq!(without.has_ssa_provenance(), enabled);
            assert_eq!(without.id ^ evidence_base_id(old.id), chosen.id ^ old.id);
            assert_eq!(for_graph(without, body), without);
        };

        for (format, isa, enabled) in [
            ("elf", "x86_64", true),
            ("macho", "x86_64", true),
            ("pe", "x86_64", true),
            ("raw_firmware", "x86_64", false),
            ("elf", "i386", false),
            ("elf", "aarch64", true),
            ("elf", "aarch64_ilp32", true),
            ("macho", "aarch64", true),
            ("pe", "aarch64", true),
            ("raw_firmware", "aarch64", false),
        ] {
            let ret: &[u8] = if crate::aarch64::is_aarch64(isa) {
                &[0xc0, 0x03, 0x5f, 0xd6]
            } else {
                &[0xc3]
            };
            let body = graph(format, isa, 0x1000, &[(&[ret], &[])]);
            check(&body, enabled);
            // The bare PE dispatcher has neither row 83 nor literal rendering.
            let earlier = with_offsets(pe_resource_calls(), 1 << 105, 0);
            assert_eq!(
                for_graph(earlier, &body),
                for_graph(pe_resource_calls(), &body)
            );
        }
        let mut arm = graph("elf", "arm", 0x1000, &[(&[&[0x1e, 0xff, 0x2f, 0xe1]], &[])]);
        check(&arm, false);
        arm.arm_mode = Some(Arm);
        check(&arm, true);
        let mut arm = graph("elf", "arm", 0x1000, &[(&[&[0x70, 0x47]], &[])]);
        arm.arm_mode = Some(Thumb);
        check(&arm, true);
        arm.format = "raw_firmware".to_owned();
        check(&arm, false);
        arm.format = "macho".to_owned();
        arm.schema_version = crate::analysis::MACHO_ARMV7_THUMB_SCHEMA;
        check(&arm, false);
        check(&super::super::go_recovery::tests::fixture(), false);
        check(&super::super::macho_cleanup::tests::fixture(), false);
    }

    #[test]
    fn pe_x64_literal_answers_require_the_literal_pass_and_a_current_row() {
        for row in NATIVE_HIR_PROFILE..=LAST_TWIN_ROW {
            let expected = matches!(row, 39 | 69 | 73 | 74 | 81 | 82);
            assert!(!pe_x64_literal_row(row | SSA_PROVENANCE_PROFILE_OFFSET));
            let literal = row | CONSTANT_LITERALS_PROFILE_OFFSET;
            assert_eq!(pe_x64_literal_row(literal), expected, "row {row}");
            assert_eq!(
                pe_x64_literal_row(literal | SSA_PROVENANCE_PROFILE_OFFSET),
                expected,
                "row {row}"
            );
        }
    }

    // Inspect the declarations so a newly added pass is covered before it
    // has been wired into any particular dispatcher or semantic profile.
    #[test]
    fn pass_set_bits_are_unique() {
        let mut seen = std::collections::BTreeMap::new();
        let source = include_str!("profile.rs");
        let (_, implementation) = source.split_once("impl PassSet {").unwrap();
        let (implementation, _) = implementation.split_once("\n}").unwrap();
        for declaration in implementation.split("pub const ").skip(1) {
            if declaration.starts_with("fn ") {
                continue;
            }
            let (name, expression) = declaration.split_once(':').unwrap();
            let value = expression.split_once(';').unwrap().0;
            let value = value.split_whitespace().collect::<String>();
            let bit = if value == "Self=Self(1)" {
                0
            } else {
                value
                    .strip_prefix("Self=Self(1<<")
                    .and_then(|rest| rest.strip_suffix(')'))
                    .and_then(|number| number.parse::<u32>().ok())
                    .unwrap_or_else(|| panic!("expected a single bit for PassSet::{name}"))
            };
            if let Some(first) = seen.insert(bit, name) {
                panic!("PassSet bit {bit} is declared by both {first} and {name}");
            }
        }
        assert!(seen.len() >= 68, "PassSet declarations were missed");
    }

    /// Bit 59 is the Linux `exit` layer over the ARM32 integer select
    /// dispatcher. A graph selects it only when the analysis ended a path
    /// at an `exit`, `exit_group` or `rt_sigreturn` system call, so every
    /// other graph keeps the profile, the lift and the text below it.
    #[test]
    fn the_linux_exit_layer_is_bit_59_and_only_exit_graphs_select_it() {
        let before = before_linux_exit();
        let now = before_simd_conversions();
        assert_eq!(now, with_linux_exit(before));
        assert_eq!(now.id, before.id | LINUX_EXIT_PROFILE_OFFSET);
        assert_eq!(LINUX_EXIT_PROFILE_OFFSET, 1 << 59);
        assert_eq!(now.passes, before.passes.union(PassSet::LINUX_EXIT));
        assert_eq!(without_linux_exit(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(profile(before.id), Some(before));
        assert!(!before.has_linux_exit() && now.has_linux_exit());

        let exit = crate::ir::linux_exit_tests::graph(true);
        let unmarked = crate::ir::linux_exit_tests::graph(false);
        let selected = for_graph(now, &exit);
        assert!(selected.has_linux_exit());
        assert_eq!(without_linux_exit(selected), for_graph(before, &exit));
        assert_eq!(for_graph(now, &unmarked), for_graph(before, &unmarked));
        assert!(!for_graph(now, &unmarked).has_linux_exit());
        let mut macho = exit.clone();
        macho.format = "macho".to_owned();
        assert!(!for_graph(now, &macho).has_linux_exit());
    }
    use crate::decomp_store::SEMANTIC_PROFILE;

    /// The lazy offsets of the former `u32` id: every bit from 0x200000 to
    /// 0x80000000.
    const U32_LAZY_OFFSETS: ProfileId = 0xffe0_0000;

    /// The id `before_itanium_names()` served when the id was a `u32`. Saved pins, sweep
    /// keys and cache names carry it; widening the id must not move it.
    const CURRENT_U32_ID: ProfileId = 0xffff_b052;

    #[test]
    fn every_u32_id_keeps_its_profile_and_its_persisted_digits() {
        assert_eq!(LAZY_OFFSETS & 0xffff_ffff, U32_LAZY_OFFSETS);
        // The id before_itanium_names() served when the id was a u32 still names the
        // same row and the same lazy layers; the row before_itanium_names() serves has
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
            ARM32_INDIRECT_PROFILE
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

    /// The persisted form of an id through `id_serde`, as text and through
    /// a `serde_json::Value` (every MCP reply), read back by `id_serde`.
    fn id_json(id: ProfileId) -> String {
        let text = serde_json::to_string(&id_serde::Json(id)).unwrap();
        let value = serde_json::to_value(id_serde::Json(id)).unwrap();
        assert_eq!(value.to_string(), text);
        let read = |json: &str| {
            id_serde::deserialize(&mut serde_json::Deserializer::from_str(json)).unwrap()
        };
        assert_eq!(read(&text), id);
        assert_eq!(id_serde::deserialize(value).unwrap(), id);
        text
    }

    #[test]
    fn every_u64_id_keeps_its_profile_and_its_persisted_form() {
        let mut ids: Vec<ProfileId> = LEGACY.iter().map(|row| row.id).collect();
        let lazy_bits: Vec<ProfileId> = (0..64)
            .map(|bit| 1 << bit)
            .filter(|bit| LAZY_OFFSETS & bit != 0)
            .collect();
        assert!(lazy_bits.len() >= 40, "{}", lazy_bits.len());
        // The newest profile below the first layer above bit 63.
        let current_lazy = before_darwin_exit().id & LAZY_OFFSETS;
        for base in 0..=0xfff {
            for flags in 0..TWIN_COMBINATIONS as ProfileId {
                let table = base + (flags << 12);
                if twin_slot(table).is_none() {
                    continue;
                }
                ids.push(table);
                ids.push(table | (LAZY_OFFSETS & ProfileId::from(u64::MAX)));
                ids.push(table | current_lazy);
                ids.push(table | ARM64E_X1_PROFILE_OFFSET);
                ids.extend(lazy_bits.iter().map(|bit| table | bit));
            }
        }
        assert!(ids.len() > 100_000, "{}", ids.len());
        let mut top_bit = 0;
        for id in ids {
            let narrow = u64::try_from(id).expect("every former id fits in 64 bits");
            top_bit += usize::from(narrow >> 63 == 1);
            let profile_ = profile(id).unwrap_or_else(|| panic!("{id:#x}"));
            assert_eq!(profile_.id, id);
            // The manifest, the sweep key, its digest, the HIR page and
            // the cache name write the id as a `u64` wrote it.
            assert_eq!(id_json(id), serde_json::to_string(&narrow).unwrap());
            assert_eq!(format!("{id}"), format!("{narrow}"));
            // Stripping the twin offsets reads only the low 12 bits.
            let base = base_profile_id(id);
            assert!(base <= 0xfff, "{id:#x}");
        }
        assert!(top_bit > 0);
    }

    /// An id with a bit above 63 is written as a string of its digits, so
    /// it fits a `serde_json::Value`; a reader of `u64` ids refuses it; an
    /// id no layer has claimed yet names no profile; and only the one form
    /// of each id is read.
    #[test]
    fn ids_above_64_bits_have_one_string_form_that_u64_readers_refuse() {
        let wide = before_itanium_names().id;
        assert_eq!(before_x64_call_evidence().id >> 64, 4095);
        assert_eq!(before_code_addresses().id >> 64, 8191);
        assert_eq!(before_frame_pointer_loads().id >> 64, 16383);
        assert_eq!(before_exact_division().id >> 64, 32767);
        assert_eq!(before_frame_types().id >> 64, 65535);
        assert_eq!(before_spill_pointers().id >> 64, 131071);
        assert_eq!(before_float_compare_operands().id >> 64, 0x3ffff);
        assert_eq!(before_lane_loads().id >> 64, 0x7ffff);
        assert_eq!(before_operand_roles().id >> 64, 0xfffff);
        assert_eq!(before_thumb_coprocessors().id >> 64, 0x1fffff);
        assert_eq!(before_svc_registers().id >> 64, 0x3fffff);
        assert_eq!(before_return_targets().id >> 64, 0x7fffff);
        assert_eq!(before_frame_index_aliases().id >> 64, 0xffffff);
        assert_eq!(before_float_result_calls().id >> 64, 0x4ffffff);
        assert_eq!(before_pair_result_calls().id >> 64, 0xcffffff);
        assert_eq!(before_repeated_tail_jumps().id >> 64, 0x1cffffff);
        assert_eq!(before_mixed_tail_jumps().id >> 64, 68736253951 | 7 << 26);
        assert_eq!(before_forwarded_floats().id >> 64, 206175207423 | 7 << 26);
        assert_eq!(before_unwind_owners().id >> 64, 481053114367 | 7 << 26);
        assert_eq!(
            before_frame_cursors().id >> 64,
            481053114367 | (7 << 26) | (1 << 46)
        );
        assert_eq!(
            before_prototype_widths().id >> 64,
            481053114367 | (7 << 26) | (1 << 46) | (1 << 56)
        );
        assert_eq!(
            before_byte_runs().id >> 64,
            481053114367 | (7 << 26) | (1 << 46) | (3 << 56)
        );
        assert_eq!(
            before_frame_local_names().id >> 64,
            481053114367 | (7 << 26) | (1 << 46) | (7 << 56)
        );
        assert_eq!(
            before_frame_effect_operands().id >> 64,
            481053114367 | (7 << 26) | (1 << 46) | (7 << 56) | (1 << 61)
        );
        assert_eq!(
            before_spill_widths().id >> 64,
            481053114367 | (7 << 26) | (1 << 46) | (7 << 56) | (3 << 61)
        );
        assert_eq!(
            before_slot_types().id >> 64,
            481053114367 | (7 << 26) | (1 << 46) | (7 << 56) | (7 << 61)
        );
        assert_eq!(
            before_call_pointers().id >> 64,
            481053114367 | (7 << 26) | (7 << 46) | (7 << 56) | (7 << 61)
        );
        assert_eq!(
            before_byte_access().id,
            before_slot_types().id | SLOT_TYPES_PROFILE_OFFSET
        );
        assert_eq!(
            before_elf_i386_stack_words().id >> 64,
            481053114367 | (7 << 26) | (1 << 39) | (15 << 46) | (63 << 50) | (31 << 56) | (7 << 61)
        );
        let prior = before_ssa_provenance().id;
        assert_eq!(prior, before_elf_i386_stack_words().id | (1 << 104));
        let status = before_individual_frame_declarations().id;
        assert_eq!(status, prior | (1 << 105));
        let frames = before_wrapper_struct_pointers().id;
        let wrapped = before_caller_structs().id;
        assert_eq!(frames, status | (1 << 106));
        assert_eq!(wrapped, frames | (1 << 107));
        let counted = before_loop_counter_names().id;
        assert_eq!(counted, wrapped | (1 << 108));
        let evidenced = before_pointer_evidence().id;
        assert_eq!(evidenced, counted | (1 << 93));
        let extended = before_arm32_caller_widths().id;
        assert_eq!(extended, evidenced | (1 << 94));
        let forwarded = before_forwarded_pointers().id;
        assert_eq!(forwarded, extended | (1 << 95));
        let framed = before_arm32_apcs_frames().id;
        assert_eq!(framed, forwarded | (1 << 96));
        assert_eq!(wide, framed | (1 << 97));
        let returned = before_explicit_returns().id;
        assert_eq!(returned, wide | (1 << 98));
        assert_eq!(before_console().id, returned | (1 << 99));
        assert_eq!(profile(forwarded), Some(before_forwarded_pointers()));
        assert_eq!(profile(forwarded | 1 << 88), None);
        assert_eq!(id_json(forwarded), format!("\"{forwarded}\""));
        assert!(serde_json::from_str::<u64>(&id_json(forwarded)).is_err());
        assert_eq!(profile(extended), Some(before_arm32_caller_widths()));
        assert_eq!(profile(extended | 1 << 88), None);
        assert_eq!(id_json(extended), format!("\"{extended}\""));
        assert!(serde_json::from_str::<u64>(&id_json(extended)).is_err());
        assert_eq!(id_json(evidenced), format!("\"{evidenced}\""));
        assert!(serde_json::from_str::<u64>(&id_json(evidenced)).is_err());
        assert_eq!(id_json(counted), format!("\"{counted}\""));
        assert!(serde_json::from_str::<u64>(&id_json(counted)).is_err());
        assert_eq!(id_json(wrapped), format!("\"{wrapped}\""));
        assert!(serde_json::from_str::<u64>(&id_json(wrapped)).is_err());
        assert_eq!(id_json(frames), format!("\"{frames}\""));
        assert!(serde_json::from_str::<u64>(&id_json(frames)).is_err());
        assert_eq!(id_json(status), format!("\"{status}\""));
        assert!(serde_json::from_str::<u64>(&id_json(status)).is_err());
        assert_eq!(id_json(prior), format!("\"{prior}\""));
        assert!(serde_json::from_str::<u64>(&id_json(prior)).is_err());
        assert_eq!(id_json(wide), format!("\"{wide}\""));
        assert_eq!(id_json(ProfileId::MAX), format!("\"{}\"", ProfileId::MAX));
        assert_eq!(id_json(ProfileId::from(u64::MAX)), u64::MAX.to_string());
        assert_eq!(id_json(1 << 64), "\"18446744073709551616\"");
        assert!(serde_json::from_str::<u64>(&id_json(wide)).is_err());
        let read = |json: &str| {
            id_serde::deserialize(&mut serde_json::Deserializer::from_str(json)).map_err(|_| ())
        };
        for refused in [
            // A narrow id as a string, a wide id as a number.
            "\"36\"",
            "\"18446744073709551615\"",
            "18446744073709551616",
            // Not canonical digits.
            "\"018446744073709551616\"",
            "\"+18446744073709551616\"",
            "\" 18446744073709551616\"",
            "\"\"",
            "\"340282366920938463463374607431768211456\"",
            "-1",
            "36.0",
            "null",
        ] {
            assert_eq!(read(refused), Err(()), "{refused}");
        }
        assert_eq!(read("36"), Ok(36));
        assert_eq!(read(&id_json(prior)), Ok(prior));
        assert_eq!(read(&id_json(status)), Ok(status));
        assert_eq!(read(&id_json(frames)), Ok(frames));
        assert_eq!(read(&id_json(wrapped)), Ok(wrapped));
        assert_eq!(read(&id_json(wide)), Ok(wide));
        // Bit 64 is the Darwin `exit` layer, bit 65 the TCHANGE layer, bit
        // 66 the floating-point slice layer, bit 67 the layer of X1 reads
        // past a caller's branches, bit 68 the layer of calls through
        // rebased slots, bit 69 the A64 gaps layer, bit 70 the layer of
        // tail jumps through loaded pointers, bit 71 the landing pad layer,
        // bit 72 the layer of callers' later calls and overwrites of X1,
        // bit 73 the guarded clamp layer and bit 74 the SIMD conversion
        // layer. Bit 75 covers full stack stores and bit 76 adds x86-64
        // call evidence. Bits 77 to 79 cover named code addresses, frame
        // pointer reloads and exact AArch64 division. Bit 80 names frame
        // locals by RBP displacement and bit 81 infers spilled pointers.
        // Bit 82 orders the operands of an AArch64 floating-point
        // comparison.
        // Bit 83 keeps vector lane loads before later memory writes.
        // Bit 84 prints ARM effect operands by role.
        // Bit 85 lifts Thumb coprocessor words as what they are.
        // Bit 86 shows the registers an ARM32 supervisor call may read.
        // Bit 87 shows a return through another value as an indirect jump.
        // Bit 88 is never defined (the tests probe it as an id without a
        // profile), and bit 89 is reserved and unused.
        // Bits 97, 98 and 99 are assigned: bit 97 lifts the APCS frames and
        // profiling calls of ARM32 ELF code, bit 98 prints Itanium C++ names
        // decoded in full on ELF x86-64, and bit 99 states the return
        // register at every return of a function declared with a result, on
        // ARM32 ELF and ELF AArch64.
        // Bit 95 types ARM32 parameters from their callers' extensions.
        // Bit 96 types ELF x86-64 parameters across forwarding calls.
        // Bit 90: A frame address plus an index may reach any byte of the frame.
        // Bit 91: A result register that reaches a later call may be its argument.
        // Bit 92: RDX that reaches a later call may be its third argument.
        // Bit 100 covers a function's later
        // tail jumps, bit 101 its indirect tail jumps beside a direct one
        // and bit 102 the floating-point argument registers a tail call
        // passes on. Bit 120 follows byte cursors in x86-64 frames.
        // Bit 103 forwards fixed ELF arguments to a named PLT target.
        // Bit 104 names incoming i386 stack words in ELF leaves.
        // Bit 105 records uncertainty about mixed parameters and literal answers for replay.
        // Bit 106 declares ELF x86-64 frame slots individually.
        // Bit 107 keeps built-in structure pointers in callee signatures.
        // Bit 108 types ELF x86-64 parameters from structure call evidence.
        // Bit 93 names the counters of ELF x86-64 counting loops.
        // Bit 94 types pointers from comparisons and wrapped formats.
        // Bit 121 reads argument widths from fixed x86-64 prototypes.
        // Bit 122 recovers ARM32 pointers to consecutive bytes.
        // Bit 123 follows pointer arguments across x86-64 calls.
        // Bits 125 and 126 name and declare x86-64 frame locals.
        // Bit 127 reads x86-64 argument widths from entry spills.
        // Bit 111 gives a frame slot the prototype type of its values and
        // bit 112 a byte pointer the type of its accesses.
        // Bit 113 infers a pointer to a byte-string slot.
        // Bit 114 declares and names the stack arguments of PE i386 and
        // ARM32 functions. Bit 115 names x86-64 and PE i386 frame objects
        // after the structure known prototypes take.
        // Bit 118 renders scalar floats and bit 119 excludes self-zeroed PE arguments.
        assert_eq!(profile(prior), Some(before_ssa_provenance()));
        assert_eq!(profile(prior | 1 << 88), None);
        assert_eq!(
            profile(status),
            Some(before_individual_frame_declarations())
        );
        assert_eq!(profile(status | 1 << 88), None);
        assert_eq!(profile(frames), Some(before_wrapper_struct_pointers()));
        assert_eq!(profile(wrapped), Some(before_caller_structs()));
        assert_eq!(profile(wrapped | 1 << 88), None);
        assert_eq!(profile(frames | 1 << 88), None);
        assert_eq!(profile(counted), Some(before_loop_counter_names()));
        assert_eq!(profile(counted | 1 << 88), None);
        assert_eq!(profile(evidenced), Some(before_pointer_evidence()));
        assert_eq!(profile(evidenced | 1 << 88), None);
        assert_eq!(profile(wide), Some(before_itanium_names()));
        assert_eq!(profile(wide | 1 << 88), None);
        assert_eq!(profile(1 << 88 | NATIVE_HIR_PROFILE), None);
    }

    /// Bit 64, the first above the former `u64` id, is the Darwin `exit`
    /// layer over the arm64e.x1 dispatcher. A graph selects it only when
    /// the analysis ended a path at an `exit` call, so every other graph
    /// keeps the profile, the lift and the text below it.
    #[test]
    fn the_darwin_exit_layer_is_bit_64_and_only_exit_graphs_select_it() {
        let before = before_darwin_exit();
        let now = before_tindex_changes();
        assert_eq!(now, with_darwin_exit(before));
        assert_eq!(now.id, before.id | DARWIN_EXIT_PROFILE_OFFSET);
        assert_eq!(DARWIN_EXIT_PROFILE_OFFSET, 1 << 64);
        assert_eq!(now.passes, before.passes.union(PassSet::DARWIN_EXIT));
        assert_eq!(without_darwin_exit(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert!(u64::try_from(before.id).is_ok() && u64::try_from(now.id).is_err());

        let exit = crate::ir::darwin_exit_tests::graph(true);
        let unmarked = crate::ir::darwin_exit_tests::graph(false);
        let selected = for_graph(now, &exit);
        assert!(selected.has_darwin_exit());
        assert_eq!(without_darwin_exit(selected), for_graph(before, &exit));
        assert_eq!(for_graph(now, &unmarked), for_graph(before, &unmarked));
        assert!(!for_graph(now, &unmarked).has_darwin_exit());
        let mut elf = exit.clone();
        elf.format = "elf".to_owned();
        assert!(!for_graph(now, &elf).has_darwin_exit());
        // The TCHANGE layer above it selects neither graph.
        assert_eq!(
            for_graph(before_ssa_provenance(), &exit),
            with_aarch64_call_arguments(with_slot_layers(with_tail_jumps(with_arm_operands(
                with_expressions(selected)
            ))))
        );
        assert_eq!(
            for_graph(before_ssa_provenance(), &unmarked),
            with_aarch64_call_arguments(with_slot_layers(with_tail_jumps(with_arm_operands(
                with_expressions(for_graph(before, &unmarked))
            ))))
        );
        for graph in [&exit, &unmarked] {
            let prior = for_graph(before_ssa_provenance(), graph);
            assert_eq!(base_profile_id(prior.id), SYSTEM_FLOAT_VALUES_PROFILE);
            assert_status_layer(prior, for_graph(before_itanium_names(), graph));
        }
    }

    /// Bit 65 is the TCHANGE layer over the Darwin `exit` layer. A graph
    /// selects it only when the analysis continued after a TCHANGEF or
    /// TCHANGEB, so every other graph keeps the profile, the lift and the
    /// text below it; the selected lift reads and writes TIndex where the
    /// one below is opaque.
    #[test]
    fn the_tindex_changes_layer_is_bit_65_and_only_graphs_that_continue_select_it() {
        let before = before_tindex_changes();
        let now = before_float_slices();
        assert_eq!(now, with_tindex_changes(before));
        assert_eq!(now.id, before.id | TINDEX_CHANGES_PROFILE_OFFSET);
        assert_eq!(TINDEX_CHANGES_PROFILE_OFFSET, 1 << 65);
        assert_eq!(now.passes, before.passes.union(PassSet::TINDEX_CHANGES));
        assert_eq!(without_tindex_changes(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert!(!before.has_tindex_changes() && now.has_tindex_changes());

        let continued = crate::ir::tindex_changes_tests::graph("next", "macho");
        let ended = crate::ir::tindex_changes_tests::graph("opaque", "macho");
        let selected = for_graph(now, &continued);
        assert!(selected.has_tindex_changes());
        assert_eq!(
            without_tindex_changes(selected),
            for_graph(before, &continued)
        );
        assert_eq!(for_graph(now, &ended), for_graph(before, &ended));
        assert!(!for_graph(now, &ended).has_tindex_changes());
        let elf = crate::ir::tindex_changes_tests::graph("next", "elf");
        assert!(!for_graph(now, &elf).has_tindex_changes());

        let status = |profile: &SemanticProfile, graph| {
            crate::ir::lift_function_for_profile(graph, profile).blocks[0].instructions[1].status
        };
        assert_eq!(status(selected, &continued), crate::ir::LiftStatus::Exact);
        assert_eq!(
            status(for_graph(before, &continued), &continued),
            crate::ir::LiftStatus::Opaque
        );
        assert_eq!(status(now, &ended), crate::ir::LiftStatus::Opaque);
    }

    #[test]
    fn x1_selection_matches_individual_layers_in_every_combination() {
        let base = with_offsets(before_itanium_names(), 0, X1_LAYERS);
        let callees = crate::decompile::calls::NoCallees;
        // mov x1, #7, a floating conditional compare, and nop.
        for word in [0xd280_00e1, 0x1e62_7408, 0xd503_201f] {
            let graph = crate::ir::arm64e_x1_tests::graph(word, 0x1000, "next");
            for flags in 0..8 {
                let apply = |mut row| {
                    if flags & 1 != 0 {
                        row = with_x1_past_branches_for_graph(row, &graph);
                    }
                    if flags & 2 != 0 {
                        row = with_a64_gaps_for_graph(row, &graph);
                    }
                    if flags & 4 != 0 {
                        row = with_call_reads_for_graph(row, &graph);
                    }
                    row
                };
                let mut requested = base;
                if flags & 1 != 0 {
                    requested = with_x1_past_branches(requested);
                }
                if flags & 2 != 0 {
                    requested = with_a64_gaps(requested);
                }
                if flags & 4 != 0 {
                    requested = with_call_reads(requested);
                }
                assert_eq!(for_graph(requested, &graph), apply(for_graph(base, &graph)));
                assert_eq!(
                    for_graph_with_callees(requested, &graph, &callees),
                    apply(for_graph_with_callees(base, &graph, &callees))
                );
            }
        }
    }

    #[test]
    fn every_twin_slot_matches_the_eager_table() {
        for combination in 0..TWIN_COMBINATIONS {
            let rows = twins(combination);
            assert!(std::ptr::eq(rows, twins(combination)));
            for (index, row) in rows.iter().enumerate() {
                let flags = (combination as ProfileId) << 12;
                assert_eq!(*row, twin_row(twin_base(index), flags));
            }
        }
    }

    #[test]
    fn a_layer_above_32_bits_is_a_twin_like_the_layers_below() {
        // The callee-types layer is the first above the former `u32` id.
        let current = before_callee_types();
        let probe = with_callee_types(current);
        assert_eq!(probe, before_array_types());
        assert_eq!(
            before_mba_carry_add(),
            with_unoptimized_switches(with_source_returns(with_source_structure(with_valid_c(
                with_pair_results(with_mba_add(with_use_types(with_return_types(with_names(
                    with_cast_types(with_array_types(probe))
                )))))
            ))))
        );
        assert_eq!(
            before_explicit_operands(),
            with_loads_read_once(with_mba_carry_add(before_mba_carry_add()))
        );
        assert_eq!(
            before_called_starts(),
            with_explicit_operands(before_explicit_operands())
        );
        assert_eq!(
            before_entry_spill_types(),
            with_called_starts(before_called_starts())
        );
        assert_eq!(
            before_source_expressions(),
            with_entry_spill_types(before_entry_spill_types())
        );
        assert_eq!(
            before_unwind_parts(),
            with_source_expressions(before_source_expressions())
        );
        assert_eq!(
            before_call_boundaries(),
            with_unwind_parts(before_unwind_parts())
        );
        assert_eq!(
            before_current_signature_reads(),
            with_call_boundaries(before_call_boundaries())
        );
        assert_eq!(
            before_floats_and_saves(),
            with_current_signature_reads(before_current_signature_reads())
        );
        assert_eq!(
            before_source_conditions(),
            with_floats_and_saves(before_floats_and_saves())
        );
        assert_eq!(
            before_same_callee_answers(),
            with_source_conditions(before_source_conditions())
        );
        assert_eq!(
            before_arm32_tail_entries(),
            with_same_callee_answers(before_same_callee_answers())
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
        // Bit 63, the last bit of the id, is the arm64e.x1 layer.
        assert_eq!(
            profile(current.id | ARM64E_X1_PROFILE_OFFSET),
            Some(with_arm64e_x1(current))
        );
        assert!(super::current().has_arm64e_x1());
        // A bit of the id that is no layer is not a profile.
        for bit in 32..64 {
            if TWIN_OFFSETS & (1 << bit) == 0 {
                assert_eq!(profile(current.id | (1 << bit)), None, "bit {bit}");
                assert_eq!(profile(super::current().id | (1 << bit)), None);
            }
        }
        assert_eq!(profile(1 << 32), None);
        assert_eq!(profile(1 << 33), None);
        assert_eq!(profile(1 << 34), None);
        assert_eq!(profile(1 << 35), None);
        assert_eq!(profile(1 << 36), None);
        assert_eq!(profile(1 << 37), None);
        assert_eq!(profile(1 << 38), None);
        assert_eq!(profile(1 << 39), None);
        assert_eq!(profile(1 << 40), None);
        assert_eq!(profile(1 << 41), None);
        assert_eq!(profile(1 << 42), None);
        assert_eq!(profile(1 << 43), None);
        assert_eq!(profile(1 << 44), None);
        assert_eq!(profile(1 << 45), None);
        assert_eq!(profile(1 << 46), None);
        assert_eq!(profile(1 << 47), None);
        assert_eq!(profile(1 << 48), None);
        assert_eq!(profile(1 << 49), None);
        assert_eq!(profile(1 << 50), None);
        assert_eq!(profile(1 << 51), None);
        assert_eq!(profile(1 << 52), None);
        assert_eq!(profile(1 << 53), None);
        assert_eq!(profile(1 << 55), None);
        assert_eq!(profile(1 << 54), None);
        assert_eq!(profile(1 << 56), None);
        assert_eq!(profile(1 << 57), None);
    }

    #[test]
    fn the_arm64e_x1_layer_is_bit_63_over_the_newest_dispatcher() {
        let before = before_arm64e_x1();
        let now = before_darwin_exit();
        assert_eq!(now, with_arm64e_x1(before));
        assert_eq!(now.id, before.id | ARM64E_X1_PROFILE_OFFSET);
        assert_eq!(now.passes, before.passes.union(PassSet::ARM64E_X1));
        assert_eq!(
            (now.ir_schema, now.ssa_schema, now.decompilation_schema),
            (
                before.ir_schema,
                before.ssa_schema,
                before.decompilation_schema
            )
        );
        assert_eq!(without_arm64e_x1(now), before);
        assert_eq!(profile(now.id), Some(now));
        // It is the last bit of the former `u64` id.
        assert_eq!(ARM64E_X1_PROFILE_OFFSET, 1 << 63);
        assert_eq!(u64::try_from(now.id).map(|id| id.leading_zeros()), Ok(0));
        // A graph selects it only for a word the lift without it leaves
        // opaque: smax x10, x9, x10 does, add x0, x1, x8 does not.
        let x1 = crate::ir::arm64e_x1_tests::graph(0x9aca_612a, 0x1000, "next");
        let plain = crate::ir::arm64e_x1_tests::graph(0x8b08_0020, 0x1000, "next");
        let selected = for_graph(now, &x1);
        assert!(selected.has_arm64e_x1());
        assert_eq!(without_arm64e_x1(selected), for_graph(before, &x1));
        assert_eq!(for_graph(now, &plain), for_graph(before, &plain));
        assert!(!for_graph(now, &plain).has_arm64e_x1());
        assert_eq!(with_arm64e_x1_for_graph(before, &plain), before);
        let mut elf = x1.clone();
        elf.format = "elf".to_owned();
        assert!(!for_graph(now, &elf).has_arm64e_x1());
    }

    #[test]
    fn the_names_layer_is_bit_35_over_cast_types() {
        let before = before_names();
        let now = with_names(before);
        assert_eq!(now, before_return_types());
        assert_eq!(
            before_mba_carry_add(),
            with_unoptimized_switches(with_source_returns(with_source_structure(with_valid_c(
                with_pair_results(with_mba_add(with_use_types(with_return_types(now))))
            ))))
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
        assert_eq!(before_pair_results(), with_mba_add(with_use_types(now)));
        assert_eq!(
            before_valid_c(),
            with_pair_results(with_mba_add(with_use_types(now)))
        );
        assert_eq!(
            before_source_structure(),
            with_valid_c(with_pair_results(with_mba_add(with_use_types(now))))
        );
        assert_eq!(
            before_source_returns(),
            with_source_structure(with_valid_c(with_pair_results(with_mba_add(
                with_use_types(now)
            ))))
        );
        assert_eq!(
            before_unoptimized_switches(),
            with_source_returns(with_source_structure(with_valid_c(with_pair_results(
                with_mba_add(with_use_types(now))
            ))))
        );
        assert_eq!(
            before_mba_carry_add(),
            with_unoptimized_switches(with_source_returns(with_source_structure(with_valid_c(
                with_pair_results(with_mba_add(with_use_types(now)))
            ))))
        );
        assert_eq!(
            before_explicit_operands(),
            with_loads_read_once(with_mba_carry_add(with_unoptimized_switches(
                with_source_returns(with_source_structure(with_valid_c(with_pair_results(
                    with_mba_add(with_use_types(now))
                ))))
            )))
        );
        assert_eq!(
            before_called_starts(),
            with_explicit_operands(before_explicit_operands())
        );
        assert_eq!(
            before_entry_spill_types(),
            with_called_starts(before_called_starts())
        );
        assert_eq!(
            before_source_expressions(),
            with_entry_spill_types(before_entry_spill_types())
        );
        assert_eq!(
            before_unwind_parts(),
            with_source_expressions(before_source_expressions())
        );
        assert_eq!(
            before_call_boundaries(),
            with_unwind_parts(before_unwind_parts())
        );
        assert_eq!(
            before_current_signature_reads(),
            with_call_boundaries(before_call_boundaries())
        );
        assert_eq!(
            before_floats_and_saves(),
            with_current_signature_reads(before_current_signature_reads())
        );
        assert_eq!(
            before_source_conditions(),
            with_floats_and_saves(before_floats_and_saves())
        );
        assert_eq!(
            before_same_callee_answers(),
            with_source_conditions(before_source_conditions())
        );
        assert_eq!(
            before_arm32_tail_entries(),
            with_same_callee_answers(before_same_callee_answers())
        );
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
            before_mba_carry_add(),
            with_unoptimized_switches(with_source_returns(with_source_structure(with_valid_c(
                with_pair_results(with_mba_add(with_use_types(with_return_types(with_names(
                    now
                )))))
            ))))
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
            assert_eq!(row.id, ProfileId::from(ir_schema) + 3);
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
        assert_eq!(
            base_profile_id(before_itanium_names().id),
            ARM32_INDIRECT_PROFILE
        );
        assert!(
            before_itanium_names().is_readable() && before_itanium_names().has_call_site_evidence()
        );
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
        assert_eq!(
            before_itanium_names().ir_schema,
            ARM32_INDIRECT_IR_SCHEMA_VERSION
        );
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
            .chain(std::iter::once(arm32_indirect()))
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
            before_ssa_provenance().id,
            ELF_I386_STACK_WORDS_PROFILE_OFFSET
                + PLT_ARGUMENTS_PROFILE_OFFSET
                + STRING_SLOTS_PROFILE_OFFSET
                + PE_ZEROED_ARGUMENTS_PROFILE_OFFSET
                + SCALAR_FLOATS_PROFILE_OFFSET
                + ARM_CALL_ARGUMENT_OFFSETS
                + NAMED_OBJECTS_PROFILE_OFFSET
                + ARGUMENT_SLOTS_PROFILE_OFFSET
                + CALL_WIDTHS_PROFILE_OFFSET
                + POINTER_USES_PROFILE_OFFSET
                + SPILL_WIDTHS_PROFILE_OFFSET
                + FRAME_EFFECT_OPERANDS_PROFILE_OFFSET
                + FRAME_LOCAL_NAMES_PROFILE_OFFSET
                + BYTE_ACCESS_PROFILE_OFFSET
                + SLOT_TYPES_PROFILE_OFFSET
                + BYTE_RUNS_PROFILE_OFFSET
                + PROTOTYPE_WIDTHS_PROFILE_OFFSET
                + FRAME_CURSORS_PROFILE_OFFSET
                + UNWIND_OWNERS_PROFILE_OFFSET
                + FORWARDED_FLOATS_PROFILE_OFFSET
                + MIXED_TAIL_JUMPS_PROFILE_OFFSET
                + REPEATED_TAIL_JUMPS_PROFILE_OFFSET
                + PAIR_RESULT_CALLS_PROFILE_OFFSET
                + FLOAT_RESULT_CALLS_PROFILE_OFFSET
                + FRAME_INDEX_ALIASES_PROFILE_OFFSET
                + RETURN_TARGETS_PROFILE_OFFSET
                + SVC_REGISTERS_PROFILE_OFFSET
                + THUMB_COPROCESSORS_PROFILE_OFFSET
                + OPERAND_ROLES_PROFILE_OFFSET
                + LANE_LOADS_PROFILE_OFFSET
                + FLOAT_COMPARE_OPERANDS_PROFILE_OFFSET
                + SPILL_POINTERS_PROFILE_OFFSET
                + FRAME_TYPES_PROFILE_OFFSET
                + EXACT_DIVISION_PROFILE_OFFSET
                + FRAME_POINTER_LOADS_PROFILE_OFFSET
                + CODE_ADDRESSES_PROFILE_OFFSET
                + X64_CALL_EVIDENCE_PROFILE_OFFSET
                + STACK_STORE_COVERAGE_PROFILE_OFFSET
                + SIMD_CONVERSIONS_PROFILE_OFFSET
                + LINUX_EXIT_PROFILE_OFFSET
                + ARM_SUBTRACT_ZERO_SELECTS_PROFILE_OFFSET
                + GUARDED_CLAMPS_PROFILE_OFFSET
                + CALL_READS_PROFILE_OFFSET
                + LANDING_PADS_PROFILE_OFFSET
                + TAIL_POINTERS_PROFILE_OFFSET
                + A64_GAPS_PROFILE_OFFSET
                + SLOT_CALLS_PROFILE_OFFSET
                + X1_PAST_BRANCHES_PROFILE_OFFSET
                + FLOAT_SLICES_PROFILE_OFFSET
                + TINDEX_CHANGES_PROFILE_OFFSET
                + DARWIN_EXIT_PROFILE_OFFSET
                + ARM64E_X1_PROFILE_OFFSET
                + ARM_PREDICATED_SELECTS_PROFILE_OFFSET
                + LEAVEW_PROFILE_OFFSET
                + ARM_SHARED_VOID_EXIT_PROFILE_OFFSET
                + ARM32_TAIL_ENTRIES_PROFILE_OFFSET
                + SAME_CALLEE_ANSWERS_PROFILE_OFFSET
                + SOURCE_CONDITIONS_PROFILE_OFFSET
                + FLOATS_AND_SAVES_PROFILE_OFFSET
                + CURRENT_SIGNATURE_READS_PROFILE_OFFSET
                + CALL_BOUNDARIES_PROFILE_OFFSET
                + UNWIND_PARTS_PROFILE_OFFSET
                + SOURCE_EXPRESSIONS_PROFILE_OFFSET
                + ENTRY_SPILL_TYPES_PROFILE_OFFSET
                + CALLED_STARTS_PROFILE_OFFSET
                + EXPLICIT_OPERANDS_PROFILE_OFFSET
                + LOADS_READ_ONCE_PROFILE_OFFSET
                + MBA_CARRY_ADD_PROFILE_OFFSET
                + UNOPTIMIZED_SWITCHES_PROFILE_OFFSET
                + SOURCE_RETURNS_PROFILE_OFFSET
                + SOURCE_STRUCTURE_PROFILE_OFFSET
                + VALID_C_PROFILE_OFFSET
                + PAIR_RESULTS_PROFILE_OFFSET
                + MBA_ADD_PROFILE_OFFSET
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
        let status = before_individual_frame_declarations();
        assert_status_layer(before_ssa_provenance(), status);
        assert_frame_declaration_layer(status, before_wrapper_struct_pointers());
        assert_wrapper_layer(before_wrapper_struct_pointers(), before_caller_structs());
        assert_caller_struct_layer(before_caller_structs(), before_loop_counter_names());
        assert_loop_counter_layer(before_loop_counter_names(), before_pointer_evidence());
        assert_pointer_evidence_layer(before_pointer_evidence(), before_arm32_caller_widths());
        assert_caller_width_layer(
            before_arm32_caller_widths(),
            before_forwarded_pointers(),
            true,
        );
        assert_forwarded_pointer_layer(
            before_forwarded_pointers(),
            before_arm32_apcs_frames(),
            true,
        );
        assert_apcs_frame_layer(before_arm32_apcs_frames(), before_itanium_names(), true);
        assert_eq!(
            before_explicit_returns().id,
            before_itanium_names().id | ITANIUM_NAMES_PROFILE_OFFSET
        );
        assert_eq!(
            before_explicit_returns().passes,
            before_itanium_names().passes.union(PassSet::ITANIUM_NAMES)
        );
        assert_explicit_return_layer(before_explicit_returns(), before_console(), true);
        assert!(before_itanium_names().has_qualified_abi_header());
        assert!(before_itanium_names().has_objc_arc_contracts());
        assert!(before_itanium_names().has_terminal_noreturn_abi());
        assert!(before_itanium_names().has_explicit_call_arguments());
        assert!(before_itanium_names().has_precise_noreturn());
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
            .chain(twins(1)[..NATIVE.len() + 1].iter())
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
        add.bytes = crate::analysis::RecordBytes::from_hex("1F1C00B1").unwrap(); // cmn x0, #7 (ADDS XZR, X0, #7)
        add.flow = "next".into();
        add.text = "unrelated disassembly".to_owned();
        let mut cond = add.clone();
        cond.address += 4;
        cond.bytes = crate::analysis::RecordBytes::from_hex("20b18a9a").unwrap(); // csel x0, x9, x10, lt

        for request in [
            before_itanium_names(),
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
            last.bytes = crate::analysis::RecordBytes::from_hex("0b000054").unwrap(); // b.lt with an immediate target
            assert_eq!(for_graph(request, &graph), selected);
            graph.blocks[0].instructions.last_mut().unwrap().flow = "invalid".into();
            assert_eq!(for_graph(request, &graph), old);
            let last = graph.blocks[0].instructions.last_mut().unwrap();
            last.flow = "next".into();
            last.bytes = crate::analysis::RecordBytes::from_hex("20218a9a").unwrap(); // csel x0, x9, x10, hs
            assert_eq!(for_graph(request, &graph), old);
            graph.blocks[0].instructions.last_mut().unwrap().bytes =
                crate::analysis::RecordBytes::from_hex("b18a9a").unwrap();
            assert_eq!(for_graph(request, &graph), old);
            *graph.blocks[0].instructions.last_mut().unwrap() = cond.clone();
            graph.architecture = "x86_64".to_owned();
            assert_eq!(for_graph(request, &graph), for_graph(prior, &graph));
            graph.architecture = "aarch64".to_owned();
            graph.blocks[0].instructions.pop();
            // A twin whose base is a dispatcher is re-evaluated from the
            // graph: without the original condition bytes the signed-add
            // pass is dropped (row 83's selection, which before_itanium_names() names).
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
        instructions[0].bytes = crate::analysis::RecordBytes::from_hex("C5F97EC0").unwrap();
        instructions[0].flow = "next".into();
        instructions[0].text = "unrelated disassembly".to_owned();
        assert_eq!(
            for_graph(before_readable(), &graph),
            with_call_site_evidence(x86_vex_extract())
        );
        assert_eq!(for_graph(pre_ppu_condition(), &graph), native());

        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("c5f97e00").unwrap(); // memory destination
        assert_eq!(
            for_graph(before_readable(), &graph),
            with_call_site_evidence(native())
        );
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("c5f97ec0").unwrap();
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
        instructions[0].bytes = crate::analysis::RecordBytes::from_hex("E800000000").unwrap(); // call rel32
        instructions[0].flow = "call".into();
        graph.blocks[0].successors.clear();

        let row = x86_carried_load();
        assert_eq!(row.id, 75);
        assert_eq!(row.ir_schema, 48);
        assert!(row.carries_registers_through_loads());
        assert!(row.reports_unrendered_xmm_results());
        assert_eq!(profile(75), Some(row));
        assert!(graph_has_pe_x64_call(&graph));
        let prior = for_graph(before_ssa_provenance(), &graph);
        assert!(prior.has_pe_zeroed_arguments());
        assert_eq!(
            prior,
            with_pe_zeroed_arguments(for_graph(before_pe_zeroed_arguments(), &graph))
        );
        let selected = for_graph(before_itanium_names(), &graph);
        assert_status_layer(prior, selected);
        assert!(selected.has_pe_zeroed_arguments());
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
            base_profile_id(for_graph_with_callees(before_itanium_names(), &graph, &callees).id),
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
        leaf.blocks[0].instructions[0].flow = "next".into();
        assert!(!graph_has_pe_x64_call(&leaf));
        let selected = for_graph(before_itanium_names(), &leaf);
        assert_eq!(base_profile_id(selected.id), MIPS_O32_PROFILE);
        assert!(!selected.has_pe_zeroed_arguments());
        assert_status_layer(for_graph(before_ssa_provenance(), &leaf), selected);
        assert_eq!(for_graph(x86_carried_load(), &leaf), native());
        let mut elf = graph.clone();
        elf.format = "elf".to_owned();
        assert!(!graph_has_pe_x64_call(&elf));
        assert!(!for_graph(before_itanium_names(), &elf).has_pe_zeroed_arguments());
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
        instructions[0].flow = "next".into();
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
            graph.blocks[0].instructions[0].bytes =
                crate::analysis::RecordBytes::from_hex(bytes).unwrap();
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
            let chosen = for_graph(before_itanium_names(), &graph);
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
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("f20f2ac1").unwrap();
        graph.format = "elf".to_owned();
        assert_eq!(for_graph(row, &graph), native());
        assert!(!for_graph(before_itanium_names(), &graph).renders_xmm_values());
    }

    #[test]
    fn constant_literal_twins_select_like_their_base_and_keep_its_bytes() {
        let earlier = before_constant_literals();
        let literal = before_library_types();
        assert!(!earlier.renders_constant_literals());
        assert!(
            literal.renders_constant_literals()
                && before_itanium_names().renders_constant_literals()
        );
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
            // The mixed Boolean-arithmetic twin of that.
            let mba = for_graph(before_pair_results(), &graph);
            assert_eq!(mba, with_mba_add(uses));
            assert!(mba.has_mba_add() && !uses.has_mba_add());
            assert_eq!(profile(mba.id), Some(mba));
            // The pair-results twin of that.
            let pairs = for_graph(before_valid_c(), &graph);
            assert_eq!(pairs, with_pair_results(mba));
            assert!(pairs.has_pair_results() && !mba.has_pair_results());
            assert_eq!(profile(pairs.id), Some(pairs));
            // The valid-C twin of that.
            let valid = for_graph(before_source_structure(), &graph);
            assert_eq!(valid, with_valid_c(pairs));
            assert!(valid.has_valid_c() && !pairs.has_valid_c());
            assert_eq!(profile(valid.id), Some(valid));
            // The source-structure twin of that.
            let structure = for_graph(before_source_returns(), &graph);
            assert_eq!(structure, with_source_structure(valid));
            assert!(structure.has_source_structure() && !valid.has_source_structure());
            assert_eq!(profile(structure.id), Some(structure));
            // The source-returns twin of that.
            let returns = for_graph(before_unoptimized_switches(), &graph);
            assert_eq!(returns, with_source_returns(structure));
            assert!(returns.has_source_returns() && !structure.has_source_returns());
            assert_eq!(profile(returns.id), Some(returns));
            // The unoptimized-switches twin of that.
            let switches = for_graph(before_mba_carry_add(), &graph);
            assert_eq!(switches, with_unoptimized_switches(returns));
            assert!(switches.has_unoptimized_switches() && !returns.has_unoptimized_switches());
            assert_eq!(profile(switches.id), Some(switches));
            // The XOR-and-carry addition twin of that.
            let carry = for_graph(before_loads_read_once(), &graph);
            assert_eq!(carry, with_mba_carry_add(switches));
            assert!(carry.has_mba_carry_add() && !switches.has_mba_carry_add());
            assert_eq!(profile(carry.id), Some(carry));
            // The loads-read-once twin of that.
            let read_once = for_graph(before_explicit_operands(), &graph);
            assert_eq!(read_once, with_loads_read_once(carry));
            assert!(read_once.has_loads_read_once() && !carry.has_loads_read_once());
            assert_eq!(profile(read_once.id), Some(read_once));
            // The explicit-operands twin of that.
            let operands = for_graph(before_called_starts(), &graph);
            assert_eq!(operands, with_explicit_operands(read_once));
            assert!(operands.has_explicit_operands() && !read_once.has_explicit_operands());
            assert_eq!(profile(operands.id), Some(operands));
            // The called-starts twin of that.
            let called = for_graph(before_entry_spill_types(), &graph);
            assert_eq!(called, with_called_starts(operands));
            assert!(called.has_called_starts() && !operands.has_called_starts());
            assert_eq!(profile(called.id), Some(called));
            // The entry-spill-types twin of that.
            let spills = for_graph(before_source_expressions(), &graph);
            assert_eq!(spills, with_entry_spill_types(called));
            assert!(spills.has_entry_spill_types() && !called.has_entry_spill_types());
            assert_eq!(profile(spills.id), Some(spills));
            // The source-expressions twin of that.
            let expressions = for_graph(before_unwind_parts(), &graph);
            assert_eq!(expressions, with_source_expressions(spills));
            assert!(expressions.has_source_expressions() && !spills.has_source_expressions());
            assert_eq!(profile(expressions.id), Some(expressions));
            // The unwind-parts twin of that.
            let unwind = for_graph(before_call_boundaries(), &graph);
            assert_eq!(unwind, with_unwind_parts(expressions));
            assert!(unwind.has_unwind_parts() && !expressions.has_unwind_parts());
            assert_eq!(profile(unwind.id), Some(unwind));
            // The call-boundaries twin of that.
            let boundaries = for_graph(before_current_signature_reads(), &graph);
            assert_eq!(boundaries, with_call_boundaries(unwind));
            assert!(boundaries.has_call_boundaries() && !unwind.has_call_boundaries());
            assert_eq!(profile(boundaries.id), Some(boundaries));
            // The current-signature-reads twin of that.
            let reads = for_graph(before_floats_and_saves(), &graph);
            assert_eq!(reads, with_current_signature_reads(boundaries));
            assert!(
                reads.has_current_signature_reads() && !boundaries.has_current_signature_reads()
            );
            assert_eq!(profile(reads.id), Some(reads));
            // The floats-and-saves twin of that.
            let floats = for_graph(before_source_conditions(), &graph);
            assert_eq!(floats, with_floats_and_saves(reads));
            assert!(floats.has_floats_and_saves() && !reads.has_floats_and_saves());
            assert_eq!(profile(floats.id), Some(floats));
            // The source-conditions twin of that.
            let conditions = for_graph(before_same_callee_answers(), &graph);
            assert_eq!(conditions, with_source_conditions(floats));
            assert!(conditions.has_source_conditions() && !floats.has_source_conditions());
            assert_eq!(profile(conditions.id), Some(conditions));
            let same = for_graph(before_arm32_tail_entries(), &graph);
            assert_eq!(same, with_same_callee_answers(conditions));
            assert!(same.has_same_callee_answers() && !conditions.has_same_callee_answers());
            let now = for_graph(before_x64_call_evidence(), &graph);
            let tail = with_arm32_tail_entries(same);
            assert_eq!(for_graph(before_arm_shared_void_exit(), &graph), tail);
            let shared = with_arm_shared_void_exit_for_graph(tail, &graph);
            let predicated = with_arm_predicated_selects_for_graph(shared, &graph);
            assert_eq!(
                now,
                with_arm_subtract_zero_selects_for_graph(predicated, &graph)
            );
            assert_eq!(
                now.has_arm_subtract_zero_selects(),
                predicated.has_arm_predicated_selects()
            );
            assert_eq!(now.has_arm_shared_void_exit(), is_arm32_graph(&graph));
            assert!(now.has_arm32_tail_entries() && !same.has_arm32_tail_entries());
            assert_eq!(profile(now.id), Some(now));
            let replay = for_graph(before_frame_types(), &graph);
            assert_eq!(
                replay,
                with_expressions(with_x64_call_evidence_for_graph(now, &graph))
            );
            assert!(!replay.has_frame_types() && !replay.has_spill_pointers());
            let prior = for_graph(before_ssa_provenance(), &graph);
            let latest = for_graph(before_itanium_names(), &graph);
            if format == "pe" {
                assert_eq!(base_profile_id(prior.id), MIPS_O32_PROFILE);
            } else {
                assert_eq!(base_profile_id(prior.id), SYSTEM_FLOAT_VALUES_PROFILE);
            }
            let status = for_graph(before_individual_frame_declarations(), &graph);
            assert_status_layer(prior, status);
            let frames = for_graph(before_wrapper_struct_pointers(), &graph);
            let wrapped = for_graph(before_caller_structs(), &graph);
            let counted = for_graph(before_loop_counter_names(), &graph);
            let evidenced = for_graph(before_pointer_evidence(), &graph);
            let extended = for_graph(before_arm32_caller_widths(), &graph);
            let forwarded = for_graph(before_forwarded_pointers(), &graph);
            if architecture == "x86_64" && format == "elf" {
                assert_frame_declaration_layer(status, frames);
                assert_wrapper_layer(frames, wrapped);
                assert_caller_struct_layer(wrapped, counted);
                assert_loop_counter_layer(counted, evidenced);
                assert_pointer_evidence_layer(evidenced, extended);
            } else {
                assert_eq!(frames, status);
                assert_eq!(wrapped, frames);
                assert_eq!(counted, frames);
                assert_eq!(evidenced, frames);
                assert_eq!(extended, frames);
            }
            assert_caller_width_layer(
                extended,
                forwarded,
                is_arm32_graph(&graph) && graph.format == "elf",
            );
            assert_forwarded_pointer_layer(
                forwarded,
                latest,
                architecture == "x86_64" && format == "elf",
            );
            assert_eq!(latest.has_x64_call_evidence(), architecture == "x86_64");
            assert_eq!(latest.has_frame_types(), architecture == "x86_64");
            assert_eq!(latest.has_spill_pointers(), architecture == "x86_64");
            assert_eq!(latest.infers_frame_cursors(), architecture == "x86_64");
            assert_eq!(latest.has_prototype_widths(), architecture == "x86_64");
            // Bits 123 and 124 on x86-64, bit 116 on a linked ARM32 image.
            // Bit 117 on an AArch64 one, or in a Mach-O image.
            let arm32_calls = is_arm32_graph(&graph) && graph.format == "elf";
            let aarch64_calls = crate::aarch64::is_aarch64(architecture)
                && matches!(graph.format.as_str(), "elf" | "macho");
            let arm_calls = arm32_calls || aarch64_calls;
            assert_eq!(latest.has_arm_call_arguments(), arm_calls);
            let calls = architecture == "x86_64" || arm_calls;
            assert_eq!(latest.has_call_pointers(), calls);
            assert_eq!(latest.has_call_widths(), calls);
            assert_eq!(latest.has_frame_local_names(), architecture == "x86_64");
            assert_eq!(latest.has_frame_effect_operands(), architecture == "x86_64");
            assert_eq!(latest.has_spill_widths(), architecture == "x86_64");
            assert_eq!(
                latest.has_string_slots(),
                architecture == "x86_64" && graph.format == "elf"
            );
            // The slot layers, bits 111 and 112: the architectures whose
            // frames and conventions the library types read.
            let arm = is_arm_architecture(architecture);
            let slots = matches!(architecture, "x86_64" | "i386") || arm;
            assert_eq!(latest.has_slot_types(), slots, "{architecture}");
            assert_eq!(latest.has_byte_access(), slots);
            // The ARM operand layers, bits 82 to 87: AArch64 and ARM32
            // graphs keep all six, every other graph none.
            let byte_runs =
                is_arm32_graph(&graph) && matches!(graph.format.as_str(), "elf" | "raw_firmware");
            assert_eq!(latest.id & ARM_OPERAND_OFFSETS != 0, arm);
            if arm {
                assert_eq!(latest.id & ARM_OPERAND_OFFSETS, ARM_OPERAND_OFFSETS);
                let previous = with_tail_jumps(with_arm_operands(replay));
                let (runs, stacked) = if byte_runs {
                    let runs = with_byte_runs(previous);
                    (runs, with_argument_slots(runs))
                } else {
                    (previous, previous)
                };
                assert_eq!(for_graph(before_slot_types(), &graph), runs);
                let slotted = with_byte_access(with_slot_types(stacked));
                assert_eq!(for_graph(before_arm32_call_arguments(), &graph), slotted);
                let called = if arm32_calls {
                    with_arm32_call_arguments(slotted)
                } else if aarch64_calls {
                    with_aarch64_call_arguments(slotted)
                } else {
                    slotted
                };
                assert_eq!(prior, called);
            }
            assert_eq!(latest.has_byte_runs(), byte_runs);
            let argument_slots =
                byte_runs || (architecture == "i386" && graph.format.as_str() == "pe");
            assert_eq!(latest.has_argument_slots(), argument_slots);
            assert_eq!(
                latest.has_named_objects(),
                architecture == "x86_64" || (argument_slots && !byte_runs)
            );
            // The tail jump layers, bits 100 to 102: every graph keeps
            // all three.
            assert_eq!(latest.id & TAIL_JUMP_OFFSETS, TAIL_JUMP_OFFSETS);
            for layer in ARM_OPERAND_LAYERS {
                let request = with_offsets(before_code_addresses(), layer, 0);
                let kept = if arm { layer } else { 0 };
                assert_eq!(
                    for_graph(request, &graph).id,
                    for_graph(before_code_addresses(), &graph).id | kept
                );
            }
            assert_eq!(
                latest.has_unwind_owners(),
                architecture == "x86_64" && graph.format == "elf"
            );
            // The unwind-owners bit alone is kept by an ELF x86-64 graph
            // and by no other.
            let owners = with_unwind_owners(before_unwind_owners());
            assert_eq!(owners.id, before_unwind_owners().id | (1 << 110));
            assert_eq!(
                for_graph(owners, &graph),
                for_graph(before_frame_cursors(), &graph)
            );
            assert_eq!(
                for_graph(owners, &graph).id ^ for_graph(before_unwind_owners(), &graph).id,
                if architecture == "x86_64" && graph.format == "elf" {
                    1 << 110
                } else {
                    0
                }
            );
            // Independently requested layers must not enable any other
            // layer, even when the dispatch consults callees.
            let callees = super::super::calls::NoCallees;
            let base = before_code_addresses();
            let plain = for_graph(base, &graph);
            let resolved = for_graph_with_callees(base, &graph, &callees);
            // Bits 111 and 112 go together over a part of the others.
            let plain_flags = (0..16384u128).map(|bits| (bits, 0));
            let typed_flags = (0..16384u128)
                .step_by(5)
                .map(|bits| (bits, POINTER_SLOT_OFFSETS));
            for (bits, typed) in plain_flags.chain(typed_flags) {
                let flags = ((bits & 31) << 77)
                    | (((bits >> 5) & 15) << 120)
                    | (((bits >> 9) & 7) << 125)
                    | ((bits >> 12) << 114)
                    | typed;
                let request = with_offsets(base, flags, 0);
                let typed = if slots { typed } else { 0 };
                let selected = if architecture == "x86_64" {
                    flags & !BYTE_RUNS_PROFILE_OFFSET & !ARGUMENT_SLOTS_PROFILE_OFFSET
                } else if byte_runs {
                    flags
                        & (EXPRESSION_OFFSETS
                            | BYTE_RUNS_PROFILE_OFFSET
                            | ARGUMENT_SLOTS_PROFILE_OFFSET
                            | typed)
                } else if argument_slots {
                    flags & (EXPRESSION_OFFSETS | SLOT_TYPE_OFFSETS | typed)
                } else {
                    flags & (EXPRESSION_OFFSETS | typed)
                };
                assert_eq!(request.id, base.id | flags);
                assert_eq!(for_graph(request, &graph).id, plain.id | selected);
                assert_eq!(
                    for_graph_with_callees(request, &graph, &callees).id,
                    resolved.id | selected
                );
            }
        }
        // Legacy rows have no twin; an unknown id stays unknown.
        assert_eq!(with_constant_literals(legacy_for_ir(32)), legacy_for_ir(32));
        assert_eq!(profile(CONSTANT_LITERALS_PROFILE_OFFSET | 0x20), None);
    }

    /// The lazy twins (Objective-C messages, constant literals, ...) each
    /// have their own id bit above the table's, compose in any order, keep
    /// every table row's id and bytes when absent, and are found by id.
    fn lazy_twin_combinations() -> Vec<ProfileId> {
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
            PAIR_RESULTS_PROFILE_OFFSET,
            VALID_C_PROFILE_OFFSET,
            SOURCE_STRUCTURE_PROFILE_OFFSET,
            SOURCE_RETURNS_PROFILE_OFFSET,
            UNOPTIMIZED_SWITCHES_PROFILE_OFFSET,
            MBA_CARRY_ADD_PROFILE_OFFSET,
            LOADS_READ_ONCE_PROFILE_OFFSET,
            EXPLICIT_OPERANDS_PROFILE_OFFSET,
            CALLED_STARTS_PROFILE_OFFSET,
            ENTRY_SPILL_TYPES_PROFILE_OFFSET,
            SOURCE_EXPRESSIONS_PROFILE_OFFSET,
            UNWIND_PARTS_PROFILE_OFFSET,
            CALL_BOUNDARIES_PROFILE_OFFSET,
            CURRENT_SIGNATURE_READS_PROFILE_OFFSET,
            FLOATS_AND_SAVES_PROFILE_OFFSET,
            SOURCE_CONDITIONS_PROFILE_OFFSET,
            SAME_CALLEE_ANSWERS_PROFILE_OFFSET,
            ARM32_TAIL_ENTRIES_PROFILE_OFFSET,
            ARM_SHARED_VOID_EXIT_PROFILE_OFFSET,
            ARM_PREDICATED_SELECTS_PROFILE_OFFSET,
            ARM_SUBTRACT_ZERO_SELECTS_PROFILE_OFFSET,
            LEAVEW_PROFILE_OFFSET,
            ARM64E_X1_PROFILE_OFFSET,
            // The first layer above the former 64-bit id.
            DARWIN_EXIT_PROFILE_OFFSET,
            TINDEX_CHANGES_PROFILE_OFFSET,
            FLOAT_SLICES_PROFILE_OFFSET,
            X1_PAST_BRANCHES_PROFILE_OFFSET,
            SLOT_CALLS_PROFILE_OFFSET,
            A64_GAPS_PROFILE_OFFSET,
            TAIL_POINTERS_PROFILE_OFFSET,
            LANDING_PADS_PROFILE_OFFSET,
            CALL_READS_PROFILE_OFFSET,
            GUARDED_CLAMPS_PROFILE_OFFSET,
            LINUX_EXIT_PROFILE_OFFSET,
            SIMD_CONVERSIONS_PROFILE_OFFSET,
            STACK_STORE_COVERAGE_PROFILE_OFFSET,
            X64_CALL_EVIDENCE_PROFILE_OFFSET,
            CODE_ADDRESSES_PROFILE_OFFSET,
            FRAME_POINTER_LOADS_PROFILE_OFFSET,
            EXACT_DIVISION_PROFILE_OFFSET,
            FRAME_TYPES_PROFILE_OFFSET,
            SPILL_POINTERS_PROFILE_OFFSET,
            FLOAT_COMPARE_OPERANDS_PROFILE_OFFSET,
            LANE_LOADS_PROFILE_OFFSET,
            OPERAND_ROLES_PROFILE_OFFSET,
            THUMB_COPROCESSORS_PROFILE_OFFSET,
            SVC_REGISTERS_PROFILE_OFFSET,
            RETURN_TARGETS_PROFILE_OFFSET,
            FRAME_INDEX_ALIASES_PROFILE_OFFSET,
            FLOAT_RESULT_CALLS_PROFILE_OFFSET,
            PAIR_RESULT_CALLS_PROFILE_OFFSET,
            REPEATED_TAIL_JUMPS_PROFILE_OFFSET,
            MIXED_TAIL_JUMPS_PROFILE_OFFSET,
            FORWARDED_FLOATS_PROFILE_OFFSET,
            UNWIND_OWNERS_PROFILE_OFFSET,
            FRAME_CURSORS_PROFILE_OFFSET,
            PROTOTYPE_WIDTHS_PROFILE_OFFSET,
            BYTE_RUNS_PROFILE_OFFSET,
            POINTER_USES_PROFILE_OFFSET,
            CALL_WIDTHS_PROFILE_OFFSET,
            FRAME_LOCAL_NAMES_PROFILE_OFFSET,
            FRAME_EFFECT_OPERANDS_PROFILE_OFFSET,
            SPILL_WIDTHS_PROFILE_OFFSET,
            SLOT_TYPES_PROFILE_OFFSET,
            BYTE_ACCESS_PROFILE_OFFSET,
            ARGUMENT_SLOTS_PROFILE_OFFSET,
            NAMED_OBJECTS_PROFILE_OFFSET,
            ARM32_CALL_ARGUMENTS_PROFILE_OFFSET,
            AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET,
            SCALAR_FLOATS_PROFILE_OFFSET,
            PE_ZEROED_ARGUMENTS_PROFILE_OFFSET,
            STRING_SLOTS_PROFILE_OFFSET,
            PLT_ARGUMENTS_PROFILE_OFFSET,
            ELF_I386_STACK_WORDS_PROFILE_OFFSET,
            SSA_PROVENANCE_PROFILE_OFFSET,
            INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET,
            AARCH64_LDG_PROFILE_OFFSET,
            WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET,
            CALLER_STRUCTS_PROFILE_OFFSET,
            LOOP_COUNTER_NAMES_PROFILE_OFFSET,
            POINTER_EVIDENCE_PROFILE_OFFSET,
            ARM32_CALLER_WIDTHS_PROFILE_OFFSET,
            FORWARDED_POINTERS_PROFILE_OFFSET,
            ARM32_APCS_FRAMES_PROFILE_OFFSET,
            ITANIUM_NAMES_PROFILE_OFFSET,
            EXPLICIT_RETURNS_PROFILE_OFFSET,
            // This fork's.
            CONSOLE_PROFILE_OFFSET,
            POWER_FLOAT_PROFILE_OFFSET,
        ];
        let mut seen = 0;
        for offset in offsets {
            assert_eq!(offset.count_ones(), 1);
            assert_eq!(offset & (TABLE_OFFSETS | 0xfff), 0);
            assert_eq!(seen & offset, 0);
            seen |= offset;
        }
        assert_eq!(seen, LAZY_OFFSETS);
        // Every combination of the offsets below the former 32-bit id with
        // none, all and each one of the layers from bit 32 to 43, and every
        // combination of those layers with none, all and each one of the
        // offsets below; then each combination of the layers from bit 44 up
        // (XOR-and-carry addition, loads read once, explicit operands,
        // called starts, entry spill types, source expressions) over none,
        // all and each
        // one of the offsets below with none, all and each one of the layers
        // from bit 32 to 43. Every combination of all of them (2^25 per
        // row, each twin made and kept for the life of the process) no
        // longer fits in the memory of a test run, and the subsets of the
        // layers from bit 32 up double with each layer, so the layers from
        // bit 44 up take the fixed combinations only.
        let low = LAZY_OFFSETS & 0xffff_ffff;
        let newest = MBA_CARRY_ADD_PROFILE_OFFSET
            | LOADS_READ_ONCE_PROFILE_OFFSET
            | EXPLICIT_OPERANDS_PROFILE_OFFSET
            | CALLED_STARTS_PROFILE_OFFSET
            | ENTRY_SPILL_TYPES_PROFILE_OFFSET
            | SOURCE_EXPRESSIONS_PROFILE_OFFSET
            | UNWIND_PARTS_PROFILE_OFFSET
            | CALL_BOUNDARIES_PROFILE_OFFSET
            | CURRENT_SIGNATURE_READS_PROFILE_OFFSET
            | FLOATS_AND_SAVES_PROFILE_OFFSET
            | SOURCE_CONDITIONS_PROFILE_OFFSET
            | SAME_CALLEE_ANSWERS_PROFILE_OFFSET;
        let special = ARM32_TAIL_ENTRIES_PROFILE_OFFSET
            | ARM_SHARED_VOID_EXIT_PROFILE_OFFSET
            | ARM_PREDICATED_SELECTS_PROFILE_OFFSET
            | ARM_SUBTRACT_ZERO_SELECTS_PROFILE_OFFSET
            | LINUX_EXIT_PROFILE_OFFSET
            | LEAVEW_PROFILE_OFFSET
            | ARM64E_X1_PROFILE_OFFSET
            | DARWIN_EXIT_PROFILE_OFFSET
            | TINDEX_CHANGES_PROFILE_OFFSET
            // From the caller call-read layer on, each layer joins the
            // special ones, whose subsets take three combinations each,
            // rather than doubling the subsets of the high layers.
            | CALL_READS_PROFILE_OFFSET
            | GUARDED_CLAMPS_PROFILE_OFFSET
            | SIMD_CONVERSIONS_PROFILE_OFFSET
            | STACK_STORE_COVERAGE_PROFILE_OFFSET
            | X64_CALL_EVIDENCE_PROFILE_OFFSET;
        let high = LAZY_OFFSETS
            & !special
            & !0xffff_ffff
            & !newest
            & !RENDERING_OFFSETS
            & !CONSOLE_OFFSETS;
        let subsets = |mask: ProfileId| {
            let mut all = Vec::new();
            let mut subset = mask;
            loop {
                all.push(subset);
                if subset == 0 {
                    break all;
                }
                subset = (subset - 1) & mask;
            }
        };
        let fixed = |mask: ProfileId| {
            [0, mask].into_iter().chain(
                (0..ProfileId::BITS)
                    .map(|bit| 1 << bit)
                    .filter(move |bit| mask & bit != 0),
            )
        };
        let mut combinations: Vec<ProfileId> = Vec::new();
        for above in fixed(high) {
            combinations.extend(subsets(low).into_iter().map(|below| below | above));
        }
        for below in fixed(low) {
            combinations.extend(subsets(high).into_iter().map(|above| below | above));
            for top in subsets(newest) {
                combinations.extend(fixed(high).map(|above| below | above | top));
            }
        }
        for layers in subsets(special) {
            combinations.extend([layers, layers | low, layers | newest]);
        }
        // This fork's console bits, each subset alone and over each group,
        // rather than doubling the subsets of the high layers.
        for console in subsets(CONSOLE_OFFSETS) {
            combinations.extend([
                console,
                console | low,
                console | high,
                console | newest,
                console | special,
                console | RENDERING_OFFSETS,
                console | LAZY_OFFSETS,
            ]);
        }
        let before_reach = EXPRESSION_OFFSETS | X64_TYPE_OFFSETS;
        for layers in subsets(before_reach) {
            combinations.extend([layers, layers | low, layers | newest, layers | special]);
        }
        // Bits 90 to 92 join the layers before them, each subset alone
        // and over all of those, rather than doubling their subsets.
        for reach in subsets(X64_REACH_OFFSETS) {
            let layers = reach | before_reach;
            combinations.extend([
                reach,
                layers,
                layers | low,
                layers | newest,
                layers | special,
            ]);
        }
        // The unwind-owners bit joins the other rendering bits alone, with
        // the x86-64 ones (an ELF x86-64 graph under the current profile)
        // and with all of them, rather than doubling their subsets.
        let x64 = EXPRESSION_OFFSETS | X64_TYPE_OFFSETS;
        let rendering_start = combinations.len();
        combinations.extend([
            UNWIND_OWNERS_PROFILE_OFFSET,
            x64 | UNWIND_OWNERS_PROFILE_OFFSET,
            x64 | TAIL_JUMP_OFFSETS | UNWIND_OWNERS_PROFILE_OFFSET,
            // The x86-64 graphs of the current profile: PE and Mach-O, then ELF.
            x64 | X64_REACH_OFFSETS | TAIL_JUMP_OFFSETS,
            x64 | X64_REACH_OFFSETS | TAIL_JUMP_OFFSETS | UNWIND_OWNERS_PROFILE_OFFSET,
            x64 | X64_REACH_OFFSETS | UNWIND_OWNERS_PROFILE_OFFSET,
            RENDERING_OFFSETS,
            RENDERING_OFFSETS & !X64_REACH_OFFSETS,
            LAZY_OFFSETS & !UNWIND_OWNERS_PROFILE_OFFSET,
            LAZY_OFFSETS & !X64_REACH_OFFSETS,
            LAZY_OFFSETS & !X64_REACH_OFFSETS & !UNWIND_OWNERS_PROFILE_OFFSET,
        ]);
        // The ARM32 argument bit alone, over the other bits of an ARM32
        // graph, and left out of everything.
        combinations.extend([
            ARM32_CALL_ARGUMENTS_PROFILE_OFFSET,
            ARM32_CALL_ARGUMENTS_PROFILE_OFFSET
                | EXPRESSION_OFFSETS
                | ARM_OPERAND_OFFSETS
                | TAIL_JUMP_OFFSETS
                | BYTE_RUNS_PROFILE_OFFSET
                | ARGUMENT_SLOTS_PROFILE_OFFSET
                | POINTER_SLOT_OFFSETS,
            LAZY_OFFSETS & !ARM32_CALL_ARGUMENTS_PROFILE_OFFSET,
            // And the AArch64 one.
            AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET,
            AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET
                | EXPRESSION_OFFSETS
                | ARM_OPERAND_OFFSETS
                | TAIL_JUMP_OFFSETS
                | POINTER_SLOT_OFFSETS,
            LAZY_OFFSETS & !AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET,
        ]);
        // Retain the fully composed replay profile in every row too.
        combinations.push(LAZY_OFFSETS & !CALL_POINTERS_PROFILE_OFFSET);
        combinations.push(LAZY_OFFSETS & !CALL_WIDTHS_PROFILE_OFFSET);
        combinations.push(LAZY_OFFSETS & !X64_LOCAL_TYPE_OFFSETS);
        combinations.push(FRAME_LOCAL_NAMES_PROFILE_OFFSET);
        combinations.push(FRAME_EFFECT_OPERANDS_PROFILE_OFFSET);
        combinations.push(SPILL_WIDTHS_PROFILE_OFFSET);
        combinations.push(X64_LOCAL_TYPE_OFFSETS);
        let previous = LAZY_OFFSETS
            & !X64_ARGUMENT_OFFSETS
            & !BYTE_RUNS_PROFILE_OFFSET
            & !X64_LOCAL_TYPE_OFFSETS
            & !SLOT_TYPE_OFFSETS
            & !STRING_SLOTS_PROFILE_OFFSET
            & !ARM_CALL_ARGUMENT_OFFSETS
            & !SCALAR_FLOATS_PROFILE_OFFSET
            & !PE_ZEROED_ARGUMENTS_PROFILE_OFFSET
            & !PLT_ARGUMENTS_PROFILE_OFFSET
            & !ELF_I386_STACK_WORDS_PROFILE_OFFSET
            & !SSA_PROVENANCE_PROFILE_OFFSET;
        combinations.extend([
            PE_ZEROED_ARGUMENTS_PROFILE_OFFSET,
            PE_ZEROED_ARGUMENTS_PROFILE_OFFSET | X64_ARGUMENT_OFFSETS,
            LAZY_OFFSETS & !PE_ZEROED_ARGUMENTS_PROFILE_OFFSET,
            SCALAR_FLOATS_PROFILE_OFFSET,
            SCALAR_FLOATS_PROFILE_OFFSET | X64_ARGUMENT_OFFSETS,
            LAZY_OFFSETS & !SCALAR_FLOATS_PROFILE_OFFSET,
            STRING_SLOTS_PROFILE_OFFSET,
            STRING_SLOTS_PROFILE_OFFSET | X64_ARGUMENT_OFFSETS,
            LAZY_OFFSETS & !STRING_SLOTS_PROFILE_OFFSET,
            PLT_ARGUMENTS_PROFILE_OFFSET,
            PLT_ARGUMENTS_PROFILE_OFFSET | X64_ARGUMENT_OFFSETS,
            LAZY_OFFSETS & !PLT_ARGUMENTS_PROFILE_OFFSET,
            ELF_I386_STACK_WORDS_PROFILE_OFFSET,
            ELF_I386_STACK_WORDS_PROFILE_OFFSET | POINTER_SLOT_OFFSETS,
            LAZY_OFFSETS & !ELF_I386_STACK_WORDS_PROFILE_OFFSET,
            SSA_PROVENANCE_PROFILE_OFFSET,
            SSA_PROVENANCE_PROFILE_OFFSET | ARM32_CALL_ARGUMENTS_PROFILE_OFFSET,
            SSA_PROVENANCE_PROFILE_OFFSET | AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET,
            SSA_PROVENANCE_PROFILE_OFFSET | X64_ARGUMENT_OFFSETS,
        ]);
        let slots = ARGUMENT_SLOTS_PROFILE_OFFSET;
        let objects = NAMED_OBJECTS_PROFILE_OFFSET;
        // The named-objects bit alone, over the bits of a PE i386 graph and
        // of an x86-64 one, and over every other layer.
        combinations.extend([
            objects,
            objects | EXPRESSION_OFFSETS,
            objects | slots,
            objects | slots | EXPRESSION_OFFSETS | TAIL_JUMP_OFFSETS,
            objects | x64 | X64_REACH_OFFSETS | TAIL_JUMP_OFFSETS | X64_ARGUMENT_OFFSETS,
            objects
                | x64
                | X64_REACH_OFFSETS
                | TAIL_JUMP_OFFSETS
                | X64_ARGUMENT_OFFSETS
                | UNWIND_OWNERS_PROFILE_OFFSET,
            LAZY_OFFSETS & !objects,
            LAZY_OFFSETS & !objects & !slots,
        ]);
        // The argument-slots bit alone, over the bits of a PE i386 and of
        // an ARM32 graph, and over every other layer.
        combinations.extend([
            slots,
            slots | EXPRESSION_OFFSETS,
            slots | EXPRESSION_OFFSETS | TAIL_JUMP_OFFSETS,
            slots
                | EXPRESSION_OFFSETS
                | TAIL_JUMP_OFFSETS
                | ARM_OPERAND_OFFSETS
                | BYTE_RUNS_PROFILE_OFFSET,
            slots | BYTE_RUNS_PROFILE_OFFSET,
            LAZY_OFFSETS & !slots,
        ]);
        combinations.push(BYTE_RUNS_PROFILE_OFFSET);
        combinations.push(previous | BYTE_RUNS_PROFILE_OFFSET);
        combinations.push(previous & !X64_TYPE_OFFSETS & !ARM_OPERAND_OFFSETS);
        combinations.push(previous & !X64_TYPE_OFFSETS);
        combinations.push(previous);
        for layers in subsets(X64_ARGUMENT_OFFSETS) {
            combinations.extend([layers, layers | previous, layers | EXPRESSION_OFFSETS]);
        }
        // The slot layers take every subset alone and over the layers of
        // each architecture they apply to.
        for layers in subsets(POINTER_SLOT_OFFSETS) {
            combinations.extend([
                layers,
                layers | previous,
                layers | previous | BYTE_RUNS_PROFILE_OFFSET,
                layers | previous | X64_ARGUMENT_OFFSETS,
                layers | LAZY_OFFSETS & !POINTER_SLOT_OFFSETS,
            ]);
        }
        let below = LAZY_OFFSETS & !X64_TYPE_OFFSETS & !X64_REACH_OFFSETS;
        combinations.push(below & !ARM_OPERAND_OFFSETS & !UNWIND_OWNERS_PROFILE_OFFSET);
        combinations.push(below & !UNWIND_OWNERS_PROFILE_OFFSET);
        combinations.push(below & !ARM_OPERAND_OFFSETS);
        combinations.push(below);
        combinations.push(
            below & !ARM_OPERAND_OFFSETS & !TAIL_JUMP_OFFSETS & !UNWIND_OWNERS_PROFILE_OFFSET,
        );
        combinations.push(LAZY_OFFSETS & !X64_TYPE_OFFSETS & !UNWIND_OWNERS_PROFILE_OFFSET);
        combinations.push(previous & !UNWIND_OWNERS_PROFILE_OFFSET);
        combinations.push(previous & !UNWIND_OWNERS_PROFILE_OFFSET & !X64_TYPE_OFFSETS);
        combinations.push(
            previous & !UNWIND_OWNERS_PROFILE_OFFSET & !X64_TYPE_OFFSETS & !ARM_OPERAND_OFFSETS,
        );
        combinations.push(LAZY_OFFSETS & !X64_TYPE_OFFSETS & !ARM_OPERAND_OFFSETS);
        combinations.push(LAZY_OFFSETS & !X64_TYPE_OFFSETS);
        combinations.push(below & !TAIL_JUMP_OFFSETS & !UNWIND_OWNERS_PROFILE_OFFSET);
        combinations.push(LAZY_OFFSETS & !TAIL_JUMP_OFFSETS & !UNWIND_OWNERS_PROFILE_OFFSET);
        // Preserve the same combinations from plans before bits 123 and 124.
        for index in rendering_start..combinations.len() {
            let layers = combinations[index];
            if layers & CALL_POINTERS_PROFILE_OFFSET != 0 {
                combinations.push(layers & !CALL_POINTERS_PROFILE_OFFSET);
            }
        }
        // The ARM operand layers take none, all and each one, over none and
        // all of the rendering layers before them: their subsets would
        // double with each layer.
        for layers in fixed(ARM_OPERAND_OFFSETS) {
            for layers in [layers, layers | EXPRESSION_OFFSETS | X64_TYPE_OFFSETS] {
                combinations.extend([layers, layers | low, layers | newest, layers | special]);
            }
        }
        // The tail jump layers take every subset, over none, the layers
        // before the ARM operand layers, and all of the rendering layers
        // before them.
        for layers in subsets(TAIL_JUMP_OFFSETS) {
            for layers in [
                layers,
                layers | EXPRESSION_OFFSETS | X64_TYPE_OFFSETS,
                layers | EXPRESSION_OFFSETS | X64_TYPE_OFFSETS | ARM_OPERAND_OFFSETS,
            ] {
                combinations.extend([layers, layers | low, layers | newest, layers | special]);
            }
        }
        combinations.push(LAZY_OFFSETS);
        // Preserve all earlier rendering masks, with and without SSA
        // provenance. Cover bits 93 to 95 and 106 to 108 separately so this adds
        // only a few masks.
        for index in rendering_start..combinations.len() {
            combinations[index] &= !(INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
                | WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET
                | CALLER_STRUCTS_PROFILE_OFFSET
                | LOOP_COUNTER_NAMES_PROFILE_OFFSET
                | POINTER_EVIDENCE_PROFILE_OFFSET
                | ARM32_CALLER_WIDTHS_PROFILE_OFFSET
                | FORWARDED_POINTERS_PROFILE_OFFSET
                | ARM32_APCS_FRAMES_PROFILE_OFFSET
                | ITANIUM_NAMES_PROFILE_OFFSET
                | EXPLICIT_RETURNS_PROFILE_OFFSET);
            let layers = combinations[index];
            if layers & SSA_PROVENANCE_PROFILE_OFFSET != 0 {
                combinations.push(layers & !SSA_PROVENANCE_PROFILE_OFFSET);
            }
        }
        combinations.extend([
            INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET,
            INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
                | FRAME_LOCAL_NAMES_PROFILE_OFFSET
                | INFERRED_TYPES_PROFILE_OFFSET,
            WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET,
            WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET | INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET,
            LAZY_OFFSETS & !WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET,
            CALLER_STRUCTS_PROFILE_OFFSET,
            CALLER_STRUCTS_PROFILE_OFFSET
                | INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
                | CALL_POINTERS_PROFILE_OFFSET
                | FRAME_LOCAL_NAMES_PROFILE_OFFSET
                | INFERRED_TYPES_PROFILE_OFFSET,
            LAZY_OFFSETS & !CALLER_STRUCTS_PROFILE_OFFSET,
            LAZY_OFFSETS & !CALLER_STRUCTS_PROFILE_OFFSET & !WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET,
            LOOP_COUNTER_NAMES_PROFILE_OFFSET,
            LOOP_COUNTER_NAMES_PROFILE_OFFSET
                | INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
                | FRAME_LOCAL_NAMES_PROFILE_OFFSET
                | INFERRED_TYPES_PROFILE_OFFSET,
            LAZY_OFFSETS & !LOOP_COUNTER_NAMES_PROFILE_OFFSET,
            POINTER_EVIDENCE_PROFILE_OFFSET,
            POINTER_EVIDENCE_PROFILE_OFFSET
                | INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
                | FRAME_LOCAL_NAMES_PROFILE_OFFSET
                | INFERRED_TYPES_PROFILE_OFFSET,
            LAZY_OFFSETS & !POINTER_EVIDENCE_PROFILE_OFFSET,
            ARM32_CALLER_WIDTHS_PROFILE_OFFSET,
            ARM32_CALLER_WIDTHS_PROFILE_OFFSET | ARM32_CALL_ARGUMENTS_PROFILE_OFFSET,
            LAZY_OFFSETS & !ARM32_CALLER_WIDTHS_PROFILE_OFFSET,
            LAZY_OFFSETS
                & !ARM32_CALLER_WIDTHS_PROFILE_OFFSET
                & !POINTER_EVIDENCE_PROFILE_OFFSET
                & !LOOP_COUNTER_NAMES_PROFILE_OFFSET
                & !CALLER_STRUCTS_PROFILE_OFFSET
                & !WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET,
            FORWARDED_POINTERS_PROFILE_OFFSET,
            FORWARDED_POINTERS_PROFILE_OFFSET
                | CALLER_STRUCTS_PROFILE_OFFSET
                | INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
                | CALL_POINTERS_PROFILE_OFFSET
                | FRAME_LOCAL_NAMES_PROFILE_OFFSET
                | INFERRED_TYPES_PROFILE_OFFSET,
            LAZY_OFFSETS & !FORWARDED_POINTERS_PROFILE_OFFSET,
            ITANIUM_NAMES_PROFILE_OFFSET,
            LAZY_OFFSETS & !ITANIUM_NAMES_PROFILE_OFFSET,
            LAZY_OFFSETS & !ITANIUM_NAMES_PROFILE_OFFSET & !FORWARDED_POINTERS_PROFILE_OFFSET,
            LAZY_OFFSETS
                & !FORWARDED_POINTERS_PROFILE_OFFSET
                & !ARM32_CALLER_WIDTHS_PROFILE_OFFSET
                & !POINTER_EVIDENCE_PROFILE_OFFSET
                & !LOOP_COUNTER_NAMES_PROFILE_OFFSET
                & !CALLER_STRUCTS_PROFILE_OFFSET
                & !WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET,
            ARM32_APCS_FRAMES_PROFILE_OFFSET,
            LAZY_OFFSETS & !ARM32_APCS_FRAMES_PROFILE_OFFSET & !EXPLICIT_RETURNS_PROFILE_OFFSET,
            LAZY_OFFSETS
                & !EXPLICIT_RETURNS_PROFILE_OFFSET
                & !ARM32_APCS_FRAMES_PROFILE_OFFSET
                & !FORWARDED_POINTERS_PROFILE_OFFSET
                & !ARM32_CALLER_WIDTHS_PROFILE_OFFSET
                & !POINTER_EVIDENCE_PROFILE_OFFSET
                & !LOOP_COUNTER_NAMES_PROFILE_OFFSET
                & !CALLER_STRUCTS_PROFILE_OFFSET
                & !WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET,
            EXPLICIT_RETURNS_PROFILE_OFFSET,
            EXPLICIT_RETURNS_PROFILE_OFFSET | SSA_PROVENANCE_PROFILE_OFFSET,
            LAZY_OFFSETS & !EXPLICIT_RETURNS_PROFILE_OFFSET,
            LAZY_OFFSETS & !ARM32_APCS_FRAMES_PROFILE_OFFSET,
            LAZY_OFFSETS,
        ]);
        // Keep every pre-LDG combination, including the exact old all-bits row.
        for i in rendering_start..combinations.len() {
            combinations[i] &= !AARCH64_LDG_PROFILE_OFFSET;
        }
        combinations.extend([
            AARCH64_LDG_PROFILE_OFFSET,
            ARM64E_X1_PROFILE_OFFSET | AARCH64_LDG_PROFILE_OFFSET,
            LAZY_OFFSETS,
        ]);
        combinations.retain(|&lazy| lazy != 0);
        combinations.sort_unstable();
        combinations.dedup();
        assert!(combinations.contains(&LAZY_OFFSETS));
        for offset in offsets {
            assert!(combinations.binary_search(&offset).is_ok());
        }
        combinations
    }

    fn lazy_twin_rows() -> impl Iterator<Item = &'static SemanticProfile> {
        BASE_ROWS
            .iter()
            .chain(twins(TWIN_COMBINATIONS - 1).iter())
            .filter(|&row| twin_slot(row.id) == Some(row))
    }

    fn check_lazy_twin_rows(
        rows: &[&'static SemanticProfile],
        combinations: &[ProfileId],
    ) -> usize {
        let mut checked = 0;
        for &row in rows {
            for &lazy in combinations {
                let twin = profile(row.id | lazy).expect("lazy twin");
                assert_eq!(twin.id, row.id | lazy);
                assert_eq!(base_profile_id(twin.id), base_profile_id(row.id));
                assert_eq!(
                    (twin.ir_schema, twin.ssa_schema, twin.decompilation_schema),
                    (
                        // The PowerPC rules lift with their own schema.
                        if lazy & POWER_FLOAT_PROFILE_OFFSET != 0 {
                            POWER_FLOAT_IR_SCHEMA_VERSION
                        } else {
                            row.ir_schema
                        },
                        row.ssa_schema,
                        row.decompilation_schema
                    )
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
                assert_eq!(
                    twin.has_pair_results(),
                    lazy & PAIR_RESULTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::PAIR_RESULTS),
                    lazy & PAIR_RESULTS_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_valid_c(), lazy & VALID_C_PROFILE_OFFSET != 0);
                assert_eq!(
                    twin.passes.contains(PassSet::VALID_C),
                    lazy & VALID_C_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_source_structure(),
                    lazy & SOURCE_STRUCTURE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::SOURCE_STRUCTURE),
                    lazy & SOURCE_STRUCTURE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_source_returns(),
                    lazy & SOURCE_RETURNS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::SOURCE_RETURNS),
                    lazy & SOURCE_RETURNS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_unoptimized_switches(),
                    lazy & UNOPTIMIZED_SWITCHES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::UNOPTIMIZED_SWITCHES),
                    lazy & UNOPTIMIZED_SWITCHES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_mba_carry_add(),
                    lazy & MBA_CARRY_ADD_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::MBA_CARRY_ADD),
                    lazy & MBA_CARRY_ADD_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_loads_read_once(),
                    lazy & LOADS_READ_ONCE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::LOADS_READ_ONCE),
                    lazy & LOADS_READ_ONCE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_explicit_operands(),
                    lazy & EXPLICIT_OPERANDS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::EXPLICIT_OPERANDS),
                    lazy & EXPLICIT_OPERANDS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_called_starts(),
                    lazy & CALLED_STARTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::CALLED_STARTS),
                    lazy & CALLED_STARTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_entry_spill_types(),
                    lazy & ENTRY_SPILL_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::ENTRY_SPILL_TYPES),
                    lazy & ENTRY_SPILL_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_source_expressions(),
                    lazy & SOURCE_EXPRESSIONS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::SOURCE_EXPRESSIONS),
                    lazy & SOURCE_EXPRESSIONS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_unwind_parts(),
                    lazy & UNWIND_PARTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::UNWIND_PARTS),
                    lazy & UNWIND_PARTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_call_boundaries(),
                    lazy & CALL_BOUNDARIES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::CALL_BOUNDARIES),
                    lazy & CALL_BOUNDARIES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_current_signature_reads(),
                    lazy & CURRENT_SIGNATURE_READS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::CURRENT_SIGNATURE_READS),
                    lazy & CURRENT_SIGNATURE_READS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_floats_and_saves(),
                    lazy & FLOATS_AND_SAVES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::FLOATS_AND_SAVES),
                    lazy & FLOATS_AND_SAVES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_source_conditions(),
                    lazy & SOURCE_CONDITIONS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::SOURCE_CONDITIONS),
                    lazy & SOURCE_CONDITIONS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_same_callee_answers(),
                    lazy & SAME_CALLEE_ANSWERS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::SAME_CALLEE_ANSWERS),
                    lazy & SAME_CALLEE_ANSWERS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_arm32_tail_entries(),
                    lazy & ARM32_TAIL_ENTRIES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_arm_shared_void_exit(),
                    lazy & ARM_SHARED_VOID_EXIT_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_arm_predicated_selects(),
                    lazy & ARM_PREDICATED_SELECTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_arm_subtract_zero_selects(),
                    lazy & ARM_SUBTRACT_ZERO_SELECTS_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_leavew(), lazy & LEAVEW_PROFILE_OFFSET != 0);
                assert_eq!(twin.has_arm64e_x1(), lazy & ARM64E_X1_PROFILE_OFFSET != 0);
                assert_eq!(
                    twin.has_darwin_exit(),
                    lazy & DARWIN_EXIT_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_tindex_changes(),
                    lazy & TINDEX_CHANGES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_simd_conversions(),
                    lazy & SIMD_CONVERSIONS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_stack_store_coverage(),
                    lazy & STACK_STORE_COVERAGE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::STACK_STORE_COVERAGE),
                    lazy & STACK_STORE_COVERAGE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_x64_call_evidence(),
                    lazy & X64_CALL_EVIDENCE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_code_addresses(),
                    lazy & CODE_ADDRESSES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_frame_pointer_loads(),
                    lazy & FRAME_POINTER_LOADS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_exact_division(),
                    lazy & EXACT_DIVISION_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_frame_types(),
                    lazy & FRAME_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_spill_pointers(),
                    lazy & SPILL_POINTERS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_frame_index_aliases(),
                    lazy & FRAME_INDEX_ALIASES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_float_result_calls(),
                    lazy & FLOAT_RESULT_CALLS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_pair_result_calls(),
                    lazy & PAIR_RESULT_CALLS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_float_compare_operands(),
                    lazy & FLOAT_COMPARE_OPERANDS_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_lane_loads(), lazy & LANE_LOADS_PROFILE_OFFSET != 0);
                assert_eq!(
                    twin.has_operand_roles(),
                    lazy & OPERAND_ROLES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_thumb_coprocessors(),
                    lazy & THUMB_COPROCESSORS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_svc_registers(),
                    lazy & SVC_REGISTERS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_return_targets(),
                    lazy & RETURN_TARGETS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_repeated_tail_jumps(),
                    lazy & REPEATED_TAIL_JUMPS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_mixed_tail_jumps(),
                    lazy & MIXED_TAIL_JUMPS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_forwarded_floats(),
                    lazy & FORWARDED_FLOATS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_unwind_owners(),
                    lazy & UNWIND_OWNERS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.infers_frame_cursors(),
                    lazy & FRAME_CURSORS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_prototype_widths(),
                    lazy & PROTOTYPE_WIDTHS_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_byte_runs(), lazy & BYTE_RUNS_PROFILE_OFFSET != 0);
                let arm_calls = lazy & ARM_CALL_ARGUMENT_OFFSETS != 0;
                assert_eq!(twin.has_arm_call_arguments(), arm_calls);
                assert_eq!(
                    twin.has_call_pointers(),
                    lazy & POINTER_USES_PROFILE_OFFSET != 0 || arm_calls
                );
                assert_eq!(
                    twin.has_call_widths(),
                    lazy & CALL_WIDTHS_PROFILE_OFFSET != 0 || arm_calls
                );
                assert_eq!(
                    twin.has_frame_local_names(),
                    lazy & FRAME_LOCAL_NAMES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_frame_effect_operands(),
                    lazy & FRAME_EFFECT_OPERANDS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_spill_widths(),
                    lazy & SPILL_WIDTHS_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_slot_types(), lazy & SLOT_TYPES_PROFILE_OFFSET != 0);
                assert_eq!(
                    twin.has_byte_access(),
                    lazy & BYTE_ACCESS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_argument_slots(),
                    lazy & ARGUMENT_SLOTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_pe_zeroed_arguments(),
                    lazy & PE_ZEROED_ARGUMENTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_string_slots(),
                    lazy & STRING_SLOTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_plt_arguments(),
                    lazy & PLT_ARGUMENTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_elf_i386_stack_words(),
                    lazy & ELF_I386_STACK_WORDS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_ssa_provenance(),
                    lazy & SSA_PROVENANCE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_individual_frame_declarations(),
                    lazy & INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_aarch64_ldg(),
                    lazy & AARCH64_LDG_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_wrapper_struct_pointers(),
                    lazy & WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_caller_structs(),
                    lazy & CALLER_STRUCTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_loop_counter_names(),
                    lazy & LOOP_COUNTER_NAMES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_pointer_evidence(),
                    lazy & POINTER_EVIDENCE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_arm32_caller_widths(),
                    lazy & ARM32_CALLER_WIDTHS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_forwarded_pointers(),
                    lazy & FORWARDED_POINTERS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_arm32_apcs_frames(),
                    lazy & ARM32_APCS_FRAMES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_itanium_names(),
                    lazy & ITANIUM_NAMES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_explicit_returns(),
                    lazy & EXPLICIT_RETURNS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_scalar_floats(),
                    lazy & SCALAR_FLOATS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_named_objects(),
                    lazy & NAMED_OBJECTS_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_linux_exit(), lazy & LINUX_EXIT_PROFILE_OFFSET != 0);
                assert_eq!(with_offsets(twin, 0, lazy), row);
                assert_eq!(with_offsets(row, lazy, 0), twin);
                checked += 1;
            }
        }
        checked
    }

    const TWIN_ROW_ENV: &str = "ZWORD_TEST_LAZY_TWIN_ROW";
    const TWIN_ROW_TEST: &str = "decompile::profile::tests::lazy_twin_row_worker";

    #[test]
    fn lazy_twin_row_worker() {
        // Ordinary test runs also check the fully composed profile for all
        // rows. Only the exact child invocation reads the row selector.
        if std::env::args_os().any(|arg| arg == TWIN_ROW_TEST)
            && std::env::args_os().any(|arg| arg == "--exact")
            && let Ok(value) = std::env::var(TWIN_ROW_ENV)
        {
            let id: ProfileId = value.parse().unwrap();
            let row = lazy_twin_rows().find(|row| row.id == id).unwrap();
            let checked = check_lazy_twin_rows(&[row], &lazy_twin_combinations());
            println!("\nchecked row {id} against {checked} lazy profiles");
        } else {
            let rows: Vec<_> = lazy_twin_rows().collect();
            assert!(!rows.is_empty());
            let declarations = LAZY_OFFSETS & !AARCH64_LDG_PROFILE_OFFSET;
            assert_eq!(check_lazy_twin_rows(&rows, &[declarations]), rows.len());
            let returned = declarations & !EXPLICIT_RETURNS_PROFILE_OFFSET;
            assert_eq!(check_lazy_twin_rows(&rows, &[returned]), rows.len());
            let named = returned & !ITANIUM_NAMES_PROFILE_OFFSET;
            assert_eq!(check_lazy_twin_rows(&rows, &[named]), rows.len());
            let framed = named & !ARM32_APCS_FRAMES_PROFILE_OFFSET;
            assert_eq!(check_lazy_twin_rows(&rows, &[framed]), rows.len());
            let forwarded = framed & !FORWARDED_POINTERS_PROFILE_OFFSET;
            assert_eq!(check_lazy_twin_rows(&rows, &[forwarded]), rows.len());
            let extended = forwarded & !ARM32_CALLER_WIDTHS_PROFILE_OFFSET;
            assert_eq!(check_lazy_twin_rows(&rows, &[extended]), rows.len());
            let evidenced = extended & !POINTER_EVIDENCE_PROFILE_OFFSET;
            assert_eq!(check_lazy_twin_rows(&rows, &[evidenced]), rows.len());
            let counted = evidenced & !LOOP_COUNTER_NAMES_PROFILE_OFFSET;
            assert_eq!(check_lazy_twin_rows(&rows, &[counted]), rows.len());
            let wrapped = counted & !CALLER_STRUCTS_PROFILE_OFFSET;
            assert_eq!(check_lazy_twin_rows(&rows, &[wrapped]), rows.len());
            let frames = wrapped & !WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET;
            let status = frames & !INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET;
            let prior = status & !SSA_PROVENANCE_PROFILE_OFFSET;
            assert_eq!(check_lazy_twin_rows(&rows, &[prior]), rows.len());
            assert_eq!(check_lazy_twin_rows(&rows, &[status]), rows.len());
            assert_eq!(check_lazy_twin_rows(&rows, &[frames]), rows.len());
            assert_eq!(check_lazy_twin_rows(&rows, &[LAZY_OFFSETS]), rows.len());
        }
    }

    #[test]
    fn lazy_twin_offsets_are_distinct_and_compose_over_every_table_row() {
        // profile() interns every twin for the process lifetime. A fresh
        // child for each row bounds the number kept alive without sampling
        // or skipping a single combination. The parent always drives all
        // the rows, even if the environment already contains a selector.
        let per_row = lazy_twin_combinations().len();
        assert!(per_row > 0);
        let executable = std::env::current_exe().unwrap();
        let rows: Vec<_> = lazy_twin_rows().collect();
        assert!(!rows.is_empty());
        // The children are independent, so a few run at a time. The limit
        // bounds the memory their interned twins take together.
        let workers = std::thread::available_parallelism()
            .map_or(1, |threads| threads.get())
            .min(6);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let check = || {
            while let Some(row) = rows.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
            {
                let output = std::process::Command::new(&executable)
                    .args(["--exact", TWIN_ROW_TEST, "--nocapture", "--test-threads=1"])
                    .env(TWIN_ROW_ENV, row.id.to_string())
                    .output()
                    .unwrap();
                // A typo in the filter can yield a successful run of zero
                // tests. Require an exact receipt for this row and count.
                let expected = format!("checked row {} against {per_row} lazy profiles", row.id);
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.lines().any(|line| line == expected),
                    "expected {expected}, got {}\n{stdout}\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        };
        // A failed check panics its thread, and the scope passes that on.
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(check);
            }
        });
        // Fixed order in before_itanium_names(): source expressions over entry spill
        // types over called starts over explicit operands over loads read
        // once over XOR-and-carry addition over unoptimized
        // switches over source returns over source structure over valid C over pair results over mixed
        // Boolean-arithmetic over use types
        // over return types over names over cast types
        // over array types over callee types over
        // propagated types over struct types over
        // exact casts over named types over readable declarations over
        // readable structure over inferred types over readable text over
        // library types over literals over Objective-C messages; the ids do
        // not depend on the order.
        assert_eq!(
            before_mba_carry_add(),
            with_unoptimized_switches(with_source_returns(with_source_structure(with_valid_c(
                with_pair_results(with_mba_add(with_use_types(with_return_types(with_names(
                    with_cast_types(with_array_types(with_callee_types(with_propagated_types(
                        with_struct_types(with_exact_casts(with_named_types(
                            with_readable_declarations(with_readable_structure(
                                with_inferred_types(with_readable_text(with_library_types(
                                    with_constant_literals(with_objc_messages(
                                        before_objc_messages()
                                    ))
                                )))
                            ))
                        )))
                    ))))
                )))))
            ))))
        );
        assert_eq!(
            with_objc_messages(with_constant_literals(with_library_types(
                with_readable_text(with_inferred_types(with_readable_structure(
                    with_readable_declarations(with_named_types(with_exact_casts(
                        with_struct_types(with_propagated_types(with_callee_types(
                            with_array_types(with_cast_types(with_names(with_return_types(
                                with_use_types(with_mba_add(with_pair_results(with_valid_c(
                                    with_source_structure(with_source_returns(
                                        with_unoptimized_switches(with_mba_carry_add(
                                            with_loads_read_once(with_explicit_operands(
                                                with_called_starts(with_entry_spill_types(
                                                    with_source_expressions(with_unwind_parts(
                                                        with_call_boundaries(
                                                            with_current_signature_reads(
                                                                with_source_conditions(
                                                                    with_floats_and_saves(
                                                                        with_same_callee_answers(
                                                                            before_objc_messages(),
                                                                        ),
                                                                    )
                                                                )
                                                            ),
                                                        ),
                                                    )),
                                                )),
                                            ))
                                        ))
                                    ))
                                ))))
                            ))))
                        )))
                    )))
                )))
            ))),
            before_arm32_tail_entries()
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
        assert_eq!(
            before_pair_results().id,
            before_mba_add().id | MBA_ADD_PROFILE_OFFSET
        );
        assert_eq!(before_pair_results().id, 0x7f_ffff_b055);
        assert_eq!(
            profile(before_pair_results().id),
            Some(before_pair_results())
        );
        assert_eq!(
            before_pair_results().passes,
            before_mba_add().passes.union(PassSet::MBA_ADD)
        );
        assert!(before_pair_results().has_mba_add() && !before_mba_add().has_mba_add());
        // The pair-results layer (bit 39) over mixed Boolean-arithmetic.
        assert_eq!(
            before_valid_c().id,
            before_pair_results().id | PAIR_RESULTS_PROFILE_OFFSET
        );
        assert_eq!(before_valid_c().id, 0xff_ffff_b055);
        assert_eq!(profile(before_valid_c().id), Some(before_valid_c()));
        assert_eq!(
            before_valid_c().passes,
            before_pair_results().passes.union(PassSet::PAIR_RESULTS)
        );
        assert!(before_valid_c().has_pair_results() && !before_pair_results().has_pair_results());
        // The valid-C layer (bit 40) over pair results.
        assert_eq!(
            before_source_structure().id,
            before_valid_c().id | VALID_C_PROFILE_OFFSET
        );
        assert_eq!(before_source_structure().id, 0x1ff_ffff_b055);
        assert_eq!(
            profile(before_source_structure().id),
            Some(before_source_structure())
        );
        assert_eq!(
            before_source_structure().passes,
            before_valid_c().passes.union(PassSet::VALID_C)
        );
        assert!(before_source_structure().has_valid_c() && !before_valid_c().has_valid_c());
        // The source-structure layer (bit 41) over valid C.
        assert_eq!(
            before_source_returns().id,
            before_source_structure().id | SOURCE_STRUCTURE_PROFILE_OFFSET
        );
        assert_eq!(before_source_returns().id, 0x3ff_ffff_b055);
        assert_eq!(
            profile(before_source_returns().id),
            Some(before_source_returns())
        );
        assert_eq!(
            before_source_returns().passes,
            before_source_structure()
                .passes
                .union(PassSet::SOURCE_STRUCTURE)
        );
        assert!(
            before_source_returns().has_source_structure()
                && !before_source_structure().has_source_structure()
        );
        // The source-returns layer (bit 42) over source structure.
        assert_eq!(
            before_unoptimized_switches().id,
            before_source_returns().id | SOURCE_RETURNS_PROFILE_OFFSET
        );
        assert_eq!(before_unoptimized_switches().id, 0x7ff_ffff_b055);
        assert_eq!(
            profile(before_unoptimized_switches().id),
            Some(before_unoptimized_switches())
        );
        assert_eq!(
            before_unoptimized_switches().passes,
            before_source_returns()
                .passes
                .union(PassSet::SOURCE_RETURNS)
        );
        assert!(
            before_unoptimized_switches().has_source_returns()
                && !before_source_returns().has_source_returns()
        );
        // The unoptimized-switches layer (bit 43) over source returns.
        assert_eq!(
            before_mba_carry_add().id,
            before_unoptimized_switches().id | UNOPTIMIZED_SWITCHES_PROFILE_OFFSET
        );
        assert_eq!(before_mba_carry_add().id, 0xfff_ffff_b055);
        assert_eq!(
            profile(before_mba_carry_add().id),
            Some(before_mba_carry_add())
        );
        assert_eq!(
            before_mba_carry_add().passes,
            before_unoptimized_switches()
                .passes
                .union(PassSet::UNOPTIMIZED_SWITCHES)
        );
        assert!(
            before_mba_carry_add().has_unoptimized_switches()
                && !before_unoptimized_switches().has_unoptimized_switches()
        );
        // The XOR-and-carry addition layer (bit 44) over unoptimized
        // switches.
        assert_eq!(
            before_loads_read_once().id,
            before_mba_carry_add().id | MBA_CARRY_ADD_PROFILE_OFFSET
        );
        assert_eq!(before_loads_read_once().id, 0x1fff_ffff_b055);
        assert_eq!(
            profile(before_loads_read_once().id),
            Some(before_loads_read_once())
        );
        assert_eq!(
            before_loads_read_once().passes,
            before_mba_carry_add().passes.union(PassSet::MBA_CARRY_ADD)
        );
        assert!(
            before_loads_read_once().has_mba_carry_add()
                && !before_mba_carry_add().has_mba_carry_add()
        );
        // The loads-read-once layer (bit 45) over XOR-and-carry addition.
        assert_eq!(
            before_explicit_operands().id,
            before_loads_read_once().id | LOADS_READ_ONCE_PROFILE_OFFSET
        );
        assert_eq!(before_explicit_operands().id, 0x3fff_ffff_b055);
        assert_eq!(
            profile(before_explicit_operands().id),
            Some(before_explicit_operands())
        );
        assert_eq!(
            before_explicit_operands().passes,
            before_loads_read_once()
                .passes
                .union(PassSet::LOADS_READ_ONCE)
        );
        assert!(
            before_explicit_operands().has_loads_read_once()
                && !before_loads_read_once().has_loads_read_once()
        );
        // The explicit-operands layer (bit 46) over loads read once.
        assert_eq!(
            before_called_starts().id,
            before_explicit_operands().id | EXPLICIT_OPERANDS_PROFILE_OFFSET
        );
        assert_eq!(before_called_starts().id, 0x7fff_ffff_b055);
        assert_eq!(
            profile(before_called_starts().id),
            Some(before_called_starts())
        );
        assert_eq!(
            before_called_starts().passes,
            before_explicit_operands()
                .passes
                .union(PassSet::EXPLICIT_OPERANDS)
        );
        assert!(
            before_called_starts().has_explicit_operands()
                && !before_explicit_operands().has_explicit_operands()
        );
        // The called-starts layer (bit 47) over explicit operands.
        assert_eq!(
            before_entry_spill_types().id,
            before_called_starts().id | CALLED_STARTS_PROFILE_OFFSET
        );
        assert_eq!(before_entry_spill_types().id, 0xffff_ffff_b055);
        assert_eq!(
            profile(before_entry_spill_types().id),
            Some(before_entry_spill_types())
        );
        assert_eq!(
            before_entry_spill_types().passes,
            before_called_starts().passes.union(PassSet::CALLED_STARTS)
        );
        assert!(
            before_entry_spill_types().has_called_starts()
                && !before_called_starts().has_called_starts()
        );
        // The entry-spill-types layer (bit 48) over called starts.
        assert_eq!(
            before_source_expressions().id,
            before_entry_spill_types().id | ENTRY_SPILL_TYPES_PROFILE_OFFSET
        );
        assert_eq!(before_source_expressions().id, 0x1_ffff_ffff_b055);
        assert_eq!(
            profile(before_source_expressions().id),
            Some(before_source_expressions())
        );
        assert_eq!(
            before_source_expressions().passes,
            before_entry_spill_types()
                .passes
                .union(PassSet::ENTRY_SPILL_TYPES)
        );
        assert!(
            before_source_expressions().has_entry_spill_types()
                && !before_entry_spill_types().has_entry_spill_types()
        );
        // The source-expressions layer (bit 50) over entry spill types.
        assert_eq!(
            before_unwind_parts().id,
            before_source_expressions().id | SOURCE_EXPRESSIONS_PROFILE_OFFSET
        );
        assert_eq!(before_unwind_parts().id, 0x5_ffff_ffff_b055);
        assert_eq!(
            profile(before_unwind_parts().id),
            Some(before_unwind_parts())
        );
        assert_eq!(
            before_unwind_parts().passes,
            before_source_expressions()
                .passes
                .union(PassSet::SOURCE_EXPRESSIONS)
        );
        assert!(
            before_unwind_parts().has_source_expressions()
                && !before_source_expressions().has_source_expressions()
        );
        // The unwind-parts layer (bit 49) over source expressions,
        // although its bit is lower.
        assert_eq!(
            before_call_boundaries().id,
            before_unwind_parts().id | UNWIND_PARTS_PROFILE_OFFSET
        );
        assert_eq!(before_call_boundaries().id, 0x7_ffff_ffff_b055);
        assert_eq!(
            profile(before_call_boundaries().id),
            Some(before_call_boundaries())
        );
        assert_eq!(
            before_call_boundaries().passes,
            before_unwind_parts().passes.union(PassSet::UNWIND_PARTS)
        );
        assert!(
            before_call_boundaries().has_unwind_parts()
                && !before_unwind_parts().has_unwind_parts()
        );
        // The call-boundaries layer (bit 52) over unwind parts.
        assert_eq!(
            before_current_signature_reads().id,
            before_call_boundaries().id | CALL_BOUNDARIES_PROFILE_OFFSET
        );
        assert_eq!(before_current_signature_reads().id, 0x17_ffff_ffff_b055);
        assert_eq!(
            profile(before_current_signature_reads().id),
            Some(before_current_signature_reads())
        );
        assert_eq!(
            before_current_signature_reads().passes,
            before_call_boundaries()
                .passes
                .union(PassSet::CALL_BOUNDARIES)
        );
        assert!(
            before_current_signature_reads().has_call_boundaries()
                && !before_call_boundaries().has_call_boundaries()
        );
        // The current-signature-reads layer (bit 51) over call boundaries,
        // although its bit is lower.
        let reads = before_floats_and_saves();
        assert_eq!(
            reads.id,
            before_current_signature_reads().id | CURRENT_SIGNATURE_READS_PROFILE_OFFSET
        );
        assert_eq!(reads.id, 0x1f_ffff_ffff_b055);
        assert_eq!(profile(reads.id), Some(reads));
        assert_eq!(
            reads.passes,
            before_current_signature_reads()
                .passes
                .union(PassSet::CURRENT_SIGNATURE_READS)
        );
        assert!(
            reads.has_current_signature_reads()
                && !before_current_signature_reads().has_current_signature_reads()
        );
        // The floats-and-saves layer (bit 55) over current signature reads.
        let floats = before_source_conditions();
        assert_eq!(floats.id, reads.id | FLOATS_AND_SAVES_PROFILE_OFFSET);
        assert_eq!(floats.id, 0x9f_ffff_ffff_b055);
        assert_eq!(profile(floats.id), Some(floats));
        assert_eq!(floats.passes, reads.passes.union(PassSet::FLOATS_AND_SAVES));
        assert!(floats.has_floats_and_saves() && !reads.has_floats_and_saves());
        // The source-conditions layer (bit 54; 53 is kept) over floats and
        // saves, although its bit is lower.
        let conditions = before_same_callee_answers();
        assert_eq!(conditions.id, floats.id | SOURCE_CONDITIONS_PROFILE_OFFSET);
        assert_eq!(conditions.id, 0xdf_ffff_ffff_b055);
        assert_eq!(profile(conditions.id), Some(conditions));
        assert_eq!(
            conditions.passes,
            floats.passes.union(PassSet::SOURCE_CONDITIONS)
        );
        assert!(conditions.has_source_conditions() && !floats.has_source_conditions());
        // The same-answers layer (bit 56) over source conditions.
        let same = before_arm32_tail_entries();
        assert_eq!(same.id, conditions.id | SAME_CALLEE_ANSWERS_PROFILE_OFFSET);
        assert_eq!(same.id, 0x1df_ffff_ffff_b055);
        assert_eq!(profile(same.id), Some(same));
        assert_eq!(
            same.passes,
            conditions.passes.union(PassSet::SAME_CALLEE_ANSWERS)
        );
        assert!(same.has_same_callee_answers() && !conditions.has_same_callee_answers());
        let tail = before_arm_shared_void_exit();
        assert_eq!(tail.id, same.id | ARM32_TAIL_ENTRIES_PROFILE_OFFSET);
        assert_eq!(tail.id, 0x3df_ffff_ffff_b055);
        assert_eq!(profile(tail.id), Some(tail));
        assert!(tail.has_arm32_tail_entries() && !same.has_arm32_tail_entries());
        let shared = before_leavew();
        assert_eq!(shared.id, tail.id | ARM_SHARED_VOID_EXIT_PROFILE_OFFSET);
        assert_eq!(shared.id, 0x7df_ffff_ffff_b055);
        let leavew = before_arm_predicated_selects();
        assert_eq!(leavew.id, shared.id | LEAVEW_PROFILE_OFFSET);
        assert_eq!(leavew.id, 0x7ff_ffff_ffff_b055);
        let selects = before_arm64e_x1();
        assert_eq!(
            selects.id,
            leavew.id | ARM_PREDICATED_SELECTS_PROFILE_OFFSET
        );
        let x1 = before_darwin_exit();
        assert_eq!(x1.id, selects.id | ARM64E_X1_PROFILE_OFFSET);
        assert_eq!(x1.id, 0xa7ff_ffff_ffff_b055);
        let exit = before_tindex_changes();
        assert_eq!(exit.id, x1.id | DARWIN_EXIT_PROFILE_OFFSET);
        assert_eq!(exit.id, 0x1_a7ff_ffff_ffff_b055);
        let tindex = before_float_slices();
        assert_eq!(tindex.id, exit.id | TINDEX_CHANGES_PROFILE_OFFSET);
        assert_eq!(tindex.id, 0x3_a7ff_ffff_ffff_b055);
        let slices = before_x1_past_branches();
        assert_eq!(slices.id, tindex.id | FLOAT_SLICES_PROFILE_OFFSET);
        assert_eq!(slices.id, 0x7_a7ff_ffff_ffff_b055);
        let branches = before_slot_calls();
        assert_eq!(branches.id, slices.id | X1_PAST_BRANCHES_PROFILE_OFFSET);
        assert_eq!(branches.id, 0xf_a7ff_ffff_ffff_b055);
        let slots = before_a64_gaps();
        assert_eq!(slots.id, branches.id | SLOT_CALLS_PROFILE_OFFSET);
        assert_eq!(slots.id, 0x1f_a7ff_ffff_ffff_b055);
        let gaps = before_tail_pointers();
        assert_eq!(gaps.id, slots.id | A64_GAPS_PROFILE_OFFSET);
        assert_eq!(gaps.id, 0x3f_a7ff_ffff_ffff_b055);
        let pointers = before_landing_pads();
        assert_eq!(pointers.id, gaps.id | TAIL_POINTERS_PROFILE_OFFSET);
        assert_eq!(pointers.id, 0x7f_a7ff_ffff_ffff_b055);
        let pads = before_call_reads();
        assert_eq!(pads.id, pointers.id | LANDING_PADS_PROFILE_OFFSET);
        assert_eq!(pads.id, 0xff_a7ff_ffff_ffff_b055);
        let reads = before_guarded_clamps();
        assert_eq!(reads.id, pads.id | CALL_READS_PROFILE_OFFSET);
        assert_eq!(reads.id, 0x1ff_a7ff_ffff_ffff_b055);
        let clamps = before_arm_subtract_zero_selects();
        assert_eq!(clamps.id, reads.id | GUARDED_CLAMPS_PROFILE_OFFSET);
        assert_eq!(clamps.id, 0x3ff_a7ff_ffff_ffff_b055);
        assert_eq!(profile(clamps.id), Some(clamps));
        let subtract = before_linux_exit();
        assert_eq!(
            subtract.id,
            clamps.id | ARM_SUBTRACT_ZERO_SELECTS_PROFILE_OFFSET
        );
        assert_eq!(subtract.id, 0x3ff_e7ff_ffff_ffff_b055);
        assert_eq!(profile(subtract.id), Some(subtract));
        let linux = before_simd_conversions();
        assert_eq!(linux.id, subtract.id | LINUX_EXIT_PROFILE_OFFSET);
        assert_eq!(linux.id, 0x3ff_efff_ffff_ffff_b055);
        assert_eq!(profile(linux.id), Some(linux));
        let simd = before_stack_store_coverage();
        assert_eq!(simd.id, linux.id | SIMD_CONVERSIONS_PROFILE_OFFSET);
        assert_eq!(simd.id, 0x7ff_efff_ffff_ffff_b055);
        assert_eq!(profile(simd.id), Some(simd));
        let coverage = before_x64_call_evidence();
        assert_eq!(coverage.id, simd.id | STACK_STORE_COVERAGE_PROFILE_OFFSET);
        assert_eq!(coverage.id, 0xfff_efff_ffff_ffff_b055);
        assert_eq!(profile(coverage.id), Some(coverage));
        let evidence = before_code_addresses();
        assert_eq!(evidence.id, coverage.id | X64_CALL_EVIDENCE_PROFILE_OFFSET);
        assert_eq!(evidence.id, 0x1fff_efff_ffff_ffff_b055);
        assert_eq!(profile(evidence.id), Some(evidence));
        let addresses = before_frame_pointer_loads();
        assert_eq!(addresses.id, evidence.id | CODE_ADDRESSES_PROFILE_OFFSET);
        assert_eq!(addresses.id, 0x3fff_efff_ffff_ffff_b055);
        assert_eq!(profile(addresses.id), Some(addresses));
        let frame = before_exact_division();
        assert_eq!(frame.id, addresses.id | FRAME_POINTER_LOADS_PROFILE_OFFSET);
        assert_eq!(frame.id, 0x7fff_efff_ffff_ffff_b055);
        assert_eq!(profile(frame.id), Some(frame));
        let replay = before_frame_types();
        assert_eq!(replay.id, frame.id | EXACT_DIVISION_PROFILE_OFFSET);
        assert_eq!(replay.id, 0xffff_efff_ffff_ffff_b055);
        assert_eq!(profile(replay.id), Some(replay));
        let names = before_spill_pointers();
        assert_eq!(names.id, replay.id | FRAME_TYPES_PROFILE_OFFSET);
        assert_eq!(names.id, 0x1_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(names.id), Some(names));
        let spills = before_float_compare_operands();
        assert_eq!(spills.id, names.id | SPILL_POINTERS_PROFILE_OFFSET);
        assert_eq!(spills.id, 0x3_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(spills.id), Some(spills));
        let compare = before_lane_loads();
        assert_eq!(
            compare.id,
            spills.id | FLOAT_COMPARE_OPERANDS_PROFILE_OFFSET
        );
        assert_eq!(compare.id, 0x7_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(compare.id), Some(compare));
        let lanes = before_operand_roles();
        assert_eq!(lanes.id, compare.id | LANE_LOADS_PROFILE_OFFSET);
        assert_eq!(lanes.id, 0xf_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(lanes.id), Some(lanes));
        let roles = before_thumb_coprocessors();
        assert_eq!(roles.id, lanes.id | OPERAND_ROLES_PROFILE_OFFSET);
        assert_eq!(roles.id, 0x1f_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(roles.id), Some(roles));
        let coprocessors = before_svc_registers();
        assert_eq!(
            coprocessors.id,
            roles.id | THUMB_COPROCESSORS_PROFILE_OFFSET
        );
        assert_eq!(coprocessors.id, 0x3f_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(coprocessors.id), Some(coprocessors));
        let svc = before_return_targets();
        assert_eq!(svc.id, coprocessors.id | SVC_REGISTERS_PROFILE_OFFSET);
        assert_eq!(svc.id, 0x7f_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(svc.id), Some(svc));
        let targets = before_frame_index_aliases();
        assert_eq!(targets.id, svc.id | RETURN_TARGETS_PROFILE_OFFSET);
        assert_eq!(targets.id, 0xff_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(targets.id), Some(targets));
        let aliases = before_float_result_calls();
        assert_eq!(aliases.id, targets.id | FRAME_INDEX_ALIASES_PROFILE_OFFSET);
        assert_eq!(aliases.id, 0x4ff_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(aliases.id), Some(aliases));
        let floats = before_pair_result_calls();
        assert_eq!(floats.id, aliases.id | FLOAT_RESULT_CALLS_PROFILE_OFFSET);
        assert_eq!(floats.id, 0xcff_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(floats.id), Some(floats));
        let reach = before_repeated_tail_jumps();
        assert_eq!(reach.id, floats.id | PAIR_RESULT_CALLS_PROFILE_OFFSET);
        assert_eq!(reach.id, 0x1cff_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(reach.id), Some(reach));
        let repeated = before_mixed_tail_jumps();
        assert_eq!(repeated.id, reach.id | REPEATED_TAIL_JUMPS_PROFILE_OFFSET);
        assert_eq!(repeated.id, 0x10_1cff_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(repeated.id), Some(repeated));
        let mixed = before_forwarded_floats();
        assert_eq!(mixed.id, repeated.id | MIXED_TAIL_JUMPS_PROFILE_OFFSET);
        assert_eq!(mixed.id, 0x30_1cff_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(mixed.id), Some(mixed));
        let pointers_layer = before_unwind_owners();
        assert_eq!(
            pointers_layer.id,
            mixed.id | FORWARDED_FLOATS_PROFILE_OFFSET
        );
        assert_eq!(pointers_layer.id, 0x70_1cff_ffff_efff_ffff_ffff_b055);
        assert_eq!(profile(pointers_layer.id), Some(pointers_layer));
        assert_eq!(
            before_frame_cursors().id,
            pointers_layer.id | UNWIND_OWNERS_PROFILE_OFFSET
        );
        assert_eq!(
            before_frame_cursors().id,
            (1 << 110) | 0x70_1cff_ffff_efff_ffff_ffff_b055
        );
        let owners = before_frame_cursors();
        assert_eq!(profile(owners.id), Some(owners));
        let cursors = before_prototype_widths();
        assert_eq!(cursors.id, owners.id | FRAME_CURSORS_PROFILE_OFFSET);
        assert_eq!(profile(cursors.id), Some(cursors));
        let widths = before_byte_runs();
        assert_eq!(widths.id, cursors.id | PROTOTYPE_WIDTHS_PROFILE_OFFSET);
        assert_eq!(profile(widths.id), Some(widths));
        let runs = before_frame_local_names();
        assert_eq!(runs.id, widths.id | BYTE_RUNS_PROFILE_OFFSET);
        assert_eq!(profile(runs.id), Some(runs));
        let locals = before_frame_effect_operands();
        assert_eq!(locals.id, runs.id | FRAME_LOCAL_NAMES_PROFILE_OFFSET);
        assert_eq!(profile(locals.id), Some(locals));
        let operands = before_spill_widths();
        assert_eq!(
            operands.id,
            locals.id | FRAME_EFFECT_OPERANDS_PROFILE_OFFSET
        );
        assert_eq!(profile(operands.id), Some(operands));
        let spilled = before_slot_types();
        assert_eq!(spilled.id, operands.id | SPILL_WIDTHS_PROFILE_OFFSET);
        assert_eq!(profile(spilled.id), Some(spilled));
        let pointer_slots = before_byte_access();
        assert_eq!(pointer_slots.id, spilled.id | SLOT_TYPES_PROFILE_OFFSET);
        assert_eq!(profile(pointer_slots.id), Some(pointer_slots));
        let typed = before_call_pointers();
        assert_eq!(typed.id, pointer_slots.id | BYTE_ACCESS_PROFILE_OFFSET);
        assert_eq!(typed.id, runs.id | X64_LOCAL_TYPE_OFFSETS);
        assert_eq!(profile(typed.id), Some(typed));
        let called = before_argument_slots();
        assert_eq!(called.id, typed.id | CALL_POINTERS_PROFILE_OFFSET);
        assert_eq!(profile(called.id), Some(called));
        let stack_slots = before_named_objects();
        assert_eq!(stack_slots.id, called.id | ARGUMENT_SLOTS_PROFILE_OFFSET);
        assert_eq!(profile(stack_slots.id), Some(stack_slots));
        let objects = before_arm32_call_arguments();
        assert_eq!(objects.id, stack_slots.id | NAMED_OBJECTS_PROFILE_OFFSET);
        assert_eq!(profile(objects.id), Some(objects));
        let arm32 = before_aarch64_call_arguments();
        assert_eq!(arm32.id, objects.id | ARM32_CALL_ARGUMENTS_PROFILE_OFFSET);
        assert_eq!(profile(arm32.id), Some(arm32));
        let aarch64 = before_scalar_floats();
        assert_eq!(aarch64.id, arm32.id | AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET);
        assert_eq!(profile(aarch64.id), Some(aarch64));
        let scalar = before_pe_zeroed_arguments();
        assert_eq!(scalar.id, aarch64.id | SCALAR_FLOATS_PROFILE_OFFSET);
        assert_eq!(profile(scalar.id), Some(scalar));
        let pe = before_string_slots();
        assert_eq!(pe.id, scalar.id | PE_ZEROED_ARGUMENTS_PROFILE_OFFSET);
        assert_eq!(profile(pe.id), Some(pe));
        let strings = before_plt_arguments();
        assert_eq!(strings.id, pe.id | STRING_SLOTS_PROFILE_OFFSET);
        assert_eq!(profile(strings.id), Some(strings));
        let plt = before_elf_i386_stack_words();
        assert_eq!(plt.id, strings.id | PLT_ARGUMENTS_PROFILE_OFFSET);
        assert_eq!(profile(plt.id), Some(plt));
        let words = before_ssa_provenance();
        assert_eq!(words.id, plt.id | ELF_I386_STACK_WORDS_PROFILE_OFFSET);
        assert_eq!(profile(words.id), Some(words));
        let status = before_individual_frame_declarations();
        assert_eq!(status.id, words.id | SSA_PROVENANCE_PROFILE_OFFSET);
        assert_eq!(profile(status.id), Some(status));
        let frames = before_wrapper_struct_pointers();
        assert_eq!(
            frames.id,
            status.id | INDIVIDUAL_FRAME_DECLARATIONS_PROFILE_OFFSET
        );
        assert_eq!(profile(frames.id), Some(frames));
        let wrapped = before_caller_structs();
        assert_eq!(
            wrapped.id,
            frames.id | WRAPPER_STRUCT_POINTERS_PROFILE_OFFSET
        );
        assert_eq!(profile(wrapped.id), Some(wrapped));
        let counted = before_loop_counter_names();
        assert_eq!(counted.id, wrapped.id | CALLER_STRUCTS_PROFILE_OFFSET);
        assert_eq!(profile(counted.id), Some(counted));
        let evidenced = before_pointer_evidence();
        assert_eq!(evidenced.id, counted.id | LOOP_COUNTER_NAMES_PROFILE_OFFSET);
        assert_eq!(profile(evidenced.id), Some(evidenced));
        let extended = before_arm32_caller_widths();
        assert_eq!(extended.id, evidenced.id | POINTER_EVIDENCE_PROFILE_OFFSET);
        assert_eq!(profile(extended.id), Some(extended));
        let forwarded = before_forwarded_pointers();
        assert_eq!(
            forwarded.id,
            extended.id | ARM32_CALLER_WIDTHS_PROFILE_OFFSET
        );
        assert_eq!(profile(forwarded.id), Some(forwarded));
        let framed = before_arm32_apcs_frames();
        assert_eq!(framed.id, forwarded.id | FORWARDED_POINTERS_PROFILE_OFFSET);
        assert_eq!(profile(framed.id), Some(framed));
        assert_eq!(
            before_itanium_names().id,
            framed.id | ARM32_APCS_FRAMES_PROFILE_OFFSET
        );
        assert_eq!(
            profile(before_itanium_names().id),
            Some(before_itanium_names())
        );
        let returned = before_explicit_returns();
        assert_eq!(
            returned.id,
            before_itanium_names().id | ITANIUM_NAMES_PROFILE_OFFSET
        );
        assert_eq!(profile(returned.id), Some(returned));
        assert_eq!(
            before_console().id,
            returned.id | EXPLICIT_RETURNS_PROFILE_OFFSET
        );
        assert_eq!(profile(current().id), Some(current()));
        assert_eq!(
            words.passes,
            pointers_layer
                .passes
                .union(PassSet::UNWIND_OWNERS)
                .union(PassSet::FRAME_CURSORS)
                .union(PassSet::PROTOTYPE_WIDTHS)
                .union(PassSet::BYTE_RUNS)
                .union(PassSet::CALL_POINTERS)
                .union(PassSet::CALL_WIDTHS)
                .union(PassSet::FRAME_LOCAL_NAMES)
                .union(PassSet::FRAME_EFFECT_OPERANDS)
                .union(PassSet::SPILL_WIDTHS)
                .union(PassSet::SLOT_TYPES)
                .union(PassSet::BYTE_ACCESS)
                .union(PassSet::ARGUMENT_SLOTS)
                .union(PassSet::NAMED_OBJECTS)
                .union(PassSet::ARM32_CALL_ARGUMENTS)
                .union(PassSet::AARCH64_CALL_ARGUMENTS)
                .union(PassSet::SCALAR_FLOATS)
                .union(PassSet::PE_ZEROED_ARGUMENTS)
                .union(PassSet::STRING_SLOTS)
                .union(PassSet::PLT_ARGUMENTS)
                .union(PassSet::ELF_I386_STACK_WORDS)
        );
        assert_eq!(
            shared.passes,
            tail.passes.union(PassSet::ARM_SHARED_VOID_EXIT)
        );
        assert_eq!(leavew.passes, shared.passes.union(PassSet::LEAVEW));
        assert_eq!(
            selects.passes,
            leavew.passes.union(PassSet::ARM_PREDICATED_SELECTS)
        );
        assert_eq!(x1.passes, selects.passes.union(PassSet::ARM64E_X1));
        assert_eq!(exit.passes, x1.passes.union(PassSet::DARWIN_EXIT));
        assert_eq!(tindex.passes, exit.passes.union(PassSet::TINDEX_CHANGES));
        assert_eq!(slices.passes, tindex.passes.union(PassSet::FLOAT_SLICES));
        assert_eq!(
            branches.passes,
            slices.passes.union(PassSet::X1_PAST_BRANCHES)
        );
        assert_eq!(slots.passes, branches.passes.union(PassSet::SLOT_CALLS));
        assert_eq!(gaps.passes, slots.passes.union(PassSet::A64_GAPS));
        assert_eq!(pointers.passes, gaps.passes.union(PassSet::TAIL_POINTERS));
        assert_eq!(pads.passes, pointers.passes.union(PassSet::LANDING_PADS));
        assert_eq!(reads.passes, pads.passes.union(PassSet::CALL_READS));
        assert_eq!(clamps.passes, reads.passes.union(PassSet::GUARDED_CLAMPS));
        assert_eq!(
            subtract.passes,
            clamps.passes.union(PassSet::ARM_SUBTRACT_ZERO_SELECTS)
        );
        assert_eq!(linux.passes, subtract.passes.union(PassSet::LINUX_EXIT));
        assert_eq!(simd.passes, linux.passes.union(PassSet::SIMD_CONVERSIONS));
        assert!(!simd.has_stack_store_coverage());
        assert!(coverage.has_stack_store_coverage());
        assert_eq!(
            coverage.passes,
            simd.passes.union(PassSet::STACK_STORE_COVERAGE)
        );
        assert!(before_itanium_names().has_stack_store_coverage());
        assert!(
            !coverage.has_x64_call_evidence() && before_itanium_names().has_x64_call_evidence()
        );
        assert_eq!(
            evidence.passes,
            coverage.passes.union(PassSet::X64_CALL_EVIDENCE)
        );
        assert_eq!(
            addresses.passes,
            evidence.passes.union(PassSet::CODE_ADDRESSES)
        );
        assert_eq!(
            frame.passes,
            addresses.passes.union(PassSet::FRAME_POINTER_LOADS)
        );
        assert_eq!(replay.passes, frame.passes.union(PassSet::EXACT_DIVISION));
        assert_eq!(names.passes, replay.passes.union(PassSet::FRAME_TYPES));
        assert_eq!(spills.passes, names.passes.union(PassSet::SPILL_POINTERS));
        assert_eq!(spills, with_spill_pointers(names));
        assert_eq!(
            compare.passes,
            spills.passes.union(PassSet::FLOAT_COMPARE_OPERANDS)
        );
        assert_eq!(lanes.passes, compare.passes.union(PassSet::LANE_LOADS));
        assert_eq!(roles.passes, lanes.passes.union(PassSet::OPERAND_ROLES));
        assert_eq!(
            coprocessors.passes,
            roles.passes.union(PassSet::THUMB_COPROCESSORS)
        );
        assert_eq!(
            svc.passes,
            coprocessors.passes.union(PassSet::SVC_REGISTERS)
        );
        assert_eq!(targets.passes, svc.passes.union(PassSet::RETURN_TARGETS));
        assert_eq!(targets, with_arm_operands(spills));
        assert_eq!(
            aliases.passes,
            targets.passes.union(PassSet::FRAME_INDEX_ALIASES)
        );
        assert_eq!(
            floats.passes,
            aliases.passes.union(PassSet::FLOAT_RESULT_CALLS)
        );
        assert_eq!(
            reach.passes,
            floats.passes.union(PassSet::PAIR_RESULT_CALLS)
        );
        assert_eq!(reach, with_x64_reach(targets));
        assert_eq!(
            repeated.passes,
            reach.passes.union(PassSet::REPEATED_TAIL_JUMPS)
        );
        assert_eq!(
            mixed.passes,
            repeated.passes.union(PassSet::MIXED_TAIL_JUMPS)
        );
        assert_eq!(
            pointers_layer.passes,
            mixed.passes.union(PassSet::FORWARDED_FLOATS)
        );
        assert_eq!(pointers_layer, with_tail_jumps(reach));
        assert_eq!(before_frame_cursors(), with_unwind_owners(pointers_layer));
        assert_eq!(
            owners.passes,
            pointers_layer.passes.union(PassSet::UNWIND_OWNERS)
        );
        assert_eq!(cursors.passes, owners.passes.union(PassSet::FRAME_CURSORS));
        assert_eq!(cursors, with_frame_cursors(owners));
        assert_eq!(
            widths.passes,
            cursors.passes.union(PassSet::PROTOTYPE_WIDTHS)
        );
        assert_eq!(widths, with_prototype_widths(cursors));
        assert_eq!(runs.passes, widths.passes.union(PassSet::BYTE_RUNS));
        assert_eq!(runs, with_byte_runs(widths));
        assert_eq!(locals, with_frame_local_names(runs));
        assert_eq!(
            operands.passes,
            locals.passes.union(PassSet::FRAME_EFFECT_OPERANDS)
        );
        assert_eq!(operands, with_frame_effect_operands(locals));
        assert_eq!(spilled.passes, operands.passes.union(PassSet::SPILL_WIDTHS));
        assert_eq!(spilled, with_spill_widths(operands));
        assert_eq!(
            pointer_slots.passes,
            spilled.passes.union(PassSet::SLOT_TYPES)
        );
        assert_eq!(pointer_slots, with_slot_types(spilled));
        assert_eq!(
            typed.passes,
            pointer_slots.passes.union(PassSet::BYTE_ACCESS)
        );
        assert_eq!(typed, with_byte_access(pointer_slots));
        assert_eq!(typed, with_local_types(runs));
        let calls = PassSet::CALL_POINTERS.union(PassSet::CALL_WIDTHS);
        assert_eq!(called.passes, typed.passes.union(calls));
        assert_eq!(called, with_call_pointers(typed));
        assert_eq!(
            stack_slots.passes,
            called.passes.union(PassSet::ARGUMENT_SLOTS)
        );
        assert_eq!(stack_slots, with_argument_slots(called));
        assert_eq!(
            objects.passes,
            stack_slots.passes.union(PassSet::NAMED_OBJECTS)
        );
        assert_eq!(objects, with_named_objects(stack_slots));
        assert_eq!(
            arm32.passes,
            objects.passes.union(PassSet::ARM32_CALL_ARGUMENTS)
        );
        assert_eq!(arm32, with_arm32_call_arguments(objects));
        assert_eq!(
            aarch64.passes,
            arm32.passes.union(PassSet::AARCH64_CALL_ARGUMENTS)
        );
        assert_eq!(aarch64, with_aarch64_call_arguments(arm32));
        assert_eq!(scalar.passes, aarch64.passes.union(PassSet::SCALAR_FLOATS));
        assert_eq!(scalar, with_scalar_floats(aarch64));
        assert_eq!(pe.passes, scalar.passes.union(PassSet::PE_ZEROED_ARGUMENTS));
        assert_eq!(pe, with_pe_zeroed_arguments(scalar));
        assert_eq!(strings.passes, pe.passes.union(PassSet::STRING_SLOTS));
        assert_eq!(strings, with_string_slots(pe));
        assert_eq!(plt.passes, strings.passes.union(PassSet::PLT_ARGUMENTS));
        assert_eq!(plt, with_plt_arguments(strings));
        assert_eq!(
            words.passes,
            plt.passes.union(PassSet::ELF_I386_STACK_WORDS)
        );
        assert_eq!(words, with_elf_i386_stack_words(plt));
        assert_status_layer(words, status);
        assert_eq!(status.passes, words.passes.union(PassSet::SSA_PROVENANCE));
        assert_frame_declaration_layer(status, frames);
        assert_eq!(
            frames.passes,
            status.passes.union(PassSet::INDIVIDUAL_FRAME_DECLARATIONS)
        );
        assert_wrapper_layer(frames, wrapped);
        assert_eq!(
            wrapped.passes,
            frames.passes.union(PassSet::WRAPPER_STRUCT_POINTERS)
        );
        assert_caller_struct_layer(wrapped, counted);
        assert_eq!(
            counted.passes,
            wrapped.passes.union(PassSet::CALLER_STRUCTS)
        );
        assert_loop_counter_layer(counted, evidenced);
        assert_eq!(
            evidenced.passes,
            counted.passes.union(PassSet::LOOP_COUNTER_NAMES)
        );
        assert_pointer_evidence_layer(evidenced, extended);
        assert_eq!(
            extended.passes,
            evidenced.passes.union(PassSet::POINTER_EVIDENCE)
        );
        let forwarded = before_forwarded_pointers();
        assert_caller_width_layer(extended, forwarded, true);
        assert_eq!(
            forwarded.passes,
            extended.passes.union(PassSet::ARM32_CALLER_WIDTHS)
        );
        let framed = before_arm32_apcs_frames();
        assert_forwarded_pointer_layer(forwarded, framed, true);
        assert_eq!(
            framed.passes,
            forwarded.passes.union(PassSet::FORWARDED_POINTERS)
        );
        assert_apcs_frame_layer(framed, before_itanium_names(), true);
        assert_eq!(
            before_itanium_names().passes,
            framed.passes.union(PassSet::ARM32_APCS_FRAMES)
        );
        let returned = before_explicit_returns();
        assert_eq!(
            returned.id,
            before_itanium_names().id | ITANIUM_NAMES_PROFILE_OFFSET
        );
        assert_eq!(
            returned.passes,
            before_itanium_names().passes.union(PassSet::ITANIUM_NAMES)
        );
        assert_explicit_return_layer(returned, before_console(), true);
        assert_eq!(
            current().passes,
            returned.passes.union(PassSet::EXPLICIT_RETURNS)
        );
        let only = with_string_slots(before_code_addresses());
        assert!(
            only.has_string_slots()
                && !only.has_frame_effect_operands()
                && !only.has_prototype_widths()
        );
        assert_eq!(only.id ^ before_code_addresses().id, 1 << 113);
        assert!(!with_frame_effect_operands(before_code_addresses()).has_string_slots());
        assert!(!with_prototype_widths(before_code_addresses()).has_string_slots());
        let narrow = before_call_widths();
        assert_eq!(before_console().id, narrow.id | CALL_WIDTHS_PROFILE_OFFSET);
        assert_eq!(current().passes, narrow.passes.union(PassSet::CALL_WIDTHS));
        assert!(!linux.has_simd_conversions());
        assert!(before_itanium_names().has_simd_conversions());
        assert!(before_itanium_names().has_arm_subtract_zero_selects());
        assert!(!clamps.has_arm_subtract_zero_selects());
        assert!(
            before_itanium_names().has_arm_shared_void_exit() && !tail.has_arm_shared_void_exit()
        );
        assert!(before_itanium_names().has_source_conditions());
        assert!(before_itanium_names().has_floats_and_saves());
        assert!(before_itanium_names().has_current_signature_reads());
        assert!(before_itanium_names().has_call_boundaries());
        assert!(before_itanium_names().has_unwind_parts());
        assert!(before_itanium_names().has_source_expressions());
        assert!(before_itanium_names().has_entry_spill_types());
        assert!(before_itanium_names().has_called_starts());
        assert!(before_itanium_names().has_explicit_operands());
        assert!(before_itanium_names().has_loads_read_once());
        assert!(before_itanium_names().has_mba_carry_add());
        assert!(before_itanium_names().has_unoptimized_switches());
        assert!(
            before_itanium_names().has_source_returns()
                && before_itanium_names().has_source_structure()
        );
        assert!(before_itanium_names().has_valid_c());
        assert!(before_itanium_names().has_pair_results() && before_itanium_names().has_mba_add());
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
        assert_eq!(without_mba_add(before_pair_results()), before_mba_add());
        assert_eq!(
            without_pair_results(before_valid_c()),
            before_pair_results()
        );
        assert_eq!(without_valid_c(before_source_structure()), before_valid_c());
        assert_eq!(
            without_source_structure(before_source_returns()),
            before_source_structure()
        );
        assert_eq!(
            without_source_returns(before_unoptimized_switches()),
            before_source_returns()
        );
        assert_eq!(
            without_unoptimized_switches(before_mba_carry_add()),
            before_unoptimized_switches()
        );
        assert_eq!(
            without_mba_carry_add(before_loads_read_once()),
            before_mba_carry_add()
        );
        assert_eq!(
            without_loads_read_once(before_explicit_operands()),
            before_loads_read_once()
        );
        assert_eq!(
            without_explicit_operands(before_called_starts()),
            before_explicit_operands()
        );
        assert_eq!(
            without_called_starts(before_entry_spill_types()),
            before_called_starts()
        );
        assert_eq!(
            without_entry_spill_types(before_source_expressions()),
            before_entry_spill_types()
        );
        assert_eq!(
            without_source_expressions(before_unwind_parts()),
            before_source_expressions()
        );
        assert_eq!(
            without_unwind_parts(before_call_boundaries()),
            before_unwind_parts()
        );
        assert_eq!(
            without_call_boundaries(before_current_signature_reads()),
            before_call_boundaries()
        );
        assert_eq!(
            without_current_signature_reads(before_floats_and_saves()),
            before_current_signature_reads()
        );
        assert_eq!(
            without_floats_and_saves(before_source_conditions()),
            before_floats_and_saves()
        );
        assert_eq!(
            without_source_conditions(before_same_callee_answers()),
            before_source_conditions()
        );
        assert_eq!(
            without_same_callee_answers(before_arm32_tail_entries()),
            before_same_callee_answers()
        );
        assert_eq!(
            without_arm32_tail_entries(before_arm_shared_void_exit()),
            before_arm32_tail_entries()
        );
        assert_eq!(
            without_arm_shared_void_exit(before_leavew()),
            before_arm_shared_void_exit()
        );
        assert_eq!(
            without_x64_call_evidence(without_rendering(before_itanium_names())),
            before_x64_call_evidence()
        );
        assert_eq!(
            without_stack_store_coverage(before_x64_call_evidence()),
            before_stack_store_coverage()
        );
        assert_eq!(
            without_simd_conversions(before_stack_store_coverage()),
            before_simd_conversions()
        );
        assert_eq!(
            without_linux_exit(before_simd_conversions()),
            before_linux_exit()
        );
        assert_eq!(
            without_arm_subtract_zero_selects(before_linux_exit()),
            before_arm_subtract_zero_selects()
        );
        assert_eq!(
            without_guarded_clamps(before_arm_subtract_zero_selects()),
            before_guarded_clamps()
        );
        assert_eq!(
            without_call_reads(before_guarded_clamps()),
            before_call_reads()
        );
        assert_eq!(
            without_landing_pads(before_call_reads()),
            before_landing_pads()
        );
        assert_eq!(
            without_tail_pointers(before_landing_pads()),
            before_tail_pointers()
        );
        assert_eq!(without_a64_gaps(before_tail_pointers()), before_a64_gaps());
        assert_eq!(without_slot_calls(before_a64_gaps()), before_slot_calls());
        assert_eq!(
            without_x1_past_branches(before_slot_calls()),
            before_x1_past_branches()
        );
        assert_eq!(
            without_float_slices(before_x1_past_branches()),
            before_float_slices()
        );
        assert_eq!(
            without_tindex_changes(before_float_slices()),
            before_tindex_changes()
        );
        assert_eq!(
            without_darwin_exit(before_tindex_changes()),
            before_darwin_exit()
        );
        assert_eq!(without_arm64e_x1(before_darwin_exit()), before_arm64e_x1());
        assert_eq!(
            without_arm_predicated_selects(before_arm64e_x1()),
            before_arm_predicated_selects()
        );
        assert_eq!(
            without_leavew(before_arm_predicated_selects()),
            before_leavew()
        );
    }

    fn elf_i386_leaf(start: u64, code: &[u8]) -> crate::analysis::FunctionGraph {
        use crate::x86_32_abi::tests::{block, graph};

        let mut block = block(start, code, &[]);
        // The PE test helper only records explicit branch destinations.
        for record in &mut block.instructions {
            if record.flow == "next" {
                record
                    .successors
                    .push(record.address + u64::from(record.size));
            }
        }
        let mut body = graph(vec![block]);
        body.format = "elf".to_owned();
        body
    }

    #[test]
    fn elf_i386_stack_words_bound_the_scan_to_the_origin_limit() {
        use super::super::origin::MAX_ORIGIN_MEMBERS;

        // A word read and a plain return count toward the same limit.
        let mut code = vec![0x90; MAX_ORIGIN_MEMBERS - 2];
        code.extend([0x8b, 0x44, 0x24, 4, 0xc3]);
        let at_limit = elf_i386_leaf(0x401000, &code);
        assert!(for_graph(before_itanium_names(), &at_limit).has_elf_i386_stack_words());
        code.insert(0, 0x90);
        let over = elf_i386_leaf(0x401000, &code);
        assert_eq!(over.instruction_count, MAX_ORIGIN_MEMBERS + 1);
        let old = for_graph(before_elf_i386_stack_words(), &over);
        assert_eq!(for_graph(before_itanium_names(), &over), old);
        assert_eq!(
            for_graph_with_callees(
                before_itanium_names(),
                &over,
                &super::super::calls::NoCallees
            ),
            old
        );
    }

    #[test]
    fn elf_i386_stack_words_require_a_word_source() {
        let check = |bytes: &[u8], selected| {
            let body = elf_i386_leaf(0x401000, bytes);
            assert_eq!(
                for_graph(before_itanium_names(), &body).has_elf_i386_stack_words(),
                selected
            );
            assert_eq!(elf_i386_stack_candidate(&body), selected);
        };
        // Register destination with a word source, including an ALU read
        // after loading the second word, and a three-operand multiply.
        check(&[0x8b, 0x44, 0x24, 4, 0xc3], true);
        check(&[0x8b, 0x44, 0x24, 8, 0x03, 0x44, 0x24, 4, 0xc3], true);
        check(&[0x6b, 0x44, 0x24, 4, 7, 0xc3], true);
        check(&[0x0f, 0x1f, 0x44, 0x24, 4, 0xc3], false); // nop
        check(&[0x89, 0x44, 0x24, 4, 0xc3], false); // store eax
        check(&[0x8d, 0x44, 0x24, 4, 0xc3], false); // lea
        check(&[0x01, 0x44, 0x24, 4, 0xc3], false); // add to memory
        check(&[0x8b, 0x64, 0x24, 4, 0xc3], false); // write esp
        check(&[0x8b, 0x44, 0x24, 4, 0x89, 0x44, 0x24, 4, 0xc3], false);

        // The comparison can read either operand from the stack. A later
        // proof must establish the use of its result.
        check(&[0x3b, 0x44, 0x24, 4, 0xc3], true); // cmp eax,[esp+4]
        check(&[0x39, 0x44, 0x24, 4, 0xc3], true); // cmp [esp+4],eax
        check(&[0x81, 0x7c, 0x24, 4, 7, 0, 0, 0, 0xc3], true);
        check(&[0x83, 0x7c, 0x24, 4, 7, 0xc3], true);
        check(&[0x38, 0x44, 0x24, 4, 0xc3], false); // cmp byte
        check(&[0x66, 0x3b, 0x44, 0x24, 4, 0xc3], false); // cmp word
        check(&[0x39, 0x44, 0x04, 4, 0xc3], false); // indexed
        check(&[0x39, 0x64, 0x24, 4, 0xc3], false); // cmp [esp+4],esp
        check(&[0x85, 0x44, 0x24, 4, 0xc3], false); // test
        check(&[0x0f, 0x45, 0x44, 0x24, 4, 0xc3], false); // cmovne
    }

    #[test]
    fn elf_i386_stack_words_require_a_verified_straight_line_candidate() {
        use crate::analysis::{AnalysisStatus, BoundaryConfidence, FunctionGraph, GoCallEvidence};

        let leaf = elf_i386_leaf;
        let check = |body: &FunctionGraph, candidate: bool| {
            assert_eq!(elf_i386_stack_candidate(body), candidate);
            let callees = super::super::calls::NoCallees;
            for old in [before_elf_i386_stack_words(), before_code_addresses()] {
                let request = with_elf_i386_stack_words(old);
                let earlier = for_graph(old, body);
                assert!(!earlier.has_elf_i386_stack_words());
                let chosen = for_graph(request, body);
                let expected = earlier.id | if candidate { 1 << 104 } else { 0 };
                assert_eq!(chosen.id, expected, "{body:?}");
                assert_eq!(chosen.has_elf_i386_stack_words(), candidate);
                assert_eq!(profile(expected), Some(chosen));
                assert_eq!(for_graph(chosen, body), chosen);
                assert_eq!(for_graph_with_callees(request, body, &callees), chosen);
                assert_eq!(for_graph_with_callees(chosen, body, &callees), chosen);
            }
        };
        let start = 0x401000;
        let read = [0x8b, 0x44, 0x24, 4, 0xc3];
        let good = leaf(start, &read);
        check(&good, true);
        // disp32 and a redundant SIB scale with no index.
        check(&leaf(start, &[0x8b, 0x84, 0xe4, 4, 0, 0, 0, 0xc3]), true);
        check(&leaf(0xffff_fffc, &read), false);
        for bytes in [
            &[0xc3][..],
            &[0x8b, 0x44, 0x24, 8, 0xc3],
            &[0x8b, 0x44, 0x04, 4, 0xc3],
            &[0xb8, 0x44, 0x24, 4, 0, 0xc3],
            &[0x66, 0x8b, 0x44, 0x24, 4, 0xc3],
            &[0x8b, 0x44, 0x24, 4, 0xc2, 0, 0],
            &[0x8b, 0x44, 0x24, 4, 0xcb],
            &[0x8b, 0x44, 0x24, 4, 0xff, 0xd0, 0xc3],
            &[0x8b, 0x44, 0x24, 4, 0xeb, 0],
        ] {
            check(&leaf(start, bytes), false);
        }
        for segment in [0x26, 0x2e, 0x36, 0x3e, 0x64, 0x65] {
            check(&leaf(start, &[segment, 0x8b, 0x44, 0x24, 4, 0xc3]), false);
        }
        let reject = |change: fn(&mut FunctionGraph)| {
            let mut body = good.clone();
            change(&mut body);
            check(&body, false);
        };
        reject(|body| body.format = "pe".to_owned());
        reject(|body| body.format = "macho".to_owned());
        reject(|body| body.format = "xbe".to_owned());
        reject(|body| body.architecture = "x86_64".to_owned());
        reject(|body| body.architecture = "arm".to_owned());
        reject(|body| body.status = AnalysisStatus::Partial);
        reject(|body| body.boundary_confidence = BoundaryConfidence::Inferred);
        reject(|body| body.call_targets.push(body.entry));
        reject(|body| body.warnings.push("unresolved".to_owned()));
        reject(|body| {
            body.exception_cleanup = super::super::macho_cleanup::tests::fixture().exception_cleanup
        });
        reject(|body| body.blocks.push(body.blocks[0].clone()));
        reject(|body| body.instruction_count += 1);
        reject(|body| body.entry += 1);
        reject(|body| body.blocks[0].successors.push(0));
        reject(|body| body.blocks[0].instructions[0].successors.clear());
        reject(|body| body.blocks[0].instructions[0].size += 1);
        reject(|body| body.blocks[0].instructions[1].address += 1);
        reject(|body| body.blocks[0].instructions[1].successors.push(0));
        reject(|body| {
            body.blocks[0].instructions[0].go_call = Some(Box::new(GoCallEvidence {
                layout: crate::go_pclntab::GoPclnLayout::Go120,
                caller_entry: body.entry,
                caller_table_entry_file_offset: 8,
                callee: None,
                stack_callee: None,
                abi: None,
            }));
        });
        // Even an already selected profile must lose the bit on a partial graph.
        let chosen = for_graph(before_itanium_names(), &good);
        let mut partial = good.clone();
        partial.status = AnalysisStatus::Partial;
        assert_eq!(
            for_graph(chosen, &partial),
            for_graph(before_elf_i386_stack_words(), &partial)
        );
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
        let selected = for_graph(before_itanium_names(), &graph);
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
        // The dispatcher after it (row 85) selects it for such a graph.
        assert!(!before_itanium_names().names_pe32_import_thunks());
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
        let selected = for_graph(before_itanium_names(), &calls);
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

    /// Row 85 is selected only for an ARM32 graph whose selection is the
    /// plain native row; every other graph keeps row 84's selection, and
    /// row 84 and earlier keep the native row for an ARM32 graph, so the
    /// artifacts stored under them keep their bytes.
    #[test]
    fn row_85_selects_arm32_graphs_and_earlier_rows_keep_the_native_row() {
        let row = arm32_indirect();
        assert_eq!(row.id, ARM32_INDIRECT_PROFILE);
        assert_eq!(row.ir_schema, ARM32_INDIRECT_IR_SCHEMA_VERSION);
        assert_eq!(profile(ARM32_INDIRECT_PROFILE), Some(row));
        assert!(row.names_arm32_frame());
        assert!(with_readable(with_call_site_evidence(row)).names_arm32_frame());
        assert!(before_itanium_names().names_arm32_frame());
        for earlier in [
            pe_i386_import_thunks(),
            system_float_values(),
            i386_abi(),
            native(),
        ] {
            assert!(!earlier.names_arm32_frame(), "{}", earlier.id);
        }
        // bx lr, in a Thumb graph.
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.architecture = "arm".to_owned();
        graph.arm_mode = Some(crate::arm32::ArmMode::Thumb);
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("7047").unwrap();
        graph.blocks[0].instructions[0].size = 2;
        let callees = super::super::calls::NoCallees;
        for format in ["elf", "raw_firmware"] {
            graph.format = format.to_owned();
            let selected = for_graph(before_itanium_names(), &graph);
            assert_eq!(base_profile_id(selected.id), ARM32_INDIRECT_PROFILE);
            assert_eq!(profile(selected.id), Some(selected));
            assert_eq!(for_graph(selected, &graph), selected);
            assert_eq!(
                for_graph_with_callees(before_itanium_names(), &graph, &callees),
                selected
            );
            assert_eq!(for_graph(row, &graph), row);
            assert_eq!(for_graph_with_callees(row, &graph, &callees), row);
            // Row 84, the dispatcher before it, keeps the native row.
            assert_eq!(for_graph(pe_i386_import_thunks(), &graph), native());
            assert_eq!(
                for_graph_with_callees(pe_i386_import_thunks(), &graph, &callees),
                native()
            );
        }
        // A Mach-O ARM32 graph is lifted only as Thumb of the ARMv7 schema.
        graph.format = "macho".to_owned();
        assert_eq!(for_graph(row, &graph), native());
        graph.schema_version = crate::analysis::MACHO_ARMV7_THUMB_SCHEMA;
        assert_eq!(for_graph(row, &graph), row);
        // ARMv7 Mach-O has no dedicated byte-run sweep key.
        assert_eq!(
            for_graph(before_slot_types(), &graph),
            for_graph(before_byte_runs(), &graph)
        );
        assert_eq!(
            for_graph_with_callees(before_slot_types(), &graph, &callees),
            for_graph_with_callees(before_byte_runs(), &graph, &callees)
        );
        assert_eq!(
            for_graph(before_itanium_names(), &graph),
            with_slot_layers(for_graph(before_byte_runs(), &graph))
        );
        graph.arm_mode = Some(crate::arm32::ArmMode::Arm);
        assert_eq!(for_graph(row, &graph), native());
        // A graph without a verified mode, or of another architecture,
        // keeps row 84's selection.
        graph.format = "elf".to_owned();
        graph.arm_mode = None;
        assert_eq!(
            for_graph(row, &graph),
            for_graph(pe_i386_import_thunks(), &graph)
        );
        graph.arm_mode = Some(crate::arm32::ArmMode::Arm);
        assert_eq!(for_graph(row, &graph), row);
        let previous = profile(
            before_itanium_names().id - ARM32_INDIRECT_PROFILE + PE_I386_IMPORT_THUNKS_PROFILE,
        )
        .unwrap();
        assert_eq!(base_profile_id(previous.id), PE_I386_IMPORT_THUNKS_PROFILE);
        assert!(!previous.names_arm32_frame());
        for architecture in ["aarch64", "x86_64", "i386", "mipsel"] {
            graph.architecture = architecture.to_owned();
            graph.arm_mode = None;
            assert_eq!(
                for_graph(row, &graph),
                for_graph(pe_i386_import_thunks(), &graph),
                "{architecture}"
            );
            // before_itanium_names() selects for it what the same twin of row 84
            // selects: the published dispatcher before row 85.
            assert_eq!(
                for_graph(before_itanium_names(), &graph),
                for_graph(previous, &graph),
                "{architecture}"
            );
        }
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
            instruction.bytes = crate::analysis::RecordBytes::from_hex(bytes).unwrap();
            instruction.flow = flow.to_owned().into();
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
            let chosen = for_graph(before_itanium_names(), &graph);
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
        instructions[0].bytes = crate::analysis::RecordBytes::from_hex("F30FE6C8").unwrap(); // cvtdq2pd xmm1, xmm0
        instructions[0].flow = "next".into();
        instructions[0].text = "unrelated disassembly".to_owned();

        // The dispatcher of sweep profile v113 selects row 72 and today's
        // row 74; every earlier dispatcher keeps the profile it selected
        // before.
        let row = x86_packed_convert();
        assert_eq!(row.id, 72);
        assert_eq!(row.ir_schema, 48);
        assert_eq!(profile(72), Some(row));
        assert_eq!(for_graph(row, &graph), row);
        let selected = for_graph(before_itanium_names(), &graph);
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
        extract.bytes = crate::analysis::RecordBytes::from_hex("c5f97ec0").unwrap(); // vmovd eax, xmm0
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
            graph.blocks[0].instructions[0].bytes =
                crate::analysis::RecordBytes::from_hex(bytes).unwrap();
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
            graph.blocks[0].instructions[0].bytes =
                crate::analysis::RecordBytes::from_hex(bytes).unwrap();
            let expected = if selected { row } else { native() };
            assert_eq!(for_graph(row, &graph), expected, "{bytes}");
            assert_eq!(for_graph(aarch64_system_dispatch(), &graph), native());
            let chosen = for_graph(before_itanium_names(), &graph);
            assert_eq!(chosen.reports_unrendered_xmm_results(), selected, "{bytes}");
        }
        assert!(!native().reports_unrendered_xmm_results());
        assert!(!x86_vex_extract().reports_unrendered_xmm_results());
        assert!(!aarch64_system_dispatch().reports_unrendered_xmm_results());
        assert!(with_readable(row).reports_unrendered_xmm_results());
        assert!(!with_readable(row).renders_xmm_values());
        // Other formats and architectures keep their earlier profile.
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("f30fe6c8").unwrap();
        assert_eq!(for_graph(row, &graph), row);
        graph.format = "elf".to_owned();
        assert_eq!(for_graph(row, &graph), native());
        graph.format = "pe".to_owned();
        graph.blocks[0].instructions[0].flow = "invalid".into();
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
        instruction.flow = "next".into();
        instruction.text = "unrelated disassembly".to_owned();
        instruction.bytes = crate::analysis::RecordBytes::from_hex("238c206E").unwrap(); // register CMEQ
        assert_eq!(select(&graph), aarch64_vector_compare_add());
        assert_eq!(for_graph(pre_ppu_condition(), &graph), native());

        graph.format = "macho".to_owned();
        assert_eq!(select(&graph), native());
        graph.format = "elf".to_owned();
        graph.architecture = "aarch64_ilp32".to_owned();
        assert_eq!(select(&graph), native());
        graph.architecture = "aarch64".to_owned();

        graph.blocks[0].instructions[0].flow = "invalid".into();
        assert_eq!(select(&graph), native());
        graph.blocks[0].instructions[0].flow = "next".into();
        graph.blocks[0].instructions[0].address = 0x1001;
        assert_eq!(select(&graph), native());
        graph.blocks[0].instructions[0].address = 0x1000;
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("c58ce72e").unwrap(); // reserved 1D
        assert_eq!(select(&graph), native());
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("a0423bd5").unwrap(); // DIT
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
        instruction.flow = "next".into();
        instruction.bytes = crate::analysis::RecordBytes::from_hex("238c206e").unwrap();
        let mut aes = instruction.clone();
        aes.address = 0x1004;
        aes.bytes = crate::analysis::RecordBytes::from_hex("4048284e").unwrap();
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
        graph.blocks[0].instructions[1].flow = "invalid".into();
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
        instruction.bytes = crate::analysis::RecordBytes::from_hex("238c206e").unwrap(); // register CMEQ
        instruction.flow = "next".into();
        // The dispatcher `before_itanium_names()` used before IR schema 47; `before_itanium_names()`
        // selects the same profile, or its system twin when schema 47 lifts
        // an instruction the selected profile's schema leaves opaque.
        let selected = |graph: &crate::analysis::FunctionGraph| {
            let earlier = for_graph_with_callees(before_readable(), graph, &ArcImport);
            let now = without_readable(for_graph_with_callees(
                before_itanium_names(),
                graph,
                &ArcImport,
            ));
            // before_itanium_names() selects row 83 over a plain AArch64 selection (the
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
        indirect_call.bytes = crate::analysis::RecordBytes::from_hex("00003fd6").unwrap(); // blr x0
        indirect_call.flow = "indirect_call".into();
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
        dit.bytes = crate::analysis::RecordBytes::from_hex("a0423bd5").unwrap(); // MRS X0, DIT
        graph.blocks[0].instructions.push(dit);
        assert_eq!(archived(&graph), macho_arc());
        assert_eq!(selected(&graph), with_call_site_evidence(archived(&graph)));

        graph.call_targets.clear();
        graph.exception_cleanup = None;
        assert_eq!(archived(&graph), aarch64_dit());
        // before_itanium_names() selects row 83 over the plain AArch64 DIT row (its
        // schema 60 lifts the DIT read), so the system twin of the earlier
        // selection is not what it keeps.
        let now = without_readable(for_graph_with_callees(
            before_itanium_names(),
            &graph,
            &ArcImport,
        ));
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
            instruction.bytes = crate::analysis::RecordBytes::from_hex("a0423bd5").unwrap(); // MRS X0, DIT
            instruction.flow = "next".into();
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
        instruction.flow = "next".into();
        instruction.bytes = crate::analysis::RecordBytes::from_hex("238c206e").unwrap(); // register CMEQ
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
        mrs.bytes = crate::analysis::RecordBytes::from_hex("81d038d5").unwrap(); // mrs x1, tpidr_el1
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
        graph.blocks[0].instructions[1].flow = "invalid".into();
        assert_eq!(
            without_readable(for_graph(before_objc_messages(), &graph)),
            with_qualified_abi_header(with_terminal_noreturn_abi(with_objc_arc_contracts(
                with_explicit_call_arguments(for_graph(
                    with_call_site_evidence(x86_vex_extract()),
                    &graph,
                ))
            )))
        );
        graph.blocks[0].instructions[1].flow = "next".into();
        graph.architecture = "x86_64".to_owned();
        assert!(!is_system_twin(
            without_readable(for_graph(before_objc_messages(), &graph)).id
        ));
        // Every twin id is unique and round-trips.
        for row in NATIVE.iter() {
            let twin = &twins(4)[(row.id - NATIVE_HIR_PROFILE) as usize];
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
