use std::collections::{BTreeMap, BTreeSet, VecDeque};

use anyhow::{Context, Result, bail, ensure};
use iced_x86::{
    Code, CodeSize, Decoder, DecoderOptions, FlowControl, Formatter, MasmFormatter, Mnemonic,
    OpKind,
};
use serde::{Deserialize, Serialize};
use yaxpeax_arm::armv8::a64::{DecodeError as ArmDecodeError, Instruction as ArmInstruction};

use crate::aarch64;
use crate::arm32::{self, ArmLocation, ArmMode, DecodeProfile};
use crate::go_pclntab::GoPclnLayout;
use crate::image::{GoImageFunctions, Image, PeUnwindRule};
use crate::pe_import_calls::{self, PeImportTransfer};
pub use crate::thumb_it::ThumbItSlot;
use crate::thumb_it::{ThumbItState, ThumbItStep};

#[path = "analysis_arm_unapplied.rs"]
mod arm_unapplied;

const READ_CHUNK: usize = 16 * 1024;
const MAX_CACHED_WINDOWS: usize = 4;
const MAX_X86_INSTRUCTION_BYTES: u64 = 15;
const MAX_INSTRUCTIONS_PER_BLOCK: usize = 256;
const HARD_MAX_INSTRUCTIONS: usize = 250_000;
const HARD_MAX_BLOCKS: usize = 20_000;
const MAX_WARNINGS: usize = 128;
/// Prefix of the warning that records why a call has no fallthrough edge.
pub const NORETURN_WARNING_PREFIX: &str = "noreturn: ";
/// The evidence of a Linux system call that does not return to the next
/// instruction (`exit`, `exit_group`, `rt_sigreturn`; [`linux_syscalls`]),
/// followed by its address.
pub const LINUX_EXIT_WARNING_PREFIX: &str = "noreturn: system call at ";

/// The evidence of a Darwin `exit` system call that ends its path
/// ([`darwin_syscalls`]), followed by its address.
pub const DARWIN_EXIT_WARNING_PREFIX: &str = "noreturn: system call at ";
/// Prefix of the warning that records why a direct jump's target is not
/// traversed: it is the start of another function.
pub const TAIL_JUMP_WARNING_PREFIX: &str = "tail jump: ";
/// Prefix of the graph warnings that name an Xbox 360 call of a register
/// save helper (`annotate_xenon_saves`).
pub const REGISTER_SAVE_WARNING_PREFIX: &str = "register save: ";
/// Prefix of the warning that records why the code after a call is not
/// traversed although nothing proves that the callee does not return: the
/// bytes there belong to another function, by the image's own tables. The
/// call either does not return there or control continues outside this
/// function, and the graph is partial for it (issue #24).
pub const FUNCTION_END_WARNING_PREFIX: &str = "function end: ";
/// Starts the graph warning that names the relocation sites of a function
/// that the layout of a relocatable ARM object left unapplied (see
/// `arm32_unapplied_relocations`). The graph is partial for it.
pub const UNAPPLIED_RELOCATION_WARNING_PREFIX: &str = "unapplied relocations: ";
/// The graph warning of a function with two return instructions in an ELF
/// AArch64 or ARM32 image whose sweep plans a key without the
/// explicit-returns layer (a big-endian image, an ELF32 AArch64 one: see
/// `Image::elf_sweep_states_returns`). A graph does not say which byte order
/// or ELF class its image has, so this warning is what tells the profile
/// selection of a one-function request to leave the layer out as the
/// image's sweep does (`decompile::profile::select_rendering`).
pub const BARE_RETURNS_WARNING: &str = "returns: a path that leaves the result register as the \
     function received it prints `return;`, as in a sweep of this image: the text that states \
     the register at every return is made for little-endian ELF64 AArch64 and little-endian \
     ELF32 ARM images only";
/// Bounds of the traversal that looks for a return path in a callee.
const NORETURN_PROOF_LIMITS: Limits = Limits {
    max_instructions: 256,
    max_blocks: 64,
};
/// Callees examined below the analyzed function for a return path.
const MAX_NORETURN_DEPTH: u32 = 2;
/// Rounds of refinement by noreturn calls and recovered tables.
const MAX_REFINEMENTS: usize = 8;
/// Dispatch tables recovered in one function.
const MAX_FUNCTION_TABLES: usize = 64;
/// Jump tables proposed for one function and then rejected before recovery
/// stops proposing. Every proposal costs one traversal of the whole
/// function, and only accepted tables count toward
/// [`MAX_FUNCTION_TABLES`]: without this bound a function of thousands of
/// dispatch-shaped jumps that fail verification paid thousands of
/// traversals. A rejected proposal is unusual in compiled code (the guard
/// was bypassed or a destination rewrote the selector), and a proposal
/// rejected in every one of the [`MAX_REFINEMENTS`] rounds counts once per
/// round, so this allows 32 such jumps in one function.
const MAX_REJECTED_TABLES: usize = 4 * MAX_FUNCTION_TABLES;
/// Prefix of the warning left when [`MAX_REJECTED_TABLES`] stopped
/// jump-table recovery in a function.
const TABLE_PROPOSALS_WARNING_PREFIX: &str = "jump-table recovery stopped: ";

/// The count of rejected jump-table proposals of one function.
#[derive(Debug, Default)]
struct TableProposals {
    rejected: usize,
    /// A proposal was not tried because the limit was reached.
    refused: bool,
}

impl TableProposals {
    /// Whether one more proposal may be traversed. A refusal is remembered
    /// for the function's warning.
    fn may_try(&mut self) -> bool {
        if self.rejected >= MAX_REJECTED_TABLES {
            self.refused = true;
            return false;
        }
        true
    }

    fn rejected(&mut self) {
        self.rejected += 1;
    }

    /// The warning for a function whose recovery stopped at the limit.
    fn warning(&self) -> Option<String> {
        self.refused.then(|| {
            format!(
                "{TABLE_PROPOSALS_WARNING_PREFIX}{} proposed tables were rejected; indirect \
                 jumps not yet resolved were left unresolved",
                self.rejected
            )
        })
    }
}

/// Whether a symbol or import name is a well-known function that does not
/// return to its caller. The list is evidence, not proof: a program can
/// define its own function with one of these names.
///
/// `defined` says the name belongs to a function defined in the image (a
/// symbol or runtime table row) rather than to an import. Short names that
/// programs commonly give their own, returning, helpers are trusted only
/// for imports; a defined function that really never returns is still found
/// by the bounded return-path traversal.
pub(crate) fn is_noreturn_name(name: &str, defined: bool) -> bool {
    /// `err(3)` and friends of BSD libc, and the C++ `terminate`.
    const IMPORT_ONLY: &[&str] = &["err", "errx", "verr", "verrx", "terminate"];
    if defined && IMPORT_ONLY.contains(&name) {
        return false;
    }
    // Go bounds, nil and arithmetic panics: `runtime.panicIndex`,
    // `runtime.goPanicSliceAcap`, `runtime.panicdivide`. Not a method or
    // closure (a further `.`), and not `runtime.panicCheck1` or
    // `runtime.panicCheck2`, which return to the panic helper that called
    // them unless the fault is inside the runtime.
    let go_panic = ["runtime.panic", "runtime.goPanic"].iter().any(|prefix| {
        name.strip_prefix(prefix)
            .is_some_and(|rest| !rest.contains('.') && !rest.starts_with("Check"))
    });
    const EXACT: &[&str] = &[
        // C and POSIX
        "exit",
        "_exit",
        "_Exit",
        "abort",
        "quick_exit",
        "pthread_exit",
        "longjmp",
        "_longjmp",
        "siglongjmp",
        "__longjmp_chk",
        "err",
        "errx",
        "verr",
        "verrx",
        // Compiler and libc support
        "__stack_chk_fail",
        "__stack_chk_fail_local",
        "__assert_fail",
        "__assert_rtn",
        "__assert",
        "__assert_perror_fail",
        "__fortify_fail",
        "__chk_fail",
        "__libc_fatal",
        // C++ runtime
        "__cxa_throw",
        "__cxa_rethrow",
        "__cxa_bad_cast",
        "__cxa_bad_typeid",
        "__cxa_pure_virtual",
        "__cxa_call_unexpected",
        "__cxa_throw_bad_array_new_length",
        "_Unwind_Resume",
        "_ZSt9terminatev",
        "_ZSt10unexpectedv",
        "?terminate@@YAXXZ",
        "terminate",
        "__std_terminate",
        "_CxxThrowException",
        "__ExceptionPtrRethrow",
        // Objective-C runtime (declared `__attribute__((noreturn))` in
        // `objc/objc-exception.h`)
        "objc_exception_throw",
        "objc_exception_rethrow",
        "objc_terminate",
        // Windows
        "ExitProcess",
        "ExitThread",
        // Not FatalAppExitA/W: the SDK does not declare them noreturn and
        // documents a debug kernel that lets the caller continue.
        "FatalExit",
        "RaiseFailFastException",
        "RtlRaiseStatus",
        "RtlExitUserProcess",
        "RtlExitUserThread",
        "_invoke_watson",
        "_invalid_parameter_noinfo_noreturn",
        "__report_rangecheckfailure",
        "__report_gsfailure",
        "_amsg_exit",
        // Rust
        "rust_begin_unwind",
        "__rust_start_panic",
        "rust_panic",
        // Go
        "runtime.throw",
        "runtime.fatal",
        "runtime.fatalthrow",
        "runtime.fatalpanic",
        "runtime.gopanic",
        "runtime.exit",
        "runtime.abort",
        "runtime.Goexit",
        "os.Exit",
        "runtime.throwinit",
        "runtime.sigpanic",
    ];
    EXACT.contains(&name)
        // libstdc++ throw helpers, such as std::__throw_bad_alloc().
        || (name.starts_with("_ZSt") && name.contains("__throw_"))
        // core::panicking::* and std::process::{abort, exit}, legacy and v0
        // mangling. `<core::panicking::AssertKind as Debug>::fmt` returns.
        || (name.contains("4core9panicking") && !name.contains("AssertKind"))
        || name.contains("3std7process5abort")
        || name.contains("3std7process4exit")
        || name.contains("5alloc5alloc18handle_alloc_error")
        || go_panic
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum InstructionSet {
    X86,
    X86_32,
    /// 16-bit x86 in real-addressed mode: the code of a 16-bit NE module,
    /// decoded with iced-x86's 16-bit decoder over the segment-linearized
    /// address space.
    X86_16,
    Aarch64,
    Arm32(ArmMode),
    MipsI,
    R5900,
    Cell(crate::cell_decode::CellIsa),
    Riscv(crate::riscv::Xlen),
    Power(crate::power::Variant),
    Sparc(crate::sparc::Variant),
    Avr,
    Xtensa,
    Mips(crate::mips64::Variant),
    M68k(crate::m68k::Cpu),
}

impl InstructionSet {
    pub(crate) fn for_image(image: &Image) -> Option<Self> {
        if image.info.architecture == "arm" && !image.is_arm32_elf() {
            return None;
        }
        if crate::cell_decode::CellIsa::for_architecture(&image.info.architecture).is_some()
            && image.cell_code_ranges().is_none()
        {
            return None;
        }
        Self::for_format(&image.info.format, &image.info.architecture)
    }

    pub(crate) fn for_format(format: &str, architecture: &str) -> Option<Self> {
        match architecture {
            "x86_64" => Some(Self::X86),
            "i386" if matches!(format, "elf" | "pe" | crate::xbe::FORMAT) => Some(Self::X86_32),
            // A 16-bit NE module is 16-bit x86 code, segmented.
            crate::ne::ARCHITECTURE if format == crate::ne::FORMAT => Some(Self::X86_16),
            // Raw ARM32 firmware views (raw_firmware) decode like ARM ELF code.
            "arm" if matches!(format, "elf" | "raw_firmware") => Some(Self::Arm32(ArmMode::Arm)),
            "mipsel" if matches!(format, "elf" | "ps-x-exe") => Some(Self::MipsI),
            crate::mips::R5900_ARCHITECTURE if format == "elf" => Some(Self::R5900),
            architecture if aarch64::is_aarch64(architecture) => Some(Self::Aarch64),
            crate::riscv::RV64_ARCHITECTURE | crate::riscv::RV32_ARCHITECTURE
                if format == "elf" =>
            {
                crate::riscv::Xlen::for_architecture(architecture).map(Self::Riscv)
            }
            crate::power::PPC32_ARCHITECTURE if format == "elf" => {
                Some(Self::Power(crate::power::Variant::Ppc32))
            }
            crate::power::PPC32_ARCHITECTURE if format == crate::dol::FORMAT => {
                Some(Self::Power(crate::power::Variant::Ppc32Gekko))
            }
            crate::power::PPC64_ARCHITECTURE | crate::power::PPC64LE_ARCHITECTURE
                if format == "elf" =>
            {
                crate::power::Variant::for_architecture(architecture).map(Self::Power)
            }
            crate::power::XENON_ARCHITECTURE if format == "pe" => {
                Some(Self::Power(crate::power::Variant::Xenon))
            }
            crate::sparc::SPARC32_ARCHITECTURE | crate::sparc::SPARC64_ARCHITECTURE
                if format == "elf" =>
            {
                crate::sparc::Variant::for_architecture(architecture).map(Self::Sparc)
            }
            crate::avr::ARCHITECTURE if format == "elf" => Some(Self::Avr),
            architecture if format == "elf" && crate::xtensa::is_xtensa(architecture) => {
                Some(Self::Xtensa)
            }
            // Raw 68000-family images (raw_firmware views with a load address).
            architecture if format == "raw_firmware" => {
                crate::m68k::Cpu::for_architecture(architecture).map(Self::M68k)
            }
            architecture
                if format == "elf"
                    && crate::mips64::Variant::for_architecture(architecture).is_some() =>
            {
                crate::mips64::Variant::for_architecture(architecture).map(Self::Mips)
            }
            architecture if format == "elf" => {
                crate::cell_decode::CellIsa::for_architecture(architecture).map(Self::Cell)
            }
            _ => None,
        }
    }

    pub(crate) fn max_instruction_bytes(self) -> usize {
        match self {
            Self::X86 | Self::X86_32 | Self::X86_16 => MAX_X86_INSTRUCTION_BYTES as usize,
            Self::Aarch64 => aarch64::INSTRUCTION_BYTES,
            Self::Arm32(_)
            | Self::MipsI
            | Self::R5900
            | Self::Cell(_)
            | Self::Riscv(_)
            | Self::Sparc(_)
            // 32-bit AVR instructions (`lds`, `sts`, `jmp`, `call`).
            | Self::Avr => 4,
            Self::Xtensa => 3,
            Self::Mips(_) => 4,
            Self::M68k(_) => crate::m68k::MAX_INSTRUCTION_BYTES,
            // Power10 prefixed instructions are 8 bytes.
            Self::Power(_) => 8,
        }
    }

    pub(crate) fn is_aligned(self, address: u64) -> bool {
        match self {
            Self::Aarch64
            | Self::Arm32(ArmMode::Arm)
            | Self::MipsI
            | Self::R5900
            | Self::Cell(_)
            | Self::Power(_)
            | Self::Sparc(_) => address.is_multiple_of(4),
            Self::Mips(_) => address.is_multiple_of(4),
            // Compressed instructions align every instruction to 2 bytes.
            Self::Arm32(ArmMode::Thumb) | Self::Riscv(_) | Self::Avr => address.is_multiple_of(2),
            // 68000-family instructions are whole words at even addresses.
            Self::M68k(_) => address.is_multiple_of(2),
            _ => true,
        }
    }

    pub(crate) fn address_space_end(self) -> u64 {
        match self {
            Self::X86_32 | Self::X86_16 | Self::Arm32(_) | Self::MipsI | Self::R5900 => 1 << 32,
            Self::Cell(isa) => isa.address_space_end(),
            Self::Riscv(xlen) => xlen.address_space_end(),
            Self::Power(variant) => variant.address_space_end(),
            Self::Sparc(variant) => variant.address_space_end(),
            Self::Avr => crate::avr::PROGRAM_END,
            Self::Xtensa => 1 << 32,
            Self::Mips(variant) => variant.address_space_end(),
            Self::M68k(_) => crate::m68k::ADDRESS_SPACE_END,
            _ => u64::MAX,
        }
    }

    pub(crate) fn is_mips(self) -> bool {
        matches!(self, Self::MipsI | Self::R5900)
    }

    pub(crate) fn decode_mips(self, address: u64, bytes: &[u8]) -> Option<crate::mips::Decoded> {
        match self {
            Self::MipsI => crate::mips::decode(address, bytes),
            Self::R5900 => crate::r5900::decode(address, bytes),
            _ => None,
        }
    }

    pub(crate) fn arm_mode(self) -> Option<ArmMode> {
        match self {
            Self::Arm32(mode) => Some(mode),
            _ => None,
        }
    }
}

/// PowerPC conditional return (`bclr` with a condition, no link, no hint):
/// its taken path returns through LR, exactly as executing a `blr` does.
/// The nearest `blr` word after it (within 16 KiB of the same mapped code)
/// stands for that path, so the graph has a block that returns. The
/// equivalence holds whatever precedes that `blr`: control enters it at the
/// `blr` itself.
fn power_return_site(instruction: &DecodedInstruction, rest: &[u8], address: u64) -> Option<u64> {
    const MAX_SCAN: usize = 16 * 1024;
    let DecodedInstruction::Power(compact) = instruction else {
        return None;
    };
    let word = compact.words[0];
    // bclr: primary 19, XO 16, LK clear, BH zero, BO not "always".
    if word >> 26 != 19
        || (word >> 1) & 0x3ff != 16
        || word & 1 != 0
        || (word >> 11) & 3 != 0
        || crate::power::decode::bo_always(((word >> 21) & 31) as u8)
    {
        return None;
    }
    rest.chunks_exact(4)
        .take(MAX_SCAN / 4)
        .skip(1)
        .position(|chunk| {
            compact.variant.word(chunk.try_into().expect("four bytes")) == 0x4e80_0020
        })
        .map(|index| address.wrapping_add(4 * (index as u64 + 1)))
}

/// The ARM32 mode the image's own metadata gives `address`: mapping and
/// function symbols, a raw flash view's Thumb-only core, the entry point's
/// bit 0, and with `elf_core` also the Thumb-only core a linked ARM ELF
/// declares in its own metadata ([`Image::arm32_elf_core_mode`]):
/// `AnalysisProfile::Current` (one-function commands, sweep v134) and v134
/// discovery. Earlier profiles pass `false`, so their graphs and plans stay
/// as they were saved.
pub(crate) fn observed_arm_mode_with(
    image: &Image,
    address: u64,
    elf_core: bool,
) -> Option<ArmMode> {
    if image.info.format == "macho" && image.info.architecture == "arm" {
        return image
            .armv7_macho_entry_window()
            .filter(|&(start, end)| address.is_multiple_of(2) && (start..end).contains(&address))
            .map(|_| ArmMode::Thumb);
    }
    match image.arm32_location(address) {
        Some(ArmLocation::Code(mode)) => Some(mode),
        Some(ArmLocation::Data) => None,
        None => image
            .arm32_symbol_mode(address)
            .or_else(|| image.arm32_core_mode(address))
            .or_else(|| {
                elf_core
                    .then(|| image.arm32_elf_core_mode(address))
                    .flatten()
            })
            .or_else(|| {
                (image.info.entry == Some(address))
                    .then(|| image.arm32_entry_mode())
                    .flatten()
            }),
    }
}

/// A32 conditional return (`BXcc LR`, `POPcc {..., pc}` and the like,
/// `DecodeProfile::System`): its taken path returns exactly as executing
/// the same return without the condition does. The nearest such word after
/// it (within 16 KiB of the same mapped code, before `read_end`) stands for
/// that path, so the graph has a block that returns, as for a PowerPC
/// conditional `bclr`.
fn arm32_return_site(
    source: &impl CodeSource,
    instruction: &DecodedInstruction,
    address: u64,
    read_end: u64,
) -> Option<u64> {
    const MAX_SCAN: u64 = 16 * 1024;
    let DecodedInstruction::Arm32(decoded) = instruction else {
        return None;
    };
    let wanted = decoded.a32_return_word()?.to_le_bytes();
    let start = address.checked_add(4)?;
    let length = read_end.saturating_sub(start).min(MAX_SCAN);
    let bytes = source.read_code(start, length as usize).ok()?;
    bytes
        .chunks_exact(4)
        .position(|word| word == wanted)
        .map(|index| start + 4 * index as u64)
}

pub(crate) enum DecodedInstruction {
    X86(iced_x86::Instruction),
    Aarch64(Result<ArmInstruction, ArmDecodeError>, usize),
    /// An arm64e.x1 A64 word the vendored decoder has no opcode for
    /// (`crate::aarch64_ext`); always four bytes.
    Aarch64Ext(crate::aarch64_ext::Ext),
    Arm32(arm32::Decoded),
    MipsI(Option<crate::mips::Decoded>, usize),
    R5900(Option<crate::mips::Decoded>, usize, bool),
    Cell(
        Option<crate::cell_decode::Decoded>,
        usize,
        crate::cell_decode::CellIsa,
    ),
    /// A compact copy of the decode: the full instruction is decoded again
    /// from `raw` only for its text, so this variant stays as small as the
    /// others and needs no drop.
    Riscv(crate::riscv::Compact),
    Power(crate::power::Compact),
    Sparc(crate::sparc::Compact),
    Avr(crate::avr::Compact),
    Xtensa(crate::xtensa::Compact),
    /// MIPS32/MIPS64 (`crate::mips64`): the decode, its length and the
    /// variant (for register names and address wrap).
    Mips(Option<crate::mips64::Insn>, usize, crate::mips64::Variant),
    /// A 68000-family decode (`crate::m68k`), decoded again for its text.
    M68k(crate::m68k::Compact),
}

impl DecodedInstruction {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::X86(instruction) => instruction.len(),
            Self::Aarch64(_, size) => *size,
            Self::Aarch64Ext(_) => aarch64::INSTRUCTION_BYTES,
            Self::Arm32(instruction) => instruction.len(),
            Self::MipsI(_, len) | Self::R5900(_, len, _) => *len,
            Self::Cell(_, len, _) => *len,
            Self::Riscv(compact) => usize::from(compact.len),
            Self::Power(compact) => usize::from(compact.len),
            Self::Sparc(compact) => usize::from(compact.len),
            Self::Avr(compact) => usize::from(compact.len),
            Self::Xtensa(compact) => usize::from(compact.len),
            Self::M68k(compact) => usize::from(compact.len),
            Self::Mips(_, len, _) => *len,
        }
    }

    #[inline]
    pub(crate) fn next_ip(&self, address: u64) -> u64 {
        match self {
            Self::X86(instruction) if instruction.code_size() == CodeSize::Code32 => {
                u64::from(instruction.next_ip32())
            }
            Self::X86(instruction) => instruction.next_ip(),
            Self::Aarch64(..) | Self::Aarch64Ext(_) => address.wrapping_add(self.len() as u64),
            Self::Cell(_, len, isa) => {
                address.wrapping_add(*len as u64) & (isa.address_space_end() - 1)
            }
            Self::Riscv(compact) => compact.next_ip(address),
            Self::Power(compact) => compact.next_ip(address),
            Self::Sparc(compact) => compact.next_ip(address),
            Self::Avr(compact) => compact.next_ip(address),
            Self::Xtensa(compact) => compact.next_ip(address),
            Self::M68k(compact) => compact.next_ip(address),
            Self::Mips(_, len, variant) => variant.advance(address, *len as u64),
            Self::Arm32(..) | Self::MipsI(..) | Self::R5900(..) => {
                u64::from((address as u32).wrapping_add(self.len() as u32))
            }
        }
    }

    #[inline]
    pub(crate) fn flow(&self) -> Option<FlowControl> {
        match self {
            Self::X86(instruction) if !instruction.is_invalid() => Some(instruction.flow_control()),
            Self::Aarch64(Ok(instruction), _) => aarch64::flow(instruction),
            Self::Aarch64Ext(instruction) => Some(instruction.flow()),
            Self::Arm32(instruction) => instruction.flow(),
            Self::MipsI(Some(instruction), _) | Self::R5900(Some(instruction), _, _) => {
                Some(instruction.flow)
            }
            Self::Cell(Some(instruction), _, _) => Some(instruction.flow),
            Self::Riscv(compact) => compact.flow(),
            Self::Power(compact) => compact.flow(),
            Self::Sparc(compact) => compact.flow(),
            Self::Avr(compact) => compact.flow(),
            Self::Xtensa(compact) => compact.flow(),
            Self::M68k(compact) => compact.flow(),
            Self::Mips(Some(instruction), _, _) => Some(crate::mips64::flow_control(instruction)),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn direct_target(&self, address: u64) -> Option<u64> {
        match self {
            Self::X86(instruction)
                if matches!(
                    instruction.op0_kind(),
                    OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
                ) =>
            {
                let target = instruction.near_branch_target();
                if instruction.code_size() == iced_x86::CodeSize::Code16 {
                    // 16-bit code (an NE segment) is linearized one segment
                    // per 64 KiB window. A near branch with a 16-bit operand
                    // wraps within the instruction's window; one with a
                    // 32-bit operand (0x66) that leaves the window faults,
                    // so it has no target. 32-bit and 64-bit code, where a
                    // 0x66 branch truncates EIP, keep iced's target.
                    let base = address & !0xffff;
                    match instruction.op0_kind() {
                        OpKind::NearBranch16 => Some(base | (target & 0xffff)),
                        _ => (target >> 16 == address >> 16).then_some(target),
                    }
                } else {
                    Some(target)
                }
            }
            Self::Aarch64(Ok(instruction), _) => aarch64::direct_target(address, instruction),
            Self::Aarch64Ext(instruction) => instruction.direct_target(address),
            Self::Arm32(instruction) => instruction.direct_target(address),
            Self::MipsI(Some(instruction), _) | Self::R5900(Some(instruction), _, _) => {
                instruction.target
            }
            Self::Cell(Some(instruction), _, _) => instruction.target,
            Self::Riscv(compact) => compact.target,
            Self::Power(compact) => compact.target,
            Self::Sparc(compact) => compact.target,
            Self::Avr(compact) => compact.target(),
            Self::Xtensa(compact) => compact.target(),
            Self::M68k(compact) => compact.target(),
            Self::Mips(Some(instruction), _, _) => instruction.target,
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn unknown_flow(&self) -> bool {
        // A complete word rejected by the decoder may be an instruction from
        // an optional architecture extension, so its flow stays unknown.
        match self {
            Self::Arm32(instruction) => instruction.unknown_flow(),
            Self::MipsI(None, 4) | Self::R5900(None, 4, _) | Self::Cell(None, 4, _) => true,
            Self::Riscv(compact) => compact.unknown_flow(),
            Self::Power(compact) => compact.unknown_flow(),
            Self::Sparc(compact) => compact.unknown_flow(),
            Self::Avr(compact) => compact.unknown_flow(),
            Self::Xtensa(compact) => compact.unknown_flow(),
            Self::M68k(compact) => compact.unknown_flow(),
            Self::Mips(None, 4, _) => true,
            _ => {
                matches!(self, Self::Aarch64(_, aarch64::INSTRUCTION_BYTES))
                    && self.flow().is_none()
            }
        }
    }

    pub(crate) fn arm_target_mode(&self) -> Option<ArmMode> {
        match self {
            Self::Arm32(instruction) => instruction.target_mode(),
            _ => None,
        }
    }

    pub(crate) fn has_delay_slot(&self) -> bool {
        if let Self::Sparc(compact) = self {
            return compact.has_delay_slot();
        }
        matches!(self, Self::MipsI(Some(instruction), _) | Self::R5900(Some(instruction), _, _) if instruction.control.is_some())
            || matches!(self, Self::Mips(Some(instruction), _, _) if instruction.delay)
    }

    pub(crate) fn annuls_delay_slot(&self) -> bool {
        if let Self::Sparc(compact) = self {
            return compact.decoded && compact.delay == crate::sparc::Delay::IfTaken;
        }
        matches!(self, Self::R5900(Some(instruction), _, true) if instruction.flow == FlowControl::ConditionalBranch)
            || matches!(self, Self::Mips(Some(instruction), _, _)
                if instruction.likely && crate::mips64::flow_control(instruction) == FlowControl::ConditionalBranch)
    }

    /// A conditional call (R5900 and MIPS32/64 `bltzal`/`bgezal` on a
    /// register): discovery names its target as a call.
    pub(crate) fn is_r5900_conditional_call(&self) -> bool {
        matches!(self, Self::R5900(Some(instruction), _, _)
            if instruction.flow == FlowControl::ConditionalBranch
                && matches!(instruction.control, Some(crate::mips::Control::Conditional { link: Some(_), .. })))
            || matches!(self, Self::Mips(Some(instruction), _, _) if crate::mips64::is_conditional_call(instruction))
    }

    /// [`Self::text`] through `scratch`, so the returned `String` is
    /// allocated once at its final length instead of growing while the
    /// formatter writes it.
    pub(crate) fn text_with(
        &self,
        formatter: &mut Option<MasmFormatter>,
        scratch: &mut String,
    ) -> String {
        use std::fmt::Write as _;
        scratch.clear();
        match self {
            Self::X86(instruction) => {
                formatter
                    .get_or_insert_with(MasmFormatter::new)
                    .format(instruction, scratch);
            }
            Self::Aarch64(Ok(instruction), _) => {
                let _ = write!(scratch, "{instruction}");
            }
            Self::Aarch64(Err(error), _) => {
                let _ = write!(scratch, "{error}");
            }
            Self::Aarch64Ext(instruction) => {
                let _ = write!(scratch, "{instruction}");
            }
            _ => return self.text(formatter),
        }
        scratch.as_str().to_owned()
    }

    pub(crate) fn text(&self, formatter: &mut Option<MasmFormatter>) -> String {
        match self {
            Self::X86(instruction) => {
                let mut text = String::new();
                formatter
                    .get_or_insert_with(MasmFormatter::new)
                    .format(instruction, &mut text);
                text
            }
            Self::Aarch64(Ok(instruction), _) => instruction.to_string(),
            Self::Aarch64(Err(error), _) => error.to_string(),
            Self::Aarch64Ext(instruction) => instruction.to_string(),
            Self::Arm32(instruction) => instruction.text(),
            Self::MipsI(Some(instruction), _) | Self::R5900(Some(instruction), _, _) => {
                instruction.text.clone()
            }
            Self::MipsI(None, _) => "unrecognized MIPS-I word".to_owned(),
            Self::R5900(None, _, _) => "unrecognized R5900 word".to_owned(),
            Self::Cell(Some(instruction), _, _) => instruction.text.clone(),
            Self::Cell(None, _, isa) => format!("unrecognized {} word", isa.architecture()),
            Self::Riscv(compact) => compact.text(),
            Self::Power(compact) => compact.text(),
            Self::Sparc(compact) => compact.text(),
            Self::Avr(compact) => compact.text(),
            Self::Xtensa(compact) => compact.text(),
            Self::M68k(compact) => compact.text(),
            Self::Mips(Some(instruction), _, variant) => instruction.text(variant.names()),
            Self::Mips(None, _, variant) => {
                format!("unrecognized {} word", variant.architecture())
            }
        }
    }
}

pub(crate) enum InstructionDecoder<'a> {
    X86(Decoder<'a>),
    Aarch64 {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        /// arm64e.x1 code: decode `crate::aarch64_ext` first.
        extensions: Option<aarch64::X1Decoder>,
        /// Decode TCHANGEF and TCHANGEB first ([`tindex_changes`]).
        tindex_changes: bool,
    },
    Mips {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        isa: InstructionSet,
    },
    Cell {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        isa: crate::cell_decode::CellIsa,
    },
    Riscv {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        xlen: crate::riscv::Xlen,
        pairing: crate::riscv::Pairing,
    },
    Power {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        variant: crate::power::Variant,
    },
    Sparc {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        variant: crate::sparc::Variant,
    },
    Avr {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
    },
    Xtensa {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
    },
    M68k {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        cpu: crate::m68k::Cpu,
    },
    Mips64 {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        variant: crate::mips64::Variant,
    },
    Arm32 {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        mode: ArmMode,
        profile: DecodeProfile,
    },
}

/// The first instruction iced decodes from `bytes` at `ip` in `bitness`-bit
/// mode, as `Decoder::with_ip(bitness, bytes, ip, DecoderOptions::NONE)
/// .decode()` gives it. The decoder decodes where it is made: moving it out
/// of the constructor's result first copies all of its several hundred
/// bytes, more than the decode itself writes.
pub(crate) fn decode_x86(bitness: u32, bytes: &[u8], ip: u64) -> iced_x86::Instruction {
    match &mut Decoder::try_with_ip(bitness, bytes, ip, DecoderOptions::NONE) {
        Ok(decoder) => decoder.decode(),
        Err(error) => panic!("x86 decoder for {bitness}-bit code: {error}"),
    }
}

impl<'a> InstructionDecoder<'a> {
    pub(crate) fn new(isa: InstructionSet, bytes: &'a [u8], ip: u64) -> Self {
        Self::with_arm32_profile(isa, bytes, ip, DecodeProfile::Parallel)
    }

    /// The same decoder, reading the arm64e.x1 encodings of
    /// `crate::aarch64_ext` when `arm64e_x1` is set and the instruction set
    /// is A64; any other decoder is returned as it is.
    pub(crate) fn with_arm64e_x1(self, arm64e_x1: bool) -> Self {
        self.with_x1_decoder(arm64e_x1.then_some(aarch64::X1Decoder::Original))
    }

    pub(crate) fn with_x1_decoder(mut self, decoder: Option<aarch64::X1Decoder>) -> Self {
        if let Self::Aarch64 { extensions, .. } = &mut self {
            *extensions = decoder;
        }
        self
    }

    /// Sets, for an A64 decoder, the extension encodings it reads (see
    /// [`Self::with_x1_decoder`]) and whether it reads TCHANGEF and TCHANGEB
    /// (`aarch64_ext::decode_tindex_change`); any other decoder is left as
    /// it is. In place: an x86 decoder is several hundred bytes, which
    /// passing it through a builder by value would copy.
    fn set_aarch64_extensions(&mut self, x1: Option<aarch64::X1Decoder>, tindex: bool) {
        if let Self::Aarch64 {
            extensions,
            tindex_changes,
            ..
        } = self
        {
            *extensions = x1;
            *tindex_changes = tindex;
        }
    }

    pub(crate) fn with_arm32_profile(
        isa: InstructionSet,
        bytes: &'a [u8],
        ip: u64,
        profile: DecodeProfile,
    ) -> Self {
        match isa {
            InstructionSet::X86 => Self::X86(Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE)),
            InstructionSet::X86_32 => {
                Self::X86(Decoder::with_ip(32, bytes, ip, DecoderOptions::NONE))
            }
            InstructionSet::X86_16 => {
                Self::X86(Decoder::with_ip(16, bytes, ip, DecoderOptions::NONE))
            }
            InstructionSet::Aarch64 => Self::Aarch64 {
                remaining: bytes,
                ip,
                position: 0,
                extensions: None,
                tindex_changes: false,
            },
            InstructionSet::MipsI | InstructionSet::R5900 => Self::Mips {
                remaining: bytes,
                ip,
                position: 0,
                isa,
            },
            InstructionSet::Cell(isa) => Self::Cell {
                remaining: bytes,
                ip,
                position: 0,
                isa,
            },
            InstructionSet::Riscv(xlen) => Self::Riscv {
                remaining: bytes,
                ip,
                position: 0,
                xlen,
                pairing: crate::riscv::Pairing::default(),
            },
            InstructionSet::Power(variant) => Self::Power {
                remaining: bytes,
                ip,
                position: 0,
                variant,
            },
            InstructionSet::Sparc(variant) => Self::Sparc {
                remaining: bytes,
                ip,
                position: 0,
                variant,
            },
            InstructionSet::Mips(variant) => Self::Mips64 {
                remaining: bytes,
                ip,
                position: 0,
                variant,
            },
            InstructionSet::Avr => Self::Avr {
                remaining: bytes,
                ip,
                position: 0,
            },
            InstructionSet::Xtensa => Self::Xtensa {
                remaining: bytes,
                ip,
                position: 0,
            },
            InstructionSet::M68k(cpu) => Self::M68k {
                remaining: bytes,
                ip,
                position: 0,
                cpu,
            },
            InstructionSet::Arm32(mode) => Self::Arm32 {
                remaining: bytes,
                ip,
                position: 0,
                mode,
                profile,
            },
        }
    }

    fn can_decode(&self) -> bool {
        match self {
            Self::X86(decoder) => decoder.can_decode(),
            Self::Aarch64 { remaining, .. }
            | Self::Arm32 { remaining, .. }
            | Self::Mips { remaining, .. }
            | Self::Cell { remaining, .. }
            | Self::Riscv { remaining, .. }
            | Self::Power { remaining, .. }
            | Self::Sparc { remaining, .. }
            | Self::Avr { remaining, .. }
            | Self::Xtensa { remaining, .. }
            | Self::M68k { remaining, .. } => !remaining.is_empty(),
            Self::Mips64 { remaining, .. } => !remaining.is_empty(),
        }
    }

    fn position(&self) -> usize {
        match self {
            Self::X86(decoder) => decoder.position(),
            Self::Aarch64 { position, .. }
            | Self::Arm32 { position, .. }
            | Self::Mips { position, .. }
            | Self::Cell { position, .. }
            | Self::Riscv { position, .. }
            | Self::Power { position, .. }
            | Self::Sparc { position, .. }
            | Self::Avr { position, .. }
            | Self::Xtensa { position, .. }
            | Self::M68k { position, .. } => *position,
            Self::Mips64 { position, .. } => *position,
        }
    }

    fn ip(&self) -> u64 {
        match self {
            Self::X86(decoder) => decoder.ip(),
            Self::Aarch64 { ip, .. }
            | Self::Arm32 { ip, .. }
            | Self::Mips { ip, .. }
            | Self::Cell { ip, .. }
            | Self::Riscv { ip, .. }
            | Self::Power { ip, .. }
            | Self::Sparc { ip, .. }
            | Self::Avr { ip, .. }
            | Self::Xtensa { ip, .. }
            | Self::M68k { ip, .. } => *ip,
            Self::Mips64 { ip, .. } => *ip,
        }
    }

    pub(crate) fn decode(&mut self) -> DecodedInstruction {
        match self {
            Self::X86(decoder) => DecodedInstruction::X86(decoder.decode()),
            Self::Aarch64 {
                remaining,
                ip,
                position,
                extensions,
                tindex_changes,
            } => {
                let len = remaining.len().min(aarch64::INSTRUCTION_BYTES);
                let (bytes, rest) = remaining.split_at(len);
                *remaining = rest;
                *position += len;
                *ip = ip.wrapping_add(len as u64);
                if *tindex_changes
                    && let Ok(word) = <[u8; aarch64::INSTRUCTION_BYTES]>::try_from(bytes)
                    && let Some(instruction) =
                        crate::aarch64_ext::decode_tindex_change(u32::from_le_bytes(word))
                {
                    DecodedInstruction::Aarch64Ext(instruction)
                } else if let Some(decoder) = *extensions {
                    decoder.decode(bytes)
                } else {
                    DecodedInstruction::Aarch64(aarch64::decode(bytes), len)
                }
            }
            Self::Mips {
                remaining,
                ip,
                position,
                isa,
            } => {
                let len = remaining.len().min(4);
                let (bytes, rest) = remaining.split_at(len);
                let decoded = isa.decode_mips(*ip, bytes);
                *remaining = rest;
                *position += len;
                *ip = u64::from((*ip as u32).wrapping_add(len as u32));
                if *isa == InstructionSet::R5900 {
                    let likely = <[u8; 4]>::try_from(bytes).ok().is_some_and(|word| {
                        crate::r5900::is_branch_likely(u32::from_le_bytes(word))
                    });
                    DecodedInstruction::R5900(decoded, len, likely)
                } else {
                    DecodedInstruction::MipsI(decoded, len)
                }
            }
            Self::Cell {
                remaining,
                ip,
                position,
                isa,
            } => {
                let len = remaining.len().min(4);
                let (bytes, rest) = remaining.split_at(len);
                let (decoded, width) = isa.decode(*ip, bytes);
                debug_assert_eq!(width, len);
                *remaining = rest;
                *position += len;
                let instruction = DecodedInstruction::Cell(decoded, len, *isa);
                *ip = instruction.next_ip(*ip);
                instruction
            }
            Self::Riscv {
                remaining,
                ip,
                position,
                xlen,
                pairing,
            } => {
                let compact = crate::riscv::Compact::decode(*xlen, *ip, remaining, pairing);
                let len = usize::from(compact.len);
                *remaining = &remaining[len..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::Riscv(compact)
            }
            Self::Power {
                remaining,
                ip,
                position,
                variant,
            } => {
                let compact = crate::power::Compact::decode(*variant, *ip, remaining);
                let len = usize::from(compact.len).min(remaining.len());
                *remaining = &remaining[len..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::Power(compact)
            }
            Self::Sparc {
                remaining,
                ip,
                position,
                variant,
            } => {
                let compact = crate::sparc::Compact::decode(*variant, *ip, remaining);
                let len = usize::from(compact.len).min(remaining.len());
                *remaining = &remaining[len..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::Sparc(compact)
            }
            Self::Avr {
                remaining,
                ip,
                position,
            } => {
                let compact = crate::avr::Compact::decode(*ip, remaining);
                let len = usize::from(compact.len).clamp(1, remaining.len().max(1));
                *remaining = &remaining[len.min(remaining.len())..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::Avr(compact)
            }
            Self::Xtensa {
                remaining,
                ip,
                position,
            } => {
                let compact = crate::xtensa::Compact::decode(*ip, remaining);
                let len = usize::from(compact.len).clamp(1, remaining.len().max(1));
                *remaining = &remaining[len.min(remaining.len())..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::Xtensa(compact)
            }
            Self::M68k {
                remaining,
                ip,
                position,
                cpu,
            } => {
                let compact = crate::m68k::Compact::decode(*ip, remaining, *cpu);
                let len = usize::from(compact.len).clamp(1, remaining.len().max(1));
                *remaining = &remaining[len.min(remaining.len())..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::M68k(compact)
            }
            Self::Mips64 {
                remaining,
                ip,
                position,
                variant,
            } => {
                let len = remaining.len().min(4);
                let (bytes, rest) = remaining.split_at(len);
                let decoded = crate::mips64::decode(*variant, *ip, bytes);
                *remaining = rest;
                *position += len;
                *ip = variant.advance(*ip, len as u64);
                DecodedInstruction::Mips(decoded, len, *variant)
            }
            Self::Arm32 {
                remaining,
                ip,
                position,
                mode,
                profile,
            } => {
                let decoded = arm32::decode_with_profile(*mode, remaining, *ip, *profile);
                let len = decoded.len();
                *remaining = &remaining[len..];
                *position += len;
                *ip = ip.wrapping_add(len as u64);
                DecodedInstruction::Arm32(decoded)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Limits {
    pub max_instructions: usize,
    pub max_blocks: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisStatus {
    /// Every directly reachable edge supported by this traversal was visited.
    /// This does not prove the extent of the containing function.
    Complete,
    Partial,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryConfidence {
    /// No independent symbol, unwind, or debug boundary has been verified.
    Unknown,
    Inferred,
    Verified,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstructionRecord {
    pub address: u64,
    pub size: u32,
    /// Original file bytes, serialized as lower-case hexadecimal.
    pub bytes: RecordBytes,
    pub text: String,
    pub flow: Flow,
    /// Explicit instruction-level successors, including targets not recovered locally.
    pub successors: Successors,
    /// Predicate supplied by the contiguous Thumb IT instruction at the origin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thumb_it: Option<ThumbItSlot>,
    /// File-backed evidence for inferred destinations of an indirect jump.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jump_table: Option<Box<crate::jump_table::JumpTableEvidence>>,
    /// Runtime table evidence for the call site and any verified Go target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub go_call: Option<Box<GoCallEvidence>>,
    /// Import identity for this instruction's slot use, independent of its runtime target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pe_import: Option<Box<PeImportTransfer>>,
    /// Observed XBE kernel thunk slot used by a statically addressed transfer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xbe_kernel_import: Option<Box<crate::xbe::XbeKernelImport>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GoCallEvidence {
    pub layout: GoPclnLayout,
    pub caller_entry: u64,
    pub caller_table_entry_file_offset: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub callee: Option<GoCallTargetEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_callee: Option<GoStackCallTargetEvidence>,
    /// Runtime table rows that fix the Go ABI of this call where no
    /// argument-liveness proof does. Added only by sweep profiles from v46.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abi: Option<Box<GoAbiEvidence>>,
}

/// `_func` rows of a Go 1.20+ runtime table (`GoPclnLayout::Go120`) that
/// decide a call's convention on amd64 and arm64, where Go 1.17 and later
/// compile every Go function for the register ABI (`ABIInternal`):
///
/// - a callee row with no flags is a function the Go compiler built (not
///   assembly, not a stack-pointer writer, not a top frame), so a direct
///   call to it from a caller row of the same kind uses `ABIInternal`
///   (assembly calls such a row only as the `ABI0` wrapper of a Go
///   function, whose entry takes stack arguments);
/// - a caller row of the same kind makes an indirect call through a Go
///   function value, which by the Go internal ABI is always `ABIInternal`;
/// - a callee named `runtime.morestack` or `runtime.morestack_noctxt` is
///   the stack-growth entry of a function prologue, whose register contract
///   is [`crate::ir::CallConvention::GoMorestackArm64`] (on arm64 the
///   instruction before the call must copy the link register to R3).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct GoAbiEvidence {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiled_caller: Option<GoFunctionRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiled_callee: Option<GoFunctionRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morestack_callee: Option<GoFunctionRow>,
    /// An assembly callee the Go runtime declares `<ABIInternal>` (see
    /// [`GO_ABI_INTERNAL_ASSEMBLY`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abi_internal_assembly_callee: Option<GoFunctionRow>,
    /// A `runtime.gcWriteBarrierN` callee, whose convention is
    /// [`crate::ir::CallConvention::GoWriteBarrierArm64`] or its amd64 form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_barrier_callee: Option<GoFunctionRow>,
}

/// Assembly functions of the Go runtime whose `TEXT` declarations carry
/// `<ABIInternal>` on amd64 and arm64, so Go code calls them directly with
/// the register ABI (`memmove_*.s`, `memclr_*.s`, `equal` in
/// `internal/bytealg`, and the bounds-check entry `panicBounds` of Go 1.25).
pub(crate) const GO_ABI_INTERNAL_ASSEMBLY: &[&str] = &[
    "runtime.memmove",
    "runtime.memclrNoHeapPointers",
    "runtime.memequal",
    "runtime.panicBounds",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GoFunctionRow {
    pub address: u64,
    pub table_entry_file_offset: u64,
    pub function_id: u8,
    pub function_id_file_offset: u64,
    pub function_flags: u8,
    pub function_flags_file_offset: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GoCallTargetEvidence {
    pub address: u64,
    pub table_entry_file_offset: u64,
    pub function_flags: u8,
    pub arg_live_reference_file_offset: u64,
    /// The encoded Go runtime reference, relative to its function data base.
    pub arg_live_reference: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GoStackCallTargetEvidence {
    pub address: u64,
    pub go_version: String,
    pub table_entry_file_offset: u64,
    pub function_id: u8,
    pub function_id_file_offset: u64,
    pub function_flags: u8,
    pub function_flags_file_offset: u64,
    /// Go runtime `_func.args`, the combined argument and result area in bytes.
    pub args_size: u32,
    pub args_size_file_offset: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Block {
    pub start: u64,
    pub instructions: Vec<InstructionRecord>,
    pub successors: Successors,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionGraph {
    pub schema_version: u32,
    pub stage: String,
    pub format: String,
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_mode: Option<ArmMode>,
    pub entry: u64,
    pub limits: Limits,
    /// Reachable traversal and retained call-target coverage. Tail jumps
    /// may cross function boundaries.
    pub status: AnalysisStatus,
    pub boundary_confidence: BoundaryConfidence,
    pub instruction_count: usize,
    pub blocks: Vec<Block>,
    /// Exceptional continuations reached through image unwind metadata. These blocks
    /// have a different entry state and do not feed the ordinary CFG.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exception_cleanup: Option<Box<ExceptionCleanup>>,
    pub call_targets: Vec<u64>,
    pub warnings: Vec<String>,
}

mod go_recovery;
mod hybrid_scope;
mod record_fields;
pub(crate) use record_fields::HexArg;
pub use record_fields::{Flow, HexText, RecordBytes, Successors};
mod darwin_ends;
mod macho_cleanup;
mod mips_delay;
mod noreturn_closure;
mod pe_seh;
mod slot_targets;
mod sparc_delay;
pub(crate) use go_recovery::MAX_INSTRUCTIONS as MAX_GO_RECOVERY_INSTRUCTIONS;
pub(crate) use macho_cleanup::MAX_CLEANUP_ROWS;
pub(crate) use macho_cleanup::supported_personality as supported_macho_lsda_personality;
pub use macho_cleanup::{
    ExceptionCallSite, ExceptionCleanup, ExceptionCleanupEvidence, GoPanicRecoveryEvidence,
    MachoLsdaPersonalityEvidence, MachoLsdaTypeTableEvidence, PeExceptionScopeEvidence,
    PeExceptionScopeWitness, PeExceptionTermination, PeFh4Catch, PeFh4Evidence, PeFh4UnwindAction,
};
pub(crate) use macho_cleanup::{MACHO_DETACHED_WARNING_PREFIX, MACHO_PAD_ENTRY_WARNING};
pub(crate) use mips_delay::{
    BEFORE_SLOT as MIPS_BEFORE_SLOT, LOCAL_CALL as MIPS_LOCAL_CALL, SLOT_END as MIPS_SLOT_END,
};
#[cfg(test)]
pub(crate) use pe_seh::HANDLER_KINDS_IN_CURRENT;
pub(crate) use pe_seh::HANDLER_PROVENANCE_PREFIX;
pub(crate) use pe_seh::{CONTINUATION_ENTRY_WARNING, DETACHED_WARNING_PREFIX};
pub(crate) use sparc_delay::{BEFORE_SLOT as SPARC_BEFORE_SLOT, SLOT_END as SPARC_SLOT_END};

/// Whether the analysis of an ARM32 ELF function runs under the current
/// profile (one-function commands, sweep v134): set for one
/// `analyze_function_as` call, on the analysing thread. Then an `SVC`
/// continues at the next instruction, and A32 code decodes with
/// `DecodeProfile::System` (coprocessor, `SVC` and media encodings).
/// Earlier profiles and raw firmware views keep `SVC` a trap that ends the
/// path and those A32 encodings without a flow.
mod arm32_elf_current {
    use std::cell::Cell;

    use super::{ArmMode, InstructionSet};

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
    }

    /// Restores the previous setting when dropped.
    pub(super) struct Guard(bool);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            ACTIVE.with(|active| active.set(previous));
        }
    }

    pub(super) fn enter(returns: bool) -> Guard {
        Guard(ACTIVE.with(|active| active.replace(returns)))
    }

    pub(super) fn active() -> bool {
        ACTIVE.with(Cell::get)
    }

    /// `SVC #imm`: Thumb `DF imm8`, or an unconditional A32 `EF imm24`.
    pub(super) fn is_svc(isa: InstructionSet, bytes: &[u8]) -> bool {
        match (isa, bytes) {
            (InstructionSet::Arm32(ArmMode::Thumb), [_, 0xdf]) => true,
            (InstructionSet::Arm32(ArmMode::Arm), [_, _, _, 0xef]) => true,
            _ => false,
        }
    }
}

/// The APCS frame rules of ARM32 ELF analysis (`AnalysisProfile::Current`
/// from the APCS analyzer on: one-function commands, and sweep v134 keys
/// with semantic bit 97), in force wherever [`arm32_elf_current`] is,
/// unless the analysing thread runs `AnalysisProfile::PreArm32ApcsFrames`:
///
/// - A32 code of a function that opens with an APCS frame push
///   (`arm32::a32_apcs_prologue`: `PUSH {..., fp, ip, lr, pc}` among its
///   first instructions) decodes with `DecodeProfile::Frames`: `LDM sp,
///   {..., fp, sp, pc}` and `LDMDB fp, {..., fp, sp, pc}` return, and with
///   a condition they branch to the nearest such return
///   (`arm32_return_site`), where every earlier graph ended the path at an
///   instruction without a flow. Without the push at the entry the word
///   alone is not trusted: such a load stays the indirect branch it was
///   (`DecodeProfile::Hints`).
/// - The A32 `NOP` hint continues, in either case.
/// - A direct call to a function symbol named `__gnu_mcount_nc`,
///   `__gnu_mcount` or `mcount` that stands where the compiler's `-pg`
///   option puts it is recorded as a profiling call
///   ([`PROFILING_CALL_WARNING_PREFIX`], `annotate_profiling_calls`).
mod arm32_apcs {
    use std::cell::Cell;

    thread_local! {
        static BEFORE: Cell<bool> = const { Cell::new(false) };
    }

    /// Restores the previous setting when dropped.
    pub(super) struct Guard(bool);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            BEFORE.with(|before| before.set(previous));
        }
    }

    /// `before` is whether the analysis is that of
    /// `AnalysisProfile::PreArm32ApcsFrames`.
    pub(super) fn enter(before: bool) -> Guard {
        Guard(BEFORE.with(|cell| cell.replace(before)))
    }

    pub(super) fn active() -> bool {
        super::arm32_elf_current::active() && !BEFORE.with(Cell::get)
    }
}

/// Prefix of the warning that says a direct call of an ARM32 ELF function
/// goes to the profiling entry the compiler's `-pg` option calls at the
/// start of every function. It is evidence about the callee, not a gap of
/// the graph: `__gnu_mcount_nc` takes the return address its caller pushed
/// and pops it, and none of the three reads or changes an argument
/// register.
pub const PROFILING_CALL_WARNING_PREFIX: &str = "profiling call: ";

/// The profiling entry a [`PROFILING_CALL_WARNING_PREFIX`] warning names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProfilingEntry {
    /// `__gnu_mcount_nc` (EABI): called after `PUSH {lr}`; it returns with
    /// that word popped into LR.
    PopsLink,
    /// `__gnu_mcount` or `mcount`: called with the frame already made.
    Plain,
}

impl ProfilingEntry {
    pub(crate) fn of_name(name: &str) -> Option<Self> {
        match name {
            "__gnu_mcount_nc" => Some(Self::PopsLink),
            "__gnu_mcount" | "mcount" => Some(Self::Plain),
            _ => None,
        }
    }
}

/// The call site and the entry of a [`PROFILING_CALL_WARNING_PREFIX`]
/// warning.
pub(crate) fn parse_profiling_call(warning: &str) -> Option<(u64, ProfilingEntry)> {
    let rest = warning
        .strip_prefix(PROFILING_CALL_WARNING_PREFIX)?
        .strip_prefix("call at 0x")?;
    let (site, rest) = rest.split_once(" to 0x")?;
    let (_, rest) = rest.split_once(" is a call to ")?;
    let name = rest.split(',').next()?;
    Some((
        u64::from_str_radix(site, 16).ok()?,
        ProfilingEntry::of_name(name)?,
    ))
}

/// `PUSH {lr}` in the encodings compilers emit before `bl
/// __gnu_mcount_nc`: A32 `str lr, [sp, #-4]!` and `stmdb sp!, {lr}`, T16
/// `push {lr}`, T32 `str lr, [sp, #-4]!`.
fn pushes_link_only(record: &InstructionRecord) -> bool {
    record.thumb_it.is_none()
        && matches!(
            record.bytes.as_slice(),
            [0x04, 0xe0, 0x2d, 0xe5]
                | [0x00, 0x40, 0x2d, 0xe9]
                | [0x00, 0xb5]
                | [0x4d, 0xf8, 0x04, 0xed]
        )
}

#[cfg(test)]
#[test]
fn only_a_push_of_lr_alone_precedes_gnu_mcount_nc() {
    let record = |bytes: &[u8]| InstructionRecord {
        address: 0x8000,
        size: bytes.len() as u32,
        bytes: RecordBytes::new(bytes),
        text: String::new(),
        flow: Flow::from_static("next"),
        successors: Default::default(),
        thumb_it: None,
        jump_table: None,
        go_call: None,
        pe_import: None,
        xbe_kernel_import: None,
    };
    for bytes in [
        &0xe52d_e004_u32.to_le_bytes()[..], // A32 str lr, [sp, #-4]!
        &0xe92d_4000_u32.to_le_bytes(),     // A32 stmdb sp!, {lr}
        &[0x00, 0xb5],                      // T16 push {lr}
        &[0x4d, 0xf8, 0x04, 0xed],          // T32 str lr, [sp, #-4]!
    ] {
        assert!(pushes_link_only(&record(bytes)), "{bytes:02x?}");
    }
    for bytes in [
        &0x152d_e004_u32.to_le_bytes()[..], // strne lr, [sp, #-4]!
        &0xe92d_4010_u32.to_le_bytes(),     // push {r4, lr}
        &0xe92d_d800_u32.to_le_bytes(),     // push {fp, ip, lr, pc}
        &0xe52d_c004_u32.to_le_bytes(),     // push {ip}
        &0xe58d_e004_u32.to_le_bytes(),     // str lr, [sp, #4]
        &[0x10, 0xb5],                      // T16 push {r4, lr}
        &[0x00, 0xbd],                      // T16 pop {pc}
        &[0x4d, 0xf8, 0x04, 0xcd],          // T32 str ip, [sp, #-4]!
    ] {
        assert!(!pushes_link_only(&record(bytes)), "{bytes:02x?}");
    }
}

/// Record the direct calls of an ARM32 ELF `graph` that are the profiling
/// call of code compiled with `-pg` (`arm32_apcs`): a call to a function
/// symbol with the name of a profiling entry that stands where the
/// compiler puts that call.
///
/// - `__gnu_mcount_nc` takes the return address its caller pushed: the
///   instruction before the call, in the call's block, is `PUSH {lr}`
///   ([`pushes_link_only`]).
/// - `__gnu_mcount` and `mcount` are called once the frame is made: the
///   call is in the entry block and no call precedes it there.
///
/// A call with a condition is not one (an A32 `BLcc`, a call in an IT
/// block), nor is an A32 `BLX` to a Thumb entry, whose condition field is
/// not a condition. Any other call to a function of such a name is an
/// ordinary call: a program may name a function of its own `mcount`.
///
/// The call instruction, the one before it and the symbol are observed;
/// that the symbol is the compiler's profiling entry, with the interface
/// its name has in GCC and the Linux kernel, is inferred from the name and
/// the call's place.
fn annotate_profiling_calls(image: &Image, graph: &mut FunctionGraph) {
    let entries = image.arm32_profiling_entries();
    if entries.is_empty() {
        return;
    }
    let Some(isa) = InstructionSet::for_image(image) else {
        return;
    };
    // A call in the other instruction set is decoded in the graph's.
    let isa = match (isa, graph.arm_mode) {
        (InstructionSet::Arm32(_), Some(mode)) => InstructionSet::Arm32(mode),
        _ => isa,
    };
    let mut found = Vec::new();
    for block in &graph.blocks {
        let entry_block = block.start == graph.entry;
        let mut earlier_call = false;
        let mut previous: Option<&InstructionRecord> = None;
        for record in &block.instructions {
            let before = previous.replace(record);
            if record.flow != "call" {
                continue;
            }
            let first_call = !std::mem::replace(&mut earlier_call, true);
            if record.thumb_it.is_some() {
                continue;
            }
            if isa == InstructionSet::Arm32(ArmMode::Arm)
                && !matches!(record.bytes.as_slice(), [_, _, _, high] if high >> 4 == 0xe)
            {
                continue;
            }
            let Some(target) = direct_record_target(isa, record) else {
                continue;
            };
            let Some((_, name)) = entries.iter().find(|(address, _)| *address == target) else {
                continue;
            };
            let placed = match ProfilingEntry::of_name(name) {
                Some(ProfilingEntry::PopsLink) => before.is_some_and(pushes_link_only),
                Some(ProfilingEntry::Plain) => entry_block && first_call,
                None => false,
            };
            if placed {
                found.push(format!(
                    "{PROFILING_CALL_WARNING_PREFIX}call at 0x{:x} to 0x{target:x} is a call \
                     to {name}, the profiling entry of code compiled with -pg",
                    record.address
                ));
            }
        }
    }
    for warning in found {
        push_warning(&mut graph.warnings, warning);
    }
}

/// Whether the analysis of an ELF AArch64 function runs under `Current`
/// itself (one-function commands, sweep v180): set for one
/// `analyze_function_as` call, on the analysing thread. Then a system
/// call, `svc #0`, continues at the next instruction, as the kernel returns
/// there: Linux's `el0_svc` (`arch/arm64/kernel/entry-common.c`) leaves the
/// result in X0 and resumes after the `svc`, and FreeBSD, OpenBSD and
/// NetBSD do the same. The lifted effect (`Aarch64SystemOp::SupervisorCall`)
/// already reads the number in X8 and writes X0, X1, NZCV and memory, a
/// superset of what Linux changes. Where the ELF header's OSABI byte says
/// System V or GNU/Linux and no OpenBSD program header is present
/// ([`crate::image::Image::elf_linux_syscall_numbers`]), a call whose
/// number a MOVZ shortly before it on its path sets to 93 (`exit`), 94
/// (`exit_group`) or 139 (`rt_sigreturn`;
/// `include/uapi/asm-generic/unistd.h`) still ends its path, as a call that
/// does not return to the next instruction (`linux_syscalls::x8_number`).
/// Earlier profiles keep `svc` a trap.
mod linux_syscalls {
    use std::cell::Cell;

    thread_local! {
        /// (continue after `svc #0`, the numbers are Linux's)
        static ACTIVE: Cell<(bool, bool)> = const { Cell::new((false, false)) };
    }

    /// Restores the previous setting when dropped.
    pub(super) struct Guard((bool, bool));

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            ACTIVE.with(|active| active.set(previous));
        }
    }

    pub(super) fn enter(active: bool, linux_numbers: bool) -> Guard {
        Guard(ACTIVE.with(|cell| cell.replace((active, active && linux_numbers))))
    }

    pub(super) fn active() -> bool {
        ACTIVE.with(Cell::get).0
    }

    pub(super) fn linux_numbers() -> bool {
        ACTIVE.with(Cell::get).1
    }

    /// `svc #0` (`d4000001`), the system call instruction of Linux and the
    /// BSDs on AArch64. Other immediates stay traps.
    pub(super) const SVC_0: [u8; 4] = 0xd400_0001_u32.to_le_bytes();

    /// The value `word` writes to X8 or W8 when it is MOVZ: `None` for any
    /// other instruction or register. None of the numbers below is a
    /// logical immediate, so `mov` encodes each as MOVZ.
    pub(super) fn x8_constant(word: u32) -> Option<u64> {
        let shift = 16 * ((word >> 21) & 3);
        let value = u64::from((word >> 5) & 0xffff) << shift;
        match word & 0xff80_001f {
            // MOVZ X8 (sf = 1) and MOVZ W8 (sf = 0, hw 0 or 1).
            0xd280_0008 => Some(value),
            0x5280_0008 if shift < 32 => Some(value),
            _ => None,
        }
    }

    /// How many instructions before a `svc` [`x8_number`] reads.
    pub(super) const X8_WINDOW: usize = 8;

    /// The number a straight run of A64 `words` leaves in X8 at its end
    /// (the instructions right before a `svc`, in address order), and how
    /// many instructions back the MOVZ that sets it is: `None` when an
    /// instruction after the last MOVZ of X8 may write X8, or none sets it.
    /// Only instructions whose single destination is another register, or
    /// that write none, are read past ([`keeps_x8`]); musl's `_Exit` puts
    /// `mov x0, x1` between `mov x8, #94` and the `svc`.
    pub(super) fn x8_number(words: &[u32]) -> Option<(u64, usize)> {
        for (back, &word) in words.iter().rev().enumerate() {
            if let Some(number) = x8_constant(word) {
                return Some((number, back + 1));
            }
            if !keeps_x8(word) {
                return None;
            }
        }
        None
    }

    /// Whether `word` leaves X8 as it was: a hint (NOP), a store without
    /// writeback, or a data-processing instruction (move wide, logical or
    /// add/subtract with an immediate or a register, MRS) whose one
    /// destination is not X8. Anything else may write X8.
    pub(super) fn keeps_x8(word: u32) -> bool {
        let destination = word & 0x1f;
        let other = destination != 8;
        // HINT (NOP, BTI, PACIASP, ...).
        (word & 0xffff_f01f) == 0xd503_201f
            // STR (unsigned offset) and STP (signed offset), general or
            // vector registers, with no writeback.
            || (word & 0x3bc0_0000) == 0x3900_0000
            || (word & 0x3bc0_0000) == 0x2900_0000
            || (other
                && ((word & 0x1f80_0000) == 0x1280_0000 // MOVN, MOVZ, MOVK
                    || (word & 0x1f80_0000) == 0x1200_0000 // logical (immediate)
                    || (word & 0x1f00_0000) == 0x1100_0000 // add/sub (immediate)
                    || (word & 0x1f00_0000) == 0x0a00_0000 // logical (shifted register)
                    || (word & 0x1f00_0000) == 0x0b00_0000 // add/sub (shifted, extended)
                    || (word & 0xfff0_0000) == 0xd530_0000)) // MRS
    }

    /// The Linux AArch64 system calls (the generic table,
    /// `include/uapi/asm-generic/unistd.h`) that never return to the
    /// instruction after the `svc`: `exit` and `exit_group` end the thread
    /// or process, and `rt_sigreturn` resumes the interrupted context.
    pub(super) fn noreturn_name(number: u64) -> Option<&'static str> {
        match number {
            93 => Some("exit"),
            94 => Some("exit_group"),
            139 => Some("rt_sigreturn"),
            _ => None,
        }
    }
}

/// Whether the analysis of a Mach-O arm64 function runs under `Current`,
/// `PreAuthSlots`, `PreSystemSummaries`, `PreCalleeKeeps` or
/// `PreClosureLimits`
/// (one-function commands, sweeps from v156): set for one
/// `analyze_whole_function` call, on the analysing thread. Then the A64
/// decoder of the traversal reads TCHANGEF and TCHANGEB (FEAT_S1POE2,
/// `aarch64_ext::decode_tindex_change`), which execute and continue at the
/// next instruction or fault, and never branch; every earlier profile
/// leaves them undecoded and ends the path there as unsupported control
/// flow. Semantic profile bit 65 lifts them
/// (`aarch64_system_ir::tindex_change`).
mod tindex_changes {
    use std::cell::Cell;

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
    }

    /// Restores the previous setting when dropped.
    pub(super) struct Guard(bool);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            ACTIVE.with(|active| active.set(previous));
        }
    }

    pub(super) fn enter(active: bool) -> Guard {
        Guard(ACTIVE.with(|cell| cell.replace(active)))
    }

    pub(super) fn active() -> bool {
        ACTIVE.with(Cell::get)
    }
}

/// Whether the no-return closure (`noreturn_closure`) examines a callee
/// whose first traversal, every call falling through, stopped at
/// `NORETURN_PROOF_LIMITS` before it reached a path that returns: set for
/// one Mach-O arm64 `analyze_whole_function` call under `Current` itself
/// (one-function commands, sweeps from v158), on the analysing thread.
/// That traversal runs on past each call into the code after it, so a
/// callee that calls another before its own end, such as dyld's
/// `__assert_rtn` (`cbnz x0`, two calls of `abort_report_np`, then
/// `_abort` and what follows it), spends the limit in the functions laid
/// out after it before it decodes its own other branch. Every earlier
/// profile then took the callee to return; under this scope the examination
/// decides, on a traversal with its proven calls ending their paths, which
/// proves nothing unless it is complete (`examine_no_return`). The
/// image keeps the answers of each setting apart
/// (`Image::noreturn_closure_proof`).
/// Whether the analysis of a Mach-O arm64 function runs under `Current`
/// itself (one-function commands, sweeps from v162): set for one
/// `analyze_whole_function` call, on the analysing thread. Then the
/// register summary of a direct callee (`callee_effects::summarize`) is
/// read from the callee's own graph under the same rules, function bounds
/// and the no-return closure included, so a call that does not return
/// ends its path there instead of running on into the code after it, and
/// a call no path from which reaches a return changes no register a return
/// hands back. Earlier profiles summarize a traversal without either.
/// `summarizing` marks the analysis of a callee for its summary, which
/// records no summaries of its own callees: the summary looks into them
/// itself, to a bounded depth. The setting names the profile the callee is
/// analysed under (the caller's), and whether the summary lifts the
/// callee's code at an IR schema that models barriers (`Current` and
/// `PreAuthSlots`, sweeps from v164; `PreSystemSummaries` keeps v162 and
/// v163 without), and whether calls through rebased slots and constant
/// `BR`s resolve (`Current`, sweeps from v168).
pub(crate) mod callee_keeps {
    use std::cell::Cell;

    use super::AnalysisProfile;

    /// How a summary is read under `callee_keeps`.
    #[derive(Clone, Copy)]
    pub(crate) struct Setting {
        /// The profile the callee's own graph is made under.
        pub(crate) profile: AnalysisProfile,
        /// Whether the callee's code is lifted at
        /// `ir::AARCH64_SYSTEM_IR_SCHEMA_VERSION`, where DMB, DSB and ISB
        /// are barriers rather than unmodeled instructions.
        pub(crate) system_summaries: bool,
        /// Whether a call through a pointer slot whose chained fixup
        /// rebases it to the image's own code is summarized as a call of
        /// that code ([`super::slot_calls`]), a `BR` whose register holds
        /// the address its ADRP and ADD form is followed
        /// ([`super::register_branches`]), and a summary reads through an
        /// indirect jump whose every destination is recovered (Mach-O
        /// arm64 sweeps from v168).
        pub(crate) auth_slots: bool,
        /// Whether the dispatch reads of the analysis accept a dynamic
        /// linker image (`MH_DYLINKER`): dyld's jump tables in its
        /// read-only `__TEXT`, whose bytes no fixup writes
        /// (`Image::read_static_dispatch_table`, sweeps from v178).
        pub(crate) dylinker_tables: bool,
    }

    thread_local! {
        static ACTIVE: Cell<Option<Setting>> = const { Cell::new(None) };
        static SUMMARIZING: Cell<bool> = const { Cell::new(false) };
    }

    /// Restores the previous setting when dropped.
    pub(crate) struct Guard(Option<Setting>);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            ACTIVE.with(|active| active.set(previous));
        }
    }

    pub(crate) fn enter(setting: Option<Setting>) -> Guard {
        Guard(ACTIVE.with(|cell| cell.replace(setting)))
    }

    pub(crate) fn setting() -> Option<Setting> {
        ACTIVE.with(Cell::get)
    }

    /// Restores the previous marking when dropped.
    pub(crate) struct Summarizing(bool);

    impl Drop for Summarizing {
        fn drop(&mut self) {
            let previous = self.0;
            SUMMARIZING.with(|cell| cell.set(previous));
        }
    }

    pub(crate) fn summarizing() -> Summarizing {
        Summarizing(SUMMARIZING.with(|cell| cell.replace(true)))
    }

    pub(crate) fn in_summary() -> bool {
        SUMMARIZING.with(Cell::get)
    }
}

/// The `BR` instructions of the function being refined whose register
/// holds, on the one path that reaches them, the address an ADRP and an ADD
/// of the function form (Mach-O arm64 under `Current` itself, sweeps from
/// v168; [`callee_keeps::Setting::auth_slots`]), with that address. The
/// traversal continues there as at a direct branch.
pub(crate) mod register_branches {
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    thread_local! {
        static TARGETS: RefCell<Option<BTreeMap<u64, u64>>> = const { RefCell::new(None) };
    }

    /// Restores the previous map when dropped.
    pub(crate) struct Guard(Option<BTreeMap<u64, u64>>);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0.take();
            TARGETS.with(|cell| *cell.borrow_mut() = previous);
        }
    }

    /// A fresh, empty map for one function.
    pub(crate) fn enter() -> Guard {
        Guard(TARGETS.with(|cell| cell.borrow_mut().replace(BTreeMap::new())))
    }

    pub(super) fn target<const RENDER_TEXT: bool>(jump: u64) -> Option<u64> {
        // A callee's private no-return traversal cannot borrow its
        // caller's register facts, even at the same instruction address.
        if !RENDER_TEXT
            && super::callee_keeps::setting()
                .is_some_and(|setting| setting.profile == super::AnalysisProfile::Current)
        {
            return None;
        }
        TARGETS.with(|cell| cell.borrow().as_ref()?.get(&jump).copied())
    }

    /// Drop the proposed edges together if any one of their proofs failed.
    /// The others may have depended on it.
    pub(super) fn verify(image: &super::Image, graph: &super::FunctionGraph) -> bool {
        TARGETS.with(|cell| {
            let mut state = cell.borrow_mut();
            let Some(targets) = state.as_mut() else {
                return true;
            };
            if targets.is_empty()
                || super::slot_targets::branches_still_proven(image, graph, targets)
            {
                return true;
            }
            targets.clear();
            false
        })
    }

    /// Adds `jump` to `target`; whether it was new.
    pub(crate) fn insert(jump: u64, target: u64) -> bool {
        TARGETS.with(|cell| {
            cell.borrow_mut()
                .as_mut()
                .is_some_and(|map| map.insert(jump, target).is_none())
        })
    }
}

/// Prefix of the warning that records a `BR` the traversal followed to the
/// address its register holds ([`register_branches`]).
pub const REGISTER_BRANCH_WARNING_PREFIX: &str = "register branch: ";

/// Prefix of the warning that records a call through a pointer slot whose
/// chained fixup rebases it to the image's own code ([`slot_calls`]).
pub const SLOT_CALL_WARNING_PREFIX: &str = "slot call: ";

pub(crate) mod closure_limits {
    use std::cell::Cell;

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
    }

    /// Restores the previous setting when dropped.
    pub(crate) struct Guard(bool);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            ACTIVE.with(|active| active.set(previous));
        }
    }

    pub(crate) fn enter(active: bool) -> Guard {
        Guard(ACTIVE.with(|cell| cell.replace(active)))
    }

    pub(crate) fn active() -> bool {
        ACTIVE.with(Cell::get)
    }
}

/// Whether the analysis of a Mach-O arm64 function runs under `Current`
/// itself (one-function commands, sweeps v150 and v151): set for one
/// `analyze_function_as` call, on the analysing thread. Then a Darwin
/// system call, `svc #0x80`, continues at the next instruction, as the
/// kernel returns there: XNU's `arm_prepare_syscall_return`
/// (`bsd/dev/arm/systemcalls.c`) sets X0 and X1 and the carry flag (set
/// on failure, with the error in X0) and resumes after the `svc`, which
/// Libsyscall's stubs test with `b.lo`/`b.cc` (`libsyscall/custom/SYS.h`).
/// The lifted effect (`Aarch64SystemOp::SupervisorCall`, `darwin_svc`)
/// already writes X0, X1, NZCV and memory. A call whose number the
/// instruction before it sets to 1, `exit` (`bsd/kern/syscalls.master`;
/// `exit` in `bsd/kern/kern_exit.c` never returns), still ends its path,
/// as a call that does not return. Earlier profiles keep `svc` a trap.
mod darwin_syscalls {
    use std::cell::Cell;

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
    }

    /// Restores the previous setting when dropped.
    pub(super) struct Guard(bool);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            ACTIVE.with(|active| active.set(previous));
        }
    }

    pub(super) fn enter(active: bool) -> Guard {
        Guard(ACTIVE.with(|cell| cell.replace(active)))
    }

    pub(super) fn active() -> bool {
        ACTIVE.with(Cell::get)
    }

    /// `svc #0x80` (`d4001001`), the only system call instruction
    /// Libsyscall emits (`SWI_SYSCALL`).
    pub(super) const SVC_0X80: [u8; 4] = 0xd400_1001_u32.to_le_bytes();

    /// `exit`, the one BSD system call that never returns.
    pub(super) const SYS_EXIT: u64 = 1;

    /// The value `word` writes to X16 or W16 when it is MOVZ: `None` for
    /// any other instruction or register. A MOVN writes a negative number,
    /// a Mach trap, which returns.
    pub(super) fn x16_constant(word: u32) -> Option<u64> {
        let shift = 16 * ((word >> 21) & 3);
        let value = u64::from((word >> 5) & 0xffff) << shift;
        match word & 0xff80_001f {
            // MOVZ X16 (sf = 1) and MOVZ W16 (sf = 0, hw 0 or 1).
            0xd280_0010 => Some(value),
            0x5280_0010 if shift < 32 => Some(value),
            _ => None,
        }
    }
}

trait CodeSource {
    fn is_executable_address(&self, address: u64) -> bool;
    fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>>;

    /// [`Self::read_code`], free to reuse the allocation of `spare`.
    fn read_code_reusing(&self, address: u64, max_len: usize, spare: Vec<u8>) -> Result<Vec<u8>> {
        drop(spare);
        self.read_code(address, max_len)
    }

    fn already_decoded(&self, _address: u64) -> bool {
        false
    }

    /// A hard reachability bound, when verified bytes cover only one window.
    fn reachability_window(&self) -> Option<(u64, u64)> {
        None
    }

    /// Limit a single contiguous decode run, without excluding separate
    /// graph edges into or across that boundary.
    fn decode_window_end(&self, _address: u64) -> Option<u64> {
        None
    }

    /// Exclusive end from a sized ELF function symbol at this PPU entry.
    fn ppu_symbol_end(&self, _entry: u64) -> Option<u64> {
        None
    }

    fn arm32_location(&self, _address: u64) -> Option<ArmLocation> {
        None
    }

    fn arm32_mode_boundary(&self, _address: u64) -> Option<u64> {
        None
    }

    fn can_reuse_code_windows(&self) -> bool {
        true
    }

    /// Whether `INT 2Eh` is the Windows system service interrupt here: the
    /// code comes from a PE image.
    fn windows_system_services(&self) -> bool {
        false
    }

    /// The x1 decoder for A64 code, if selected by the image or its view.
    fn arm64e_x1_decoder(&self) -> Option<aarch64::X1Decoder> {
        None
    }
}

impl CodeSource for Image {
    fn windows_system_services(&self) -> bool {
        self.info.format == "pe"
    }

    fn arm64e_x1_decoder(&self) -> Option<aarch64::X1Decoder> {
        aarch64::X1Decoder::for_image(self)
    }

    fn is_executable_address(&self, address: u64) -> bool {
        self.is_executable_address(address)
    }

    fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
        self.read_code(address, max_len)
    }

    fn read_code_reusing(&self, address: u64, max_len: usize, spare: Vec<u8>) -> Result<Vec<u8>> {
        self.read_code_reusing(address, max_len, spare)
    }

    fn ppu_symbol_end(&self, entry: u64) -> Option<u64> {
        // The PPU ELF profile has no other source of sized function ranges.
        self.function_extents().get(&entry).copied().flatten()
    }

    fn arm32_location(&self, address: u64) -> Option<ArmLocation> {
        self.arm32_location(address)
    }

    fn arm32_mode_boundary(&self, address: u64) -> Option<u64> {
        self.arm32_mode_boundary(address)
    }

    fn can_reuse_code_windows(&self) -> bool {
        // A read starting at an overlapping segment can select a different
        // file offset, even when the address is in a cached window.
        let mut ranges: Vec<_> = self
            .info
            .segments
            .iter()
            .filter_map(|segment| {
                let start = segment.address;
                let end = start.saturating_add(segment.file_size.min(segment.memory_size));
                (segment.executable && start < end).then_some((start, end))
            })
            .collect();
        ranges.sort_unstable();
        ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0)
    }
}

struct MachoArmv7Code<'a, S> {
    source: &'a S,
    start: u64,
    end: u64,
}

impl<S: CodeSource> MachoArmv7Code<'_, S> {
    fn contains(&self, address: u64) -> bool {
        (self.start..self.end).contains(&address)
    }
}

impl<S: CodeSource> CodeSource for MachoArmv7Code<'_, S> {
    fn is_executable_address(&self, address: u64) -> bool {
        self.contains(address) && self.source.is_executable_address(address)
    }

    fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
        ensure!(
            self.contains(address),
            "code read outside the verified Thumb entry window"
        );
        let max_len = max_len.min(usize::try_from(self.end - address).unwrap_or(usize::MAX));
        let mut bytes = self.source.read_code(address, max_len)?;
        bytes.truncate(max_len);
        Ok(bytes)
    }

    fn reachability_window(&self) -> Option<(u64, u64)> {
        Some((self.start, self.end))
    }

    fn decode_window_end(&self, address: u64) -> Option<u64> {
        self.contains(address).then_some(self.end)
    }

    fn arm32_location(&self, address: u64) -> Option<ArmLocation> {
        self.contains(address)
            .then_some(ArmLocation::Code(ArmMode::Thumb))
    }

    fn can_reuse_code_windows(&self) -> bool {
        self.source.can_reuse_code_windows()
    }
}

struct CodeWindow {
    start: u64,
    bytes: Vec<u8>,
}

thread_local! {
    /// Window buffers of finished traversals, for the next one to read into.
    static SPARE_WINDOWS: std::cell::RefCell<Vec<Vec<u8>>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}

/// Returns a traversal's window buffers for the next traversal to reuse.
fn recycle_code_windows(windows: VecDeque<CodeWindow>) {
    SPARE_WINDOWS.with_borrow_mut(|spare| {
        for window in windows {
            if spare.len() >= MAX_CACHED_WINDOWS {
                break;
            }
            if window.bytes.capacity() <= READ_CHUNK {
                spare.push(window.bytes);
            }
        }
    });
}

impl CodeWindow {
    fn offset(&self, address: u64) -> Option<usize> {
        usize::try_from(address.checked_sub(self.start)?).ok()
    }
}

fn code_window<'a>(
    source: &impl CodeSource,
    windows: &'a mut VecDeque<CodeWindow>,
    cursor: u64,
    cache_capacity: usize,
    max_instruction_bytes: usize,
) -> Result<&'a [u8]> {
    let cached = if cache_capacity == 0 {
        None
    } else {
        windows.iter().position(|window| {
            window.offset(cursor).is_some_and(|offset| {
                window.bytes.len().saturating_sub(offset) >= max_instruction_bytes
            })
        })
    };
    if let Some(index) = cached {
        let window = windows.remove(index).expect("cached window index exists");
        windows.push_front(window);
    } else {
        let spare = if windows.len() >= cache_capacity {
            windows.pop_back().map(|window| window.bytes)
        } else {
            None
        }
        .or_else(|| SPARE_WINDOWS.with_borrow_mut(Vec::pop))
        .unwrap_or_default();
        let bytes = source.read_code_reusing(cursor, READ_CHUNK, spare)?;
        windows.push_front(CodeWindow {
            start: cursor,
            bytes,
        });
    }
    let window = &windows[0];
    let offset = window.offset(cursor).expect("window contains cursor");
    Ok(&window.bytes[offset..])
}

pub fn supports(image: &Image) -> bool {
    InstructionSet::for_image(image).is_some()
}

/// Whether the image can be analyzed at this entry. ARMv7 Mach-O supports
/// only its canonical, loader-proven Thumb entry.
pub fn supports_entry(image: &Image, entry: u64) -> bool {
    if image.info.format == "macho" && image.info.architecture == "arm" {
        return image
            .armv7_macho_entry_window()
            .is_some_and(|(start, _)| entry == start);
    }
    supports(image)
}

pub fn analyze_function(image: &Image, entry: u64, limits: Limits) -> Result<FunctionGraph> {
    analyze_function_with_profile(image, entry, limits, AnalysisProfile::Current, None)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AnalysisProfile {
    Direct,
    X86Tables,
    ElfTables,
    MachoTables,
    PreGoCalls,
    PrePeGoCalls,
    PrePeImports,
    PreI386GoCalls,
    PreThumbIt,
    PreArm32Transfers,
    PreArm32Parallel,
    /// Sweep profiles v40 to v45: calls always fall through, a table guard
    /// is the entry block's branch, and boundaries are never classified.
    PreFunctionBounds,
    /// Sweep profiles v46 to v48, before bit-extract bounded dispatches.
    PreBoundedDispatch,
    /// Sweep profile v49, before masked AND and Prospero dispatches.
    PreExtendedDispatch,
    /// Sweep profile v50, before Mach-O cleanup recovery.
    PreMachoCleanup,
    /// Sweep profile v53, before MIPS local O32 call evidence.
    PreMipsO32,
    /// Sweep profiles v54 and v55, before Windows exception continuations.
    PrePeExceptionScopes,
    /// Sweep profile v56, before verification of additional PE handlers.
    PreVerifiedPeHandlers,
    /// Sweep profile v57, before verified PE x64 dispatch re-entry.
    PrePeDispatchReentry,
    /// Sweep profile v58, before verified PE x64 byte-remapped dispatch.
    PrePeRemappedSwitches,
    /// Sweep profile v59, before additional PE x64 selector bounds.
    PrePeSwitchBounds,
    /// Sweep profile v60, before compressed PE x64 exception metadata.
    PrePeFh4,
    /// Sweep profile v61, before Go runtime panic-recovery paths.
    PreGoPanicRecovery,
    /// Sweep profiles v62 and v63, before typed Mach-O LSDA cleanup rows.
    PreMachoTypedLsda,
    /// XBE sweeps before kernel import attribution.
    PreXbeKernelImports,
    /// Sweep v88, with a loader-verified Intel stack-failure edge cut.
    MachoEarlyStackFailure,
    /// Mach-O graphs before nonstandard preserved-register call evidence.
    PreAarch64CalleeWrites,
    /// PE x64 by-kind graphs before proof of FH4 rethrowing catches.
    PrePeFh4Rethrows,
    /// `Current` as sweep profiles v112 to v123 (and v121 for ARM64X x64
    /// ranges) saved it: PE x64 unwind records are read only from read-only
    /// data, never from read-only code. Also `Current` as sweep profile v104
    /// saved PowerPC ELF graphs: no PowerPC switch tables. Identical to
    /// `Current` for every other format and architecture.
    PrePeUnwindInCode,
    /// `Current` as sweep profiles v130 and v131 saved it for ELF x86-64
    /// and AArch64: without the evidence that names a PLT stub of one of
    /// the image's own exports (issue #25, [`PLT_EXPORT_WARNING_PREFIX`]).
    /// Identical to `Current` for every other format and architecture.
    PreElfPltExports,
    /// `Current` as sweep v132 saves it for ELF x86-64: without the jump
    /// tables of unoptimized code that one-function commands and sweep v137
    /// recover (analyzer `+reachable-disassembly-unoptimized-dispatch-v1`),
    /// so its graphs keep the PLT export analyzer's name. Identical to `Current`
    /// for every other format and architecture.
    PreUnoptimizedDispatch,
    /// `Current` as sweep v124 saved it: a PE x64 exception directory is
    /// read under the limits of every reader up to then, which leave a
    /// directory of more than 65,536 rows unindexed (each function of the
    /// image partial) and, past about 32,000 rows, give no function an
    /// unwind owner extent. Identical to `Current` for every image those
    /// limits do not reach (`Image::pe_x64_large_exception_directory`) but
    /// for the PE x64 dispatch forms only `Current` itself reads
    /// ([`dispatch_forms`], sweep v138), and for every other format and
    /// architecture; keeps analyzer
    /// `+reachable-disassembly-pe-unwind-in-code-v1`.
    PrePeAnySizeDirectory,
    /// Sweep v129, which only an image with a large PE x64 exception
    /// directory plans: the directory is read whatever its row count
    /// (`PeUnwindRule::any_size`; analyzer
    /// `+reachable-disassembly-pe-any-size-directory-v1`). `Current` was
    /// this profile on such an image before sweep v139.
    PeAnySizeDirectory,
    /// `Current` as sweep v138 saved it (and one-function commands before
    /// v139): a PE x64 image whose exception directory is larger than the
    /// readers of sweep v124 read in full is analyzed as under
    /// `PeAnySizeDirectory`, and every other one as under
    /// `PrePeAnySizeDirectory` with the dispatch forms of [`dispatch_forms`]
    /// (analyzer `+reachable-disassembly-pe-dispatch-forms-v1`). Identical to
    /// `Current` for every other format and architecture.
    PrePeTolerantDirectory,
    /// `Current` as sweeps v137 (ELF x86-64) and v139 (PE x64) save it,
    /// and one-function commands before v144: without the guarded jump
    /// tables whose row is a shifted or masked copy of the bounded value
    /// (`jump_table::DispatchForms::shifted`, GCC's `switch (x >> 3)`), and
    /// on PE x64 without the no-return closure and the function-end calls
    /// of [`settles_pe_noreturn_closure`]. Identical to `Current` for every
    /// other format and architecture.
    PreShiftedDispatch,
    /// Sweeps v144 (PE x64) and v145 (ELF x86-64) used the raw byte
    /// for short signed CMP and AND immediates in shifted dispatches.
    /// Otherwise identical to Current, including PE no-return closure.
    PreSignedDispatch,
    /// `Current` as sweep v186 saved it for ELF x86-64, and one-function
    /// commands before v191: a jump with no guard whose selector a mask
    /// bounds stays unresolved (not read as under
    /// `jump_table::DispatchForms::unguarded`). Identical
    /// to `Current` for every other format and architecture.
    PreUnguardedTables,
    /// `Current` as sweep v133 saves it for little-endian ELF AArch64, and
    /// one-function commands before v180: a system call (`svc #0`) ends
    /// its path as a trap. Identical to `Current` for every other format
    /// and architecture; keeps analyzer
    /// `+reachable-disassembly-elf-plt-exports-v1`.
    PreLinuxSyscalls,
    /// `Current` as sweep v134 saved it for ARM32 ELF, and one-function
    /// commands before the APCS analyzer: an A32 `LDM sp, {..., fp, sp, pc}`
    /// or `LDMDB fp, {..., fp, sp, pc}` is an indirect branch without a
    /// destination, with a condition it has no flow and ends its path, and
    /// no call is named a profiling call (`arm32_apcs`). Plans whose
    /// semantic key lacks bit 97 arrive here. Identical to `Current` for
    /// every other format and architecture; keeps analyzer
    /// `+reachable-disassembly-arm32-elf-core-v1`.
    PreArm32ApcsFrames,
    /// `Current` as Mach-O arm64 sweeps from v110 to v147 (v117 and v147
    /// among them) and one-function commands before v148 saved it: the
    /// compact unwind index is read with strictly increasing function
    /// offsets (`macho_unwind::RowOrder::Strict`), so a page with a run of
    /// rows at one offset (an alias's, as in macOS 27's dyld) refuses the
    /// whole index and makes every function of the image partial.
    /// Identical to `Current` for every other format and architecture;
    /// keeps analyzer `+reachable-disassembly-v43`.
    PreMachoUnwindRows,
    /// `Current` as Mach-O arm64 sweeps v148 and v149 and one-function
    /// commands before v150 saved it: the compact unwind index is read as
    /// libunwind reads it, but a Darwin system call (`svc #0x80`) ends its
    /// path as a trap. Identical to `Current` for every other format and
    /// architecture; keeps analyzer
    /// `+reachable-disassembly-macho-unwind-rows-v1`.
    PreDarwinSyscalls,
    /// `Current` as Mach-O arm64 sweeps v150 and v151 and one-function
    /// commands before v152 saved it: a Darwin system call continues, but
    /// the hardened jump tables Clang emits for arm64e
    /// ([`crate::aarch64_jump_table::infer_clamped`]) stay unresolved.
    /// Identical to `Current` for every other format and architecture;
    /// keeps analyzer `+reachable-disassembly-darwin-syscalls-v1`.
    PreClampedTables,
    /// `Current` as Mach-O arm64 sweeps v152 and v153 and one-function
    /// commands before v154 saved it: hardened jump tables are read, but a
    /// callee is proven not to return only a bounded number of calls deep,
    /// and a proof ends a path only at `brk #1`, `udf` or a call (not at
    /// the Darwin ends of `darwin_ends`). Identical to `Current` for every
    /// other format and architecture; keeps analyzer
    /// `+reachable-disassembly-clamped-tables-v1`.
    PreMachoNoreturn,
    /// `Current` as Mach-O arm64 sweeps v154 and v155 and one-function
    /// commands before v156 saved it: calls that do not return are settled
    /// over the direct-call graph, but TCHANGEF and TCHANGEB stay
    /// undecoded and end their paths as unsupported control flow (not the
    /// fall-through of [`tindex_changes`]). Identical to `Current` for
    /// every other format and architecture; keeps analyzer
    /// `+reachable-disassembly-macho-noreturn-v1`.
    PreTindexChanges,
    /// `Current` as Mach-O arm64 sweeps v156 and v157 and one-function
    /// commands before v158 saved it: TCHANGEF and TCHANGEB continue, but
    /// a callee whose first no-return traversal stops at its limits is
    /// taken to return (not examined, as under [`closure_limits`]).
    /// Identical to `Current` for every other format and architecture;
    /// keeps analyzer `+reachable-disassembly-tindex-changes-v1`.
    PreClosureLimits,
    /// `Current` as Mach-O arm64 sweeps v158 to v161 and one-function
    /// commands before v162 saved it: a callee's register summary
    /// (`callee_effects`) is read from a traversal without function bounds
    /// or the no-return closure, so a callee with a call that does not
    /// return runs on past it and keeps nothing (not as under
    /// [`callee_keeps`]). Identical to `Current` for every other format
    /// and architecture; keeps analyzer
    /// `+reachable-disassembly-closure-limits-v1`.
    PreCalleeKeeps,
    /// `Current` as Mach-O arm64 sweeps v162 and v163 and one-function
    /// commands before v164 saved it: a callee's register summary is read
    /// as under [`callee_keeps`], from code lifted at the native IR schema,
    /// where a barrier (DMB, DSB, ISB) is an unmodeled instruction, so a
    /// callee with one (a machine-outlined helper) keeps and writes
    /// nothing. Identical to `Current` for every other format and
    /// architecture; keeps analyzer `+reachable-disassembly-callee-keeps-v1`.
    PreSystemSummaries,
    /// `Current` as Mach-O arm64 sweeps v164 to v167 and one-function
    /// commands before v168 saved it: a call through a pointer slot is not
    /// resolved by the slot's chained fixup, and a `BR` whose register an
    /// ADRP and an ADD set is not followed ([`slot_targets`]). Identical to
    /// `Current` for every other format and architecture; keeps analyzer
    /// `+reachable-disassembly-system-summaries-v1`.
    PreAuthSlots,
    /// `Current` as Mach-O arm64 sweeps v168 to v177 and one-function
    /// commands before v178 saved it: the dispatch reads of a dynamic
    /// linker image (`MH_DYLINKER`, dyld itself) are refused, so its jump
    /// tables stay unresolved ([`callee_keeps::Setting::dylinker_tables`]).
    /// Identical to `Current` for every other format and architecture;
    /// keeps analyzer `+reachable-disassembly-auth-slots-v1`.
    PreDylinkerTables,
    /// Mach-O arm64 sweeps v178, v179, v181 and v182 followed a constant
    /// register branch even if its proof passed the function entry or
    /// disappeared after refining the graph. Other targets use `Current`.
    PreBranchProofs,
    /// From sweep v139 for PE32+ x64 (v138, v129 and v124 before), and
    /// one-function commands: PE x64 unwind records are also read from
    /// read-only code where no loader write reaches them, the exception
    /// directory is read whatever its row count, leaving out a row whose
    /// end is not after its start instead of refusing the directory
    /// (`PeUnwindRule::ANY_SIZE`, at any directory size), and the dispatch
    /// forms of [`dispatch_forms`] are recovered on every PE x64 image, a
    /// large directory's included (analyzer
    /// `+reachable-disassembly-pe-tolerant-directory-v1`).
    /// A PE i386 function is analyzed as under `I386CallerCleanup`.
    Current,
    /// Sweeps v120 and v128 for PE i386 inputs: the graphs of v70
    /// (`PreXbeKernelImports`) with import slots and callee stack evidence
    /// for 32-bit calls (`crate::x86_32_abi::annotate`).
    I386Abi,
    /// Sweep v187 on PE i386: `I386Abi` with
    /// inferred return cleanup when a nested call hides the stack depth.
    I386Returns,
    /// Sweep v188 and one-function commands on PE i386 distinguish
    /// caller cleanup from a conditional plain return and bound nested
    /// return inference.
    I386CallerCleanup,
}

impl AnalysisProfile {
    /// Whether this profile classifies boundaries, follows evidence of
    /// calls that do not return, and accepts a table guard in any block.
    pub(crate) fn recovers_function_bounds(self) -> bool {
        matches!(
            self,
            Self::PreBoundedDispatch
                | Self::PreExtendedDispatch
                | Self::PreMachoCleanup
                | Self::PrePeExceptionScopes
                | Self::PreVerifiedPeHandlers
                | Self::PrePeFh4
                | Self::PrePeSwitchBounds
                | Self::PrePeRemappedSwitches
                | Self::PrePeDispatchReentry
                | Self::PreGoPanicRecovery
                | Self::PreXbeKernelImports
                | Self::MachoEarlyStackFailure
                | Self::PrePeFh4Rethrows
                | Self::PrePeUnwindInCode
                | Self::PreElfPltExports
                | Self::PreUnoptimizedDispatch
                | Self::PrePeAnySizeDirectory
                | Self::PeAnySizeDirectory
                | Self::PrePeTolerantDirectory
                | Self::PreShiftedDispatch
                | Self::PreSignedDispatch
                | Self::PreUnguardedTables
                | Self::PreLinuxSyscalls
                | Self::PreArm32ApcsFrames
                | Self::PreMachoUnwindRows
                | Self::PreDarwinSyscalls
                | Self::PreClampedTables
                | Self::PreMachoNoreturn
                | Self::PreTindexChanges
                | Self::PreClosureLimits
                | Self::PreCalleeKeeps
                | Self::PreSystemSummaries
                | Self::PreAuthSlots
                | Self::PreBranchProofs
                | Self::PreDylinkerTables
                | Self::Current
        )
    }

    /// The profile whose decoding and annotation rules this one shares.
    fn decoding(self) -> Self {
        match self {
            Self::PreFunctionBounds
            | Self::PreBoundedDispatch
            | Self::PreExtendedDispatch
            | Self::PreMachoCleanup
            | Self::PrePeExceptionScopes
            | Self::PreVerifiedPeHandlers
            | Self::PrePeFh4
            | Self::PrePeSwitchBounds
            | Self::PrePeRemappedSwitches
            | Self::PreGoPanicRecovery
            | Self::PreXbeKernelImports
            | Self::MachoEarlyStackFailure
            | Self::PrePeFh4Rethrows
            | Self::PrePeUnwindInCode
            | Self::PreElfPltExports
            | Self::PreUnoptimizedDispatch
            | Self::PrePeAnySizeDirectory
            | Self::PeAnySizeDirectory
            | Self::PrePeTolerantDirectory
            | Self::PreShiftedDispatch
            | Self::PreSignedDispatch
            | Self::PreUnguardedTables
            | Self::PreLinuxSyscalls
            | Self::PreArm32ApcsFrames
            | Self::PreMachoUnwindRows
            | Self::PreDarwinSyscalls
            | Self::PreClampedTables
            | Self::PreMachoNoreturn
            | Self::PreTindexChanges
            | Self::PreClosureLimits
            | Self::PreCalleeKeeps
            | Self::PreSystemSummaries
            | Self::PreAuthSlots
            | Self::PreBranchProofs
            | Self::PreDylinkerTables
            | Self::PrePeDispatchReentry => Self::Current,
            other => other,
        }
    }

    pub(crate) fn enables_go_calls_for(self, format: &str, architecture: &str) -> bool {
        let this = self.decoding();
        if architecture == "i386" {
            return matches!(
                this,
                Self::Current | Self::PreThumbIt | Self::PreArm32Transfers | Self::PreArm32Parallel
            ) && matches!(format, "elf" | "pe");
        }
        matches!(
            this,
            Self::Current
                | Self::PrePeImports
                | Self::PreI386GoCalls
                | Self::PreThumbIt
                | Self::PreArm32Transfers
                | Self::PreArm32Parallel
        ) || (matches!(this, Self::PrePeGoCalls) && format != "pe")
    }

    /// How this profile reads the exception metadata of a PE x64 image.
    ///
    /// Only `Current` and the sweeps from v124 read unwind records in
    /// read-only code. `Current` (sweep v139, one-function commands) reads
    /// the directory whatever its size, leaving out a row whose end is not
    /// after its start, as sweep v129 (`PeAnySizeDirectory`) reads a large
    /// one. Sweep v138 (`PrePeTolerantDirectory`) reads a large directory
    /// so and every other one as v124 does; sweep v124 arrives as
    /// `PrePeAnySizeDirectory` and keeps the limits its plans were saved
    /// with. On an image of at most `LEGACY_DIRECTORY_ROWS` rows with no
    /// such row the rules read the same rows.
    pub(crate) fn pe_unwind_rule(self, image: &Image) -> PeUnwindRule {
        match self {
            Self::Current
            | Self::PreShiftedDispatch
            | Self::PreSignedDispatch
            | Self::PreUnguardedTables
            | Self::PeAnySizeDirectory => PeUnwindRule::ANY_SIZE,
            Self::PrePeTolerantDirectory | Self::PreUnoptimizedDispatch => PeUnwindRule {
                in_code: true,
                any_size: image.pe_x64_large_exception_directory(),
            },
            Self::PrePeAnySizeDirectory => PeUnwindRule::from(true),
            _ => PeUnwindRule::from(false),
        }
    }

    pub(crate) fn enables_pe_imports(self, format: &str) -> bool {
        matches!(
            self.decoding(),
            Self::Current
                | Self::PreI386GoCalls
                | Self::PreThumbIt
                | Self::PreArm32Transfers
                | Self::PreArm32Parallel
        ) && format == "pe"
    }
}

pub(crate) const AARCH64_REGISTER_OFFSET_SCHEMA: u32 = 3;
pub(crate) const AARCH64_LITERAL_LOAD_SCHEMA: u32 = 4;
pub(crate) const MACHO_ARMV7_THUMB_SCHEMA: u32 = 5;

fn go_call_evidence(
    index: &GoImageFunctions,
    address: u64,
    next: u64,
    target: Option<u64>,
    isa: InstructionSet,
    instruction: &DecodedInstruction,
) -> Option<GoCallEvidence> {
    let functions = &index.table.entries;
    let caller_index = functions
        .partition_point(|function| function.address <= address)
        .checked_sub(1)?;
    let caller = &functions[caller_index];
    if next <= address
        || next > caller.end
        || index
            .build_id_range
            .as_ref()
            .is_some_and(|range| range.contains(&address))
    {
        return None;
    }
    let target = target.and_then(|address| {
        let entry = functions
            .binary_search_by_key(&address, |function| function.address)
            .ok()?;
        Some(&functions[entry])
    });
    let file_offset = |offset| index.table_file_offset.checked_add(offset);
    let callee = target
        .filter(|_| !matches!(isa, InstructionSet::X86_32 | InstructionSet::X86_16))
        .and_then(|function| {
            let proof = function.arg_liveness?;
            Some(GoCallTargetEvidence {
                address: function.address,
                table_entry_file_offset: file_offset(function.table_offset)?,
                function_flags: proof.flag,
                arg_live_reference_file_offset: file_offset(proof.reference_offset)?,
                arg_live_reference: proof.reference,
            })
        });
    let stack_callee = target
        .filter(|function| {
            isa == InstructionSet::X86_32
                && function.address != next
                && matches!(instruction, DecodedInstruction::X86(instruction) if instruction.code() == Code::Call_rel32_32)
                && function.name.as_deref().is_some_and(|name| name != "go:buildid")
                // A normal compiler function has no special runtime ID or flags.
                && function.func_id == 0
                && function.flag == 0
        })
        .and_then(|function| {
            Some(GoStackCallTargetEvidence {
                address: function.address,
                go_version: index.stack_abi_version.as_ref()?.clone(),
                table_entry_file_offset: file_offset(function.table_offset)?,
                function_id: function.func_id,
                function_id_file_offset: file_offset(function.func_id_offset)?,
                function_flags: function.flag,
                function_flags_file_offset: file_offset(function.flag_offset)?,
                args_size: function.args_size?,
                args_size_file_offset: file_offset(function.args_size_offset)?,
            })
        });
    Some(GoCallEvidence {
        layout: index.table.layout,
        caller_entry: caller.address,
        caller_table_entry_file_offset: file_offset(caller.table_offset)?,
        callee,
        stack_callee,
        abi: None,
    })
}

/// Add [`GoAbiEvidence`] to the Go call sites of a graph (sweep profiles
/// from v46 only).
fn annotate_go_abi(graph: &mut FunctionGraph, index: &GoImageFunctions, isa: InstructionSet) {
    if index.table.layout != GoPclnLayout::Go120
        || !matches!(isa, InstructionSet::X86 | InstructionSet::Aarch64)
    {
        return;
    }
    let functions = &index.table.entries;
    let row = |function: &crate::go_pclntab::GoFunction| -> Option<GoFunctionRow> {
        let offset = |value: u64| index.table_file_offset.checked_add(value);
        Some(GoFunctionRow {
            address: function.address,
            table_entry_file_offset: offset(function.table_offset)?,
            function_id: function.func_id,
            function_id_file_offset: offset(function.func_id_offset)?,
            function_flags: function.flag,
            function_flags_file_offset: offset(function.flag_offset)?,
            name: function.name.clone(),
        })
    };
    // No flag: not assembly (`FuncFlagAsm`), not a stack-pointer writer and
    // not a top frame. A nonzero function ID alone (`runtime.gopanic`,
    // ABI wrappers) marks a compiled function the traceback treats
    // specially, not another convention.
    let compiled = |function: &&crate::go_pclntab::GoFunction| function.flag == 0;
    let find = |address: u64| {
        functions
            .binary_search_by_key(&address, |function| function.address)
            .ok()
            .map(|position| &functions[position])
    };
    for block in &mut graph.blocks {
        for position in 0..block.instructions.len() {
            let record = &block.instructions[position];
            let Some(evidence) = record.go_call.as_deref() else {
                continue;
            };
            let target = (record.flow == "call")
                .then(|| direct_record_target(isa, record))
                .flatten();
            let caller = find(evidence.caller_entry).filter(compiled).and_then(row);
            let callee = target.and_then(find);
            // Only compiled Go code calls a compiled function at its
            // `ABIInternal` entry. Assembly reaches a Go function through
            // its `ABI0` wrapper, compiled code without flags whose entry
            // takes its arguments on the stack.
            let compiled_callee = callee
                .filter(compiled)
                .and_then(row)
                .filter(|_| evidence.callee.is_none() && caller.is_some());
            let compiled_caller =
                caller.filter(|_| record.flow == "indirect_call" || compiled_callee.is_some());
            // On arm64 the prologue hands morestack its link register in R3
            // (`MOV R3, R30` directly before the call).
            let link_copied = isa != InstructionSet::Aarch64
                || position.checked_sub(1).is_some_and(|previous| {
                    let previous = &block.instructions[previous];
                    previous.bytes == "e3031eaa"
                        && previous.address.checked_add(4) == Some(record.address)
                });
            let morestack_callee = callee
                .filter(|function| {
                    link_copied
                        && matches!(
                            function.name.as_deref(),
                            Some("runtime.morestack" | "runtime.morestack_noctxt")
                        )
                })
                .and_then(row);
            // Assembly (`FuncFlagAsm`) with the runtime's own name.
            let assembly = |function: &&crate::go_pclntab::GoFunction, names: &[&str]| {
                function.flag & 4 != 0
                    && function
                        .name
                        .as_deref()
                        .is_some_and(|name| names.contains(&name))
            };
            let abi_internal_assembly_callee = callee
                .filter(|function| assembly(function, GO_ABI_INTERNAL_ASSEMBLY))
                .and_then(row);
            let write_barrier_callee = callee
                .filter(|function| {
                    assembly(
                        function,
                        &[
                            "runtime.gcWriteBarrier1",
                            "runtime.gcWriteBarrier2",
                            "runtime.gcWriteBarrier3",
                            "runtime.gcWriteBarrier4",
                            "runtime.gcWriteBarrier5",
                            "runtime.gcWriteBarrier6",
                            "runtime.gcWriteBarrier7",
                            "runtime.gcWriteBarrier8",
                        ],
                    )
                })
                .and_then(row);
            let abi = GoAbiEvidence {
                compiled_caller,
                compiled_callee,
                morestack_callee,
                abi_internal_assembly_callee,
                write_barrier_callee,
            };
            if abi == GoAbiEvidence::default() {
                continue;
            }
            if let Some(evidence) = block.instructions[position].go_call.as_deref_mut() {
                evidence.abi = Some(Box::new(abi));
            }
        }
    }
}

fn analyze_macho_armv7_entry(
    source: &impl CodeSource,
    (start, end): (u64, u64),
    limits: Limits,
) -> Result<FunctionGraph> {
    let isa = InstructionSet::Arm32(ArmMode::Thumb);
    ensure!(
        start < end
            && end <= isa.address_space_end()
            && isa.is_aligned(start)
            && isa.is_aligned(end),
        "invalid verified ARMv7 Mach-O Thumb entry window"
    );
    // Do not apply image-wide refinement or inspect callees in this view.
    let bounded = MachoArmv7Code { source, start, end };
    let mut graph = analyze_with_isa(
        &bounded,
        start,
        limits,
        isa,
        None,
        None,
        AnalysisProfile::Current,
    )?;
    graph.schema_version = MACHO_ARMV7_THUMB_SCHEMA;
    graph.format = "macho".to_owned();
    graph.architecture = "arm".to_owned();
    graph.arm_mode = Some(ArmMode::Thumb);
    // The loader bounds the decoded bytes. That does not independently
    // establish the function's semantic extent.
    graph.boundary_confidence = BoundaryConfidence::Inferred;
    Ok(graph)
}

/// What the limit checks of one analysis read, for the question whether
/// the same analysis under smaller limits would have stopped anywhere (see
/// [`analyze_function_tracking_limits`]).
pub(crate) mod limit_use {
    use std::cell::Cell;

    use super::{Limits, NORETURN_PROOF_LIMITS};

    /// The largest counts the limit checks of the traversals under the
    /// tracked limits compared, and whether a traversal under other
    /// limits ran.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct LimitUse {
        limits: Limits,
        instructions: usize,
        leaders: usize,
        blocks: usize,
        /// A traversal under the tracked limits ran.
        seen: bool,
        other: bool,
    }

    impl LimitUse {
        /// Whether the analysis would have run exactly as it did under
        /// `smaller` limits: every traversal it made was one under the
        /// tracked limits (or a no-return proof's, whose limits are fixed),
        /// and none of their limit checks would have stopped under
        /// `smaller`. The graph is then the same but for its `limits`.
        pub(crate) fn fits(&self, smaller: Limits) -> bool {
            self.seen
                && !self.other
                && smaller.max_instructions <= self.limits.max_instructions
                && smaller.max_blocks <= self.limits.max_blocks
                && self.instructions < smaller.max_instructions
                && self.leaders <= smaller.max_blocks
                && self.blocks <= smaller.max_blocks
        }
    }

    thread_local! {
        static TRACKED: Cell<Option<LimitUse>> = const { Cell::new(None) };
        /// Analyses of whole functions running on this thread.
        static DEPTH: Cell<u32> = const { Cell::new(0) };
    }

    /// Run one analysis of a whole function. An analysis inside another
    /// (a callee's summary, under limits of its own that are constants) is
    /// not tracked: the outer analysis's limits do not change it.
    pub(super) fn whole<T>(analyze: impl FnOnce() -> T) -> T {
        struct Leave(Option<Option<LimitUse>>);
        impl Drop for Leave {
            fn drop(&mut self) {
                DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
                if let Some(tracked) = self.0 {
                    TRACKED.with(|cell| cell.set(tracked));
                }
            }
        }
        let nested = DEPTH.with(|depth| {
            let outer = depth.get();
            depth.set(outer.saturating_add(1));
            outer > 0
        });
        let _leave = Leave(nested.then(|| TRACKED.with(Cell::take)));
        analyze()
    }

    fn note(limits: Limits, update: impl FnOnce(&mut LimitUse)) {
        TRACKED.with(|tracked| {
            if let Some(mut used) = tracked.get() {
                if limits == used.limits {
                    update(&mut used);
                } else if limits != NORETURN_PROOF_LIMITS {
                    // A traversal whose limits derive from the graph's (an
                    // exception continuation's remaining blocks).
                    used.other = true;
                }
                tracked.set(Some(used));
            }
        });
    }

    /// One traversal under `limits` decoded `instructions` and queued
    /// `leaders` block starts. A repaired Thumb IT block may have removed
    /// instructions after a check read them: such a traversal is not
    /// tracked.
    pub(super) fn traversed(limits: Limits, instructions: usize, leaders: usize, repaired: bool) {
        note(limits, |used| {
            used.instructions = used.instructions.max(instructions);
            used.leaders = used.leaders.max(leaders);
            used.seen = true;
            used.other |= repaired;
        });
    }

    /// The analysis traverses with code of its own, which reports nothing.
    pub(super) fn untracked() {
        TRACKED.with(|tracked| {
            if let Some(mut used) = tracked.get() {
                used.other = true;
                tracked.set(Some(used));
            }
        });
    }

    /// One traversal under `limits` split its instructions into `blocks`.
    pub(super) fn split(limits: Limits, blocks: usize) {
        note(limits, |used| used.blocks = used.blocks.max(blocks));
    }

    /// Run `analyze` with the traversals under `limits` tracked.
    pub(super) fn track<T>(limits: Limits, analyze: impl FnOnce() -> T) -> (T, LimitUse) {
        struct Reset(Option<LimitUse>);
        impl Drop for Reset {
            fn drop(&mut self) {
                TRACKED.with(|tracked| tracked.set(self.0));
            }
        }
        let start = LimitUse {
            limits,
            instructions: 0,
            leaders: 0,
            blocks: 0,
            seen: false,
            other: false,
        };
        let reset = Reset(TRACKED.with(|tracked| tracked.replace(Some(start))));
        let result = analyze();
        let used = TRACKED.with(Cell::get).unwrap_or(LimitUse {
            other: true,
            ..start
        });
        drop(reset);
        (result, used)
    }
}

/// [`analyze_function_with_profile`], with what its limit checks read.
/// Only the traversals shared by every instruction set but MIPS, R5900,
/// SPARC and ARMv7 Mach-O entries report to the tracker; for those the
/// answer never fits (see [`limit_use::LimitUse::fits`]).
pub(crate) fn analyze_function_tracking_limits(
    image: &Image,
    entry: u64,
    limits: Limits,
    profile: AnalysisProfile,
    inferred_arm_mode: Option<ArmMode>,
) -> (Result<FunctionGraph>, limit_use::LimitUse) {
    limit_use::track(limits, || {
        analyze_function_with_profile(image, entry, limits, profile, inferred_arm_mode)
    })
}

pub(crate) fn analyze_function_with_profile(
    image: &Image,
    entry: u64,
    limits: Limits,
    profile: AnalysisProfile,
    inferred_arm_mode: Option<ArmMode>,
) -> Result<FunctionGraph> {
    let mut graph = limit_use::whole(|| {
        analyze_whole_function(image, entry, limits, profile, inferred_arm_mode)
    })?;
    // Keep every target during refinement. Once the graph is final its
    // status must agree with the pack, even for a direct analysis whose
    // instruction budget exceeds the number of targets the store retains.
    if graph.call_targets.len() > crate::store::MAX_GRAPH_CALL_TARGETS {
        crate::store::note_call_target_limit(&mut graph.status, &mut graph.warnings);
    }
    // In the layout of a relocatable ARM object, a graph without the
    // reason is read once more for the unapplied sites its values reach.
    if graph.arm_mode.is_some()
        && let Some(warning) = arm32_unapplied_constant_reads(image, &graph)
    {
        graph.status = AnalysisStatus::Partial;
        push_reason(&mut graph.warnings, warning);
    }
    // The graphs of one-function requests only, which ask for `Current`: a
    // sweep of such an image plans a key without the explicit-returns layer
    // and asks for an earlier profile (`PreXbeKernelImports`, which
    // analyzes it as `Current` does), so its graphs keep their bytes.
    if profile == AnalysisProfile::Current
        && graph.format == "elf"
        && matches!(graph.architecture.as_str(), "aarch64" | "arm")
        && !image.elf_sweep_states_returns()
        && crate::decompile::explicit_returns::has_two_returns(&graph)
    {
        push_kept(&mut graph.warnings, BARE_RETURNS_WARNING.to_owned());
    }
    Ok(graph)
}

fn analyze_whole_function(
    image: &Image,
    entry: u64,
    limits: Limits,
    profile: AnalysisProfile,
    inferred_arm_mode: Option<ArmMode>,
) -> Result<FunctionGraph> {
    // Only `Current` itself reads the ELF x86-64 tables no guard bounds
    // (sweeps from v191, one-function commands). Sweep v186 arrives as
    // `PreUnguardedTables`, every other profile that is `Current` here as
    // itself, and keeps the graphs it was saved with.
    // Only `Current` itself reads the frames and profiling calls of ARM32
    // ELF code built for the APCS (`arm32_apcs`; one-function commands and
    // sweep v134 keys with semantic bit 97). Earlier v134 plans arrive as
    // `PreArm32ApcsFrames`, which is `Current` without them.
    let apcs_before = profile == AnalysisProfile::PreArm32ApcsFrames;
    let _apcs_scope = arm32_apcs::enter(apcs_before);
    let profile = match profile {
        AnalysisProfile::PreArm32ApcsFrames => AnalysisProfile::Current,
        profile => profile,
    };
    let unguarded_tables = profile == AnalysisProfile::Current;
    let legacy_shifted_immediates = profile == AnalysisProfile::PreSignedDispatch;
    let profile = if legacy_shifted_immediates || profile == AnalysisProfile::PreUnguardedTables {
        AnalysisProfile::Current
    } else {
        profile
    };
    // Only `Current` itself continues after an ELF AArch64 system call
    // (sweep v180, one-function commands; [`linux_syscalls`]). Sweep v133
    // arrives as `PreLinuxSyscalls`, which is `Current` without it, and
    // every older profile keeps `svc` a trap. The Mach-O arm64 profiles
    // from `PreMachoUnwindRows` to `PreBranchProofs` are `Current`
    // outside Mach-O arm64, so they continue too.
    let linux_syscalls = matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PreMachoUnwindRows
            | AnalysisProfile::PreDarwinSyscalls
            | AnalysisProfile::PreClampedTables
            | AnalysisProfile::PreMachoNoreturn
            | AnalysisProfile::PreTindexChanges
            | AnalysisProfile::PreClosureLimits
            | AnalysisProfile::PreCalleeKeeps
            | AnalysisProfile::PreSystemSummaries
            | AnalysisProfile::PreAuthSlots
            | AnalysisProfile::PreBranchProofs
            | AnalysisProfile::PreDylinkerTables
    );
    let profile = match profile {
        AnalysisProfile::PreLinuxSyscalls => AnalysisProfile::Current,
        profile => profile,
    };
    // Only `Current`, `PreAuthSlots`, `PreSystemSummaries`, `PreCalleeKeeps`,
    // `PreClosureLimits`, `PreTindexChanges`, `PreMachoNoreturn`,
    // `PreClampedTables` and `PreDarwinSyscalls` read a Mach-O arm64 compact unwind index as
    // libunwind does (sweeps from v148, one-function commands). Earlier
    // Mach-O arm64 sweeps arrive as `PreMachoUnwindRows`, which is
    // `Current` with the strict reading, and older profiles keep theirs.
    let macho_unwind_rows = if matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PreSystemSummaries
            | AnalysisProfile::PreAuthSlots
            | AnalysisProfile::PreBranchProofs
            | AnalysisProfile::PreDylinkerTables
            | AnalysisProfile::PreCalleeKeeps
            | AnalysisProfile::PreClosureLimits
            | AnalysisProfile::PreTindexChanges
            | AnalysisProfile::PreMachoNoreturn
            | AnalysisProfile::PreClampedTables
            | AnalysisProfile::PreDarwinSyscalls
    ) {
        crate::macho_unwind::RowOrder::Libunwind
    } else {
        crate::macho_unwind::RowOrder::Strict
    };
    // Only `Current`, `PreAuthSlots`, `PreSystemSummaries`, `PreCalleeKeeps`,
    // `PreClosureLimits`, `PreTindexChanges`, `PreMachoNoreturn` and
    // `PreClampedTables` continue after a Darwin system call (sweeps from v150, one-function
    // commands; [`darwin_syscalls`]).
    let darwin_syscalls = matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PreSystemSummaries
            | AnalysisProfile::PreAuthSlots
            | AnalysisProfile::PreBranchProofs
            | AnalysisProfile::PreDylinkerTables
            | AnalysisProfile::PreCalleeKeeps
            | AnalysisProfile::PreClosureLimits
            | AnalysisProfile::PreTindexChanges
            | AnalysisProfile::PreMachoNoreturn
            | AnalysisProfile::PreClampedTables
    );
    let macho_arm64 = image.info.format == "macho" && image.info.architecture == "aarch64";
    // Only `Current`, `PreAuthSlots`, `PreSystemSummaries`, `PreCalleeKeeps`,
    // `PreClosureLimits`, `PreTindexChanges` and `PreMachoNoreturn` read the hardened jump
    // tables of Mach-O arm64 code (sweeps from v152, one-function commands;
    // [`crate::aarch64_jump_table::infer_clamped`]).
    let clamped_tables = matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PreSystemSummaries
            | AnalysisProfile::PreAuthSlots
            | AnalysisProfile::PreBranchProofs
            | AnalysisProfile::PreDylinkerTables
            | AnalysisProfile::PreCalleeKeeps
            | AnalysisProfile::PreClosureLimits
            | AnalysisProfile::PreTindexChanges
            | AnalysisProfile::PreMachoNoreturn
    ) && macho_arm64;
    // Only `Current`, `PreAuthSlots`, `PreSystemSummaries`, `PreCalleeKeeps`,
    // `PreClosureLimits` and `PreTindexChanges` settle the calls of Mach-O arm64 code that do not
    // return over the direct-call graph, with the
    // Darwin path ends of [`darwin_ends`] (sweeps from v154, one-function
    // commands).
    // Unlike ELF and PE, a call that is not proven keeps its fallthrough
    // ([`function_end_calls`] is not applied).
    let macho_noreturn = matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PreSystemSummaries
            | AnalysisProfile::PreAuthSlots
            | AnalysisProfile::PreBranchProofs
            | AnalysisProfile::PreDylinkerTables
            | AnalysisProfile::PreCalleeKeeps
            | AnalysisProfile::PreClosureLimits
            | AnalysisProfile::PreTindexChanges
    ) && macho_arm64;
    // Only `Current`, `PreAuthSlots`, `PreSystemSummaries`, `PreCalleeKeeps` and
    // `PreClosureLimits` decode
    // TCHANGEF and TCHANGEB in Mach-O arm64 code, which continue at the
    // next instruction (sweeps from v156, one-function commands;
    // [`tindex_changes`]).
    let _tindex_scope = tindex_changes::enter(
        matches!(
            profile,
            AnalysisProfile::Current
                | AnalysisProfile::PreSystemSummaries
                | AnalysisProfile::PreAuthSlots
                | AnalysisProfile::PreBranchProofs
                | AnalysisProfile::PreDylinkerTables
                | AnalysisProfile::PreCalleeKeeps
                | AnalysisProfile::PreClosureLimits
        ) && macho_arm64,
    );
    // Only `Current`, `PreAuthSlots`, `PreSystemSummaries` and `PreCalleeKeeps` examine a
    // Mach-O arm64 callee
    // whose first no-return traversal stops at its limits (sweeps from
    // v158, one-function commands; [`closure_limits`]).
    let _closure_limits_scope = closure_limits::enter(
        matches!(
            profile,
            AnalysisProfile::Current
                | AnalysisProfile::PreSystemSummaries
                | AnalysisProfile::PreAuthSlots
                | AnalysisProfile::PreBranchProofs
                | AnalysisProfile::PreDylinkerTables
                | AnalysisProfile::PreCalleeKeeps
        ) && macho_arm64,
    );
    // Mach-O arm64 reads a callee's register summary under the same
    // profile as the caller from v162. Later analyzers model barriers
    // (v164), rebased slots and constant BRs (v168), dyld tables (v178)
    // and branch proofs checked at the function boundary (v183).
    let _callee_keeps_scope = callee_keeps::enter(
        matches!(
            profile,
            AnalysisProfile::Current
                | AnalysisProfile::PreAuthSlots
                | AnalysisProfile::PreBranchProofs
                | AnalysisProfile::PreDylinkerTables
                | AnalysisProfile::PreSystemSummaries
        )
        .then_some(callee_keeps::Setting {
            profile,
            system_summaries: matches!(
                profile,
                AnalysisProfile::Current
                    | AnalysisProfile::PreAuthSlots
                    | AnalysisProfile::PreBranchProofs
                    | AnalysisProfile::PreDylinkerTables
            ),
            auth_slots: matches!(
                profile,
                AnalysisProfile::Current
                    | AnalysisProfile::PreBranchProofs
                    | AnalysisProfile::PreDylinkerTables
            ),
            dylinker_tables: matches!(
                profile,
                AnalysisProfile::Current | AnalysisProfile::PreBranchProofs
            ),
        })
        .filter(|_| macho_arm64),
    );
    let profile = match profile {
        AnalysisProfile::PreMachoUnwindRows
        | AnalysisProfile::PreDarwinSyscalls
        | AnalysisProfile::PreClampedTables
        | AnalysisProfile::PreMachoNoreturn
        | AnalysisProfile::PreTindexChanges
        | AnalysisProfile::PreClosureLimits
        | AnalysisProfile::PreCalleeKeeps
        | AnalysisProfile::PreSystemSummaries
        | AnalysisProfile::PreAuthSlots
        | AnalysisProfile::PreBranchProofs
        | AnalysisProfile::PreDylinkerTables => AnalysisProfile::Current,
        profile => profile,
    };
    // Only `Current` itself recovers the jump tables of unoptimized x86-64
    // code and, on PE x64, the masked tables (`dispatch_forms`), and sweep
    // v138 (`PrePeTolerantDirectory`) on a PE x64 image whose directory is
    // not large. Sweep v132 arrives as `PreUnoptimizedDispatch`, which is
    // `Current` without them, earlier ELF x86-64 sweeps under older
    // profiles, PE x64 sweeps v124 and v129 as `PrePeAnySizeDirectory` and
    // `PeAnySizeDirectory`, and callee reads as `PrePeUnwindInCode`, so
    // their graphs keep the tables they were made with.
    let unoptimized_dispatch = crate::jump_table::DispatchForms {
        clamped: clamped_tables,
        legacy_shifted_immediates,
        unguarded: unguarded_tables
            && image.info.format == "elf"
            && image.info.architecture == "x86_64",
        ..dispatch_forms(image, profile)
    };
    // Only `Current` itself settles the calls of PE x64 code that do not
    // return over the direct-call graph ([`settles_pe_noreturn_closure`]).
    // Sweeps v137 (ELF x86-64) and v139 (PE x64) arrive as
    // `PreShiftedDispatch`, which is `Current` without it and without the
    // shifted tables of `dispatch_forms`.
    let pe_noreturn_closure =
        matches!(profile, AnalysisProfile::Current) && settles_pe_noreturn_closure(image);
    let profile = match profile {
        AnalysisProfile::PreUnoptimizedDispatch | AnalysisProfile::PreShiftedDispatch => {
            AnalysisProfile::Current
        }
        profile => profile,
    };
    // Only `Current` names the PLT stubs of the image's own exports
    // (issue #25), for the images of [`settles_noreturn_closure`]. Sweeps
    // v130 and v131 arrive as `PreElfPltExports` and keep every other rule
    // of `Current`.
    let plt_exports =
        matches!(profile, AnalysisProfile::Current) && settles_noreturn_closure(image);
    let profile = match profile {
        AnalysisProfile::PreElfPltExports => AnalysisProfile::Current,
        profile => profile,
    };
    // One-function commands use v188's callee stack evidence. Sweeps
    // v120, v128 and v187 ask for their own annotations directly.
    if matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PrePeUnwindInCode
            | AnalysisProfile::PrePeAnySizeDirectory
            | AnalysisProfile::PeAnySizeDirectory
            | AnalysisProfile::PrePeTolerantDirectory
    ) && image.info.format == "pe"
        && image.info.architecture == "i386"
    {
        return analyze_whole_function(
            image,
            entry,
            limits,
            AnalysisProfile::I386CallerCleanup,
            inferred_arm_mode,
        );
    }
    // Only `Current` and its two any-size directory profiles read PE x64
    // unwind records in read-only code (`AnalysisProfile::pe_unwind_rule`).
    // Sweeps v112 to v123 arrive as `PrePeUnwindInCode` and keep every
    // other rule of `Current`.
    let unwind_in_code = profile.pe_unwind_rule(image);
    // Only `Current` settles calls that do not return over the direct-call
    // graph and ends a path where a call's fallthrough leaves the function
    // (issue #24), and only for the images of [`settles_noreturn_closure`].
    // Sweeps before v130 and v131 arrive as `PreXbeKernelImports` and keep
    // the bounded proof; so do the PE x64 profiles of sweeps v124 and v129,
    // which no ELF input plans.
    let noreturn_closure = (matches!(profile, AnalysisProfile::Current)
        && (settles_noreturn_closure(image) || pe_noreturn_closure))
        || macho_noreturn;
    // Only `Current` itself (one-function commands, sweep v134 for ARM32
    // ELF) reads the Thumb-only core a linked ARM ELF declares in its own
    // metadata. ARM32 ELF sweeps v70 and earlier arrive under older
    // profiles and keep the graphs they were saved with; the profiles that
    // are `Current` only outside their own images (`PrePeAnySizeDirectory`,
    // `PeAnySizeDirectory`, `PreElfPltExports`) do not read it either.
    let arm32_elf_core = matches!(profile, AnalysisProfile::Current);
    let profile = match profile {
        AnalysisProfile::PrePeUnwindInCode
        | AnalysisProfile::PrePeAnySizeDirectory
        | AnalysisProfile::PeAnySizeDirectory
        | AnalysisProfile::PrePeTolerantDirectory => AnalysisProfile::Current,
        profile => profile,
    };
    // Earlier PE x64 sweeps reach this function as `PreXbeKernelImports` or
    // an older profile and keep the reader they were made with. Sweep v92
    // uses the by-kind reader with the original continuation rules.
    let pe_handler_kinds = matches!(
        profile,
        AnalysisProfile::Current | AnalysisProfile::PrePeFh4Rethrows
    ) && pe_seh::HANDLER_KINDS_IN_CURRENT;
    let mut graph = analyze_function_as(
        image,
        entry,
        limits,
        profile,
        inferred_arm_mode,
        pe_handler_kinds,
        matches!(profile, AnalysisProfile::Current),
        unwind_in_code,
        noreturn_closure,
        arm32_elf_core,
        unoptimized_dispatch,
        linux_syscalls,
        macho_unwind_rows,
        darwin_syscalls,
    )?;
    if plt_exports {
        annotate_plt_exports(image, &mut graph);
    }
    if arm32_elf_core
        && image.info.format == "elf"
        && image.info.architecture == "arm"
        && !apcs_before
    {
        annotate_profiling_calls(image, &mut graph);
    }
    Ok(graph)
}

/// The dispatch forms beyond those every profile reads that `profile`
/// recovers in `image` (`jump_table::DispatchForms`). Only `Current` itself
/// reads them:
///
/// * on ELF x86-64, the tables of unoptimized code (one-function commands
///   and sweep v137; analyzer `+reachable-disassembly-unoptimized-dispatch-v1`);
/// * on PE x64, those and the masked tables Clang emits for a switch whose
///   cases cover its masked selector (issue #16; one-function commands and
///   sweep v139; analyzer `+reachable-disassembly-pe-tolerant-directory-v1`),
///   on every image. Sweep v138 (`AnalysisProfile::PrePeTolerantDirectory`)
///   reads them except on an image whose exception directory is larger than
///   the readers of sweep v124 read in full: it analyzed such an image as
///   sweep v129 does, and its graphs are saved under v129's analyzer.
pub(crate) fn dispatch_forms(
    image: &Image,
    profile: AnalysisProfile,
) -> crate::jump_table::DispatchForms {
    let x64 = image.info.architecture == "x86_64";
    let current = matches!(
        profile,
        AnalysisProfile::Current | AnalysisProfile::PreShiftedDispatch
    ) && x64;
    let elf = current && image.info.format == "elf";
    let pe = x64
        && image.info.format == "pe"
        && match profile {
            AnalysisProfile::Current | AnalysisProfile::PreShiftedDispatch => true,
            AnalysisProfile::PrePeTolerantDirectory => !image.pe_x64_large_exception_directory(),
            _ => false,
        };
    crate::jump_table::DispatchForms {
        unoptimized: elf || pe,
        masked: pe,
        shifted: matches!(profile, AnalysisProfile::Current) && (elf || pe),
        legacy_shifted_immediates: false,
        clamped: false,
        // Only `Current` itself reads them, decided before the profiles
        // that are `Current` here are reduced to it (`analyze_whole_function`).
        unguarded: false,
    }
}

/// Prefix of the warning that says a direct call or jump of the function
/// goes to a PLT stub of one of the image's own exports (issue #25). It is
/// evidence about the callee, not a gap of the graph.
pub const PLT_EXPORT_WARNING_PREFIX: &str = "plt export: ";

/// What a [`PLT_EXPORT_WARNING_PREFIX`] warning says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PltExport<'a> {
    /// The PLT stub a call or jump of the function goes to.
    pub stub: u64,
    /// The import slot the stub jumps through.
    pub slot: u64,
    /// The symbol the slot's relocation names.
    pub name: &'a str,
    /// Where the image defines that symbol.
    pub definition: u64,
}

/// The fields of a [`PLT_EXPORT_WARNING_PREFIX`] warning.
pub(crate) fn parse_plt_export(warning: &str) -> Option<PltExport<'_>> {
    let hex = |text: &str| u64::from_str_radix(text, 16).ok();
    let rest = warning
        .strip_prefix(PLT_EXPORT_WARNING_PREFIX)?
        .strip_prefix("stub 0x")?;
    let (stub, rest) = rest.split_once(" jumps through slot 0x")?;
    let (slot, rest) = rest.split_once(", bound to the symbol ")?;
    let (name, rest) = rest.rsplit_once(", which this image defines at 0x")?;
    let definition = rest.split(|c: char| !c.is_ascii_hexdigit()).next()?;
    Some(PltExport {
        stub: hex(stub)?,
        slot: hex(slot)?,
        name,
        definition: hex(definition)?,
    })
}

/// The image's own definition of the symbol whose PLT stub starts at
/// `stub`: the stub jumps through an import slot whose relocation names a
/// function this image defines (see [`annotate_plt_exports`]). The call is a
/// call to the symbol; another object's definition may answer it at run
/// time. `None` for any other address.
pub(crate) fn plt_export_definition(image: &Image, stub: u64) -> Option<u64> {
    let definitions = image.elf_slot_definitions();
    if definitions.is_empty() {
        return None;
    }
    let isa = InstructionSet::for_image(image)?;
    let slot = stub_slot(image, stub, isa)?;
    definitions.get(&slot).map(|definition| definition.address)
}

/// Record, for every direct call or jump of `graph` to a PLT stub of one of
/// the image's own exports, which symbol the stub's slot is bound to: an
/// ELF shared object calls its own default-visibility functions through the
/// PLT like any import, because another object's definition of the symbol
/// may come first at run time (see [`Image::elf_slot_definitions`]). The
/// stub's jump and the relocation are observed; that the symbol is the one
/// called follows from them. The call is a call to the symbol, not provably
/// to the image's own definition, and the warning says so.
fn annotate_plt_exports(image: &Image, graph: &mut FunctionGraph) {
    let definitions = image.elf_slot_definitions();
    if definitions.is_empty() {
        return;
    }
    let Some(isa) = InstructionSet::for_image(image) else {
        return;
    };
    let mut targets: Vec<u64> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|record| matches!(record.flow.as_str(), "call" | "branch"))
        .filter_map(|record| direct_record_target(isa, record))
        .collect();
    targets.sort_unstable();
    targets.dedup();
    for stub in targets {
        let Some(slot) = stub_slot(image, stub, isa) else {
            continue;
        };
        let Some(definition) = definitions.get(&slot) else {
            continue;
        };
        let binding = if definition.interposable {
            "; the call is a call to the symbol: another object's definition may answer it at \
             run time"
        } else {
            "; the symbol's visibility binds the call to that definition"
        };
        push_warning(
            &mut graph.warnings,
            format!(
                "{PLT_EXPORT_WARNING_PREFIX}stub 0x{stub:x} jumps through slot 0x{slot:x}, bound \
                 to the symbol {}, which this image defines at 0x{:x}{binding}",
                definition.name, definition.address
            ),
        );
    }
}

/// The images whose `AnalysisProfile::Current` graphs settle calls that do
/// not return over the direct-call graph (`noreturn_closure`) and end a
/// path at a call whose fallthrough leaves the function
/// ([`function_end_calls`]): x86-64 and AArch64 ELF. Their graphs are saved
/// under an analyzer id of their own
/// (`store::ELF_NORETURN_CLOSURE_ANALYZER`); every other image keeps the
/// graphs and the analyzer id it had.
pub(crate) fn settles_noreturn_closure(image: &Image) -> bool {
    noreturn_closure_applies(&image.info.format, &image.info.architecture)
}

/// Whether `AnalysisProfile::Current` analyzes `image` with rules that
/// `PrePeUnwindInCode` and `PreXbeKernelImports` (`Current` outside PE,
/// Xbe and Mach-O images) do not apply: the jump tables of unoptimized
/// ELF x86-64 code (one-function commands and sweep v137), the no-return
/// closure and the PLT export evidence of [`settles_noreturn_closure`], and
/// the Thumb-only core a linked ARM32 ELF declares. A graph of such an
/// image under `Current` (or `PreUnoptimizedDispatch`, sweep v132) may
/// differ from theirs.
pub(crate) fn current_adds_rules(image: &Image) -> bool {
    image.info.format == "elf"
        && (settles_noreturn_closure(image)
            || InstructionSet::for_image(image).is_some_and(|isa| isa.arm_mode().is_some()))
}

/// The images whose `AnalysisProfile::Current` graphs also settle calls that
/// do not return over the direct-call graph, as those of
/// [`settles_noreturn_closure`] do, from sweep v144 and in one-function
/// commands: PE x64. A callee is proven only where every path ends in a
/// call to a known no-return import or to a proven callee and the
/// exception directory shows that no handler covers it
/// (`Image::pe_x64_handler_cover`); a call that is not proven ends its path
/// where the bytes after it are another function's, as on ELF. Earlier
/// sweeps (`PreShiftedDispatch` and older profiles) keep the bounded proof.
pub(crate) fn settles_pe_noreturn_closure(image: &Image) -> bool {
    image.info.format == "pe" && image.info.architecture == "x86_64"
}

/// [`settles_noreturn_closure`] by format and architecture name, for the
/// analyzer id of a stored graph.
pub(crate) fn noreturn_closure_applies(format: &str, architecture: &str) -> bool {
    format == "elf" && matches!(architecture, "x86_64" | "aarch64")
}

/// `analyze_function` with PE x64 language handlers read by kind, whatever
/// [`pe_seh::HANDLER_KINDS_IN_CURRENT`] says.
#[cfg(test)]
pub(crate) fn analyze_function_by_handler_kind(
    image: &Image,
    entry: u64,
    limits: Limits,
) -> Result<FunctionGraph> {
    analyze_function_as(
        image,
        entry,
        limits,
        AnalysisProfile::Current,
        None,
        true,
        false,
        PeUnwindRule::from(false),
        false,
        false,
        crate::jump_table::DispatchForms::default(),
        true,
        crate::macho_unwind::RowOrder::Libunwind,
        true,
    )
}

/// Rounds of R5900 jump-table re-validation before giving up on settling.
const R5900_TABLE_SETTLE_ROUNDS: usize = 16;

/// Re-validate recovered R5900 jump tables against the graph they produced.
///
/// Each round keeps only the tables `valid` still recovers from the current
/// graph and rebuilds the graph from them, until a round drops nothing. If
/// the cap is hit before that, one more check runs on the last graph; if it
/// would still drop a table, every table is dropped and the graph is
/// rebuilt without any. A table never verified against the graph it shapes
/// must not survive.
fn settle_r5900_tables<G, D, K: PartialEq, E>(
    mut tables: Vec<D>,
    mut graph: G,
    valid: impl Fn(&G) -> Vec<K>,
    key: impl Fn(&D) -> K,
    rebuild: impl Fn(&[D]) -> Result<G, E>,
) -> Result<(Vec<D>, G), E> {
    for _ in 0..R5900_TABLE_SETTLE_ROUNDS {
        if tables.is_empty() {
            return Ok((tables, graph));
        }
        let valid = valid(&graph);
        let before = tables.len();
        tables.retain(|existing| valid.contains(&key(existing)));
        if tables.len() == before {
            return Ok((tables, graph));
        }
        graph = rebuild(&tables)?;
    }
    // The last round rebuilt the graph without checking it. Keep the tables
    // only if that graph still recovers every one of them.
    let valid = valid(&graph);
    if tables.iter().all(|existing| valid.contains(&key(existing))) {
        return Ok((tables, graph));
    }
    tables.clear();
    let graph = rebuild(&tables)?;
    Ok((tables, graph))
}

#[allow(clippy::too_many_arguments)]
fn analyze_function_as(
    image: &Image,
    entry: u64,
    limits: Limits,
    profile: AnalysisProfile,
    inferred_arm_mode: Option<ArmMode>,
    pe_handler_kinds: bool,
    prove_fh4_rethrows: bool,
    unwind_in_code: PeUnwindRule,
    noreturn_closure: bool,
    arm32_elf_core: bool,
    unoptimized_dispatch: crate::jump_table::DispatchForms,
    linux_syscalls: bool,
    macho_unwind_rows: crate::macho_unwind::RowOrder,
    darwin_syscalls: bool,
) -> Result<FunctionGraph> {
    if matches!(
        profile,
        AnalysisProfile::I386Abi
            | AnalysisProfile::I386Returns
            | AnalysisProfile::I386CallerCleanup
    ) {
        let mut graph = analyze_function_as(
            image,
            entry,
            limits,
            AnalysisProfile::PreXbeKernelImports,
            inferred_arm_mode,
            pe_handler_kinds,
            prove_fh4_rethrows,
            unwind_in_code,
            noreturn_closure,
            arm32_elf_core,
            unoptimized_dispatch,
            linux_syscalls,
            macho_unwind_rows,
            darwin_syscalls,
        )?;
        crate::x86_32_abi::annotate(image, &mut graph, profile);
        return Ok(graph);
    }
    let profile = match profile {
        AnalysisProfile::PrePeFh4Rethrows => AnalysisProfile::Current,
        profile => profile,
    };
    let record_preserved_writes = matches!(profile, AnalysisProfile::Current)
        && image.info.format == "macho"
        && image.info.architecture == "aarch64";
    // PE ARM64 under the current profile (sweep v121, one-function
    // commands): literal loads, and an ARM64X image's code map choosing the
    // instruction set. v70 sweeps arrive as `PreXbeKernelImports`.
    let pe_aarch64_current = matches!(profile, AnalysisProfile::Current)
        && image.info.format == "pe"
        && image.info.architecture == "aarch64";
    let hybrid = pe_aarch64_current
        .then(|| image.pe_hybrid())
        .flatten()
        .filter(|hybrid| hybrid.kind == crate::image::pe_hybrid::HybridKind::Arm64x);
    let profile = match profile {
        AnalysisProfile::PreAarch64CalleeWrites => AnalysisProfile::Current,
        profile => profile,
    };
    if image.info.format == "macho" && image.info.architecture == "arm" {
        let window = image
            .armv7_macho_entry_window()
            .context("ARMv7 Mach-O has no verified Thumb entry window")?;
        ensure!(
            entry == window.0
                && matches!(profile, AnalysisProfile::Current)
                && inferred_arm_mode.is_none_or(|mode| mode == ArmMode::Thumb),
            "ARMv7 Mach-O supports only its canonical verified Thumb entry"
        );
        limit_use::untracked();
        return analyze_macho_armv7_entry(image, window, limits);
    }
    let xbe_kernel_imports =
        matches!(profile, AnalysisProfile::Current) && image.info.format == crate::xbe::FORMAT;
    // Mach-O arm64 sweeps before v93 reach this function as
    // `PreXbeKernelImports` or an older profile and keep the detached
    // traversal they were made with, seeded by cleanup-only landing pads.
    let macho_action_pads = matches!(profile, AnalysisProfile::Current);
    let early_stack_failure = if matches!(profile, AnalysisProfile::MachoEarlyStackFailure) {
        let slots = image.macho_early_stack_failure_slots();
        ensure!(
            !slots.is_empty(),
            "early Mach-O analysis has no verified loader evidence"
        );
        Some(slots)
    } else {
        None
    };
    let profile = match profile {
        AnalysisProfile::PreXbeKernelImports | AnalysisProfile::MachoEarlyStackFailure => {
            AnalysisProfile::Current
        }
        profile => profile,
    };
    let recover_go_panic = matches!(
        profile,
        AnalysisProfile::Current | AnalysisProfile::PreMachoTypedLsda
    );
    let recover_typed_lsda = matches!(profile, AnalysisProfile::Current);
    let profile = if matches!(
        profile,
        AnalysisProfile::PreGoPanicRecovery | AnalysisProfile::PreMachoTypedLsda
    ) {
        AnalysisProfile::Current
    } else {
        profile
    };
    let Some(isa) = InstructionSet::for_image(image) else {
        bail!(
            "instruction analysis does not support {} images for {}",
            image.info.format,
            image.info.architecture
        );
    };
    let _hybrid_scope = hybrid_scope::enter(hybrid);
    let isa = match hybrid_scope::row_at(entry) {
        Some(None) => bail!(
            "0x{entry:x} is outside the ARM64X code map, which declares no instruction set there"
        ),
        Some(Some((_, _, architecture))) if !architecture.is_arm64() => InstructionSet::X86,
        _ => isa,
    };
    let _elf_current_scope = arm32_elf_current::enter(
        arm32_elf_core && image.info.format == "elf" && isa.arm_mode().is_some(),
    );
    let linux_syscalls =
        linux_syscalls && image.info.format == "elf" && isa == InstructionSet::Aarch64;
    let _linux_syscall_scope = linux_syscalls::enter(
        linux_syscalls,
        linux_syscalls && image.elf_linux_syscall_numbers(),
    );
    let _darwin_syscall_scope = darwin_syscalls::enter(
        darwin_syscalls && image.info.format == "macho" && isa == InstructionSet::Aarch64,
    );
    let isa = if isa.arm_mode().is_some() {
        let observed = observed_arm_mode_with(image, entry, arm32_elf_core);
        if image.arm32_location(entry) == Some(ArmLocation::Data)
            || observed
                .is_some_and(|mode| inferred_arm_mode.is_some_and(|inferred| mode != inferred))
        {
            bail!("0x{entry:x} conflicts with verified ARM32 code mode");
        }
        let Some(mode) = observed.or(inferred_arm_mode) else {
            bail!("0x{entry:x} has no verified ARM32 code mode");
        };
        InstructionSet::Arm32(mode)
    } else {
        isa
    };
    if matches!(
        isa,
        InstructionSet::Mips(_)
            | InstructionSet::R5900
            | InstructionSet::Sparc(_)
            | InstructionSet::MipsI
    ) {
        limit_use::untracked();
    }
    if let InstructionSet::Mips(variant) = isa {
        let mut graph = mips_delay::analyze_mips(image, entry, limits, variant)?;
        graph.format = image.info.format.clone();
        graph.architecture = image.info.architecture.clone();
        graph.boundary_confidence = boundary_confidence(image, &graph);
        return Ok(graph);
    }
    if isa == InstructionSet::R5900 {
        let mut tables: Vec<crate::jump_table::Dispatch> = Vec::new();
        let mut tail_jumps: BTreeMap<u64, String> = BTreeMap::new();
        let mut graph =
            mips_delay::analyze_r5900_with_tables(image, entry, limits, &tables, &tail_jumps)?;
        // Cut tail jumps before jump-table discovery so inlined callees do not
        // contribute foreign jump tables or inflate the graph.
        let initial_tails = r5900_tail_jumps(image, &graph);
        if !initial_tails.is_empty() {
            tail_jumps.extend(initial_tails);
            graph =
                mips_delay::analyze_r5900_with_tables(image, entry, limits, &tables, &tail_jumps)?;
        }
        for _ in 0..16 {
            let found = crate::r5900_jump_table::infer_all(image, &graph);
            let mut added = false;
            for dispatch in found {
                if !tables
                    .iter()
                    .any(|existing| existing.jump_address == dispatch.jump_address)
                {
                    tables.push(dispatch);
                    added = true;
                }
            }
            if !added {
                break;
            }
            graph =
                mips_delay::analyze_r5900_with_tables(image, entry, limits, &tables, &tail_jumps)?;
            let more_tails = r5900_tail_jumps(image, &graph);
            let mut cut_more = false;
            for (slot, warning) in more_tails {
                if tail_jumps.insert(slot, warning).is_none() {
                    cut_more = true;
                }
            }
            if cut_more {
                graph = mips_delay::analyze_r5900_with_tables(
                    image,
                    entry,
                    limits,
                    &tables,
                    &tail_jumps,
                )?;
            }
        }
        // Re-validate recovered jump tables against the final graph so any
        // dispatch invalidated by newly discovered predecessors is dropped.
        let (settled_tables, settled_graph) = settle_r5900_tables(
            tables,
            graph,
            |graph| {
                crate::r5900_jump_table::infer_all(image, graph)
                    .into_iter()
                    .map(|dispatch| dispatch.jump_address)
                    .collect()
            },
            |dispatch| dispatch.jump_address,
            |tables| {
                mips_delay::analyze_r5900_with_tables(image, entry, limits, tables, &tail_jumps)
            },
        )?;
        graph = settled_graph;
        let final_tails = r5900_tail_jumps(image, &graph);
        let mut added_final = false;
        for (slot, warning) in final_tails {
            if tail_jumps.insert(slot, warning).is_none() {
                added_final = true;
            }
        }
        if added_final {
            graph = mips_delay::analyze_r5900_with_tables(
                image,
                entry,
                limits,
                &settled_tables,
                &tail_jumps,
            )?;
        }
        graph.format = image.info.format.clone();
        graph.architecture = image.info.architecture.clone();
        graph.boundary_confidence = boundary_confidence(image, &graph);
        return Ok(graph);
    }
    if let InstructionSet::Sparc(variant) = isa {
        let mut graph = sparc_delay::analyze(image, entry, limits, variant)?;
        graph.format = image.info.format.clone();
        graph.architecture = image.info.architecture.clone();
        graph.boundary_confidence = boundary_confidence(image, &graph);
        return Ok(graph);
    }
    if isa == InstructionSet::MipsI {
        let mut graph = mips_delay::analyze(
            image,
            entry,
            limits,
            matches!(
                profile,
                AnalysisProfile::Current
                    | AnalysisProfile::PrePeExceptionScopes
                    | AnalysisProfile::PreVerifiedPeHandlers
                    | AnalysisProfile::PrePeFh4
                    | AnalysisProfile::PrePeSwitchBounds
                    | AnalysisProfile::PrePeRemappedSwitches
                    | AnalysisProfile::PrePeDispatchReentry
            ),
        )?;
        graph.format = image.info.format.clone();
        graph.architecture = image.info.architecture.clone();
        graph.boundary_confidence = boundary_confidence(image, &graph);
        return Ok(graph);
    }
    let pe_exception_scopes = matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PreVerifiedPeHandlers
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
            | AnalysisProfile::PrePeDispatchReentry
    );
    let verified_local_handlers = matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
            | AnalysisProfile::PrePeDispatchReentry
    );
    let profile = if matches!(
        profile,
        AnalysisProfile::PreMipsO32
            | AnalysisProfile::PrePeExceptionScopes
            | AnalysisProfile::PreVerifiedPeHandlers
    ) {
        AnalysisProfile::PrePeDispatchReentry
    } else {
        profile
    };
    let go = if profile.enables_go_calls_for(&image.info.format, &image.info.architecture) {
        image.go_call_index()
    } else {
        None
    };
    let annotate_imports =
        isa != InstructionSet::X86_32 && profile.enables_pe_imports(&image.info.format);
    let function_bounds = profile.recovers_function_bounds();
    let analysis_profile = profile;
    let profile = profile.decoding();
    let decode_profile = profile;
    let profile = match profile {
        AnalysisProfile::PrePeGoCalls
        | AnalysisProfile::PrePeImports
        | AnalysisProfile::PreI386GoCalls
        | AnalysisProfile::PreThumbIt
        | AnalysisProfile::PreArm32Transfers
        | AnalysisProfile::PreArm32Parallel => AnalysisProfile::Current,
        other => other,
    };
    let mut graph = if function_bounds {
        let analyze = |defer_text| {
            let graph = traverse_for_refinement(
                image,
                entry,
                limits,
                isa,
                &[],
                &BTreeMap::new(),
                go,
                decode_profile,
                defer_text,
                early_stack_failure,
            )?;
            refine(
                image,
                entry,
                limits,
                isa,
                go,
                analysis_profile,
                graph,
                MAX_NORETURN_DEPTH,
                noreturn_closure && noreturn_closure::applies(isa),
                defer_text,
                early_stack_failure,
                unwind_in_code,
                unoptimized_dispatch,
                // Sweep v104 predates PowerPC ELF switch tables: it
                // arrives as `PrePeUnwindInCode` (`in_code` is
                // false) and keeps its graphs. DOL graphs always do.
                unwind_in_code.in_code || image.info.format == crate::dol::FORMAT,
            )
        };
        // Refinement can discard most of the preliminary instruction
        // records. Their bytes and control flow still guide it, but nothing
        // there reads their assembly text: Mach-O and ELF x86-64 records are
        // rendered once, in the graph refinement keeps. A PE function's
        // preliminary graph is nearly always the one kept, and rendering
        // it later decodes every instruction a second time, which costs
        // more than the discarded text did.
        let defer_x86_text =
            isa == InstructionSet::X86 && matches!(image.info.format.as_str(), "elf" | "macho");
        // A private arm64 callee graph goes straight to the lifter, which
        // uses the instruction bytes. It skips annotate_callee_preserves
        // below, the only consumer of the assembly. Defer just the text:
        // the full traversal's branch and instruction rules still apply.
        let summary_only = isa == InstructionSet::Aarch64 && callee_keeps::in_summary();
        let mut graph = analyze(defer_x86_text || summary_only)?;
        if defer_x86_text && !render_retained_x86_text(&mut graph) {
            graph = analyze(false)?;
        }
        graph
    } else {
        analyze_with_isa(image, entry, limits, isa, None, go, decode_profile)?
    };
    // Function-bounds profiles already infer dispatches during refinement.
    // The entry-only inference is used by the older profiles.
    if !function_bounds {
        let dispatch = match (
            profile,
            image.info.format.as_str(),
            image.info.architecture.as_str(),
        ) {
            (
                AnalysisProfile::Current
                | AnalysisProfile::PreGoCalls
                | AnalysisProfile::MachoTables
                | AnalysisProfile::ElfTables
                | AnalysisProfile::X86Tables,
                "elf",
                "x86_64",
            )
            | (AnalysisProfile::Current | AnalysisProfile::PreGoCalls, "pe", "x86_64") => {
                crate::jump_table::infer(image, &graph)
            }
            (
                AnalysisProfile::Current
                | AnalysisProfile::PreGoCalls
                | AnalysisProfile::MachoTables
                | AnalysisProfile::ElfTables,
                "elf",
                "aarch64",
            )
            | (
                AnalysisProfile::Current
                | AnalysisProfile::PreGoCalls
                | AnalysisProfile::MachoTables,
                "macho",
                "aarch64",
            )
            | (AnalysisProfile::Current | AnalysisProfile::PreGoCalls, "pe", "aarch64") => {
                crate::aarch64_jump_table::infer(image, &graph)
            }
            _ => None,
        };
        if let Some(dispatch) = dispatch
            && let Ok(candidate) = analyze_with_isa(
                image,
                entry,
                limits,
                isa,
                Some(&dispatch),
                go,
                decode_profile,
            )
            && verified_dispatch(&candidate, &dispatch, false, None).is_some()
        {
            graph = candidate;
        }
    }
    graph.format = image.info.format.clone();
    graph.architecture = image.info.architecture.clone();
    if hybrid.is_some() && isa == InstructionSet::X86 {
        // An x64 range of an ARM64X image's code map.
        graph.architecture = "x86_64".to_owned();
    }
    graph.arm_mode = isa.arm_mode();
    if function_bounds {
        graph.boundary_confidence = boundary_confidence(image, &graph);
    }
    if graph.arm_mode.is_some()
        && let Err(error) = image.arm32_modes_status()
    {
        graph.status = AnalysisStatus::Partial;
        push_warning(
            &mut graph.warnings,
            format!("ARM32 mode metadata skipped: {error}"),
        );
    }
    if graph.arm_mode.is_some()
        && let Some(warning) = arm32_unapplied_relocations(image, &graph)
    {
        graph.status = AnalysisStatus::Partial;
        push_reason(&mut graph.warnings, warning);
    }
    if matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PreGoCalls
            | AnalysisProfile::MachoTables
            | AnalysisProfile::ElfTables
    ) && graph.architecture == "aarch64"
    {
        graph.schema_version = if (matches!(
            profile,
            AnalysisProfile::Current | AnalysisProfile::PreGoCalls | AnalysisProfile::MachoTables
        ) && graph.format == "macho")
            || (pe_aarch64_current && graph.format == "pe")
        {
            AARCH64_LITERAL_LOAD_SCHEMA
        } else {
            AARCH64_REGISTER_OFFSET_SCHEMA
        };
    }
    if annotate_imports {
        annotate_pe_imports(image, &mut graph, isa);
    }
    if isa == InstructionSet::Power(crate::power::Variant::Xenon) {
        annotate_xenon_saves(image, &mut graph);
    }
    if image.info.format == crate::ne::FORMAT {
        annotate_ne_relocations(image, &mut graph);
    }
    if xbe_kernel_imports {
        annotate_xbe_kernel_imports(image, &mut graph);
    }
    if function_bounds && matches!(image.info.format.as_str(), "elf" | "macho") {
        annotate_slot_jumps(image, &mut graph, isa);
    }
    if function_bounds && annotate_imports && isa == InstructionSet::X86 {
        annotate_guard_dispatch_jumps(image, &mut graph);
        annotate_delay_load_jump(image, &mut graph);
    }
    if function_bounds && let Some(go) = go {
        annotate_go_abi(&mut graph, go, isa);
    }
    // The analysis of a callee for its own summary (`callee_keeps`) records
    // none of its callees' summaries.
    if function_bounds && !callee_keeps::in_summary() {
        annotate_callee_preserves(image, &mut graph, isa, record_preserved_writes);
    }
    if matches!(
        analysis_profile,
        AnalysisProfile::Current
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
            | AnalysisProfile::PrePeDispatchReentry
    ) && graph.format == "macho"
        && isa == InstructionSet::Aarch64
    {
        macho_cleanup::append(
            image,
            &mut graph,
            decode_profile,
            recover_typed_lsda,
            macho_action_pads,
            macho_unwind_rows,
        );
    }
    if pe_handler_kinds && graph.format == "pe" && isa == InstructionSet::X86 {
        pe_seh::append_by_kind(
            image,
            &mut graph,
            decode_profile,
            prove_fh4_rethrows,
            unwind_in_code,
        );
    } else if pe_exception_scopes && graph.format == "pe" && isa == InstructionSet::X86 {
        pe_seh::append(
            image,
            &mut graph,
            decode_profile,
            verified_local_handlers,
            matches!(analysis_profile, AnalysisProfile::Current),
        );
    }
    if recover_go_panic
        && isa == InstructionSet::Aarch64
        && matches!(graph.format.as_str(), "elf" | "macho")
        && let Some(index) = go
        && index.table.layout == GoPclnLayout::Go120
    {
        append_go_panic_recovery(image, &mut graph, index);
    }
    Ok(graph)
}

fn append_go_panic_recovery(image: &Image, graph: &mut FunctionGraph, index: &GoImageFunctions) {
    let entries = &index.table.entries;
    let Ok(position) = entries.binary_search_by_key(&graph.entry, |row| row.address) else {
        return;
    };
    let owner = &entries[position];
    let Some(field) = owner.defer_return else {
        return;
    };
    let recovery = (|| {
        let Some(path) = go_recovery::recover(image, graph, index, owner, field.offset)? else {
            return Ok::<_, anyhow::Error>(None);
        };
        if graph.exception_cleanup.is_some() {
            bail!("function already has another exception entry partition");
        }
        let descriptor_file_offset = index
            .table_file_offset
            .checked_add(field.table_offset)
            .context("Go panic recovery field file offset overflow")?;
        let entry = path.block.start;
        let end = entry
            .checked_add(path.epilogue_bytes.len() as u64)
            .context("Go panic recovery epilogue end overflow")?;
        let call_targets = vec![path.callee.address];
        Ok(Some(ExceptionCleanup {
            evidence: ExceptionCleanupEvidence {
                ordinary_block_count: graph.blocks.len(),
                code_end: owner.end,
                descriptor_file_offset,
                descriptor_bytes: hex(&field.offset.to_le_bytes()),
                lsda_address: None,
                lsda_file_offset: None,
                macho_lsda_type_table: None,
                pe_scope_table: None,
                go_recovery: Some(GoPanicRecoveryEvidence {
                    entry,
                    end,
                    entry_file_offset: path.entry_file_offset,
                    runtime_deferreturn: path.callee,
                }),
                call_sites: Vec::new(),
                status: AnalysisStatus::Complete,
                call_targets,
            },
            blocks: vec![path.block],
        }))
    })();
    let warning = match recovery {
        Ok(None) => return,
        Ok(Some(recovery)) => {
            graph.instruction_count += recovery.blocks[0].instructions.len();
            graph.exception_cleanup = Some(Box::new(recovery));
            "Go panic recovery entry state is unmodeled".to_owned()
        }
        Err(error) => format!("Go panic recovery metadata: {error}"),
    };
    graph.status = AnalysisStatus::Partial;
    push_warning(&mut graph.warnings, warning);
}

/// Whether an instruction of an Xbox 360 graph reads what register `root`
/// held before a call of `callee`: on some path from the call an instruction
/// reads it before one writes it. The path goes on behind another call only
/// when that one's callee keeps the register too (`keeps`); that the
/// register is there at the call does not count, as it may be by chance.
fn xenon_kept_value_read(
    graph: &FunctionGraph,
    callee: u64,
    root: &str,
    keeps: impl Fn(u64) -> bool,
) -> bool {
    let isa = InstructionSet::Power(crate::power::Variant::Xenon);
    let blocks: BTreeMap<u64, &Block> = graph
        .blocks
        .iter()
        .map(|block| (block.start, block))
        .collect();
    let mut work: Vec<(&Block, usize)> = Vec::new();
    for block in &graph.blocks {
        for (index, record) in block.instructions.iter().enumerate() {
            if record.flow == "call" && direct_record_target(isa, record) == Some(callee) {
                work.push((block, index + 1));
            }
        }
    }
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    while let Some((block, from)) = work.pop() {
        let mut ended = false;
        for record in block.instructions.iter().skip(from) {
            if record.flow == "call" {
                ended = !direct_record_target(isa, record).is_some_and(&keeps);
            } else if let Ok(word) = <[u8; 4]>::try_from(record.bytes.as_slice()) {
                let (reads, writes) = crate::power_ir::register_use(u32::from_be_bytes(word), root);
                if reads {
                    return true;
                }
                ended = writes;
            }
            if ended {
                break;
            }
        }
        if !ended {
            for successor in &block.successors {
                if seen.insert(*successor)
                    && let Some(next) = blocks.get(successor)
                {
                    work.push((next, 0));
                }
            }
        }
    }
    false
}

/// Record which registers outside the image convention's preserved set
/// each direct callee hands back unchanged (see [`crate::callee_effects`]),
/// for the registers this function's own instructions name. The summary is
/// one warning; it marks nothing partial.
fn annotate_callee_preserves(
    image: &Image,
    graph: &mut FunctionGraph,
    isa: InstructionSet,
    record_preserved_writes: bool,
) {
    let xenon = isa == InstructionSet::Power(crate::power::Variant::Xenon);
    if !xenon && !matches!(isa, InstructionSet::X86 | InstructionSet::Aarch64) {
        return;
    }
    use crate::ir::CallConvention;
    let convention = match (image.info.format.as_str(), image.info.architecture.as_str()) {
        ("pe", "x86_64") => CallConvention::MicrosoftX64,
        ("elf" | "macho", "x86_64") => CallConvention::SysvAmd64,
        ("elf" | "macho" | "pe", "aarch64") => CallConvention::Aapcs64,
        ("pe", crate::power::XENON_ARCHITECTURE) => CallConvention::Xbox360,
        _ => return,
    };
    // Mach-O arm64 under `Current` itself: a call through a slot whose
    // chained fixup rebases it to the image's own code is a call of that
    // code (sweeps from v168, [`slot_targets::slot_calls`]).
    let slot_calls = if isa == InstructionSet::Aarch64
        && image.info.format == "macho"
        && callee_keeps::setting().is_some_and(|setting| setting.auth_slots)
    {
        slot_targets::slot_calls(image, graph)
    } else {
        Vec::new()
    };
    for call in &slot_calls {
        push_warning(
            &mut graph.warnings,
            format!(
                "{SLOT_CALL_WARNING_PREFIX}call at 0x{:x} to 0x{:x}: slot 0x{:x} of {}, which its \
                 chained fixup rebases there",
                call.call, call.target, call.slot, call.section
            ),
        );
    }
    let instructions = || graph.blocks.iter().flat_map(|block| &block.instructions);
    let mut targets = BTreeSet::new();
    for record in instructions() {
        if record.flow == "call"
            && !record.successors.is_empty()
            && let Some(target) = direct_record_target(isa, record)
            && image.is_executable_address(target)
        {
            targets.insert(target);
        }
    }
    targets.extend(slot_calls.iter().map(|call| call.target));
    if targets.is_empty() {
        return;
    }

    // Only registers named by the caller can be read after a call. Flags
    // are implicit; they count even when no instruction spells their names.
    let words = || instructions().flat_map(|record| callee_words(&record.text));
    // The registers named, one bit each: the scan stops once all `every`
    // are named, as the rest of the text can name no other.
    let named_of = |register_of: fn(&[u8]) -> Option<u32>, every: u32| {
        let found = words()
            .filter_map(register_of)
            .try_fold(0_u32, |named, register| {
                let named = named | (1 << register);
                if named == every {
                    std::ops::ControlFlow::Break(named)
                } else {
                    std::ops::ControlFlow::Continue(named)
                }
            });
        match found {
            std::ops::ControlFlow::Break(named) | std::ops::ControlFlow::Continue(named) => named,
        }
    };
    let (arm, x86) = match image.info.architecture.as_str() {
        "aarch64" => (
            named_of(aarch64_callee_register, (1 << 29) - 1),
            BTreeSet::new(),
        ),
        "x86_64" => {
            // One bit per candidate named, then the set of their roots.
            let found = named_of(
                |word| x86_callee_register(word).map(|register| register as u32),
                (1 << X86_CALLEE_REGISTERS.len()) - 1,
            );
            let named = X86_CALLEE_REGISTERS
                .iter()
                .enumerate()
                .filter(|(register, _)| found & (1 << register) != 0)
                .map(|(_, root)| *root)
                .collect();
            (0, named)
        }
        _ if xenon => (0, BTreeSet::new()),
        _ => return,
    };
    let xenon_named: std::collections::HashSet<&[u8]> = if xenon {
        words().collect()
    } else {
        Default::default()
    };
    let named = |root: &str| {
        root.strip_prefix("ppc_")
            .is_some_and(|name| xenon_named.contains(name.as_bytes()))
            || matches!(root, "flags" | "nzcv")
            || x86.contains(root)
            || (root.starts_with('x')
                && aarch64_callee_register(root.as_bytes())
                    .is_some_and(|register| arm & (1 << register) != 0))
    };
    let mut kept = BTreeMap::new();
    let mut written = BTreeMap::new();
    let mut overwrites = BTreeMap::new();
    let key = crate::callee_effects::image_key(image);
    for target in targets
        .into_iter()
        .take(crate::callee_effects::MAX_SUMMARIZED_CALLEES)
    {
        let summary = crate::callee_effects::summarize(image, key, target);
        // A callee with nothing to list is left out, as the warnings leave
        // out an empty list.
        let kept_named: Vec<String> = summary
            .kept
            .iter()
            .filter(|root| named(root))
            .map(|root| (*root).to_owned())
            .collect();
        if !kept_named.is_empty() {
            kept.insert(target, kept_named);
        }
        // A register the convention preserves is not left unknown by the
        // call, and the integer result register is the call's result.
        let mut outputs: Vec<_> = summary
            .written
            .into_iter()
            .filter(|root| {
                named(root)
                    && !convention.preserves_register(root)
                    && !matches!(root.as_str(), "rax" | "x0" | "x30")
            })
            .collect();
        if record_preserved_writes {
            let mut changed = Vec::new();
            for (root, all_returns) in summary.preserved_writes {
                if named(root) {
                    changed.push(root.to_owned());
                    if all_returns {
                        outputs.push(root.to_owned());
                    }
                }
            }
            if !changed.is_empty() {
                overwrites.insert(target, changed);
            }
        }
        if !outputs.is_empty() {
            written.insert(target, outputs);
        }
    }
    if xenon {
        let all = kept.clone();
        kept.retain(|&callee, registers: &mut Vec<String>| {
            registers.retain(|root| {
                xenon_kept_value_read(graph, callee, root, |other| {
                    all.get(&other).is_some_and(|kept| kept.contains(root))
                })
            });
            !registers.is_empty()
        });
    }
    use crate::callee_effects::{
        CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX, CALLEE_PRESERVES_WARNING_PREFIX,
        CALLEE_WRITES_WARNING_PREFIX,
    };
    for (prefix, summaries) in [
        (CALLEE_PRESERVES_WARNING_PREFIX, &kept),
        (CALLEE_WRITES_WARNING_PREFIX, &written),
        (CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX, &overwrites),
    ] {
        for warning in crate::callee_effects::warnings(prefix, summaries) {
            push_warning(&mut graph.warnings, warning);
        }
    }
}

/// Only ASCII letters and digits form words. Every byte of a non-ASCII
/// character is a separator, so skipping empty runs gives the same words
/// as splitting on characters without decoding UTF-8 on every instruction.
fn callee_words(text: &str) -> impl Iterator<Item = &[u8]> {
    text.as_bytes()
        .split(|byte| !byte.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
}

/// The x86-64 registers a callee may hand back unchanged outside the
/// convention's preserved set, in the order their names are tried.
const X86_CALLEE_REGISTERS: [&str; 15] = [
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "r8", "r9", "r10", "r11", "r12", "r13", "r14",
    "r15",
];

/// Index in [`X86_CALLEE_REGISTERS`] of the first register named by `word`.
/// Keep the exact historical spellings from `callee_effects::text_names`.
/// In particular rax, rbx and rbp take the same suffixes as r8.
fn x86_callee_register(word: &[u8]) -> Option<usize> {
    match word {
        b"rax" | b"raxd" | b"raxw" | b"raxb" => Some(0),
        b"rbx" | b"rbxd" | b"rbxw" | b"rbxb" => Some(1),
        b"rcx" | b"ecx" | b"cx" | b"cl" | b"ch" => Some(2),
        b"rdx" | b"edx" | b"dx" | b"dl" | b"dh" => Some(3),
        b"rsi" | b"esi" | b"si" | b"sil" => Some(4),
        b"rdi" | b"edi" | b"di" | b"dil" => Some(5),
        b"rbp" | b"rbpd" | b"rbpw" | b"rbpb" => Some(6),
        b"r8" | b"r8d" | b"r8w" | b"r8b" => Some(7),
        b"r9" | b"r9d" | b"r9w" | b"r9b" => Some(8),
        b"r10" | b"r10d" | b"r10w" | b"r10b" => Some(9),
        b"r11" | b"r11d" | b"r11w" | b"r11b" => Some(10),
        b"r12" | b"r12d" | b"r12w" | b"r12b" => Some(11),
        b"r13" | b"r13d" | b"r13w" | b"r13b" => Some(12),
        b"r14" | b"r14d" | b"r14w" | b"r14b" => Some(13),
        b"r15" | b"r15d" | b"r15w" | b"r15b" => Some(14),
        _ => None,
    }
}

/// The caller's exact lowercase register spellings, with no leading zero.
fn aarch64_callee_register(word: &[u8]) -> Option<u32> {
    match word {
        [b'x' | b'w', ones @ b'0'..=b'9'] => Some(u32::from(ones - b'0')),
        [b'x' | b'w', tens @ b'1'..=b'2', ones @ b'0'..=b'9'] => {
            let register = 10 * u32::from(tens - b'0') + u32::from(ones - b'0');
            (register < 29).then_some(register)
        }
        _ => None,
    }
}

/// Attribute every jump through a loader-bound import slot of an ELF or
/// Mach-O image (see [`Image::import_slots`]): the jump of a PLT entry, a
/// Mach-O symbol stub, or a tail jump through a GOT slot. The slot address
/// is computed from the decoded bytes of the jump and the instructions
/// directly before it in its block; the binding is read from the image's
/// relocation or indirect symbol table. Only jumps are attributed: they are
/// the transfers whose continuation was otherwise unknown.
fn annotate_slot_jumps(image: &Image, graph: &mut FunctionGraph, isa: InstructionSet) {
    let mut slots = None;
    for block in &mut graph.blocks {
        for index in 0..block.instructions.len() {
            if block.instructions[index].flow != "indirect_branch"
                || block.instructions[index].pe_import.is_some()
            {
                continue;
            }
            let use_site = match isa {
                InstructionSet::X86 => x86_slot_jump(&block.instructions[index]),
                InstructionSet::Aarch64 => aarch64_slot_jump(block, index),
                _ => None,
            };
            let Some(use_site) = use_site else {
                continue;
            };
            let slots = slots.get_or_insert_with(|| image.import_slots());
            let Some(slot) = slots.get(&use_site.slot_address) else {
                continue;
            };
            let string = |value: Option<(&str, u64)>| {
                value.map(|(text, file_offset)| crate::pe_metadata::PeString {
                    text: text.to_owned(),
                    file_offset,
                })
            };
            let library = slot
                .library
                .as_ref()
                .map(|(text, file_offset)| (&**text, *file_offset));
            let name = slot
                .name
                .as_ref()
                .map(|(text, file_offset)| (text.as_str(), *file_offset));
            block.instructions[index].pe_import = Some(Box::new(PeImportTransfer {
                target: crate::pe_metadata::PeImportTarget {
                    slot_address: use_site.slot_address,
                    iat_file_offset: slot.slot_file_offset,
                    descriptor_file_offset: slot.binding_file_offset,
                    lookup_file_offset: slot.symbol_file_offset.unwrap_or(0),
                    library: string(library).unwrap_or(crate::pe_metadata::PeString {
                        text: String::new(),
                        file_offset: 0,
                    }),
                    name: string(name),
                    ordinal: None,
                    table: crate::pe_metadata::PeImportTable::Ordinary,
                },
                use_site,
            }));
        }
    }
}

/// Attribute the final `jmp rax` of a PE x86-64 delay-load thunk to the
/// delay-load import it reaches. The MSVC thunk for an import loads the
/// address of the import's address table row (`lea rax, [__imp_X]`) and
/// jumps to the module's tail-merge code, which saves the argument
/// registers, calls the delay-load helper with the module's delay import
/// descriptor in RCX and the row in RDX (`__delayLoadHelper2(pidd,
/// ppfnIATEntry)` in `delayimp.h`), restores the registers and jumps to the
/// address the helper returns: the bound import, also stored in the row.
/// Each step is checked on the decoded path from the function entry: one
/// straight path without branches, the row is a delay-load row of the
/// import directory, RCX holds that row's descriptor, and RAX is not
/// written between the helper call and the jump.
fn annotate_delay_load_jump(image: &Image, graph: &mut FunctionGraph) {
    use iced_x86::{InstructionInfoFactory, OpAccess, Register};
    const MAX_PATH: usize = 96;
    let decode = |record: &InstructionRecord| {
        let mut buffer = [0; 15];
        let bytes = record_bytes(record, &mut buffer)?;
        let instruction = decode_x86(64, bytes, record.address);
        (!instruction.is_invalid() && instruction.len() == bytes.len()).then_some(instruction)
    };
    let starts: BTreeMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let Some(&first_block) = starts.get(&graph.entry) else {
        return;
    };
    let Some(first) = graph.blocks[first_block].instructions.first() else {
        return;
    };
    let Some(lea) = decode(first) else {
        return;
    };
    if lea.code() != Code::Lea_r64_m
        || lea.op0_register() != Register::RAX
        || !lea.is_ip_rel_memory_operand()
    {
        return;
    }
    let slot = lea.ip_rel_memory_address();
    let Ok(Some(imports)) = image.pe_import_index() else {
        return;
    };
    let Some(target) = imports
        .get(&slot)
        .filter(|target| target.table == crate::pe_metadata::PeImportTable::DelayLoad)
    else {
        return;
    };
    let mut factory = InstructionInfoFactory::new();
    let mut writes = |instruction: &iced_x86::Instruction, register: Register| {
        factory
            .info(instruction)
            .used_registers()
            .iter()
            .any(|used| {
                used.register().full_register() == register
                    && !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
            })
    };
    // RAX holds the row until the helper call, then the helper's result.
    let (mut rdx_row, mut rcx_descriptor, mut called) = (false, false, None);
    let (mut block, mut position) = (first_block, 1);
    for _ in 0..MAX_PATH {
        let Some(record) = graph.blocks[block].instructions.get(position) else {
            // A block end that is not a transfer falls through to its one
            // successor.
            match graph.blocks[block].successors.as_slice() {
                [next] => match starts.get(next) {
                    Some(&next) => (block, position) = (next, 0),
                    None => return,
                },
                _ => return,
            }
            continue;
        };
        let Some(instruction) = decode(record) else {
            return;
        };
        match record.flow.as_str() {
            "next" => {
                if writes(&instruction, Register::RAX) {
                    return;
                }
                if writes(&instruction, Register::RDX) {
                    rdx_row = called.is_none()
                        && instruction.code() == Code::Mov_r64_rm64
                        && instruction.op0_register() == Register::RDX
                        && instruction.op1_kind() == OpKind::Register
                        && instruction.op1_register() == Register::RAX;
                }
                if writes(&instruction, Register::RCX) {
                    rcx_descriptor = called.is_none()
                        && instruction.code() == Code::Lea_r64_m
                        && instruction.op0_register() == Register::RCX
                        && instruction.is_ip_rel_memory_operand()
                        && image.pe_file_offset(instruction.ip_rel_memory_address())
                            == Some(target.descriptor_file_offset);
                }
                position += 1;
            }
            "branch" => match record.successors.as_slice() {
                [next] => match starts.get(next) {
                    Some(&next) => (block, position) = (next, 0),
                    None => return,
                },
                _ => return,
            },
            "call" => {
                if called.is_some()
                    || !rdx_row
                    || !rcx_descriptor
                    || instruction.op0_kind() != OpKind::NearBranch64
                {
                    return;
                }
                called = Some(record.address);
                position += 1;
            }
            "indirect_branch" => {
                let Some(call) = called else {
                    return;
                };
                if instruction.code() != Code::Jmp_rm64
                    || instruction.op0_kind() != OpKind::Register
                    || instruction.op0_register() != Register::RAX
                {
                    return;
                }
                let target = target.clone();
                graph.blocks[block].instructions[position].pe_import =
                    Some(Box::new(PeImportTransfer {
                        use_site: pe_import_calls::PeImportUse {
                            slot_address: slot,
                            load_address: graph.entry,
                            setup_address: Some(call),
                        },
                        target,
                    }));
                return;
            }
            _ => return,
        }
    }
}

/// Attribute every jump through the PE control-flow guard dispatch slot
/// ([`Image::pe_guard_dispatch_slot`]). Such a jump hands its target in RAX
/// to the routine the loader stores in the slot, so it is a tail call
/// through a loader-bound slot like a jump through an import address table
/// row. The transfer is named after the load configuration field that
/// declares the slot, `_guard_dispatch_icall` as call naming names a call
/// through it; the name's file offset is that field's.
fn annotate_guard_dispatch_jumps(image: &Image, graph: &mut FunctionGraph) {
    let mut dispatch = None;
    for block in &mut graph.blocks {
        for record in &mut block.instructions {
            if record.flow != "indirect_branch" || record.pe_import.is_some() {
                continue;
            }
            let Some(use_site) = x86_slot_jump(record) else {
                continue;
            };
            let Some((slot, field_file_offset, slot_file_offset)) =
                *dispatch.get_or_insert_with(|| image.pe_guard_dispatch_slot())
            else {
                return;
            };
            if use_site.slot_address != slot {
                continue;
            }
            record.pe_import = Some(Box::new(PeImportTransfer {
                target: crate::pe_metadata::PeImportTarget {
                    slot_address: slot,
                    iat_file_offset: slot_file_offset,
                    descriptor_file_offset: field_file_offset,
                    lookup_file_offset: 0,
                    library: crate::pe_metadata::PeString {
                        text: String::new(),
                        file_offset: 0,
                    },
                    name: Some(crate::pe_metadata::PeString {
                        text: "_guard_dispatch_icall".to_owned(),
                        file_offset: field_file_offset,
                    }),
                    ordinal: None,
                    table: crate::pe_metadata::PeImportTable::Ordinary,
                },
                use_site,
            }));
        }
    }
}

/// `jmp qword ptr [rip+disp32]`, optionally with a BND prefix as in
/// `.plt.sec` entries: the slot is the decoded RIP-relative address.
fn x86_slot_jump(record: &InstructionRecord) -> Option<pe_import_calls::PeImportUse> {
    let mut buffer = [0; 15];
    let bytes = record_bytes(record, &mut buffer)?;
    let instruction = decode_x86(64, bytes, record.address);
    if instruction.is_invalid()
        || instruction.len() != bytes.len()
        || instruction.code() != Code::Jmp_rm64
        || instruction.op0_kind() != OpKind::Memory
        || instruction.memory_base() != iced_x86::Register::RIP
        || instruction.memory_index() != iced_x86::Register::None
        || instruction.segment_prefix() != iced_x86::Register::None
        || instruction.has_lock_prefix()
        || instruction.has_rep_prefix()
    {
        return None;
    }
    Some(pe_import_calls::PeImportUse {
        slot_address: instruction.ip_rel_memory_address(),
        load_address: record.address,
        setup_address: None,
    })
}

/// A register branch (`BR`, `BRAA`, `BRAAZ`, `BRAB`, `BRABZ`) whose target
/// register was loaded from a constant address by the instructions directly
/// before it: `ADRP` to a page, optional `ADD` of an immediate, then a
/// 64-bit `LDR` with an unsigned immediate offset. Other instructions may
/// sit between them only when they write neither register. This covers ELF
/// PLT entries and Mach-O `__stubs` and `__auth_stubs` entries.
fn aarch64_slot_jump(block: &Block, index: usize) -> Option<pe_import_calls::PeImportUse> {
    const WINDOW: usize = 4;
    if index == 0 {
        return None;
    }
    let word = |record: &InstructionRecord| -> Option<u32> {
        if record.size != 4 {
            return None;
        }
        let mut buffer = [0; 15];
        let bytes = record_bytes(record, &mut buffer)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    };
    let branch = word(&block.instructions[index])?;
    let target = match branch {
        // BR Xn
        _ if branch & 0xffff_fc1f == 0xd61f_0000 => (branch >> 5) & 31,
        // BRAAZ / BRABZ Xn
        _ if branch & 0xffff_fbff == 0xd61f_081f => (branch >> 5) & 31,
        // BRAA / BRAB Xn, Xm
        _ if branch & 0xffff_f800 == 0xd71f_0800 => (branch >> 5) & 31,
        _ => return None,
    };
    let first = index.saturating_sub(WINDOW);
    // Walk forward through the adjacent instructions before the branch,
    // tracking registers that hold a constant address or a slot load.
    #[derive(Clone, Copy)]
    enum Known {
        Address(u64, u64),
        Loaded { slot: u64, load: u64, setup: u64 },
    }
    let mut known: [Option<Known>; 32] = [None; 32];
    for position in first..index {
        let record = &block.instructions[position];
        if record.address.checked_add(4) != block.instructions.get(position + 1).map(|r| r.address)
        {
            known = [None; 32];
            continue;
        }
        let Some(insn) = word(record) else {
            known = [None; 32];
            continue;
        };
        let rd = (insn & 31) as usize;
        let rn = ((insn >> 5) & 31) as usize;
        if insn & 0x9f00_0000 == 0x9000_0000 {
            // ADRP Xd, page
            let immediate = ((insn >> 29) & 3) | (((insn >> 5) & 0x7ffff) << 2);
            let pages = i64::from((immediate << 11) as i32 >> 11);
            known[rd] = (record.address & !0xfff)
                .checked_add_signed(pages.checked_mul(4096)?)
                .map(|page| Known::Address(page, record.address));
        } else if insn & 0xff80_0000 == 0x9100_0000 && rd != 31 {
            // ADD Xd, Xn, #imm{, LSL #12} (64-bit, no flags)
            let shift = if insn & (1 << 22) != 0 { 12 } else { 0 };
            let immediate = u64::from((insn >> 10) & 0xfff) << shift;
            known[rd] = match (rn != 31).then(|| known[rn]).flatten() {
                Some(Known::Address(base, setup)) => base
                    .checked_add(immediate)
                    .map(|address| Known::Address(address, setup)),
                _ => None,
            };
        } else if insn & 0xffc0_0000 == 0xf940_0000 && rd != 31 {
            // LDR Xt, [Xn, #imm] (64-bit, unsigned offset)
            let offset = u64::from((insn >> 10) & 0xfff) * 8;
            known[rd] = match (rn != 31).then(|| known[rn]).flatten() {
                Some(Known::Address(base, setup)) => {
                    base.checked_add(offset).map(|slot| Known::Loaded {
                        slot,
                        load: record.address,
                        setup,
                    })
                }
                _ => None,
            };
        } else {
            // Anything else: forget the registers it may write. Without a
            // full decoder, forget every tracked register.
            known = [None; 32];
        }
    }
    if block.instructions[index - 1].address.checked_add(4)
        != Some(block.instructions[index].address)
    {
        return None;
    }
    match known[target as usize]? {
        Known::Loaded { slot, load, setup } => Some(pe_import_calls::PeImportUse {
            slot_address: slot,
            load_address: load,
            setup_address: Some(setup),
        }),
        Known::Address(..) => None,
    }
}

/// Name the far calls and far jumps a 16-bit NE module's relocation records
/// patch. Each record patches a far pointer; a far call or far jump whose
/// inline pointer sits at a patched place becomes a call to the record's
/// target — an internal address, or an import the decompiler names.
fn annotate_ne_relocations(image: &Image, graph: &mut FunctionGraph) {
    let relocations = match image.ne_relocation_index() {
        Ok(Some(relocations)) => relocations,
        Ok(None) => return,
        Err(error) => {
            // Far calls and jumps stay unsupported in the lift; say why.
            graph.warnings.push(format!(
                "NE relocation records were not read, so far calls and jumps are not resolved: {error}"
            ));
            return;
        }
    };
    for block in &mut graph.blocks {
        for record in &mut block.instructions {
            // A far call (`9a`) or far jump (`ea`) with its inline 4-byte
            // pointer: the pointer begins one byte into the instruction.
            let bytes = record.bytes.as_str();
            if record.size != 5 || !(bytes.starts_with("9a") || bytes.starts_with("ea")) {
                continue;
            }
            let pointer = record.address + 1;
            let Some(target) = relocations.get(&pointer) else {
                continue;
            };
            record.pe_import = Some(Box::new(ne_relocation_transfer(pointer, target)));
        }
    }
}

/// The import-transfer record for an NE relocation: an internal target keeps
/// an empty library (the decompiler resolves it as a direct address), an
/// import keeps its module name and function name or ordinal.
pub(crate) fn ne_relocation_transfer(
    pointer: u64,
    target: &crate::ne::NeRelocation,
) -> PeImportTransfer {
    let (slot_address, library, name, ordinal) = match target {
        crate::ne::NeRelocation::Internal { address } => (*address, String::new(), None, None),
        crate::ne::NeRelocation::Import {
            library,
            name,
            ordinal,
        } => (pointer, library.clone(), name.clone(), *ordinal),
    };
    PeImportTransfer {
        use_site: pe_import_calls::PeImportUse {
            slot_address: pointer,
            load_address: pointer - 1,
            setup_address: None,
        },
        target: crate::pe_metadata::PeImportTarget {
            slot_address,
            iat_file_offset: 0,
            descriptor_file_offset: 0,
            lookup_file_offset: 0,
            library: crate::pe_metadata::PeString {
                text: library,
                file_offset: 0,
            },
            name: name.map(|text| crate::pe_metadata::PeString {
                text,
                file_offset: 0,
            }),
            ordinal,
            table: crate::pe_metadata::PeImportTable::NeRelocation,
        },
    }
}

fn annotate_pe_imports(image: &Image, graph: &mut FunctionGraph, isa: InstructionSet) {
    for block in &mut graph.blocks {
        for index in 0..block.instructions.len() {
            if !matches!(
                block.instructions[index].flow.as_str(),
                "indirect_call" | "indirect_branch"
            ) {
                continue;
            }
            let Some(use_site) = pe_import_calls::find_slot(isa, block, index) else {
                continue;
            };
            let imports = match image.pe_import_index() {
                Ok(Some(imports)) => imports,
                Ok(None) => return,
                Err(error) => {
                    push_warning(
                        &mut graph.warnings,
                        format!("PE import attribution skipped: {error}"),
                    );
                    return;
                }
            };
            if let Some(target) = imports.get(&use_site.slot_address) {
                block.instructions[index].pe_import = Some(Box::new(PeImportTransfer {
                    use_site,
                    target: target.clone(),
                }));
            }
        }
    }
}

fn annotate_xbe_kernel_imports(image: &Image, graph: &mut FunctionGraph) {
    for record in graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
        .filter(|record| matches!(record.flow.as_str(), "indirect_call" | "indirect_branch"))
    {
        let slot = crate::ir::decode_hex(&record.bytes)
            .as_deref()
            .and_then(crate::xbe::transfer_slot)
            .and_then(|address| image.xbe_kernel_import(address));
        record.xbe_kernel_import = slot.cloned().map(Box::new);
    }
}

/// Apply the evidence sweep profile v46 adds to a function graph: calls
/// that do not return lose their fallthrough edge, and every guarded
/// dispatch table in the function is recovered, wherever its guard is.
#[allow(clippy::too_many_arguments)]
fn refine(
    image: &Image,
    entry: u64,
    limits: Limits,
    isa: InstructionSet,
    go: Option<&GoImageFunctions>,
    analysis_profile: AnalysisProfile,
    mut graph: FunctionGraph,
    depth: u32,
    closure: bool,
    defer_text: bool,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
    pe_unwind: PeUnwindRule,
    unoptimized_dispatch: crate::jump_table::DispatchForms,
    power_switches: bool,
) -> Result<FunctionGraph> {
    let profile = analysis_profile.decoding();
    let analyze = |tables: &[crate::jump_table::Dispatch], noreturn: &BTreeMap<u64, String>| {
        traverse_for_refinement(
            image,
            entry,
            limits,
            isa,
            tables,
            noreturn,
            go,
            profile,
            defer_text,
            early_stack_failure,
        )
    };
    let reentry_image = (matches!(
        analysis_profile,
        AnalysisProfile::Current
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
    ) && image.info.format == "pe"
        && isa == InstructionSet::X86)
        .then_some((image, pe_unwind));
    let mut noreturn = BTreeMap::new();
    let mut tables: Vec<crate::jump_table::Dispatch> = Vec::new();
    let mut proposals = TableProposals::default();
    // Mach-O arm64 under `Current` itself follows a `BR` to the address an
    // ADRP and an ADD on its one path form (sweeps from v168).
    let register_branches = isa == InstructionSet::Aarch64
        && image.info.format == "macho"
        && callee_keeps::setting().is_some_and(|setting| setting.auth_slots);
    let branch_proofs = register_branches
        && callee_keeps::setting()
            .is_some_and(|setting| setting.profile == AnalysisProfile::Current);
    let _register_branches = register_branches.then(register_branches::enter);
    for _ in 0..MAX_REFINEMENTS {
        let mut changed = false;
        let found = if closure {
            noreturn_closure::calls(image, &graph, isa)
        } else {
            noreturn_calls(image, &graph, isa, depth)
        };
        for (address, evidence) in found {
            changed |= noreturn.insert(address, evidence).is_none();
        }
        // Mach-O arm64 settles its calls over the closure but does not end
        // a path at a call that is not proven.
        if closure && image.info.format != "macho" {
            // After the calls proved not to return: a call whose callee is
            // not proven, and whose fallthrough is another function's.
            for (address, evidence) in function_end_calls(image, &graph, isa) {
                if let std::collections::btree_map::Entry::Vacant(entry) = noreturn.entry(address) {
                    entry.insert(evidence);
                    changed = true;
                }
            }
        }
        if changed {
            graph = analyze(&tables, &noreturn)?;
        }
        // The table readers of an image follow its machine: an x64 range
        // of an ARM64X image recovers no tables.
        let foreign = hybrid_scope::active() && isa == InstructionSet::X86;
        let inferred = if foreign {
            Vec::new()
        } else {
            infer_dispatches(
                image,
                &graph,
                analysis_profile,
                go.is_some(),
                pe_unwind,
                unoptimized_dispatch,
                power_switches,
            )
        };
        for dispatch in inferred {
            if tables.len() == MAX_FUNCTION_TABLES
                || tables
                    .iter()
                    .any(|known| known.jump_address == dispatch.jump_address)
            {
                continue;
            }
            if !proposals.may_try() {
                break;
            }
            tables.push(dispatch);
            let proposed = analyze(&tables, &noreturn).ok().and_then(|candidate| {
                let guards = tables
                    .iter()
                    .map(|table| verified_dispatch(&candidate, table, true, reentry_image))
                    .collect::<Option<Vec<_>>>()?;
                Some((candidate, guards))
            });
            if let Some((candidate, guards)) = proposed {
                for (table, guards) in tables.iter_mut().zip(guards) {
                    table.evidence.reentry_guards = guards;
                }
                graph = candidate;
                changed = true;
            } else {
                tables.pop();
                proposals.rejected();
            }
        }
        if register_branches {
            let mut added = false;
            for (jump, target) in slot_targets::constant_branches(image, &graph, branch_proofs) {
                added |= register_branches::insert(jump, target);
            }
            if added {
                graph = analyze(&tables, &noreturn)?;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Each table was inferred on a graph that did not yet contain its own
    // destinations, nor those of tables added after it. Those paths may
    // reach the guard or the dispatch again with other register contents
    // (the general x86-64 recovery reads register facts gathered over the
    // whole function, and a destination may also split the guard's block).
    // A table is kept only when the graph it completes still yields it with
    // the same rows; the rest are dropped, which leaves their jumps
    // unresolved. A kept table takes the assumptions of its recovery on the
    // final graph (a path through a call may now lead to the dispatch).
    let mut settled = tables.is_empty();
    for _ in 0..=MAX_FUNCTION_TABLES + 1 {
        if settled {
            break;
        }
        let current = infer_dispatches(
            image,
            &graph,
            analysis_profile,
            go.is_some(),
            pe_unwind,
            unoptimized_dispatch,
            power_switches,
        );
        let mut changed = false;
        tables.retain_mut(
            |table| match current.iter().find(|again| same_dispatch(again, table)) {
                Some(again) => {
                    if again.evidence.assumptions != table.evidence.assumptions {
                        table.evidence.assumptions = again.evidence.assumptions.clone();
                        changed = true;
                    }
                    true
                }
                None => {
                    changed = true;
                    false
                }
            },
        );
        if changed {
            graph = analyze(&tables, &noreturn)?;
        }
        settled = !changed || tables.is_empty();
    }
    if !settled {
        // Not settled within the bound: keep no table rather than one that
        // was not confirmed on the graph it completes.
        tables.clear();
        graph = analyze(&tables, &noreturn)?;
    }
    let tail = tail_jumps(image, &graph, isa);
    if !tail.is_empty() {
        noreturn.extend(tail);
        graph = analyze(&tables, &noreturn)?;
    }
    // A compiler-split part is followed into the function it belongs to,
    // as any jump is. Where that function's code, entered in its middle,
    // does not resolve (a dispatch whose bounds check ran before the part
    // was entered), the part is cut at its exits instead: they continue in
    // that function, and the part's own code is then all there is to show.
    let unresolved = graph
        .warnings
        .iter()
        .any(|warning| warning.starts_with("unresolved indirect branch at "));
    let exits = if unresolved {
        fragment_exits(image, &graph, isa)
    } else {
        Vec::new()
    };
    if !exits.is_empty() {
        noreturn.extend(exits);
        graph = analyze(&tables, &noreturn)?;
    }
    if reentry_image.is_some()
        && tables
            .iter()
            .any(|table| !table.evidence.reentry_guards.is_empty())
    {
        // Later passes can remove predecessors. Revalidate and save only
        // the re-entry proofs observed on the final published graph.
        loop {
            let count = tables.len();
            tables.retain_mut(|table| {
                let Some(guards) = verified_dispatch(&graph, table, true, reentry_image) else {
                    return false;
                };
                table.evidence.reentry_guards = guards;
                true
            });
            if count == tables.len() {
                break;
            }
            graph = analyze(&tables, &noreturn)?;
        }
        for record in graph
            .blocks
            .iter_mut()
            .filter_map(|block| block.instructions.last_mut())
        {
            if let Some(table) = tables
                .iter()
                .find(|table| table.jump_address == record.address)
                && let Some(evidence) = &mut record.jump_table
            {
                evidence
                    .reentry_guards
                    .clone_from(&table.evidence.reentry_guards);
            }
        }
    }
    if branch_proofs && !register_branches::verify(image, &graph) {
        // Later destinations can defeat a unique-predecessor proof. A
        // table or path cut may itself rely on the rejected edge. Return
        // the unrefined traversal, with its unresolved branch evidence.
        graph = analyze(&[], &BTreeMap::new())?;
    }
    // Last, on the graph that is returned: the checks above read the
    // warnings of the graphs they verify.
    if let Some(warning) = proposals.warning() {
        push_warning(&mut graph.warnings, warning);
    }
    // A path cut where it leaves the function is a gap of the graph: what
    // runs after the call, if anything does, is not in it.
    if noreturn
        .values()
        .any(|evidence| evidence.starts_with(FUNCTION_END_WARNING_PREFIX))
    {
        graph.status = AnalysisStatus::Partial;
    }
    Ok(graph)
}

/// Calls of `graph` that still fall through, where the image's own tables
/// say the bytes after the call are not this function's: with the evidence
/// as the text of the warning the refined graph carries. Nothing proves
/// that such a callee does not return, so the warning says both things the
/// bytes allow: the call does not return there, or control continues
/// outside this function. Either way the code after it is not presented as
/// this function's (issue #24).
///
/// The evidence, in this order:
/// - no executable byte is mapped after the call;
/// - a table declares a function start there, or after alignment padding
///   (a symbol, an unwind row, Go's function table);
/// - the range a table declares around the call (a symbol's size, an
///   unwind row's range) ends with the call;
/// - the address after the call, or after alignment padding, is one this
///   function itself calls, other than by that very call.
///
/// A trap after the call is left to the traversal, which shows it.
fn function_end_calls(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
) -> Vec<(u64, String)> {
    let extents = image.function_extents();
    let cover = image.unwind_cover();
    // On PE x64 a row of the exception directory may continue the function
    // of the row before it (`UNW_FLAG_CHAININFO`, as a compiler splits one
    // function's unwind ranges): its start is no other function's, and
    // neither is the start of a row whose unwind information was not read.
    let pe = image.info.format == "pe";
    let pe_cover = if pe {
        image.pe_x64_handler_cover()
    } else {
        None
    };
    let starts_function =
        |start: u64| !pe || pe_cover.is_some_and(|pe_cover| !pe_cover.continuing.contains(&start));
    let mut found = Vec::new();
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        if !matches!(record.flow.as_str(), "call" | "indirect_call") || record.successors.is_empty()
        {
            continue;
        }
        let address = record.address;
        let Some(next) = address.checked_add(u64::from(record.size)) else {
            continue;
        };
        let declared = |start: u64| extents.contains_key(&start) && starts_function(start);
        let evidence = match after_call(image, isa, next, &declared) {
            Some(AfterCall::Trap(_)) => continue,
            Some(AfterCall::NotExecutable) => {
                Some(format!("no executable byte follows it at 0x{next:x}"))
            }
            Some(AfterCall::DeclaredStart(start)) => Some(format!(
                "a declared function starts at 0x{start:x}, after it"
            )),
            None => None,
        }
        .or_else(|| {
            let (&start, &end) = extents.range(..=address).next_back()?;
            let end = end.filter(|&end| address < end && end <= next && starts_function(end))?;
            Some(format!(
                "the range 0x{start:x}..0x{end:x} that a table of the image declares ends with it"
            ))
        })
        .or_else(|| {
            let (start, end) = cover?.range(address)?;
            (end <= next).then(|| format!("the unwind row 0x{start:x}..0x{end:x} ends with it"))
        })
        .or_else(|| {
            let own = direct_record_target(isa, record);
            let called = |start: u64| {
                start != graph.entry && Some(start) != own && graph.call_targets.contains(&start)
            };
            match after_call(image, isa, next, &called)? {
                AfterCall::DeclaredStart(start) => Some(format!(
                    "this function calls 0x{start:x}, which starts after it"
                )),
                _ => None,
            }
        });
        if let Some(evidence) = evidence {
            found.push((
                address,
                format!(
                    "{FUNCTION_END_WARNING_PREFIX}call at 0x{address:x}: {evidence}; the call does not return here, or control continues outside this function"
                ),
            ));
        }
    }
    found
}

/// Prefix of the warning naming a jump by which a compiler-split part of a
/// function continues in the function whose frame it runs in.
pub const FRAGMENT_EXIT_WARNING_PREFIX: &str = "fragment exit: ";

/// The direct jumps of a graph whose entry starts a compiler-split part of
/// another function (an unwind row whose frame description already holds
/// that function's frame at its first instruction, see
/// [`crate::unwind_fragments`]) to an address outside the range the row
/// covers: by them the part continues in the function it belongs to, in
/// that function's frame. The graph does not follow them; the decompiler
/// shows each as that continuation.
fn fragment_exits(image: &Image, graph: &FunctionGraph, isa: InstructionSet) -> Vec<(u64, String)> {
    if isa != InstructionSet::X86 {
        return Vec::new();
    }
    let Some(&end) = image.unwind_facts().fragments.get(&graph.entry) else {
        return Vec::new();
    };
    let own = graph.entry..end;
    let mut found = Vec::new();
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        let [target] = record.successors[..] else {
            continue;
        };
        if record.flow != "branch"
            || own.contains(&target)
            || !image.is_executable_address(target)
            || direct_record_target(isa, record) != Some(target)
        {
            continue;
        }
        found.push((
            record.address,
            format!(
                "{FRAGMENT_EXIT_WARNING_PREFIX}jump at 0x{:x} to 0x{target:x} leaves the part 0x{:x}..0x{end:x}, whose unwind row describes a frame entered elsewhere",
                record.address, graph.entry
            ),
        ));
    }
    found
}

/// Unconditional direct jumps of an x86-64 graph to the start of another
/// function the image declares (an exception-directory row, a symbol, an
/// unwind index row), with the evidence as the warning text. Such a jump
/// leaves the function: the target's code belongs to the declared function.
/// From a PE leaf function, a padded and aligned target is inferred to be
/// another leaf function's start, and so is the target of a function whose
/// first instruction jumps below its entry (the warning says so). A target
/// that the graph also reaches by a conditional branch or by
/// falling through, from outside the target's own range, is not taken: a
/// separated cold part of this function is entered that way. Whether the
/// jump is a tail call, with the stack as at entry, is for the decompiler
/// to show; it leaves the jump unrecovered otherwise.
fn tail_jumps(image: &Image, graph: &FunctionGraph, isa: InstructionSet) -> Vec<(u64, String)> {
    if matches!(
        isa,
        InstructionSet::Power(
            crate::power::Variant::Ppc32
                | crate::power::Variant::Ppc32Gekko
                | crate::power::Variant::Xenon
        )
    ) {
        return power_tail_jumps(image, graph, isa);
    }
    if isa != InstructionSet::X86 {
        return Vec::new();
    }
    select_tail_jumps(
        graph,
        image.function_extents(),
        image.info.format == "pe",
        |address| image.read_code(address, 1).ok(),
        isa,
    )
}

/// Whether an Xbox 360 helper that stores or loads a run of preserved
/// registers for its caller starts at `target` (`__savegprlr_N`,
/// `__savefpr_N`, `__restfpr_N`): `std rN` to `r31` below `r1` and then `stw
/// r12,-8(r1)`, or `stfd`/`lfd fN` to `f31` below `r12`, and `blr`.
/// Compilers call them in place of the instructions.
fn is_xenon_save_helper(image: &Image, target: u64) -> bool {
    const STW_R12: u32 = 0x9181_fff8;
    const BLR: u32 = 0x4e80_0020;
    let Ok(bytes) = image.read_code(target, 21 * 4) else {
        return false;
    };
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_be_bytes(word.try_into().expect("four bytes")))
        .collect();
    let Some(&first) = words.first() else {
        return false;
    };
    if is_vector_save_helper(&words) || words.starts_with(&XENON_STACK_CHECK) {
        return true;
    }
    let (op, base, register) = (first >> 26, first >> 16 & 31, first >> 21 & 31);
    if !matches!((op, base), (62, 1) | (54 | 50, 12)) || register < 14 {
        return false;
    }
    let count = 32 - register;
    let run = (0..count)
        .all(|index| words.get(index as usize) == Some(&first.wrapping_add(index * (1 << 21 | 8))));
    let mut end = words.iter().skip(count as usize);
    run && (op != 62 || end.next() == Some(&STW_R12)) && end.next() == Some(&BLR)
}

/// The start of `_RtlCheckStack12`, which touches the pages of a large frame
/// and leaves `r12`, its size, and the arguments as they are: `neg r11,r12`,
/// `addi r0,r11,0xfff`, `srawi. r0,r0,12`, `blelr`.
const XENON_STACK_CHECK: [u32; 4] = [0x7d6c_00d0, 0x380b_0fff, 0x7c00_6671, 0x4c81_0020];

/// `__savevmx_N` and `__restvmx_N`: `li r11,-D` and a store or load of
/// vector register N at `r11 + r12`, for each register to v31 or v127.
fn is_vector_save_helper(words: &[u32]) -> bool {
    let row = |pair: &[u32]| {
        let &[offset, access] = pair else {
            return None;
        };
        let instruction = crate::power::decode::decode_xenon(access, 0)?;
        let Some(crate::power::decode::Op::V(register)) = instruction.operands().first() else {
            return None;
        };
        let known = matches!(instruction.mnemonic, "lvx" | "lvx128" | "stvx" | "stvx128");
        // rA is r11 and rB r12.
        (known && offset >> 16 == 0x3960 && access >> 11 & 0x3ff == 11 << 5 | 12).then_some((
            instruction.mnemonic,
            *register,
            offset as u16 as i16,
        ))
    };
    let Some(first) = words.get(..2).and_then(row) else {
        return false;
    };
    let last = if first.1 < 32 { 31 } else { 127 };
    // Only the start of a long run was read.
    words.chunks(2).enumerate().all(|(index, pair)| {
        let register = usize::from(first.1) + index;
        if register > last {
            return index > 0 && (register > last + 1 || pair[0] == 0x4e80_0020);
        }
        pair.len() < 2
            || row(pair)
                == Some((
                    first.0,
                    register as u8,
                    first.2.wrapping_add(16 * index as i16),
                ))
    })
}

/// Turn each call of an Xbox 360 register save helper into an instruction
/// of the function that goes on to the next, and note it for the lifter.
/// What the helper stores is not modeled: the registers belong to the
/// function's caller, and only the matching restore reads them.
fn annotate_xenon_saves(image: &Image, graph: &mut FunctionGraph) {
    let isa = InstructionSet::Power(crate::power::Variant::Xenon);
    let records = graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions);
    for record in records {
        if record.flow == "call"
            && let Some(target) = direct_record_target(isa, record)
            && is_xenon_save_helper(image, target)
        {
            record.flow = Flow::from_static("next");
            graph.warnings.push(format!(
                "{REGISTER_SAVE_WARNING_PREFIX}call at 0x{:x} to 0x{target:x}",
                record.address
            ));
        }
    }
}

/// The addresses of the calls [`annotate_xenon_saves`] noted.
pub(crate) fn xenon_saves(warnings: &[String]) -> BTreeSet<u64> {
    warnings
        .iter()
        .filter_map(|warning| {
            let rest = warning
                .strip_prefix(REGISTER_SAVE_WARNING_PREFIX)?
                .strip_prefix("call at 0x")?;
            u64::from_str_radix(rest.split_once(' ')?.0, 16).ok()
        })
        .collect()
}

/// The offset of `r1` from its value at entry before each instruction of a
/// 32-bit PowerPC graph, and whether the path there popped a frame (`r1`
/// went from below its entry value back to it). `None` where paths
/// disagree or an instruction sets `r1` some other way. Frames are opened
/// with `stwu r1,-N(r1)` and closed with `addi r1,r1,N` or by loading the
/// back chain (`lwz r1,0(r1)`).
fn power_stack_offsets(graph: &FunctionGraph) -> BTreeMap<u64, Option<(i64, bool)>> {
    type State = Option<(i64, bool)>;
    // Indexed stores of op 31, whose `rD` field is a source.
    const STORES: [u32; 16] = [
        150, 151, 183, 215, 247, 407, 439, 661, 662, 663, 695, 725, 727, 759, 918, 983,
    ];
    let step = |state: State, word: u32| -> State {
        let (op, d, a) = (word >> 26, (word >> 21) & 31, (word >> 16) & 31);
        let immediate = i64::from(word as u16 as i16);
        let (offset, popped) = state?;
        let moved = |to: i64| Some((to, popped || (offset != 0 && to == 0)));
        match op {
            // stwu r1, -N(r1)
            37 if d == 1 && a == 1 => moved(offset.checked_add(immediate)?),
            37 if a == 1 => None,
            // addi r1, r1, N
            14 if d == 1 && a == 1 => moved(offset.checked_add(immediate)?),
            // lwz r1, 0(r1): the back chain, which holds the entry value.
            32 if d == 1 && a == 1 && immediate == 0 && offset != 0 => moved(0),
            14 | 15 | 32..=35 | 40..=43 | 46 if d == 1 => None,
            24..=29 if a == 1 => None,
            31 if a == 1
                && matches!((word >> 1) & 0x3ff, 444 | 183 | 124 | 412 | 476 | 28 | 60) =>
            {
                None
            }
            31 if d == 1 && !STORES.contains(&((word >> 1) & 0x3ff)) => None,
            _ => state,
        }
    };
    let index: BTreeMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(at, block)| (block.start, at))
        .collect();
    let mut offsets: BTreeMap<u64, State> = BTreeMap::new();
    let Some(&first) = index.get(&graph.entry) else {
        return offsets;
    };
    let mut entry_states: Vec<Option<State>> = vec![None; graph.blocks.len()];
    entry_states[first] = Some(Some((0, false)));
    let mut work = VecDeque::from([first]);
    let mut visits = vec![0usize; graph.blocks.len()];
    while let Some(block_index) = work.pop_front() {
        let Some(mut state) = entry_states[block_index] else {
            continue;
        };
        let block = &graph.blocks[block_index];
        for record in &block.instructions {
            offsets
                .entry(record.address)
                .and_modify(|before| {
                    if *before != state {
                        *before = None;
                    }
                })
                .or_insert(state);
            let mut buffer = [0; 15];
            state = match record_bytes(record, &mut buffer) {
                Some(bytes) if bytes.len() == 4 => step(
                    state,
                    u32::from_be_bytes(bytes.try_into().expect("four bytes")),
                ),
                _ => None,
            };
        }
        for &successor in &block.successors {
            let Some(&next) = index.get(&successor) else {
                continue;
            };
            let changed = match &mut entry_states[next] {
                None => {
                    entry_states[next] = Some(state);
                    true
                }
                Some(existing) if *existing != state && existing.is_some() => {
                    *existing = None;
                    true
                }
                Some(_) => false,
            };
            if changed && visits[next] < MAX_STACK_REVISITS {
                visits[next] += 1;
                work.push_back(next);
            }
        }
    }
    offsets
}

/// Plain `b` tail jumps of a 32-bit PowerPC graph (GameCube, Wii and PowerPC
/// ELF code have no unwind rows to say where functions end). A `b` leaves
/// the function when `r1` is back at its entry value and the target opens
/// a stack frame (`mflr r0` or `stwu r1,-N(r1)`, which no label inside a
/// function does), when the path popped this function's own frame first,
/// or when the `b` is the function's first instruction (a thunk). A target
/// the graph also reaches another way, from outside the callee, is kept.
fn power_tail_jumps(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
) -> Vec<(u64, String)> {
    const MFLR_R0: u32 = 0x7c08_02a6;
    const MFLR_R12: u32 = 0x7d88_02a6;
    let xenon = isa == InstructionSet::Power(crate::power::Variant::Xenon);
    let read_word = |address: u64| -> Option<u32> {
        let bytes = image.read_code(address, 4).ok()?;
        Some(u32::from_be_bytes(bytes.get(..4)?.try_into().ok()?))
    };
    let records = || graph.blocks.iter().flat_map(|block| &block.instructions);
    let mut offsets = None;
    let mut found = Vec::new();
    for record in records() {
        let [target] = record.successors[..] else {
            continue;
        };
        if record.flow != "branch"
            || target == graph.entry
            || direct_record_target(isa, record) != Some(target)
        {
            continue;
        }
        let Some(Some((0, popped))) = offsets
            .get_or_insert_with(|| power_stack_offsets(graph))
            .get(&record.address)
            .copied()
        else {
            continue;
        };
        let first = read_word(target);
        // The Xbox 360 helpers that load the preserved registers and return
        // (`__restgprlr_N`: `ld rN,-D(r1)`) end the function itself.
        if xenon && first.is_some_and(|first| first & 0xfc1f_8003 == 0xe801_8000) {
            continue;
        }
        let opens = first.is_some_and(|first| {
            first == MFLR_R0
                || (xenon && first == MFLR_R12)
                || (first >> 16 == 0x9421 && first & 0x8000 != 0)
        });
        let thunk = record.address == graph.entry;
        // The Xbox 360 function table says where the functions around start:
        // the jump leaves this one when it goes back past its entry or on
        // past another's.
        let crosses = xenon
            && (target < graph.entry
                || image
                    .function_extents()
                    .range(graph.entry + 1..=target.max(graph.entry + 1))
                    .any(|(&start, _)| start <= target));
        if !(opens || popped || thunk || crosses) {
            continue;
        }
        let callee = if graph.entry < target {
            target..u64::MAX
        } else {
            target..graph.entry
        };
        let entered_otherwise = records().any(|other| {
            other.address != record.address
                && !callee.contains(&other.address)
                && other.successors.contains(&target)
        });
        if entered_otherwise {
            continue;
        }
        let evidence = if opens {
            "inferred: PowerPC tail branch to a stack-frame prologue"
        } else if popped {
            "inferred: PowerPC tail branch after popping the stack frame"
        } else if crosses {
            "inferred: Xbox 360 branch into another function"
        } else {
            "inferred: the function's first instruction branches away"
        };
        found.push((
            record.address,
            format!(
                "{TAIL_JUMP_WARNING_PREFIX}jump at 0x{:x} to 0x{target:x}, {evidence}",
                record.address
            ),
        ));
    }
    found
}

/// `tail_jumps` over the image's declared extents and a byte reader.
fn select_tail_jumps(
    graph: &FunctionGraph,
    extents: &BTreeMap<u64, Option<u64>>,
    pe: bool,
    read: impl Fn(u64) -> Option<Vec<u8>>,
    isa: InstructionSet,
) -> Vec<(u64, String)> {
    let range_of = |start: u64| {
        let end = extents
            .get(&start)
            .copied()
            .flatten()
            .or_else(|| {
                extents
                    .range(start.saturating_add(1)..)
                    .next()
                    .map(|(&next, _)| next)
            })
            .unwrap_or(u64::MAX);
        start..end
    };
    let own = range_of(graph.entry);
    // A PE leaf function has no exception-directory row. When this
    // function has none either, a jump target that starts 16-byte aligned
    // right after int3 padding is taken as another leaf function's start:
    // MSVC pads between functions with int3 and aligns them so.
    let pe_leaf = pe && !extents.contains_key(&graph.entry);
    let padded_start = |target: u64| {
        target.is_multiple_of(16)
            && target
                .checked_sub(1)
                .and_then(&read)
                .is_some_and(|bytes| bytes.first() == Some(&0xcc))
    };
    let records = || graph.blocks.iter().flat_map(|block| &block.instructions);
    // Only a jump that leaves with the stack pointer as at entry returns
    // to this function's caller from wherever it goes. A jump with this
    // function's frame still allocated continues this function: a
    // separated cold part (a GCC `.cold` block, an MSVC chained unwind
    // fragment) has an unwind row of its own, and it is followed.
    let mut offsets = None;
    let mut found = Vec::new();
    for record in records() {
        let [target] = record.successors[..] else {
            continue;
        };
        let declared = extents.contains_key(&target);
        // A function whose first instruction jumps below its entry is a
        // jump thunk: its body is elsewhere, in another function.
        let thunk = record.address == graph.entry && target < graph.entry;
        if record.flow != "branch"
            || target == graph.entry
            || own.contains(&target)
            || !(declared || thunk || (pe_leaf && padded_start(target)))
            || offsets
                .get_or_insert_with(|| x86_stack_offsets(graph))
                .get(&record.address)
                != Some(&0)
            || direct_record_target(isa, record) != Some(target)
        {
            continue;
        }
        let range = range_of(target);
        let entered_otherwise = records().any(|other| {
            other.flow != "branch"
                && !range.contains(&other.address)
                && other.successors.contains(&target)
        });
        if !entered_otherwise {
            let evidence = if declared {
                "a function start the image declares"
            } else if thunk {
                "inferred: the function's first instruction jumps below its entry"
            } else {
                "inferred: from a PE leaf function to a 16-byte aligned start after int3 padding"
            };
            found.push((
                record.address,
                format!(
                    "{TAIL_JUMP_WARNING_PREFIX}jump at 0x{:x} to 0x{target:x}, {evidence}",
                    record.address
                ),
            ));
        }
    }
    found
}

fn r5900_record_word(record: &InstructionRecord) -> Option<u32> {
    let mut raw = [0_u8; 4];
    (record.bytes.copy_into(&mut raw) == 4).then(|| u32::from_le_bytes(raw))
}

/// Track `$sp` (`r29`) and GPR copies of it across an R5900 graph, returning
/// `(sp_before, sp_after)` for each instruction address and whether any block
/// allocated a non-zero stack frame.
fn r5900_stack_offsets(graph: &FunctionGraph) -> (BTreeMap<u64, (Option<i64>, Option<i64>)>, bool) {
    type State = [Option<i64>; 32];
    const SP: usize = 29;
    // Callee-saved GPRs in R5900 EABI64: $s0-$s7 (16..=23), $gp (28), $sp (29), $fp (30).
    const PRESERVED: u32 = (0xff << 16) | (1 << 28) | (1 << 29) | (1 << 30);

    let index: BTreeMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(at, block)| (block.start, at))
        .collect();
    let Some(&first) = index.get(&graph.entry) else {
        return (BTreeMap::new(), false);
    };
    let mut entry_states: Vec<Option<State>> = vec![None; graph.blocks.len()];
    let mut initial: State = [None; 32];
    initial[SP] = Some(0);
    entry_states[first] = Some(initial);
    let mut work = VecDeque::from([first]);
    let mut visits = vec![0usize; graph.blocks.len()];
    let mut offsets: BTreeMap<u64, (Option<i64>, Option<i64>)> = BTreeMap::new();
    let mut has_frame = false;

    let step_word = |state: &mut State, address: u64, word: u32| {
        let op = word >> 26;
        let rs = ((word >> 21) & 31) as usize;
        let rt = ((word >> 16) & 31) as usize;
        let rd = ((word >> 11) & 31) as usize;
        let funct = word & 63;
        match op {
            // addiu / daddiu rt, rs, imm
            9 | 25 => {
                if rt != 0 {
                    let imm = i64::from((word as u16) as i16);
                    state[rt] = state[rs].and_then(|base| base.checked_add(imm));
                }
            }
            // daddu / addu / or rd, rs, rt (register moves with $zero)
            0 if matches!(funct, 0x21 | 0x25 | 0x2d) && ((word >> 6) & 31) == 0 => {
                if rd != 0 {
                    state[rd] = if rt == 0 {
                        state[rs]
                    } else if rs == 0 {
                        state[rt]
                    } else {
                        None
                    };
                }
            }
            _ => {
                if let Some(decoded) = crate::r5900::decode(address, &word.to_le_bytes()) {
                    let mut mask = decoded.writes;
                    while mask != 0 {
                        let reg = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if reg < 32 {
                            state[reg] = None;
                        }
                    }
                } else {
                    *state = [None; 32];
                }
            }
        }
    };

    while let Some(block_index) = work.pop_front() {
        let Some(mut state) = entry_states[block_index] else {
            continue;
        };
        let block = &graph.blocks[block_index];
        let mut pending_call = false;
        for record in &block.instructions {
            let before = state[SP];
            if before.is_some_and(|off| off < 0) {
                has_frame = true;
            }
            let mut is_call = false;
            if let Some(word) = r5900_record_word(record) {
                if let Some(decoded) = crate::r5900::decode(record.address, &word.to_le_bytes())
                    && matches!(decoded.flow, FlowControl::Call | FlowControl::IndirectCall)
                {
                    is_call = true;
                }
                step_word(&mut state, record.address, word);
            } else {
                state = [None; 32];
            }
            if pending_call {
                // Delay slot ran before the call; now apply call clobbers.
                for (reg, slot) in state.iter_mut().enumerate() {
                    if (PRESERVED & (1_u32 << reg)) == 0 {
                        *slot = None;
                    }
                }
                pending_call = false;
            }
            if is_call {
                pending_call = true;
            }
            let after = state[SP];
            offsets
                .entry(record.address)
                .and_modify(|(prev_before, prev_after)| {
                    if *prev_before != before {
                        *prev_before = None;
                    }
                    if *prev_after != after {
                        *prev_after = None;
                    }
                })
                .or_insert((before, after));
        }
        for &successor in &block.successors {
            let Some(&next) = index.get(&successor) else {
                continue;
            };
            let changed = match &mut entry_states[next] {
                None => {
                    entry_states[next] = Some(state);
                    true
                }
                Some(existing) => {
                    let mut changed = false;
                    for (slot, &incoming) in existing.iter_mut().zip(&state) {
                        if *slot != incoming && slot.is_some() {
                            *slot = None;
                            changed = true;
                        }
                    }
                    changed
                }
            };
            if changed && visits[next] < MAX_STACK_REVISITS {
                visits[next] += 1;
                work.push_back(next);
            }
        }
    }
    (offsets, has_frame)
}

/// Direct `j target` tail jumps in an R5900 graph whose delay slot leaves `$sp`
/// at entry (`offset == 0`) and targets another function start.
fn r5900_tail_jumps(image: &Image, graph: &FunctionGraph) -> BTreeMap<u64, String> {
    let extents = image.function_extents();
    let range_of = |start: u64| {
        let end = extents
            .get(&start)
            .copied()
            .flatten()
            .or_else(|| {
                extents
                    .range(start.saturating_add(1)..)
                    .next()
                    .map(|(&next, _)| next)
            })
            .unwrap_or(u64::MAX);
        start..end
    };
    // Only exclude an "own" range when the image actually declared `graph.entry`;
    // in stripped PS2 ELFs `extents` is empty and `range_of` would span to u64::MAX.
    let own = if extents.contains_key(&graph.entry) {
        range_of(graph.entry)
    } else {
        0..0
    };
    let read_word = |address: u64| -> Option<u32> {
        let bytes = image.read_code(address, 4).ok()?;
        bytes.get(..4)?.try_into().ok().map(u32::from_le_bytes)
    };
    let is_prologue = |target: u64| -> bool {
        read_word(target)
            .is_some_and(|word| matches!(word >> 16, 0x27bd | 0x67bd) && ((word as u16) as i16) < 0)
    };
    let after_ret = |target: u64| -> bool {
        // `jr $ra; <slot>` followed by 0..=2 zero padding words before `target`.
        for back in [8_u64, 12, 16] {
            let Some(ret_pc) = target.checked_sub(back) else {
                continue;
            };
            if read_word(ret_pc) != Some(0x03e0_0008) {
                continue;
            }
            let mut pad = ret_pc + 8;
            let mut all_zero = true;
            while pad < target {
                if read_word(pad) != Some(0) {
                    all_zero = false;
                    break;
                }
                pad += 4;
            }
            if all_zero {
                return true;
            }
        }
        false
    };

    let (offsets, has_frame) = r5900_stack_offsets(graph);
    let mut found = BTreeMap::new();
    let mut j_slots: BTreeSet<u64> = BTreeSet::new();
    let mut candidates = Vec::new();
    for block in &graph.blocks {
        for pair in block.instructions.windows(2) {
            let [jump, slot] = pair else {
                continue;
            };
            if jump.flow != "mips_delay"
                || slot.flow != "mips_delay_end"
                || slot.address != jump.address.wrapping_add(4)
            {
                continue;
            }
            let Some(word) = r5900_record_word(jump) else {
                continue;
            };
            // Only 26-bit `j target` (opcode 2), not intra-function `b` (`beq $0,$0`).
            if word >> 26 != 2 {
                continue;
            }
            let [target] = slot.successors[..] else {
                continue;
            };
            j_slots.insert(slot.address);
            candidates.push((jump.address, slot.address, target));
        }
    }

    for (jump_pc, slot_pc, target) in candidates {
        if target == graph.entry || own.contains(&target) {
            continue;
        }
        let sp_before_jump = offsets.get(&jump_pc).and_then(|(b, _)| *b);
        let sp_after_slot = offsets.get(&slot_pc).and_then(|(_, a)| *a);
        if sp_after_slot != Some(0) {
            continue;
        }
        let declared = extents.contains_key(&target);
        let popped = sp_before_jump.is_some_and(|off| off != 0) || has_frame;
        let prologue = !declared && !popped && is_prologue(target);
        let padded_ret = !declared && !popped && !prologue && after_ret(target);
        let thunk = jump_pc == graph.entry && target < graph.entry;
        if !(declared || popped || prologue || padded_ret || thunk) {
            continue;
        }
        let range = if declared {
            range_of(target)
        } else if graph.entry < target {
            target..u64::MAX
        } else {
            target..graph.entry
        };
        let entered_otherwise = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|other| {
                !j_slots.contains(&other.address)
                    && !range.contains(&other.address)
                    && other.successors.contains(&target)
            });
        if entered_otherwise {
            continue;
        }
        let evidence = if declared {
            "a function start the image declares"
        } else if popped {
            "inferred: R5900 tail jump after popping the stack frame"
        } else if prologue {
            "inferred: R5900 tail jump to a stack-frame prologue"
        } else if padded_ret {
            "inferred: R5900 tail jump to a function start after jr $ra"
        } else {
            "inferred: the function's first instruction jumps below its entry"
        };
        found.insert(
            slot_pc,
            format!("{TAIL_JUMP_WARNING_PREFIX}jump at 0x{slot_pc:x} to 0x{target:x}, {evidence}"),
        );
    }
    found
}

/// Most times one block is visited when following the stack pointer, past
/// the first: each block's state can only lose known values, and it has
/// 16 of them.
const MAX_STACK_REVISITS: usize = 16;

/// The x86-64 stack pointer before each instruction of `graph` that every
/// path reaches with one known value, as an offset from its value at
/// entry. Each 64-bit general register that holds the entry stack pointer
/// plus a constant is followed through pushes, pops, constant additions
/// and subtractions, register copies, `lea r, [base + d]` and `leave`
/// (MSVC restores it with `lea r11, [rsp + d]; mov rsp, r11`, GCC with
/// `leave`); a call returns with the stack pointer unchanged and keeps
/// only the registers both x86-64 conventions preserve. Any other write
/// makes a register unknown, and so do paths that disagree.
fn x86_stack_offsets(graph: &FunctionGraph) -> BTreeMap<u64, i64> {
    use iced_x86::{InstructionInfoFactory, OpAccess, Register};
    type State = [Option<i64>; 16];
    const SP: usize = 4;
    const BP: usize = 5;
    // rbx, rbp, r12-r15: preserved by both the SysV and Microsoft x64 calls.
    const PRESERVED: [usize; 6] = [3, 5, 12, 13, 14, 15];
    let gpr = |register: Register| register.is_gpr64().then(|| register.number());
    let index: BTreeMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(at, block)| (block.start, at))
        .collect();
    let Some(&first) = index.get(&graph.entry) else {
        return BTreeMap::new();
    };
    let mut entry_state: Vec<Option<State>> = vec![None; graph.blocks.len()];
    let mut start = [None; 16];
    start[SP] = Some(0);
    entry_state[first] = Some(start);
    let mut factory = InstructionInfoFactory::new();
    let mut offsets = BTreeMap::new();
    let mut queue = VecDeque::from([first]);
    let budget = graph
        .blocks
        .len()
        .saturating_mul(MAX_STACK_REVISITS + 1)
        .saturating_add(1);
    let mut visits = 0usize;
    while let Some(at) = queue.pop_front() {
        visits += 1;
        if visits > budget {
            // Not settled within the bound: claim nothing.
            return BTreeMap::new();
        }
        let Some(mut state) = entry_state[at] else {
            continue;
        };
        for record in &graph.blocks[at].instructions {
            match state[SP] {
                Some(offset) => offsets.insert(record.address, offset),
                None => offsets.remove(&record.address),
            };
            let mut buffer = [0; 15];
            let instruction = match record_bytes(record, &mut buffer) {
                Some(bytes) => decode_x86(64, bytes, record.address),
                None => iced_x86::Instruction::default(),
            };
            if instruction.is_invalid() {
                state = [None; 16];
                continue;
            }
            let operand = |at: u32| {
                (instruction.op_kind(at) == OpKind::Register)
                    .then(|| instruction.op_register(at))
                    .unwrap_or(Register::None)
            };
            let (to, from) = (gpr(operand(0)), gpr(operand(1)));
            let immediate = match instruction.op1_kind() {
                OpKind::Immediate8to64 | OpKind::Immediate32to64 => {
                    Some(instruction.immediate(1) as i64)
                }
                _ => None,
            };
            let before = state;
            // Every general register the instruction writes is unknown
            // unless a rule below says what it holds.
            let info = factory.info(&instruction);
            for used in info.used_registers() {
                if matches!(
                    used.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                ) && let Some(number) = gpr(used.register().full_register())
                {
                    state[number] = None;
                }
            }
            match (instruction.mnemonic(), to, from, immediate) {
                (Mnemonic::Call, ..) => {
                    state = [None; 16];
                    state[SP] = before[SP];
                    for number in PRESERVED {
                        state[number] = before[number];
                    }
                }
                (Mnemonic::Leave, ..) => {
                    state[SP] = before[BP].and_then(|bp| bp.checked_add(8));
                }
                (Mnemonic::Add, Some(to), _, Some(value)) => {
                    state[to] = before[to].and_then(|old| old.checked_add(value));
                }
                (Mnemonic::Sub, Some(to), _, Some(value)) => {
                    state[to] = before[to].and_then(|old| old.checked_sub(value));
                }
                (Mnemonic::Mov, Some(to), Some(from), _) => state[to] = before[from],
                (Mnemonic::Lea, Some(to), ..) => {
                    let base = gpr(instruction.memory_base()).and_then(|base| before[base]);
                    state[to] = (instruction.memory_index() == Register::None)
                        .then_some(base)
                        .flatten()
                        .and_then(|base| {
                            base.checked_add(instruction.memory_displacement64() as i64)
                        });
                }
                (Mnemonic::Push | Mnemonic::Pop | Mnemonic::Pushfq | Mnemonic::Popfq, ..)
                    if to != Some(SP) =>
                {
                    let increment = i64::from(instruction.stack_pointer_increment());
                    state[SP] = before[SP].and_then(|sp| sp.checked_add(increment));
                }
                _ => {}
            }
        }
        for successor in &graph.blocks[at].successors {
            let Some(&next) = index.get(successor) else {
                continue;
            };
            let merged = match entry_state[next] {
                None => state,
                Some(old) => {
                    std::array::from_fn(|at| (old[at] == state[at]).then_some(old[at]).flatten())
                }
            };
            if entry_state[next] != Some(merged) {
                entry_state[next] = Some(merged);
                queue.push_back(next);
            }
        }
    }
    offsets
}

fn infer_dispatches(
    image: &Image,
    graph: &FunctionGraph,
    profile: AnalysisProfile,
    has_go_table: bool,
    pe_unwind: PeUnwindRule,
    unoptimized_dispatch: crate::jump_table::DispatchForms,
    power_switches: bool,
) -> Vec<crate::jump_table::Dispatch> {
    let extended = matches!(
        profile,
        AnalysisProfile::PreMachoCleanup
            | AnalysisProfile::Current
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
            | AnalysisProfile::PrePeDispatchReentry
    );
    let bounded_dispatch =
        has_go_table && (extended || matches!(profile, AnalysisProfile::PreExtendedDispatch));
    match (image.info.format.as_str(), image.info.architecture.as_str()) {
        ("elf" | "pe", "x86_64") => {
            use crate::jump_table::PeSwitchProfile;
            let pe_profile = match profile {
                AnalysisProfile::Current | AnalysisProfile::PrePeFh4 => PeSwitchProfile::Bounds,
                AnalysisProfile::PrePeSwitchBounds => PeSwitchProfile::Remapped,
                AnalysisProfile::PrePeRemappedSwitches => PeSwitchProfile::Reentry,
                _ => PeSwitchProfile::Original,
            };
            crate::jump_table::infer_all(
                image,
                graph,
                extended,
                pe_profile,
                pe_unwind,
                unoptimized_dispatch,
            )
        }
        ("elf" | "macho" | "pe", "aarch64") => {
            let mut tables = crate::aarch64_jump_table::infer_all(image, graph, bounded_dispatch);
            if bounded_dispatch {
                tables.extend(crate::aarch64_jump_table::infer_bounded_absolute(
                    image, graph, extended,
                ));
            }
            if unoptimized_dispatch.clamped {
                for dispatch in crate::aarch64_jump_table::infer_clamped(image, graph) {
                    if !tables
                        .iter()
                        .any(|known| known.jump_address == dispatch.jump_address)
                    {
                        tables.push(dispatch);
                    }
                }
            }
            tables
        }
        ("elf", crate::riscv::RV64_ARCHITECTURE | crate::riscv::RV32_ARCHITECTURE) => {
            crate::riscv_jump_table::infer_all(image, graph)
        }
        ("elf", crate::power::PPC32_ARCHITECTURE) if power_switches => {
            crate::power_jump_table::infer_all(image, graph)
        }
        (crate::dol::FORMAT, crate::power::PPC32_ARCHITECTURE)
        | ("pe", crate::power::XENON_ARCHITECTURE) => {
            crate::power_jump_table::infer_all(image, graph)
        }
        _ => Vec::new(),
    }
}

/// Whether two recoveries describe the same dispatch: the same jump, guard,
/// default, table and destinations.
fn same_dispatch(a: &crate::jump_table::Dispatch, b: &crate::jump_table::Dispatch) -> bool {
    let (x, y) = (&a.evidence, &b.evidence);
    a.jump_address == b.jump_address
        && a.protected_start == b.protected_start
        && a.compare_address == b.compare_address
        && x.encoding == y.encoding
        && x.guard_address == y.guard_address
        && x.alternate_guard_address == y.alternate_guard_address
        && x.default_address == y.default_address
        && x.table_address == y.table_address
        && x.target_base == y.target_base
        && x.index_remap == y.index_remap
        && x.selector_proof == y.selector_proof
        && x.entries.len() == y.entries.len()
        && x.entries
            .iter()
            .zip(&y.entries)
            .all(|(p, q)| p.target_address == q.target_address && p.bytes == q.bytes)
}

fn record_bytes<'a>(record: &InstructionRecord, buffer: &'a mut [u8; 15]) -> Option<&'a [u8]> {
    let size = record.size as usize;
    if !(1..=buffer.len()).contains(&size) || record.bytes.byte_len() != size {
        return None;
    }
    let decoded = crate::ir::decode_hex_into(&record.bytes, buffer)?;
    (decoded == size).then_some(&buffer[..size])
}

fn direct_record_target(isa: InstructionSet, record: &InstructionRecord) -> Option<u64> {
    let mut buffer = [0; 15];
    let bytes = record_bytes(record, &mut buffer)?;
    InstructionDecoder::new(isa, bytes, record.address)
        .decode()
        .direct_target(record.address)
}

/// Calls in `graph` that evidence says do not return, with the evidence as
/// the text of the warning the refined graph carries.
fn noreturn_calls(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
    depth: u32,
) -> Vec<(u64, String)> {
    noreturn_calls_with_strength(image, graph, isa, depth)
        .into_iter()
        .map(|(address, evidence, _)| (address, evidence))
        .collect()
}

/// [`noreturn_calls`], each with whether its evidence stands without the
/// call site: a noreturn name, an import stub of one, or a callee proof
/// that [`NoReturnProof::stands_alone`].
fn noreturn_calls_with_strength(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
    depth: u32,
) -> Vec<(u64, String, bool)> {
    noreturn_calls_by(image, graph, isa, true, &mut |target| {
        noreturn_target(image, target, isa, depth)
    })
}

/// [`noreturn_calls_with_strength`] with the evidence about a direct
/// call's target answered by `target_evidence`: why a call to it does not
/// return, and whether that also needs evidence at the call site. With
/// `catchable_weak`, evidence that names a routine that raises something a
/// handler may catch never stands alone ([`raises_catchable`]); a caller
/// that judges a graph no handler covers passes `false`, as what such a
/// call raises then leaves the function.
fn noreturn_calls_by(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
    catchable_weak: bool,
    target_evidence: &mut dyn FnMut(u64) -> Option<(String, bool)>,
) -> Vec<(u64, String, bool)> {
    let mut found = Vec::new();
    for block in &graph.blocks {
        for (index, record) in block.instructions.iter().enumerate() {
            if record.successors.is_empty() {
                continue;
            }
            let address = record.address;
            let evidence = match record.flow.as_str() {
                "call" => {
                    direct_record_target(isa, record).and_then(|target| {
                        if let Some(reason) = exiting_error_call(image, block, index, target, isa)
                        {
                            return Some((
                                format!(
                                    "{NORETURN_WARNING_PREFIX}call at 0x{address:x} to 0x{target:x}: {reason}"
                                ),
                                true,
                            ));
                        }
                        let (reason, needs_call_site) = target_evidence(target)?;
                        let evidence = if needs_call_site {
                            let next = address.checked_add(u64::from(record.size))?;
                            format!(
                                "{NORETURN_WARNING_PREFIX}call at 0x{address:x} to 0x{target:x}: {reason}, and {}",
                                dead_fallthrough(image, isa, next)?
                            )
                        } else {
                            format!(
                                "{NORETURN_WARNING_PREFIX}call at 0x{address:x} to 0x{target:x}: {reason}"
                            )
                        };
                        Some((evidence, !needs_call_site))
                    })
                }
                "indirect_call" => {
                    pe_import_calls::find_slot(isa, block, index).and_then(|slot| {
                        image.noreturn_slot_name(slot.slot_address).map(|name| {
                            (
                                format!(
                                    "{NORETURN_WARNING_PREFIX}call at 0x{address:x} through import slot 0x{:x}: {name} does not return",
                                    slot.slot_address
                                ),
                                true,
                            )
                        })
                    })
                }
                _ => None,
            };
            if let Some((evidence, strong)) = evidence {
                // A callee that throws or unwinds may be caught in the very
                // function that calls it, which then returns: such evidence
                // never stands for that function on its own. The evidence
                // is spelled with its warning prefix in one allocation.
                let strong = strong
                    && !(catchable_weak
                        && raises_catchable(&evidence[NORETURN_WARNING_PREFIX.len()..]));
                found.push((address, evidence, strong));
            }
        }
    }
    found
}

/// Whether noreturn evidence names a routine that raises something a
/// handler may catch (a C++, Objective-C, SEH or Rust exception, an
/// unwind resumption, a Go panic) rather than one that ends the process.
fn raises_catchable(evidence: &str) -> bool {
    [
        "throw",
        "Unwind",
        "Raise",
        "rust",
        "panic",
        "bad_cast",
        "bad_typeid",
        "unexpected",
        "pure_virtual",
        "objc_exception",
        "Goexit",
    ]
    .iter()
    .any(|word| evidence.contains(word))
}

/// Why a call to `target` does not return, if evidence says so, and whether
/// that evidence also needs the call site to show that nothing continues
/// after the call (see [`NoReturnProof::call_free`]).
fn noreturn_target(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    depth: u32,
) -> Option<(String, bool)> {
    if let Some(named) = named_noreturn_target(image, target, isa) {
        return Some(named);
    }
    if depth == 0 {
        return None;
    }
    proves_no_return(image, target, isa, depth - 1).map(proof_evidence)
}

/// The evidence a well-known name gives that a call to `target` does not
/// return: the name of the function there, or of the import its stub jumps
/// to. It stands without the call site.
fn named_noreturn_target(
    image: &Image,
    target: u64,
    isa: InstructionSet,
) -> Option<(String, bool)> {
    if let Some(name) = image.noreturn_names().entries.get(&target) {
        return Some((format!("{name} does not return"), false));
    }
    import_stub(image, target, isa).map(|(slot, name)| (noreturn_import_reason(slot, &name), false))
}

/// Whether a well-known name says that a direct call to `target` does not
/// return, as it says so to the graph of a function that makes the call
/// ([`named_noreturn_target`]): the name of the function there, or of the
/// import its stub jumps to.
pub(crate) fn has_noreturn_name(image: &Image, target: u64) -> bool {
    match InstructionSet::for_image(image) {
        Some(isa) => named_noreturn_target(image, target, isa).is_some(),
        None => image.noreturn_names().entries.contains_key(&target),
    }
}

/// The evidence a callee's proof gives, and whether it also needs the call
/// site to show that nothing continues after the call.
fn proof_evidence(proof: NoReturnProof) -> (String, bool) {
    let reason = if !proof.call_free && proof.grounded {
        format!(
            "every path of the {} instructions reachable from it ends in a call that does not return",
            proof.instructions
        )
    } else {
        format!(
            "none of the {} instructions reachable from it returns",
            proof.instructions
        )
    };
    (reason, !proof.stands_alone())
}

fn noreturn_import_reason(slot: u64, name: &str) -> String {
    format!("it is the import stub of slot 0x{slot:x}, and {name} does not return")
}

/// A traversal of a callee that found no path to a return.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NoReturnProof {
    pub instructions: usize,
    /// The traversed code makes no call of any kind, so nothing it runs can
    /// hand control back to its caller.
    ///
    /// A callee that does make calls can have no return path and still
    /// resume its caller at the instruction after the call: it saves its
    /// return address and something it calls jumps there later. Go's
    /// `runtime.morestack` ends in `BL runtime.newstack; UNDEF` and
    /// `runtime.mcall` in an indirect call and a branch to a fatal error,
    /// yet every Go function continues after its call to `morestack` and
    /// `runtime.Gosched` continues after `mcall`. Such a proof therefore
    /// removes a fallthrough only where the call site itself shows that
    /// nothing was meant to run after the call.
    pub call_free: bool,
    /// Every path of the traversed code ends in a call whose own evidence
    /// stands without a call site (a noreturn name, an import stub of one,
    /// or a callee proof that stands alone), and the code holds no trap and
    /// no indirect transfer. What `call_free` guards against is a callee
    /// that ends in a trap after a call that does return (Go's
    /// `BL runtime.newstack; UNDEF`), where control comes back another
    /// way. Here no path ends in a trap: every path hands control to a
    /// function that itself never returns (GNU `xalloc_die`: `error`,
    /// then `abort`).
    pub grounded: bool,
}

impl NoReturnProof {
    /// Whether the proof removes a call's fallthrough without evidence at
    /// the call site.
    pub fn stands_alone(self) -> bool {
        self.call_free || self.grounded
    }
}

/// Evidence at a call site that the bytes after the call, at `next`, are not
/// a continuation of the calling function: no executable byte is there, or
/// a table of the image declares a function start there, or a trap is
/// there. Alignment padding (NOPs) before the start or the trap is skipped.
fn dead_fallthrough(image: &Image, isa: InstructionSet, next: u64) -> Option<String> {
    let extents = image.function_extents();
    let declared = |start: u64| extents.contains_key(&start);
    Some(match after_call(image, isa, next, &declared)? {
        AfterCall::NotExecutable => format!("no executable byte follows the call at 0x{next:x}"),
        AfterCall::DeclaredStart(start) => {
            format!("a declared function starts at 0x{start:x}, after the call")
        }
        AfterCall::Trap(trap) => format!("a trap follows the call at 0x{trap:x}"),
    })
}

/// What [`after_call`] found at the address after a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AfterCall {
    /// No executable byte is mapped there.
    NotExecutable,
    /// A function start is there, or after alignment padding.
    DeclaredStart(u64),
    /// A trap is there, or after alignment padding.
    Trap(u64),
}

/// The bytes at `next`, the address after a call, when they are not a
/// continuation of the calling function (see [`dead_fallthrough`]).
/// `is_start` says which addresses start a function.
fn after_call(
    image: &Image,
    isa: InstructionSet,
    next: u64,
    is_start: &dyn Fn(u64) -> bool,
) -> Option<AfterCall> {
    /// Padding skipped: one alignment unit of either architecture.
    const MAX_PADDING: u64 = 16;
    if !image.is_executable_address(next) {
        return Some(AfterCall::NotExecutable);
    }
    let mut buffer = [0; MAX_PADDING as usize + 15];
    let bytes = image.read_code_into(next, &mut buffer).ok()?;
    let mut offset = 0_u64;
    while offset <= MAX_PADDING {
        let cursor = next.checked_add(offset)?;
        if is_start(cursor) {
            return Some(AfterCall::DeclaredStart(cursor));
        }
        let rest = bytes.get(offset as usize..)?;
        match isa {
            InstructionSet::X86 | InstructionSet::X86_32 | InstructionSet::X86_16 => {
                let DecodedInstruction::X86(instruction) =
                    InstructionDecoder::new(isa, rest, cursor).decode()
                else {
                    return None;
                };
                match instruction.mnemonic() {
                    Mnemonic::Int3 | Mnemonic::Ud2 => {
                        return Some(AfterCall::Trap(cursor));
                    }
                    Mnemonic::Nop if instruction.len() != 0 => offset += instruction.len() as u64,
                    _ => return None,
                }
            }
            InstructionSet::Aarch64 => {
                let word = u32::from_le_bytes(rest.get(..4)?.try_into().ok()?);
                // UDF #imm16, or BRK #imm16.
                if word >> 16 == 0 || word & 0xffe0_001f == 0xd420_0000 {
                    return Some(AfterCall::Trap(cursor));
                }
                if word != 0xd503_201f {
                    return None;
                }
                offset += 4;
            }
            InstructionSet::Power(variant) => {
                let word = variant.word(rest.get(..4)?.try_into().ok()?);
                // `trap` (tw 31,0,0), as compilers emit for unreachable code.
                if word == 0x7fe0_0008 {
                    return Some(AfterCall::Trap(cursor));
                }
                // The TOC restore slot after a 64-bit call: nop, or
                // ld r2,24(r1) (ELFv2) or ld r2,40(r1) (ELFv1).
                if !matches!(word, 0x6000_0000 | 0xe841_0018 | 0xe841_0028) {
                    return None;
                }
                offset += 4;
            }
            InstructionSet::Arm32(_)
            | InstructionSet::MipsI
            | InstructionSet::R5900
            | InstructionSet::Cell(_)
            | InstructionSet::Riscv(_)
            | InstructionSet::Sparc(_)
            | InstructionSet::Avr
            | InstructionSet::Xtensa
            | InstructionSet::Mips(_)
            | InstructionSet::M68k(_) => {
                return None;
            }
        }
    }
    None
}

/// The import slot a stub at `target` jumps through, when that slot is
/// bound to a well-known noreturn name.
fn import_stub(image: &Image, target: u64, isa: InstructionSet) -> Option<(u64, String)> {
    let slot = stub_slot(image, target, isa)?;
    image
        .noreturn_stub_name(target, slot)
        .map(|name| (slot, name))
}

/// Why a call at `block.instructions[index]` to `target` does not return
/// when the callee is glibc's `error` or `error_at_line` (an ELF or Mach-O
/// import stub of that name) and the block sets the first argument, the
/// status, to a nonzero constant before the call: with a nonzero status
/// both call `exit` (glibc manual, "Error Messages"). x86-64 only.
fn exiting_error_call(
    image: &Image,
    block: &Block,
    index: usize,
    target: u64,
    isa: InstructionSet,
) -> Option<String> {
    use iced_x86::{InstructionInfoFactory, OpAccess, Register};
    if isa != InstructionSet::X86 || !matches!(image.info.format.as_str(), "elf" | "macho") {
        return None;
    }
    let slot = stub_slot(image, target, isa)?;
    let (name, _) = image.import_slots().get(&slot)?.name.as_ref()?;
    let name = name.split('@').next().unwrap_or(name);
    let name = name
        .strip_prefix('_')
        .filter(|_| image.info.format == "macho")
        .unwrap_or(name);
    if !matches!(name, "error" | "error_at_line") {
        return None;
    }
    let mut factory = InstructionInfoFactory::new();
    for record in block.instructions[..index].iter().rev() {
        if matches!(record.flow.as_str(), "call" | "indirect_call") {
            return None;
        }
        let mut buffer = [0; 15];
        let bytes = record_bytes(record, &mut buffer)?;
        let DecodedInstruction::X86(instruction) =
            InstructionDecoder::new(isa, bytes, record.address).decode()
        else {
            return None;
        };
        let writes_rdi = factory
            .info(&instruction)
            .used_registers()
            .iter()
            .any(|used| {
                used.register().full_register() == Register::RDI
                    && !matches!(
                        used.access(),
                        OpAccess::Read | OpAccess::CondRead | OpAccess::None
                    )
            });
        if !writes_rdi {
            continue;
        }
        let constant = (instruction.mnemonic() == Mnemonic::Mov
            && instruction.op0_kind() == OpKind::Register
            && matches!(instruction.op0_register(), Register::EDI | Register::RDI)
            && matches!(
                instruction.op1_kind(),
                OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64
            ))
        .then(|| instruction.immediate(1) as u32)?;
        return (constant != 0).then(|| {
            format!("{name} with the nonzero status {constant} does not return (it calls exit)")
        });
    }
    None
}

/// The import slot the code at `address` jumps through, when its first
/// instructions are a PLT entry or an import stub of the image's
/// instruction set.
pub(crate) fn import_stub_slot(image: &Image, address: u64) -> Option<u64> {
    stub_slot(image, address, InstructionSet::for_image(image)?)
}

/// The import slot a stub at `target` jumps through.
fn stub_slot(image: &Image, target: u64, isa: InstructionSet) -> Option<u64> {
    if !image.is_executable_address(target) {
        return None;
    }
    let mut buffer = [0; 20];
    let bytes = image.read_code_into(target, &mut buffer).ok()?;
    let slot = match isa {
        InstructionSet::X86 => {
            let mut decoder = Decoder::with_ip(64, bytes, target, DecoderOptions::NONE);
            let mut instruction = decoder.decode();
            if instruction.code() == Code::Endbr64 {
                instruction = decoder.decode();
            }
            (instruction.code() == Code::Jmp_rm64
                && instruction.op0_kind() == OpKind::Memory
                && instruction.is_ip_rel_memory_operand())
            .then(|| instruction.ip_rel_memory_address())?
        }
        InstructionSet::Aarch64 => {
            let word = |index: usize| {
                bytes
                    .get(index * 4..index * 4 + 4)
                    .map(|raw| u32::from_le_bytes(raw.try_into().expect("four bytes")))
            };
            // An optional BTI landing pad, then ADRP x16 and LDR x17, [x16, #offset]
            // (an ELF PLT entry) or LDR x16, [x16, #offset] (a Mach-O
            // `__stubs` entry), or ADRP x17, ADD x17, x17, #offset and
            // LDR x16, [x17] (a Mach-O `__auth_stubs` entry).
            let first = usize::from(word(0)? & 0xffff_ff3f == 0xd503_241f);
            let (adrp, second) = (word(first)?, word(first + 1)?);
            let immediate = (((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3);
            let pages = i64::from(((immediate << 11) as i32) >> 11);
            let pc = target.checked_add(first as u64 * 4)?;
            let page = (pc & !0xfff).checked_add_signed(pages << 12)?;
            let macho = image.info.format == "macho";
            if adrp & 0x9f00_001f == 0x9000_0010
                && (second & 0xffc0_03ff == 0xf940_0211
                    || (macho && second & 0xffc0_03ff == 0xf940_0210))
            {
                page.checked_add(u64::from((second >> 10) & 0xfff) * 8)?
            } else if macho
                && adrp & 0x9f00_001f == 0x9000_0011
                && second & 0xffc0_03ff == 0x9100_0231
                && word(first + 2)? == 0xf940_0230
            {
                page.checked_add(u64::from((second >> 10) & 0xfff))?
            } else {
                return None;
            }
        }
        _ => return None,
    };
    Some(slot)
}

/// Traverse the function at `target` within small bounds and report its
/// instruction count when nothing reachable from it returns: every path ends
/// in a call that does not return or in an instruction that always faults.
/// `depth` is how many calls below `target` may be examined in turn. The
/// answer depends only on the image, `target` and `depth`, and is remembered
/// under all three: a traversal that could look less deep must not answer
/// for one that can look deeper, or graphs would depend on analysis order.
/// The key under which the image remembers a bounded proof
/// ([`proves_no_return`]): the depth, and every scope of the analysing
/// thread that changes the proof graph, so that one image analysed under
/// two profiles in one process answers each as a fresh process would.
///
/// - Under an ARM64X scope the answer also depends on the code map and
///   the instruction set (bits 31 and 30).
/// - Where Darwin system calls continue ([`darwin_syscalls`], sweeps from
///   v150 and one-function commands), a `svc #0x80` in the proof graph is
///   not a trap (bit 29).
/// - Under [`arm32_elf_current`] an ARM32 `svc` continues and system
///   instructions decode as `Current` reads them (bit 28).
/// - Under [`linux_syscalls`] an ELF AArch64 `svc #0` can continue
///   (bit 27). The OS ABI selecting syscall numbers belongs to the image.
/// - Under [`arm32_apcs`] an A32 APCS frame load returns (bit 26).
///
/// [`tindex_changes`] does not reach proof graphs: it only decodes in the
/// rendered traversal. [`closure_limits`] does not change a bounded proof;
/// the closure keeps its answers apart by it.
fn proof_key(isa: InstructionSet, depth: u32) -> u32 {
    let mut key = depth;
    if hybrid_scope::active() {
        key |= 1 << 31 | u32::from(isa == InstructionSet::X86) << 30;
    }
    if darwin_syscalls::active() {
        key |= 1 << 29;
    }
    if arm32_elf_current::active() {
        key |= 1 << 28;
    }
    if arm32_apcs::active() {
        key |= 1 << 26;
    }
    if linux_syscalls::active() {
        key |= 1 << 27;
    }
    key
}

/// The recursion ends because every nested examination has a smaller depth.
fn proves_no_return(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    depth: u32,
) -> Option<NoReturnProof> {
    let key = proof_key(isa, depth);
    if let Some(known) = image.noreturn_proof(target, key) {
        return known;
    }
    let proof = (|| {
        if isa.arm_mode().is_some() || !isa.is_aligned(target) {
            return None;
        }
        let graph = proof_graph(image, target, isa, &BTreeMap::new()).ok()?;
        let strengths = noreturn_calls_with_strength(image, &graph, isa, depth);
        examine_no_return(image, target, isa, &graph, strengths, false, |_| {
            image.unwind_facts().without_handlers.contains(&target)
        })
    })();
    image.record_noreturn_proof(target, key, proof);
    proof
}

/// The graph a no-return proof inspects: the code reachable from `target`
/// within small bounds, with the calls named in `noreturn` not falling
/// through. These private graphs are inspected only for bytes, flow and
/// edges. A published graph always uses the rendering traversal.
fn proof_graph(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    noreturn: &BTreeMap<u64, String>,
) -> Result<FunctionGraph> {
    analyze_seeded_with_text::<false, false>(
        image,
        target,
        &[],
        NORETURN_PROOF_LIMITS,
        isa,
        &[],
        noreturn,
        None,
        AnalysisProfile::Current,
        None,
    )
}

/// Whether nothing reachable from `target` returns, given `first`, its
/// [`proof_graph`] with every call falling through, and `strengths`, the
/// calls of that graph that do not return with whether the evidence of each
/// stands without its call site. `handler_free` says, of the graph that is
/// judged, that no exception handler covers the function (see
/// [`NoReturnProof::grounded`]). `darwin_ends` also ends a path at the
/// Darwin proof ends of [`darwin_ends`].
fn examine_no_return(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    first: &FunctionGraph,
    strengths: Vec<(u64, String, bool)>,
    darwin_ends: bool,
    handler_free: impl FnOnce(&FunctionGraph) -> bool,
) -> Option<NoReturnProof> {
    let all_strong = strengths.iter().all(|(_, _, strong)| *strong);
    let noreturn: BTreeMap<u64, String> = strengths
        .into_iter()
        .map(|(address, evidence, _)| (address, evidence))
        .collect();
    let cut;
    let graph = if noreturn.is_empty() {
        first
    } else {
        cut = proof_graph(image, target, isa, &noreturn).ok()?;
        &cut
    };
    let ends = darwin_ends.then(|| darwin_ends::Ends::of(image, isa, graph));
    let explained = graph.warnings.iter().all(|warning| {
        warning.starts_with(NORETURN_WARNING_PREFIX)
            || warning.starts_with("unresolved indirect call at")
            || warning.starts_with("interrupt or exception at")
            || ends
                .as_ref()
                .is_some_and(|ends| ends.explains(&graph.blocks, warning))
    });
    let closed = graph.blocks.iter().all(|block| {
        block.successors.iter().all(|successor| {
            graph
                .blocks
                .binary_search_by_key(successor, |block| block.start)
                .is_ok()
        }) && block.instructions.iter().all(|record| {
            if ends
                .as_ref()
                .is_some_and(|ends| ends.ends_path(block, record))
            {
                return true;
            }
            match record.flow.as_str() {
                "next" | "call" | "indirect_call" | "conditional_branch" | "branch" => true,
                // UD2 and INT 29h (__fastfail) on x86; UDF and BRK #1 on
                // AArch64. A breakpoint can be continued and proves nothing.
                "trap" => match isa {
                    InstructionSet::X86 | InstructionSet::X86_32 | InstructionSet::X86_16 => {
                        matches!(&*record.bytes.as_str(), "0f0b" | "cd29")
                    }
                    InstructionSet::Aarch64 => {
                        record.bytes == "200020d4" || record.bytes.as_str().ends_with("0000")
                    }
                    // A MIPS `break` can be continued by its handler.
                    InstructionSet::Arm32(_)
                    | InstructionSet::MipsI
                    | InstructionSet::R5900
                    | InstructionSet::Cell(_)
                    | InstructionSet::Sparc(_) => false,
                    // `break` stops the core only under a debugger.
                    InstructionSet::Avr => false,
                    // `ill` and `ill.n` (illegal by definition).
                    InstructionSet::Xtensa => {
                        matches!(&*record.bytes.as_str(), "000000" | "6df0")
                    }
                    InstructionSet::Mips(_) => false,
                    // `illegal` (0x4afc) takes the illegal-instruction
                    // exception by definition; a handler may resume.
                    InstructionSet::M68k(_) => false,
                    // UNIMP (C.UNIMP, or CSRRW zero, cycle, zero) is
                    // illegal by definition; EBREAK can be continued.
                    InstructionSet::Riscv(_) => {
                        matches!(&*record.bytes.as_str(), "0000" | "731000c0")
                    }
                    // `trap` (tw 31,0,0) in either byte order.
                    InstructionSet::Power(_) => {
                        matches!(&*record.bytes.as_str(), "7fe00008" | "0800e07f")
                    }
                },
                _ => false,
            }
        })
    });
    let call_free = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .all(|record| !matches!(record.flow.as_str(), "call" | "indirect_call"));
    // Grounded: every path ends in a call with evidence of its own; no
    // trap and no indirect branch is reachable. (A call on the way may
    // return or not; either way the path ends in one that does not.)
    // Only where the unwind table shows that no handler covers the
    // function (an x86-64 ELF row without a language-specific data
    // area): a function with a landing pad or an exception filter may
    // catch what a call on its way raises and return, and a Go function
    // that defers a recovering function returns after a panic through
    // its own deferred return. None of that is in the graph.
    let grounded = all_strong
        && !noreturn.is_empty()
        && image.go_call_index().is_none()
        && handler_free(graph)
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .all(|record| {
                matches!(
                    record.flow.as_str(),
                    "next" | "call" | "indirect_call" | "conditional_branch" | "branch"
                )
            });
    (explained && closed && graph.instruction_count != 0).then_some(NoReturnProof {
        instructions: graph.instruction_count,
        call_free,
        grounded,
    })
}

/// Classify the function's boundary from the image's own tables. `verified`
/// means a table declares the range `[entry, end)` and every block lies in
/// it. `inferred` means a declared range or the next declared start bounds
/// some but not all of the blocks, or only a neighbouring start bounds them.
fn boundary_confidence(image: &Image, graph: &FunctionGraph) -> BoundaryConfidence {
    let extents = image.function_extents();
    let Some(&declared) = extents.get(&graph.entry) else {
        return BoundaryConfidence::Unknown;
    };
    let within = |end: u64| {
        graph.blocks.iter().all(|block| {
            block.start >= graph.entry
                && block.instructions.last().is_some_and(|last| {
                    last.address
                        .checked_add(u64::from(last.size))
                        .is_some_and(|block_end| block_end <= end)
                })
        })
    };
    match declared {
        Some(end) if within(end) => BoundaryConfidence::Verified,
        Some(_) => BoundaryConfidence::Inferred,
        None => {
            let next = extents
                .range(graph.entry.saturating_add(1)..)
                .next()
                .map(|(&start, _)| start);
            if next.is_some_and(within) {
                BoundaryConfidence::Inferred
            } else {
                BoundaryConfidence::Unknown
            }
        }
    }
}

impl FunctionGraph {
    /// Ordinary and separately discovered exceptional blocks, in page order.
    pub fn all_blocks(&self) -> impl Iterator<Item = &Block> {
        self.blocks.iter().chain(
            self.exception_cleanup
                .iter()
                .flat_map(|cleanup| cleanup.blocks.iter()),
        )
    }

    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
            + self
                .exception_cleanup
                .as_ref()
                .map_or(0, |cleanup| cleanup.blocks.len())
    }

    /// The address ranges the function's blocks cover, merged and sorted.
    pub fn extents(&self) -> Vec<std::ops::Range<u64>> {
        let mut ranges: Vec<std::ops::Range<u64>> = Vec::new();
        for block in &self.blocks {
            let Some(last) = block.instructions.last() else {
                continue;
            };
            let end = last.address.saturating_add(u64::from(last.size));
            match ranges.last_mut() {
                Some(previous) if previous.end >= block.start => {
                    previous.end = previous.end.max(end);
                }
                _ => ranges.push(block.start..end),
            }
        }
        ranges
    }

    /// Calls whose fallthrough edge was removed because evidence says the
    /// callee does not return. The evidence is in `warnings`, each starting
    /// with [`NORETURN_WARNING_PREFIX`].
    pub fn noreturn_calls(&self) -> Vec<u64> {
        self.blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|record| {
                matches!(record.flow.as_str(), "call" | "indirect_call")
                    && record.successors.is_empty()
            })
            .map(|record| record.address)
            .collect()
    }
}

/// Reject reachable transfers that can bypass the guard, including ones found
/// only after traversing the inferred successors. `relaxed` accepts a graph
/// that is partial only because other indirect transfers stay unresolved.
fn verified_dispatch(
    graph: &FunctionGraph,
    dispatch: &crate::jump_table::Dispatch,
    relaxed: bool,
    reentry_image: Option<(&Image, PeUnwindRule)>,
) -> Option<Vec<crate::jump_table::ReentryGuardEvidence>> {
    let acceptable = graph.status == AnalysisStatus::Complete
        || (relaxed
            && graph.warnings.iter().all(|warning| {
                warning.starts_with(NORETURN_WARNING_PREFIX)
                    || warning.starts_with(FUNCTION_END_WARNING_PREFIX)
                    || warning.starts_with("unresolved indirect call at")
                    || warning.starts_with("unresolved indirect branch at")
                    || warning.starts_with("interrupt or exception at")
            }));
    if !acceptable {
        return None;
    }
    let is_block_start = |address| {
        graph
            .blocks
            .binary_search_by_key(&address, |block| block.start)
            .is_ok()
    };
    let jump = graph
        .blocks
        .iter()
        .filter_map(|block| block.instructions.last())
        .find(|record| record.address == dispatch.jump_address && record.jump_table.is_some())?;
    let end = jump.address.checked_add(u64::from(jump.size))?;
    let protected = dispatch.protected_start..end;
    let alternate_entry = dispatch
        .evidence
        .alternate_guard_address
        .and_then(|alternate| {
            let primary_guard = graph
                .blocks
                .iter()
                .filter_map(|block| block.instructions.last())
                .find(|record| record.address == dispatch.evidence.guard_address)?;
            let fallthrough = primary_guard
                .address
                .checked_add(u64::from(primary_guard.size))?;
            Some((alternate, fallthrough))
        });
    if graph
        .call_targets
        .iter()
        .any(|target| protected.contains(target))
    {
        return None;
    }
    let mut reentries = Vec::new();
    let mut owner = None;
    for block in &graph.blocks {
        if !block.successors.iter().copied().all(is_block_start) {
            return None;
        }
        for record in &block.instructions {
            for &target in &record.successors {
                if !protected.contains(&target)
                    || alternate_entry == Some((record.address, target))
                    || ((record.address == graph.entry
                        || record.address == dispatch.compare_address
                        || protected.contains(&record.address))
                        && record.address.checked_add(u64::from(record.size)) == Some(target))
                {
                    continue;
                }
                if reentries.len() == MAX_FUNCTION_TABLES {
                    return None;
                }
                let (image, pe_unwind) = reentry_image?;
                if owner.is_none() {
                    let range = image.pe_x64_unwind_owner_extent_under(graph.entry, pe_unwind)?;
                    if !range.contains(&dispatch.compare_address)
                        || end > range.end
                        || dispatch
                            .evidence
                            .entries
                            .iter()
                            .any(|row| !range.contains(&row.target_address))
                        || !range.contains(&dispatch.evidence.default_address?)
                        || !crate::jump_table::replays_guarded_setup(graph, dispatch)
                    {
                        return None;
                    }
                    owner = Some(range);
                }
                let proof =
                    crate::jump_table::reentry::prove(graph, dispatch, record.address, target)?;
                let range = owner.as_ref()?;
                if record.address.checked_add(u64::from(record.size))? > range.end
                    || [
                        proof.compare_address,
                        proof.guard_address,
                        proof.bridge_start,
                        proof.reentry_address,
                    ]
                    .iter()
                    .any(|address| !range.contains(address))
                {
                    return None;
                }
                reentries.push(proof);
            }
        }
    }
    Some(reentries)
}

#[cfg(test)]
fn analyze_with_source(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
) -> Result<FunctionGraph> {
    analyze_with_isa(
        source,
        entry,
        limits,
        InstructionSet::X86,
        None,
        None,
        AnalysisProfile::Direct,
    )
}

fn analyze_with_isa(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    isa: InstructionSet,
    dispatch: Option<&crate::jump_table::Dispatch>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
) -> Result<FunctionGraph> {
    analyze_refined(
        source,
        entry,
        limits,
        isa,
        dispatch.map_or(&[], std::slice::from_ref),
        &BTreeMap::new(),
        go,
        profile,
    )
}

/// Render valid deferred records from their exact original bytes and
/// address. Invalid and truncated decodes already have their eager text.
fn render_retained_x86_text(graph: &mut FunctionGraph) -> bool {
    let mut formatter = None;
    let mut scratch = String::new();
    let mut buffer = [0; 15];
    for record in graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
        .filter(|record| record.text.is_empty())
    {
        let Some(bytes) = record_bytes(record, &mut buffer) else {
            return false;
        };
        let mut decoder = InstructionDecoder::new(InstructionSet::X86, bytes, record.address);
        let instruction = decoder.decode();
        if instruction.flow().is_none() || instruction.len() != bytes.len() {
            return false;
        }
        record.text = instruction.text_with(&mut formatter, &mut scratch);
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn traverse_for_refinement(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
    defer_text: bool,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
) -> Result<FunctionGraph> {
    if defer_text {
        analyze_seeded_with_text::<true, true>(
            source,
            entry,
            &[],
            limits,
            isa,
            tables,
            noreturn,
            go,
            profile,
            early_stack_failure,
        )
    } else {
        analyze_seeded_with_text::<true, false>(
            source,
            entry,
            &[],
            limits,
            isa,
            tables,
            noreturn,
            go,
            profile,
            early_stack_failure,
        )
    }
}

/// Traverse from `entry`. `tables` gives the successors of the indirect
/// jumps it names, a call named in `noreturn` does not fall through, and a
/// direct jump named there is a tail jump whose target is not traversed.
#[allow(clippy::too_many_arguments)]
fn analyze_refined(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
) -> Result<FunctionGraph> {
    analyze_seeded(
        source,
        entry,
        &[],
        limits,
        isa,
        tables,
        noreturn,
        go,
        profile,
    )
}

#[allow(clippy::too_many_arguments)]
fn analyze_seeded(
    source: &impl CodeSource,
    entry: u64,
    extra_entries: &[u64],
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
) -> Result<FunctionGraph> {
    analyze_seeded_with_text::<true, false>(
        source,
        entry,
        extra_entries,
        limits,
        isa,
        tables,
        noreturn,
        go,
        profile,
        None,
    )
}

/// Slot indexes up to which [`Slots`] keeps a sorted vector: below it an
/// insertion shifts a few cache lines, cheaper than allocating tree nodes;
/// above it out-of-order insertions would shift too much, so it moves to a
/// tree.
const SORTED_SLOTS_LIMIT: usize = 2048;
/// Records and sorted slots one thread keeps between traversals. A larger
/// buffer left by a large function is shrunk back to this.
const POOLED_RECORDS: usize = 1024;

/// The record buffer and sorted slots a finished traversal leaves.
type DecodedBuffers = (Vec<Option<InstructionRecord>>, Vec<(u64, usize)>);

thread_local! {
    static DECODED_POOL: std::cell::Cell<Option<DecodedBuffers>> =
        const { std::cell::Cell::new(None) };
}

/// Address-ordered slot numbers of the decoded records.
enum Slots {
    Sorted(Vec<(u64, usize)>),
    Tree(BTreeMap<u64, usize>),
}

impl Slots {
    fn contains_key(&self, address: &u64) -> bool {
        self.get(address).is_some()
    }

    fn len(&self) -> usize {
        match self {
            Self::Sorted(sorted) => sorted.len(),
            Self::Tree(tree) => tree.len(),
        }
    }

    fn get(&self, address: &u64) -> Option<usize> {
        match self {
            Self::Sorted(sorted) => sorted
                .binary_search_by_key(address, |&(key, _)| key)
                .ok()
                .map(|index| sorted[index].1),
            Self::Tree(tree) => tree.get(address).copied(),
        }
    }

    /// Adds `address` at `slot`, or returns the slot it already has.
    fn insert_new(&mut self, address: u64, slot: usize) -> Option<usize> {
        match self {
            Self::Sorted(sorted) => {
                // Decoding mostly appends in address order.
                let at = match sorted.last() {
                    Some(&(last, _)) if last < address => sorted.len(),
                    _ => match sorted.binary_search_by_key(&address, |&(key, _)| key) {
                        Ok(index) => return Some(sorted[index].1),
                        Err(index) => index,
                    },
                };
                if sorted.len() < SORTED_SLOTS_LIMIT {
                    sorted.insert(at, (address, slot));
                    return None;
                }
                let mut tree: BTreeMap<u64, usize> = sorted.drain(..).collect();
                tree.insert(address, slot);
                *self = Self::Tree(tree);
                None
            }
            Self::Tree(tree) => match tree.entry(address) {
                std::collections::btree_map::Entry::Occupied(entry) => Some(*entry.get()),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(slot);
                    None
                }
            },
        }
    }

    /// The lowest address in `start..end`.
    fn first_in(&self, start: u64, end: u64) -> Option<u64> {
        match self {
            Self::Sorted(sorted) => {
                let index = sorted.partition_point(|&(key, _)| key < start);
                sorted
                    .get(index)
                    .map(|&(key, _)| key)
                    .filter(|&key| key < end)
            }
            Self::Tree(tree) => tree.range(start..end).next().map(|(&key, _)| key),
        }
    }

    /// The highest address at or below `address`, and its slot.
    fn at_or_before(&self, address: u64) -> Option<(u64, usize)> {
        match self {
            Self::Sorted(sorted) => sorted
                .partition_point(|&(key, _)| key <= address)
                .checked_sub(1)
                .map(|index| sorted[index]),
            Self::Tree(tree) => tree
                .range(..=address)
                .next_back()
                .map(|(&key, &slot)| (key, slot)),
        }
    }

    fn iter(&self) -> impl Iterator<Item = (u64, usize)> + '_ {
        let (sorted, tree) = match self {
            Self::Sorted(sorted) => (sorted.as_slice(), None),
            Self::Tree(tree) => (&[][..], Some(tree)),
        };
        sorted.iter().copied().chain(
            tree.into_iter()
                .flat_map(|tree| tree.iter().map(|(&key, &slot)| (key, slot))),
        )
    }

    fn values(&self) -> impl Iterator<Item = usize> + '_ {
        self.iter().map(|(_, slot)| slot)
    }

    fn retain(&mut self, mut keep: impl FnMut(&u64, &mut usize) -> bool) {
        match self {
            Self::Sorted(sorted) => sorted.retain_mut(|(key, slot)| keep(key, slot)),
            Self::Tree(tree) => tree.retain(|key, slot| keep(key, slot)),
        }
    }
}

/// The ordered index answers overlap queries and controls artifact order.
/// Keeping only slot numbers in it avoids shifting whole instruction records
/// during insertions. Decoding appends records until the final Thumb
/// pruning pass, which clears dead slots without changing surviving indexes.
/// Both buffers come from, and go back to, a per-thread pool.
struct DecodedInstructions {
    slots: Slots,
    records: Vec<Option<InstructionRecord>>,
}

impl Default for DecodedInstructions {
    fn default() -> Self {
        let (records, sorted) = DECODED_POOL.take().unwrap_or_default();
        Self {
            slots: Slots::Sorted(sorted),
            records,
        }
    }
}

impl DecodedInstructions {
    fn insert(&mut self, record: InstructionRecord) {
        match self.slots.insert_new(record.address, self.records.len()) {
            Some(slot) => self.records[slot] = Some(record),
            None => self.records.push(Some(record)),
        }
    }

    /// Moves the records into blocks, in address order, and returns the
    /// buffers to the pool.
    fn into_blocks(self, leaders: &BTreeSet<u64>) -> Vec<Block> {
        let Self { slots, mut records } = self;
        let lengths = block_lengths(
            slots.iter().map(|(address, slot)| {
                (
                    address,
                    records[slot].as_ref().expect("live instruction slot"),
                )
            }),
            leaders,
        );
        let blocks = {
            let mut order = slots.values();
            assemble_blocks(
                &lengths,
                std::iter::from_fn(|| {
                    order
                        .next()
                        .map(|slot| records[slot].take().expect("live instruction slot"))
                }),
            )
        };
        records.clear();
        records.shrink_to(POOLED_RECORDS);
        let mut sorted = match slots {
            Slots::Sorted(sorted) => sorted,
            Slots::Tree(_) => Vec::new(),
        };
        sorted.clear();
        sorted.shrink_to(POOLED_RECORDS);
        DECODED_POOL.set(Some((records, sorted)));
        blocks
    }

    fn get(&self, address: &u64) -> Option<&InstructionRecord> {
        self.records[self.slots.get(address)?].as_ref()
    }

    fn get_mut(&mut self, address: &u64) -> Option<&mut InstructionRecord> {
        self.records[self.slots.get(address)?].as_mut()
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_seeded_with_text<const RENDER_TEXT: bool, const DEFER_TEXT: bool>(
    source: &impl CodeSource,
    entry: u64,
    extra_entries: &[u64],
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
) -> Result<FunctionGraph> {
    if limits.max_instructions == 0 || limits.max_blocks == 0 {
        bail!("analysis limits must be positive");
    }
    if limits.max_instructions > HARD_MAX_INSTRUCTIONS || limits.max_blocks > HARD_MAX_BLOCKS {
        bail!(
            "analysis limits exceed hard ceilings of {HARD_MAX_INSTRUCTIONS} instructions and {HARD_MAX_BLOCKS} blocks"
        );
    }
    if entry >= isa.address_space_end() || !source.is_executable_address(entry) {
        bail!("0x{entry:x} is not in file-backed executable memory");
    }
    if !isa.is_aligned(entry) {
        if isa == InstructionSet::Aarch64 {
            bail!("0x{entry:x} is not aligned to an AArch64 instruction boundary");
        }
        bail!("0x{entry:x} is not aligned to its ARM32 instruction mode");
    }

    let reachability_window = source.reachability_window();
    let outside_window_warning = |address| {
        reachability_window.and_then(|(start, end)| {
            (!(start..end).contains(&address)).then(|| {
                format!(
                    "control flow reaches 0x{address:x} outside the verified Thumb entry window [0x{start:x}, 0x{end:x})"
                )
            })
        })
    };
    let mut queue = VecDeque::from([entry]);
    queue.extend(extra_entries.iter().copied());
    let mut leaders = BTreeSet::from([entry]);
    leaders.extend(extra_entries.iter().copied());
    let mut decoded = DecodedInstructions::default();
    // Instructions starting above this byte cannot intersect an existing record.
    let mut highest_decoded_byte = 0;
    let mut calls = BTreeMap::<u64, u64>::new();
    let mut warnings = Vec::new();
    let mut partial = false;
    // Linux system calls ended as calls that do not return.
    let mut linux_exit_calls = Vec::new();
    // Darwin `exit` system calls ended as calls that do not return.
    let mut exit_calls = Vec::new();
    // Iced initializes its x86 formatting tables on first use.
    let mut formatter = None;
    let mut text_scratch = String::new();
    let cache_capacity = if source.can_reuse_code_windows() {
        MAX_CACHED_WINDOWS
    } else {
        0
    };
    let mut windows = VecDeque::with_capacity(cache_capacity.max(1));
    let max_instruction_bytes = isa.max_instruction_bytes();
    let ppu_symbol_end = if matches!(isa, InstructionSet::Cell(crate::cell_decode::CellIsa::Ppu)) {
        source
            .ppu_symbol_end(entry)
            .filter(|&end| end > entry && end <= isa.address_space_end() && isa.is_aligned(end))
    } else {
        None
    };
    let arm_mode = isa.arm_mode();
    let arm64e_x1 = source.arm64e_x1_decoder();
    // Only the rendered traversal: a no-return proof and the closure's
    // graphs keep the earlier decoding, so that the answers the image
    // remembers (`Image::noreturn_proof`, `Image::noreturn_closure_proof`)
    // stay a function of the image and the target alone.
    let tindex_changes = RENDER_TEXT && tindex_changes::active();
    let enable_thumb_it = arm_mode == Some(ArmMode::Thumb)
        && matches!(
            profile,
            AnalysisProfile::Current
                | AnalysisProfile::PreArm32Transfers
                | AnalysisProfile::PreArm32Parallel
        );
    let arm32_profile = match profile {
        // A frame return is trusted where the function's own frame push
        // is in sight (`arm32_apcs`).
        AnalysisProfile::Current | AnalysisProfile::PreAarch64CalleeWrites
            if arm32_apcs::active() =>
        {
            if arm_mode == Some(ArmMode::Arm)
                && source
                    .read_code(entry, 4 * crate::arm32::APCS_PROLOGUE_WORDS)
                    .is_ok_and(|bytes| crate::arm32::a32_apcs_prologue(&bytes, true))
            {
                DecodeProfile::Frames
            } else {
                DecodeProfile::Hints
            }
        }
        AnalysisProfile::Current | AnalysisProfile::PreAarch64CalleeWrites
            if arm32_elf_current::active() =>
        {
            DecodeProfile::System
        }
        AnalysisProfile::Current | AnalysisProfile::PreAarch64CalleeWrites => {
            DecodeProfile::Parallel
        }
        AnalysisProfile::PreArm32Parallel => DecodeProfile::Transfers,
        _ => DecodeProfile::Legacy,
    };
    let mut saw_thumb_it = false;

    'work: while let Some(start) = queue.pop_front() {
        if decoded.slots.contains_key(&start) || source.already_decoded(start) {
            continue;
        }
        if let Some(owner) = covering_instruction(&decoded, start) {
            partial = true;
            push_warning(
                &mut warnings,
                format!("branch target 0x{start:x} enters instruction at 0x{owner:x}"),
            );
            continue;
        }
        if leaders.len() > limits.max_blocks {
            partial = true;
            push_warning(
                &mut warnings,
                format!("block limit {} reached", limits.max_blocks),
            );
            break;
        }
        if !source.is_executable_address(start) {
            partial = true;
            push_warning(
                &mut warnings,
                format!("branch target 0x{start:x} is outside file-backed executable memory"),
            );
            continue;
        }

        let mut cursor = start;
        let mut thumb_it = ThumbItState::default();
        loop {
            if source.already_decoded(cursor) {
                break;
            }
            if decoded.slots.contains_key(&cursor) {
                if let Some(slot) = thumb_it.slot_at(cursor) {
                    mark_thumb_it_conflict(&mut decoded, &mut calls, cursor, slot, &mut warnings);
                    partial = true;
                }
                break;
            }
            if let Some(owner) = covering_instruction(&decoded, cursor) {
                partial = true;
                push_warning(
                    &mut warnings,
                    format!("control flow at 0x{cursor:x} enters instruction at 0x{owner:x}"),
                );
                break;
            }
            if decoded.slots.len() >= limits.max_instructions {
                partial = true;
                push_warning(
                    &mut warnings,
                    format!("instruction limit {} reached", limits.max_instructions),
                );
                break 'work;
            }
            if let Some(end) = ppu_symbol_end
                && !(entry..end).contains(&cursor)
            {
                // Keep the observed outgoing edge without absorbing another
                // symbol's instructions or assuming a call does not return.
                partial = true;
                push_warning(
                    &mut warnings,
                    format!(
                        "control flow reaches 0x{cursor:x} outside the PPU symbol extent [0x{entry:x}, 0x{end:x})"
                    ),
                );
                break;
            }
            if cursor >= isa.address_space_end() || !source.is_executable_address(cursor) {
                partial = true;
                push_warning(
                    &mut warnings,
                    format!("control flow left file-backed executable memory at 0x{cursor:x}"),
                );
                break;
            }
            let mut read_end = source
                .decode_window_end(cursor)
                .map_or(isa.address_space_end(), |end| {
                    end.min(isa.address_space_end())
                });
            if let Some(end) = ppu_symbol_end {
                read_end = read_end.min(end);
            }
            match hybrid_scope::check(cursor, isa == InstructionSet::Aarch64) {
                Ok(end) => read_end = end.map_or(read_end, |end| read_end.min(end)),
                Err(warning) => {
                    partial = true;
                    push_warning(&mut warnings, warning);
                    break;
                }
            }
            if let Some(mode) = arm_mode {
                if let Some(location) = source.arm32_location(cursor)
                    && location != ArmLocation::Code(mode)
                {
                    partial = true;
                    push_warning(
                        &mut warnings,
                        format!("ARM32 control flow at 0x{cursor:x} reaches data or changes mode"),
                    );
                    break;
                }
                if let Some(end) = source.arm32_mode_boundary(cursor) {
                    read_end = read_end.min(end);
                }
            }

            let bytes = code_window(
                source,
                &mut windows,
                cursor,
                cache_capacity,
                max_instruction_bytes,
            )?;
            if bytes.is_empty() {
                partial = true;
                push_warning(
                    &mut warnings,
                    format!("no file bytes available at 0x{cursor:x}"),
                );
                break;
            }
            let bytes = &bytes[..(bytes.len() as u64).min(read_end - cursor) as usize];
            let mut decoder =
                InstructionDecoder::with_arm32_profile(isa, bytes, cursor, arm32_profile);
            decoder.set_aarch64_extensions(arm64e_x1, tindex_changes);
            let mut advanced = false;
            let mut stop_path = false;

            while decoder.can_decode() {
                let position = decoder.position();
                let current = decoder.ip();
                // Refresh the buffer before decoding a potentially split instruction.
                if bytes.len() - position < max_instruction_bytes
                    && ((!matches!(
                        isa,
                        InstructionSet::X86_32 | InstructionSet::X86_16 | InstructionSet::Arm32(_)
                    )) || position != 0)
                    && current
                        .checked_add(max_instruction_bytes as u64 - 1)
                        .is_some_and(|last| last < read_end && source.is_executable_address(last))
                {
                    break;
                }
                if source.already_decoded(current) {
                    stop_path = true;
                    break;
                }
                if current <= highest_decoded_byte {
                    if decoded.slots.contains_key(&current) {
                        if let Some(slot) = thumb_it.slot_at(current) {
                            mark_thumb_it_conflict(
                                &mut decoded,
                                &mut calls,
                                current,
                                slot,
                                &mut warnings,
                            );
                            partial = true;
                        }
                        stop_path = true;
                        break;
                    }
                    if let Some(owner) = covering_instruction(&decoded, current) {
                        partial = true;
                        push_warning(
                            &mut warnings,
                            format!(
                                "control flow at 0x{current:x} enters instruction at 0x{owner:x}"
                            ),
                        );
                        stop_path = true;
                        break;
                    }
                }
                if decoded.slots.len() >= limits.max_instructions {
                    partial = true;
                    push_warning(
                        &mut warnings,
                        format!("instruction limit {} reached", limits.max_instructions),
                    );
                    break 'work;
                }

                let instruction = decoder.decode();
                let length = instruction.len();
                if length == 0 || position + length > bytes.len() {
                    partial = true;
                    push_warning(&mut warnings, format!("decoder stopped at 0x{current:x}"));
                    stop_path = true;
                    break;
                }
                if current < highest_decoded_byte
                    && length > 1
                    && let Some(owner) = decoded.slots.first_in(
                        current.saturating_add(1),
                        current.saturating_add(length as u64),
                    )
                {
                    if let Some(slot) = thumb_it.slot_at(current) {
                        mark_thumb_it_conflict(
                            &mut decoded,
                            &mut calls,
                            owner,
                            slot,
                            &mut warnings,
                        );
                    }
                    partial = true;
                    push_warning(
                        &mut warnings,
                        format!("instruction at 0x{current:x} overlaps instruction at 0x{owner:x}"),
                    );
                    stop_path = true;
                    break;
                }
                let next = instruction.next_ip(current);
                let original_flow = instruction.flow();
                let source_bytes = &bytes[position..position + length];
                let (slot, flow, it_start, invalid_it) = if enable_thumb_it {
                    let expected_slot = thumb_it.slot_at(current);
                    match thumb_it.step(current, source_bytes, original_flow) {
                        ThumbItStep::Instruction {
                            slot,
                            flow,
                            it_start,
                        } => (slot, flow, it_start, false),
                        ThumbItStep::Invalid => (expected_slot, None, false, true),
                    }
                } else {
                    (None, original_flow, false, false)
                };
                let mut successors = Successors::new();
                let mut jump_table = None;
                let mut stop = false;
                let mut leaves = false;
                let label = match flow {
                    Some(flow) => match flow {
                        FlowControl::Next => {
                            successors.push(next);
                            if it_start {
                                saw_thumb_it = true;
                                "thumb_it"
                            } else {
                                "next"
                            }
                        }
                        // SYSCALL (sweep profile v46 and later): the decoder
                        // reports a call, but the instruction enters the
                        // kernel, which returns to the next instruction. It
                        // has no target in the image.
                        FlowControl::Call
                            if profile.recovers_function_bounds()
                                && isa == InstructionSet::X86
                                && source_bytes == [0x0f, 0x05] =>
                        {
                            successors.push(next);
                            "next"
                        }
                        FlowControl::Call => {
                            let target = instruction.direct_target(current);
                            if let Some(target) = target {
                                calls.insert(current, target);
                                if let Some(mode) = instruction.arm_target_mode()
                                    && let Some(location) = source.arm32_location(target)
                                    && location != ArmLocation::Code(mode)
                                {
                                    partial = true;
                                    push_warning(
                                        &mut warnings,
                                        format!(
                                            "ARM32 call at 0x{current:x} conflicts with mapped target mode at 0x{target:x}"
                                        ),
                                    );
                                }
                            } else {
                                partial = true;
                                push_warning(
                                    &mut warnings,
                                    format!("unrepresentable direct call target at 0x{current:x}"),
                                );
                            }
                            if let Some(evidence) = noreturn.get(&current) {
                                push_warning(&mut warnings, evidence.clone());
                                stop = true;
                            } else if let Some(slots) = early_stack_failure
                                && isa == InstructionSet::X86
                                && matches!(source_bytes, [0xe8, _, _, _, _])
                                && let Some(target) = target
                                && let Some(&slot) = slots.get(&target)
                            {
                                let reason = noreturn_import_reason(slot, "__stack_chk_fail");
                                push_warning(
                                    &mut warnings,
                                    format!(
                                        "{NORETURN_WARNING_PREFIX}call at 0x{current:x} to 0x{target:x}: {reason}"
                                    ),
                                );
                                stop = true;
                            } else {
                                successors.push(next);
                            }
                            "call"
                        }
                        FlowControl::IndirectCall => {
                            partial = true;
                            push_warning(
                                &mut warnings,
                                format!("unresolved indirect call at 0x{current:x}"),
                            );
                            if let Some(evidence) = noreturn.get(&current) {
                                push_warning(&mut warnings, evidence.clone());
                                stop = true;
                            } else {
                                successors.push(next);
                            }
                            "indirect_call"
                        }
                        FlowControl::ConditionalBranch => {
                            if let Some(target) = instruction
                                .direct_target(current)
                                .or_else(|| {
                                    power_return_site(&instruction, &bytes[position..], current)
                                })
                                .or_else(|| {
                                    arm32_return_site(source, &instruction, current, read_end)
                                })
                            {
                                successors.push(target);
                            } else {
                                partial = true;
                                push_warning(
                                    &mut warnings,
                                    format!("unrepresentable branch target at 0x{current:x}"),
                                );
                            }
                            successors.push(next);
                            stop = true;
                            "conditional_branch"
                        }
                        FlowControl::UnconditionalBranch => {
                            if let Some(target) = instruction.direct_target(current) {
                                successors.push(target);
                            } else {
                                partial = true;
                                push_warning(
                                    &mut warnings,
                                    format!("unrepresentable branch target at 0x{current:x}"),
                                );
                            }
                            // A tail jump keeps its target as the
                            // instruction's successor, but the other
                            // function's code is not traversed.
                            if let Some(evidence) = noreturn.get(&current) {
                                push_warning(&mut warnings, evidence.clone());
                                leaves = true;
                            }
                            stop = true;
                            "branch"
                        }
                        FlowControl::IndirectBranch => {
                            if let Some(dispatch) = tables
                                .iter()
                                .find(|dispatch| dispatch.jump_address == current)
                            {
                                successors.extend(
                                    dispatch
                                        .evidence
                                        .entries
                                        .iter()
                                        .map(|entry| entry.target_address),
                                );
                                successors.sort_unstable();
                                successors.dedup();
                                jump_table = Some(Box::new(dispatch.evidence.clone()));
                            } else if let Some(target) =
                                register_branches::target::<RENDER_TEXT>(current)
                            {
                                successors.push(target);
                                push_warning(
                                    &mut warnings,
                                    format!(
                                        "{REGISTER_BRANCH_WARNING_PREFIX}jump at 0x{current:x} to \
                                         0x{target:x}: its register holds the address an ADRP and \
                                         an ADD before it form"
                                    ),
                                );
                            } else {
                                partial = true;
                                push_warning(
                                    &mut warnings,
                                    format!("unresolved indirect branch at 0x{current:x}"),
                                );
                            }
                            stop = true;
                            "indirect_branch"
                        }
                        FlowControl::Return => {
                            stop = true;
                            "return"
                        }
                        // `INT 2Eh` in an x86-64 PE image (sweep profile
                        // v46 and later): the Windows system service
                        // interrupt, which returns to the next instruction
                        // like SYSCALL. The decompiler models it as a call
                        // into the kernel (`X86SystemOp::WindowsSystemCall`).
                        FlowControl::Interrupt
                            if profile.recovers_function_bounds()
                                && isa == InstructionSet::X86
                                && source.windows_system_services()
                                && source_bytes == [0xcd, 0x2e] =>
                        {
                            successors.push(next);
                            "next"
                        }
                        // `SVC` in an ARM32 ELF function under the current
                        // profile (`arm32_elf_current`): the handler returns
                        // to the next instruction. The decompiler models it
                        // as a call into the supervisor (`Arm32SystemOp`).
                        FlowControl::Exception
                            if arm32_elf_current::active()
                                && arm32_elf_current::is_svc(isa, source_bytes) =>
                        {
                            successors.push(next);
                            "next"
                        }
                        // `svc #0` in an ELF AArch64 function under
                        // `Current` itself ([`linux_syscalls`]): the kernel
                        // returns to the next instruction, except from
                        // `exit`, `exit_group` and `rt_sigreturn`, which the
                        // instruction before it names by setting X8 on this
                        // path.
                        FlowControl::Exception
                            if linux_syscalls::active()
                                && isa == InstructionSet::Aarch64
                                && source_bytes == linux_syscalls::SVC_0 =>
                        {
                            // The instructions this path decoded right
                            // before the svc, from its own start.
                            let back = ((current - start) / 4).min(linux_syscalls::X8_WINDOW as u64)
                                as usize;
                            let before = if !linux_syscalls::linux_numbers() || back == 0 {
                                None
                            } else if position >= back * 4 {
                                Some(bytes[position - back * 4..position].to_vec())
                            } else {
                                source.read_code(current - back as u64 * 4, back * 4).ok()
                            };
                            let ends = before
                                .filter(|bytes| bytes.len() == back * 4)
                                .and_then(|bytes| {
                                    let words: Vec<u32> = bytes
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .map(|word| u32::from_le_bytes(*word))
                                        .collect();
                                    linux_syscalls::x8_number(&words)
                                })
                                .and_then(|(number, back)| {
                                    Some((number, back, linux_syscalls::noreturn_name(number)?))
                                });
                            if let Some((number, back, name)) = ends {
                                push_warning(
                                    &mut warnings,
                                    format!(
                                        "{LINUX_EXIT_WARNING_PREFIX}0x{current:x}: X8 is {number}, {name}, which does not return"
                                    ),
                                );
                                linux_exit_calls.push((current - back as u64 * 4, current));
                                stop = true;
                                "trap"
                            } else {
                                successors.push(next);
                                "next"
                            }
                        }
                        // `svc #0x80` in a Mach-O arm64 function under
                        // `Current` itself ([`darwin_syscalls`]): the kernel
                        // returns to the next instruction, except from
                        // `exit`, which the instruction before it names by
                        // setting X16 to 1 on this path.
                        FlowControl::Exception
                            if darwin_syscalls::active()
                                && isa == InstructionSet::Aarch64
                                && source_bytes == darwin_syscalls::SVC_0X80 =>
                        {
                            let before = (current > start)
                                .then(|| {
                                    if position >= 4 {
                                        Some(bytes[position - 4..position].to_vec())
                                    } else {
                                        source.read_code(current - 4, 4).ok()
                                    }
                                })
                                .flatten()
                                .and_then(|word| <[u8; 4]>::try_from(word.as_slice()).ok())
                                .map(u32::from_le_bytes);
                            if before.and_then(darwin_syscalls::x16_constant)
                                == Some(darwin_syscalls::SYS_EXIT)
                            {
                                push_warning(
                                    &mut warnings,
                                    format!(
                                        "{DARWIN_EXIT_WARNING_PREFIX}0x{current:x}: X16 is 1, exit, which does not return"
                                    ),
                                );
                                exit_calls.push(current);
                                stop = true;
                                "trap"
                            } else {
                                successors.push(next);
                                "next"
                            }
                        }
                        FlowControl::Interrupt | FlowControl::Exception => {
                            partial = true;
                            push_warning(
                                &mut warnings,
                                format!("interrupt or exception at 0x{current:x}"),
                            );
                            stop = true;
                            "trap"
                        }
                        FlowControl::XbeginXabortXend => {
                            partial = true;
                            push_warning(
                                &mut warnings,
                                format!("transactional control flow at 0x{current:x}"),
                            );
                            stop = true;
                            "transaction"
                        }
                    },
                    None => {
                        partial = true;
                        stop = true;
                        if invalid_it {
                            push_warning(
                                &mut warnings,
                                format!("malformed Thumb IT state at 0x{current:x}"),
                            );
                            "thumb_it_invalid"
                        } else if instruction.unknown_flow() {
                            push_warning(
                                &mut warnings,
                                format!("unsupported instruction control flow at 0x{current:x}"),
                            );
                            "opaque"
                        } else {
                            push_warning(
                                &mut warnings,
                                format!("invalid or truncated instruction at 0x{current:x}"),
                            );
                            "invalid"
                        }
                    }
                };
                if stop && !leaves {
                    for &target in &successors {
                        if let Some(warning) = outside_window_warning(target) {
                            partial = true;
                            push_warning(&mut warnings, warning);
                            continue;
                        }
                        if leaders.insert(target) {
                            queue.push_back(target);
                        }
                    }
                }
                let record = InstructionRecord {
                    address: current,
                    size: length as u32,
                    bytes: RecordBytes::new(source_bytes),
                    text: if RENDER_TEXT && (!DEFER_TEXT || original_flow.is_none()) {
                        instruction.text_with(&mut formatter, &mut text_scratch)
                    } else {
                        String::new()
                    },
                    flow: Flow::from_static(label),
                    successors,
                    thumb_it: slot,
                    jump_table,
                    go_call: if matches!(label, "call" | "indirect_call") {
                        go.and_then(|index| {
                            go_call_evidence(
                                index,
                                current,
                                next,
                                calls.get(&current).copied(),
                                isa,
                                &instruction,
                            )
                        })
                        .map(Box::new)
                    } else {
                        None
                    },
                    pe_import: None,
                    xbe_kernel_import: None,
                };
                decoded.insert(record);
                highest_decoded_byte =
                    highest_decoded_byte.max(current.saturating_add(length as u64 - 1));
                advanced = true;
                cursor = next;

                if stop {
                    stop_path = true;
                    break;
                }
                if !source.is_executable_address(cursor) {
                    partial = true;
                    push_warning(
                        &mut warnings,
                        outside_window_warning(cursor).unwrap_or_else(|| {
                            format!(
                                "control flow left file-backed executable memory at 0x{cursor:x}"
                            )
                        }),
                    );
                    stop_path = true;
                    break;
                }
                if matches!(isa, InstructionSet::X86_32 | InstructionSet::Arm32(_))
                    && next < current
                {
                    // The next instruction is in a different code window after EIP wraps.
                    if leaders.insert(next) {
                        queue.push_back(next);
                    }
                    stop_path = true;
                    break;
                }
                if isa == InstructionSet::X86_16 && (next >> 16) != (current >> 16) {
                    // A 16-bit fall-through leaves its segment's 64 KiB
                    // window: the next segment is a separate code window.
                    if leaders.insert(next) {
                        queue.push_back(next);
                    }
                    stop_path = true;
                    break;
                }
            }

            if stop_path {
                break;
            }
            if !advanced {
                partial = true;
                push_warning(
                    &mut warnings,
                    format!("could not advance decoder at 0x{cursor:x}"),
                );
                break;
            }
            // A nonterminal path continues from cursor with a fresh bounded read.
        }
        if thumb_it.active() {
            partial = true;
            push_warning(
                &mut warnings,
                format!("Thumb IT block ended before its remaining slots at 0x{cursor:x}"),
            );
        }
    }

    if saw_thumb_it {
        partial |= remove_illegal_it_entries(entry, &mut decoded, &mut calls, &mut warnings);
    }
    // A Linux system call that ends its path where some branch reaches the
    // call, or an instruction after the MOVZ that set X8, directly: X8 is
    // known only on the path that falls through from the MOVZ.
    for (setter, address) in linux_exit_calls {
        if leaders.range(setter + 1..=address).next().is_some() {
            partial = true;
            push_warning(
                &mut warnings,
                format!(
                    "system call at 0x{address:x} is reached by a branch after X8 is set at 0x{setter:x}, so X8 is not known on every path"
                ),
            );
        }
    }
    // An `exit` call some branch reaches directly: the instruction before
    // it sets X16 only on the path that falls into it.
    for address in exit_calls {
        if leaders.contains(&address) {
            partial = true;
            push_warning(
                &mut warnings,
                format!(
                    "system call at 0x{address:x} is a branch target, so X16 is not known on every path"
                ),
            );
        }
    }
    // Every limit check above read a count no larger than these: neither
    // set shrinks during the traversal (a Thumb IT repair may, see
    // `limit_use`).
    limit_use::traversed(limits, decoded.slots.len(), leaders.len(), saw_thumb_it);
    recycle_code_windows(windows);
    let blocks = decoded.into_blocks(&leaders);
    Ok(finish_graph(
        entry,
        extra_entries,
        blocks,
        calls,
        warnings,
        partial,
        limits,
    ))
}

fn mark_thumb_it_conflict(
    decoded: &mut DecodedInstructions,
    calls: &mut BTreeMap<u64, u64>,
    address: u64,
    slot: ThumbItSlot,
    warnings: &mut Vec<String>,
) {
    if let Some(instruction) = decoded.get_mut(&address) {
        instruction.flow = Flow::from_static("thumb_it_conflict");
        instruction.thumb_it = Some(slot);
        instruction.successors.clear();
        calls.remove(&address);
    }
    push_warning(
        warnings,
        format!("conflicting Thumb IT context at 0x{address:x}"),
    );
}

fn remove_illegal_it_entries(
    entry: u64,
    decoded: &mut DecodedInstructions,
    calls: &mut BTreeMap<u64, u64>,
    warnings: &mut Vec<String>,
) -> bool {
    let slots: BTreeMap<_, _> = decoded
        .slots
        .iter()
        .filter_map(|(addr, slot)| {
            let row = decoded.records[slot]
                .as_ref()
                .expect("live instruction slot");
            row.thumb_it.map(|slot| (addr, row.size, slot.origin))
        })
        .flat_map(|(addr, size, origin)| {
            std::iter::once((addr, Some(origin))).chain((size == 4).then_some((addr + 2, None)))
        })
        .collect();
    if slots.is_empty() {
        return false;
    }
    let mut changed = false;
    for slot in decoded.slots.values() {
        let instruction = decoded.records[slot]
            .as_mut()
            .expect("live instruction slot");
        changed |= instruction.flow == "thumb_it_conflict";
        let next = instruction.address + u64::from(instruction.size);
        let origin = instruction
            .thumb_it
            .map(|slot| slot.origin)
            .or_else(|| (instruction.flow == "thumb_it").then_some(instruction.address));
        let previous_len = instruction.successors.len();
        instruction.successors.retain(|target| {
            slots
                .get(target)
                .is_none_or(|&required| required.is_some() && *target == next && origin == required)
        });
        let call_into_slot = calls
            .get(&instruction.address)
            .is_some_and(|target| slots.contains_key(target));
        if previous_len != instruction.successors.len() || call_into_slot {
            changed = true;
            calls.remove(&instruction.address);
            instruction.flow = Flow::from_static("thumb_it_conflict");
            push_warning(
                warnings,
                format!(
                    "control flow at 0x{:x} enters a Thumb IT slot",
                    instruction.address
                ),
            );
        }
    }
    if changed {
        // A slot may have been traversed before its IT instruction was reached.
        // Once that path is cut, keep only rows with a surviving path from entry.
        let mut reachable = BTreeSet::new();
        let mut pending = vec![entry];
        while let Some(address) = pending.pop() {
            if let Some(instruction) = decoded.get(&address)
                && reachable.insert(address)
            {
                pending.extend(&instruction.successors);
            }
        }
        let records = &mut decoded.records;
        decoded.slots.retain(|address, slot| {
            let keep = reachable.contains(address);
            if !keep {
                records[*slot] = None;
            }
            keep
        });
    }
    changed
}

fn finalize(
    entry: u64,
    extra_entries: &[u64],
    decoded: impl IntoIterator<Item = (u64, InstructionRecord)>,
    leaders: BTreeSet<u64>,
    calls: BTreeMap<u64, u64>,
    warnings: Vec<String>,
    partial: bool,
    limits: Limits,
) -> FunctionGraph {
    let rows = decoded.into_iter().collect::<Vec<_>>();
    let lengths = block_lengths(
        rows.iter().map(|(address, record)| (*address, record)),
        &leaders,
    );
    let blocks = assemble_blocks(&lengths, rows.into_iter().map(|(_, record)| record));
    finish_graph(
        entry,
        extra_entries,
        blocks,
        calls,
        warnings,
        partial,
        limits,
    )
}

/// The instruction count of each block of `records`, given in address
/// order with the address each is keyed by: a block ends before a leader
/// or an address gap, after a terminal instruction, and at
/// [`MAX_INSTRUCTIONS_PER_BLOCK`].
fn block_lengths<'a>(
    records: impl Iterator<Item = (u64, &'a InstructionRecord)>,
    leaders: &BTreeSet<u64>,
) -> Vec<u32> {
    let mut lengths = Vec::new();
    let mut current = 0_u32;
    let mut expected_next = None;

    for (address, record) in records {
        let starts_new =
            current != 0 && (leaders.contains(&address) || expected_next != Some(address));
        if starts_new {
            lengths.push(current);
            current = 0;
        }
        expected_next = address.checked_add(record.size as u64);
        let terminal = matches!(
            record.flow.as_str(),
            "conditional_branch"
                | "branch"
                | "indirect_branch"
                | "return"
                | "trap"
                | "transaction"
                | "invalid"
                | "thumb_it_invalid"
                | "thumb_it_conflict"
                | "mips_delay_end"
                | "sparc_delay_end"
        ) || (record.thumb_it.is_some() && record.flow == "opaque")
            // A call without a fallthrough edge does not return.
            || (matches!(record.flow.as_str(), "call" | "indirect_call")
                && record.successors.is_empty());
        current += 1;
        if terminal {
            lengths.push(current);
            current = 0;
            expected_next = None;
        } else if current as usize == MAX_INSTRUCTIONS_PER_BLOCK {
            lengths.push(current);
            current = 0;
        }
    }
    if current != 0 {
        lengths.push(current);
    }
    lengths
}

/// Blocks of `lengths[i]` consecutive records each, every instruction
/// vector allocated once at its final length.
fn assemble_blocks(
    lengths: &[u32],
    mut records: impl Iterator<Item = InstructionRecord>,
) -> Vec<Block> {
    let mut blocks = Vec::with_capacity(lengths.len());
    for &length in lengths {
        let mut instructions = Vec::with_capacity(length as usize);
        instructions.extend(records.by_ref().take(length as usize));
        let start = instructions[0].address;
        let successors = instructions
            .last()
            .map(|i| i.successors.clone())
            .unwrap_or_default();
        blocks.push(Block {
            start,
            instructions,
            successors,
        });
    }
    blocks
}

fn finish_graph(
    entry: u64,
    extra_entries: &[u64],
    mut blocks: Vec<Block>,
    calls: BTreeMap<u64, u64>,
    mut warnings: Vec<String>,
    mut partial: bool,
    limits: Limits,
) -> FunctionGraph {
    limit_use::split(limits, blocks.len());
    if blocks.len() > limits.max_blocks {
        let by_start: BTreeMap<u64, usize> = blocks
            .iter()
            .enumerate()
            .map(|(index, block)| (block.start, index))
            .collect();
        let mut selected = BTreeSet::new();
        let mut frontier = VecDeque::from([entry]);
        frontier.extend(extra_entries.iter().copied());
        while let Some(start) = frontier.pop_front() {
            let Some(&index) = by_start.get(&start) else {
                continue;
            };
            if !selected.insert(index) {
                continue;
            }
            if selected.len() == limits.max_blocks {
                break;
            }
            frontier.extend(blocks[index].successors.iter().copied());
        }
        blocks = blocks
            .into_iter()
            .enumerate()
            .filter_map(|(index, block)| selected.contains(&index).then_some(block))
            .collect();
        partial = true;
        push_warning(
            &mut warnings,
            format!(
                "block limit {} reached while splitting graph",
                limits.max_blocks
            ),
        );
    }
    warnings.sort();
    warnings.dedup();
    let instruction_count = blocks.iter().map(|block| block.instructions.len()).sum();
    let call_targets = blocks
        .iter()
        .flat_map(|block| block.instructions.iter())
        .filter_map(|instruction| calls.get(&instruction.address).copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    FunctionGraph {
        schema_version: 2,
        exception_cleanup: None,
        stage: "reachable_disassembly".to_owned(),
        format: String::new(),
        architecture: "x86_64".to_owned(),
        arm_mode: None,
        entry,
        limits,
        status: if partial {
            AnalysisStatus::Partial
        } else {
            AnalysisStatus::Complete
        },
        boundary_confidence: BoundaryConfidence::Unknown,
        instruction_count,
        blocks,
        call_targets,
        warnings,
    }
}

fn covering_instruction(decoded: &DecodedInstructions, address: u64) -> Option<u64> {
    if let Some((start, slot)) = decoded.slots.at_or_before(address) {
        let instruction = decoded.records[slot]
            .as_ref()
            .expect("live instruction slot");
        if start != address && address < start.saturating_add(instruction.size as u64) {
            return Some(start);
        }
    }
    None
}

/// In the layout zword made of a relocatable ARM object: the relocation
/// sites of `graph` whose relocation was not applied, as the reason the
/// graph is partial. A site is the graph's when one of its instructions
/// holds it (a branch, a `MOVW`, an instruction of a type zword does not
/// relocate), loads any byte of it (a literal-pool word of any width, a
/// word behind an address a register holds), or forms an address inside it
/// (`adr`, `add` with the PC, a `MOVW`/`MOVT` pair, a literal word that is
/// an address; see [`arm_unapplied`]): what the instruction encodes, or
/// what is read there, is the object's stored bytes, or the marker or trap
/// the layout wrote, never a linked value. The site may be in data as well
/// as in code.
///
/// The addresses are followed through the registers over the edges of the
/// graph's blocks: a block starts with what every block that leads to it
/// ends with, and the entry, like a block nothing leads to, with nothing
/// known. Two more sites are the graph's, each named as what it is: one
/// that begins within [`UNAPPLIED_NEAR_BYTES`] above an address the graph
/// forms, when the graph has a load through a register that is not
/// followed (which may be that address with an offset), and one in the 64
/// KiB a `MOVT` over a low half that is not followed points into.
///
/// `None` for every other image and for a graph without such a site.
fn arm32_unapplied_relocations(image: &Image, graph: &FunctionGraph) -> Option<String> {
    use arm_unapplied::{AddressTracker, AddressUse, Registers, UNKNOWN_REGISTERS, join_registers};
    let (any, unlisted) = image.arm32_unapplied_relocations();
    if !any {
        return None;
    }
    if unlisted {
        return Some(format!(
            "{UNAPPLIED_RELOCATION_WARNING_PREFIX}relocations of this object were not applied \
             and the layout does not list every site: any instruction of this function may \
             hold, load or address the object's stored bytes, not a linked value"
        ));
    }
    let thumb = graph.arm_mode == Some(ArmMode::Thumb);
    // The words a block reads addresses from are bytes of the file.
    let word_at = |address: u64| {
        let read = image.read_mapped_bytes(address, 4).ok()?;
        Some(u32::from_le_bytes(read.bytes.as_slice().try_into().ok()?))
    };
    let mut tracker = AddressTracker::new(&word_at);
    let step_block = |tracker: &mut AddressTracker<'_>,
                      block: &Block,
                      uses: &mut dyn FnMut(u64, u64, u64, AddressUse)| {
        for instruction in &block.instructions {
            let start = instruction.address;
            tracker.step(
                instruction.bytes.as_slice(),
                start,
                thumb,
                instruction.thumb_it.is_some(),
                &mut |address, width, how| uses(start, address, width, how),
            );
        }
    };

    // What the registers hold where each block starts: the join of what
    // its predecessors end with. A register's set of values only grows and
    // holds a few, so each block is walked a bounded number of times; the
    // limit is far above that bound's use by code a compiler writes.
    let index_of: BTreeMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let mut has_predecessor = vec![false; graph.blocks.len()];
    for block in &graph.blocks {
        for successor in &block.successors {
            if let Some(&index) = index_of.get(successor) {
                has_predecessor[index] = true;
            }
        }
    }
    let mut at_start: Vec<Option<Registers>> = vec![None; graph.blocks.len()];
    let mut pending = BTreeSet::new();
    for (index, block) in graph.blocks.iter().enumerate() {
        if block.start == graph.entry || !has_predecessor[index] {
            at_start[index] = Some(UNKNOWN_REGISTERS);
            pending.insert(index);
        }
    }
    let mut walks_left = UNAPPLIED_WALKS_PER_BLOCK * graph.blocks.len() + 256;
    loop {
        let Some(index) = pending.pop_first() else {
            // Blocks only a cycle leads to that nothing above reaches.
            let Some(unreached) = at_start.iter().position(Option::is_none) else {
                break;
            };
            at_start[unreached] = Some(UNKNOWN_REGISTERS);
            pending.insert(unreached);
            continue;
        };
        if walks_left == 0 {
            return Some(format!(
                "{UNAPPLIED_RELOCATION_WARNING_PREFIX}relocations of this object were not \
                 applied, and the search for the sites this function loads or addresses \
                 reached its work limit over the function's {} blocks: any of its \
                 instructions may load or address the object's stored bytes, not a linked \
                 value",
                graph.blocks.len()
            ));
        }
        walks_left -= 1;
        let block = &graph.blocks[index];
        tracker.enter(
            at_start[index]
                .as_ref()
                .expect("a pending block has a start"),
        );
        step_block(&mut tracker, block, &mut |_, _, _, _| {});
        let at_end = *tracker.registers();
        for successor in &block.successors {
            let Some(&next) = index_of.get(successor) else {
                continue;
            };
            let changed = match &mut at_start[next] {
                Some(registers) => join_registers(registers, &at_end),
                empty => {
                    *empty = Some(at_end);
                    true
                }
            };
            if changed {
                pending.insert(next);
            }
        }
    }

    // Site -> (type, instruction, how the instruction reaches it). Of
    // several instructions the one that says most of the site names it.
    let mut sites: BTreeMap<u64, (u32, u64, UnappliedReach)> = BTreeMap::new();
    let mut reach = |site: u64, kind: u32, instruction: u64, how: UnappliedReach| {
        let reached = sites.entry(site).or_insert((kind, instruction, how));
        if how < reached.2 {
            *reached = (kind, instruction, how);
        }
    };
    // Sites near an address formed, which count when a load of the
    // function is not followed.
    let mut near = Vec::new();
    tracker.forget_unfollowed_loads();
    for (block, registers) in graph.blocks.iter().zip(&at_start) {
        for instruction in &block.instructions {
            let start = instruction.address;
            let end = start + u64::from(instruction.size);
            if let Some((site, kind)) = image.arm32_unapplied_relocation(start, end) {
                reach(site, kind, start, UnappliedReach::Held);
            }
        }
        tracker.enter(registers.as_ref().expect("every block has a start"));
        step_block(
            &mut tracker,
            block,
            &mut |instruction, address, width, how| {
                let end = address.saturating_add(width);
                match how {
                    AddressUse::Load => {
                        if let Some((site, kind)) = arm32_unapplied_site_in(image, address, end) {
                            reach(site, kind, instruction, UnappliedReach::Loaded);
                        }
                    }
                    AddressUse::Form => {
                        if let Some((site, kind)) = arm32_unapplied_site_in(image, address, end) {
                            reach(site, kind, instruction, UnappliedReach::Addressed);
                        } else if let Some((site, kind)) = image.arm32_unapplied_relocation(
                            address,
                            address.saturating_add(UNAPPLIED_NEAR_BYTES),
                        ) {
                            near.push((site, kind, instruction, site - address));
                        }
                    }
                    AddressUse::High => {
                        if let Some((site, kind)) = arm32_unapplied_site_in(image, address, end) {
                            reach(site, kind, instruction, UnappliedReach::UpperHalf);
                        }
                    }
                }
            },
        );
    }
    if tracker.has_unfollowed_load() {
        for (site, kind, instruction, above) in near {
            reach(site, kind, instruction, UnappliedReach::Near(above));
        }
    }
    if sites.is_empty() {
        return None;
    }
    let listed = sites
        .iter()
        .take(4)
        .map(|(site, &(kind, instruction, how))| {
            let name = arm32_relocation_text(kind);
            match how {
                UnappliedReach::Held => format!("{name} at 0x{site:x}"),
                UnappliedReach::Loaded => {
                    format!("{name} at 0x{site:x}, loaded by the instruction at 0x{instruction:x}")
                }
                UnappliedReach::Addressed => format!(
                    "{name} at 0x{site:x}, whose address the instruction at 0x{instruction:x} \
                     forms or loads as a word"
                ),
                UnappliedReach::Near(above) => format!(
                    "{name} at 0x{site:x}, {above} bytes above an address the instruction at \
                     0x{instruction:x} forms or loads as a word, in a function with loads \
                     through registers that are not followed"
                ),
                UnappliedReach::UpperHalf => format!(
                    "{name} at 0x{site:x}, in the 64 KiB the instruction at 0x{instruction:x} \
                     sets the upper half of an address to, over a lower half that is not \
                     followed"
                ),
            }
        })
        .collect::<Vec<_>>()
        .join("; ");
    Some(format!(
        "{UNAPPLIED_RELOCATION_WARNING_PREFIX}{} relocation sites of this function were not \
         applied by the object layout, so what is read there is the object's stored bytes (or \
         the marker or trap the layout wrote for a branch), not a linked target or address: \
         {listed}{}",
        sites.len(),
        if sites.len() > 4 { "; ..." } else { "" }
    ))
}

/// How a function reaches a relocation site that was not applied, the one
/// that says most first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum UnappliedReach {
    /// An instruction holds the site.
    Held,
    /// An instruction loads bytes of it.
    Loaded,
    /// An instruction forms an address inside it.
    Addressed,
    /// It begins this many bytes above an address formed.
    Near(u64),
    /// It lies where a `MOVT` over an unknown low half points.
    UpperHalf,
}

/// The bytes above an address a function forms in which a relocation site
/// is taken as within reach of the function's loads that are not followed.
const UNAPPLIED_NEAR_BYTES: u64 = 8;

/// Walks of a block, per block of the function, that the search for loads
/// of unapplied sites makes before it gives up. A walk follows a change in
/// what a register may hold where the block starts, and each of the 15
/// registers changes at most `MAX_VALUES + 2` times.
const UNAPPLIED_WALKS_PER_BLOCK: usize = 16;

fn arm32_relocation_text(kind: u32) -> String {
    crate::elf_rel::arm_relocation_name(kind)
        .map_or_else(|| format!("type {kind}"), |name| format!("{name} ({kind})"))
}

/// The bytes a relocation of type `kind` covers at its site: one and two
/// for `R_ARM_ABS8` and `R_ARM_ABS16`, a word for every other type (the
/// 16-bit Thumb branches are sites of code, which an instruction holds).
fn arm32_relocation_width(kind: u32) -> u64 {
    match kind {
        8 => 1,
        5 => 2,
        _ => 4,
    }
}

/// The first unapplied relocation site of which `start..end` holds a byte:
/// (address, type). A load into the middle of a site reads it too.
fn arm32_unapplied_site_in(image: &Image, start: u64, end: u64) -> Option<(u64, u32)> {
    let mut from = start.saturating_sub(3);
    while let Some((site, kind)) = image.arm32_unapplied_relocation(from, end) {
        if site + arm32_relocation_width(kind) > start {
            return Some((site, kind));
        }
        from = site + 1;
    }
    None
}

/// The backstop of [`arm32_unapplied_relocations`], which needs no
/// tracking of registers: in the layout of a relocatable ARM object with
/// unapplied sites, the sites that `graph` reads at an address the
/// decompiler's own values make a constant (what its text prints as
/// `*(uint32_t*)(g_1005c + 0x30)`, with the word the file holds at
/// `g_1005c`), whatever instructions formed it.
/// Any byte of a site counts. `None` for every other image, for a layout
/// that does not list its sites (every graph of it has the reason already),
/// for a graph that has the reason, and for one that reads no site so.
///
/// The graph is decompiled for this under the current profile and without
/// the image's names, which no address depends on.
fn arm32_unapplied_constant_reads(image: &Image, graph: &FunctionGraph) -> Option<String> {
    use crate::decompile::pipeline;
    if image.arm32_unapplied_relocations() != (true, false)
        || graph
            .warnings
            .iter()
            .any(|warning| warning.starts_with(UNAPPLIED_RELOCATION_WARNING_PREFIX))
    {
        return None;
    }
    let output = pipeline::run(graph, &pipeline::Context::current());
    let pipeline::SsaDocument::Pruned(ssa) = &output.ssa else {
        return None;
    };
    // Site -> (type, address read, bytes read).
    let mut sites: BTreeMap<u64, (u32, u64, u64)> = BTreeMap::new();
    // An address the function loads is a word of the file, as it is for
    // the register tracking.
    let stored = |address: u64, bytes: u16| {
        let read = image.read_mapped_bytes(address, usize::from(bytes)).ok()?;
        let mut word = [0; 16];
        word.get_mut(..read.bytes.len())?
            .copy_from_slice(read.bytes.as_slice());
        (read.bytes.len() == usize::from(bytes)).then(|| u128::from_le_bytes(word))
    };
    for (address, bytes) in ssa.function.constant_reads(&stored) {
        if let Some((site, kind)) =
            arm32_unapplied_site_in(image, address, address.saturating_add(bytes))
        {
            sites.entry(site).or_insert((kind, address, bytes));
        }
    }
    if sites.is_empty() {
        return None;
    }
    let listed = sites
        .iter()
        .take(4)
        .map(|(site, &(kind, address, bytes))| {
            format!(
                "{} at 0x{site:x}, of which the function reads {bytes} bytes at 0x{address:x}",
                arm32_relocation_text(kind)
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    Some(format!(
        "{UNAPPLIED_RELOCATION_WARNING_PREFIX}{} relocation sites that this function reads at \
         constant addresses were not applied by the object layout, so what is read there is \
         the object's stored bytes, not a linked target or address: {listed}{}",
        sites.len(),
        if sites.len() > 4 { "; ..." } else { "" }
    ))
}

/// A warning that is the reason a graph is partial, kept whatever else the
/// graph warns of: past [`MAX_WARNINGS`] it takes the place of the last
/// warning kept, and the note that warnings were omitted stays.
fn push_reason(warnings: &mut Vec<String>, message: String) {
    if warnings.len() < MAX_WARNINGS {
        warnings.push(message);
        return;
    }
    warnings.truncate(MAX_WARNINGS);
    warnings[MAX_WARNINGS - 1] = message;
    warnings.push("additional warnings omitted after limit".to_owned());
}

/// A warning the decompiler reads, kept whatever else the graph warns of:
/// in a graph that has every warning it keeps it takes the place of the
/// last one, or of the one before where the last is the reason the graph
/// is partial ([`push_reason`], which comes first), which stays: the two
/// never share a place.
fn push_kept(warnings: &mut Vec<String>, message: String) {
    if warnings.len() < MAX_WARNINGS {
        warnings.push(message);
        return;
    }
    let last = MAX_WARNINGS - 1;
    let place = if warnings[last].starts_with(UNAPPLIED_RELOCATION_WARNING_PREFIX) {
        last - 1
    } else {
        last
    };
    warnings[place] = message;
}

fn push_warning(warnings: &mut Vec<String>, message: String) {
    if warnings.len() < MAX_WARNINGS {
        warnings.push(message);
    } else if warnings.len() == MAX_WARNINGS {
        warnings.push("additional warnings omitted after limit".to_owned());
    }
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

/// The x86-64 graph of `bytes` placed at `base`, entered at `entry`, as an
/// ELF image's graph, with every jump followed (no tail jump cut). For tests
/// of stored and derived artifacts that need a real graph.
#[cfg(test)]
pub(crate) fn test_x64_graph(bytes: &[u8], base: u64, entry: u64) -> FunctionGraph {
    struct Bytes(Vec<u8>, u64);

    impl CodeSource for Bytes {
        fn is_executable_address(&self, address: u64) -> bool {
            address >= self.1 && address - self.1 < self.0.len() as u64
        }

        fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
            let offset = (address - self.1) as usize;
            Ok(self.0[offset..(offset + max_len).min(self.0.len())].to_vec())
        }
    }

    let mut graph = analyze_with_isa(
        &Bytes(bytes.to_vec(), base),
        entry,
        Limits {
            max_instructions: 64,
            max_blocks: 16,
        },
        InstructionSet::X86,
        None,
        None,
        AnalysisProfile::Direct,
    )
    .expect("the test bytes analyze");
    graph.format = "elf".to_owned();
    graph
}

#[cfg(test)]
mod proof_cache_tests {
    use super::*;
    use crate::strings::{fixtures, import_fixture};

    const LIMITS: Limits = Limits {
        max_instructions: 64,
        max_blocks: 16,
    };
    /// `_local_helper`: `bl _main; ret`, where `_main` (0x100000300) is
    /// `svc #0x80; brk #1`.
    const CALLER: u64 = 0x1_0000_0308;

    /// ELF AArch64 v133 ends the path at `svc #0` without a proof. Under
    /// v180 the same callee continues to a fatal trap. A historical sweep
    /// and a new one may share an image and ask in either order.
    #[test]
    fn elf_syscall_proofs_follow_the_profile_in_either_order() {
        let code: Vec<_> = [
            0xd400_0001_u32, // svc #0
            0xd420_0020,     // brk #1
            0x97ff_fffe,     // bl 0x1000
            0xd65f_03c0,     // ret
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        let mut bytes = fixtures::elf64_code(&code);
        bytes[18..20].copy_from_slice(&183_u16.to_le_bytes());
        for order in [[false, true, false], [true, false, true]] {
            let root = fixtures::Scratch::new("elf-syscall-proof-cache");
            let binary_id = import_fixture(&root.0, &bytes);
            let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
            let image = Image::open(&snapshot).unwrap();
            for current in order {
                let profile = if current {
                    AnalysisProfile::Current
                } else {
                    AnalysisProfile::PreLinuxSyscalls
                };
                let graph =
                    analyze_function_with_profile(&image, 0x1008, LIMITS, profile, None).unwrap();
                assert_eq!(
                    graph.instruction_count,
                    if current { 1 } else { 2 },
                    "current={current} {order:?} {:?}",
                    graph.warnings,
                );
                let _scope = linux_syscalls::enter(current, current);
                let isa = InstructionSet::Aarch64;
                assert_eq!(
                    noreturn_closure::proof(&image, 0x1000, isa).is_some(),
                    current
                );
                assert_eq!(proves_no_return(&image, 0x1000, isa, 0).is_some(), current);
            }
        }
    }

    /// The Mach-O fixture as a thin arm64 image with the code above.
    fn image_bytes() -> Vec<u8> {
        let mut bytes = fixtures::macho64();
        bytes[4..8].copy_from_slice(&0x0100_000c_u32.to_le_bytes()); // CPU_TYPE_ARM64
        bytes[8..12].copy_from_slice(&0_u32.to_le_bytes()); // CPU_SUBTYPE_ARM64_ALL
        for (index, word) in [0xd400_1001_u32, 0xd420_0020, 0x97ff_fffe, 0xd65f_03c0]
            .into_iter()
            .enumerate()
        {
            bytes[0x300 + index * 4..0x304 + index * 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    fn with_image<T>(name: &str, test: impl FnOnce(&Image) -> T) -> T {
        let root = fixtures::Scratch::new(name);
        let binary_id = import_fixture(&root.0, &image_bytes());
        let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
        let image = Image::open(&snapshot).unwrap();
        test(&image)
    }

    /// What the caller's graph says about its call, which the bounded
    /// proof of `_main` decides.
    fn caller(image: &Image, profile: AnalysisProfile) -> (AnalysisStatus, Vec<String>, usize) {
        let graph = analyze_function_with_profile(image, CALLER, LIMITS, profile, None).unwrap();
        (graph.status, graph.warnings, graph.instruction_count)
    }

    /// Under `PreDarwinSyscalls` (sweeps v148 and v149) a `svc #0x80` ends
    /// its path as a trap, which proves nothing, so the call to `_main`
    /// returns; under `PreMachoNoreturn` (sweeps v152 and v153, which still
    /// use the bounded proof) the call continues to `brk #1`, so `_main` is
    /// proven not to return. One image analysed under both, in either
    /// order, answers each as a fresh image does.
    #[test]
    fn one_image_answers_each_profile_as_a_fresh_image_does() {
        let profiles = [
            AnalysisProfile::PreDarwinSyscalls,
            AnalysisProfile::PreMachoNoreturn,
        ];
        let fresh: Vec<_> = profiles
            .iter()
            .map(|&profile| with_image("proof-cache-fresh", |image| caller(image, profile)))
            .collect();
        assert_ne!(fresh[0], fresh[1], "the profiles must disagree here");
        let noreturn = |answer: &(AnalysisStatus, Vec<String>, usize)| {
            answer
                .1
                .iter()
                .any(|warning| warning.starts_with("noreturn: "))
        };
        assert!(!noreturn(&fresh[0]), "{:?}", fresh[0]);
        assert!(noreturn(&fresh[1]), "{:?}", fresh[1]);
        for order in [[0, 1, 0, 1], [1, 0, 1, 0]] {
            with_image("proof-cache-shared", |image| {
                for index in order {
                    assert_eq!(caller(image, profiles[index]), fresh[index], "{order:?}");
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The graph of A64 `words` from 0x1000, analyzed as an ELF AArch64
    /// function under `Current` with system calls continuing (`active`,
    /// sweep v180) or ending their path (every earlier profile), and with
    /// the system call numbers read as Linux's or not.
    fn linux_graph(words: &[u32], active: bool, linux_numbers: bool) -> FunctionGraph {
        struct Words(Vec<u8>);

        impl CodeSource for Words {
            fn is_executable_address(&self, address: u64) -> bool {
                (0x1000..0x1000 + self.0.len() as u64).contains(&address)
            }

            fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
                let offset = (address - 0x1000) as usize;
                Ok(self.0[offset..(offset + max_len).min(self.0.len())].to_vec())
            }
        }

        let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let _scope = linux_syscalls::enter(active, linux_numbers);
        analyze_with_isa(
            &Words(bytes),
            0x1000,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            InstructionSet::Aarch64,
            None,
            None,
            AnalysisProfile::Current,
        )
        .expect("the test words analyze")
    }

    fn linux_record(graph: &FunctionGraph, address: u64) -> Option<&InstructionRecord> {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == address)
    }

    const SVC_0: u32 = 0xd400_0001;
    const A64_RET: u32 = 0xd65f_03c0;
    /// `cbnz x0` to 0x10 bytes ahead.
    const CBNZ_X0_16: u32 = 0xb500_0080;
    const MOV_X0_0: u32 = 0xd280_0000;
    /// `mov x8, #270`, the number the issue's wrapper passes.
    const MOV_X8_270: u32 = 0xd280_21c8;
    const MOV_X8_63: u32 = 0xd280_07e8;
    const MOV_X8_93: u32 = 0xd280_0ba8;
    const MOV_W8_93: u32 = 0x5280_0ba8;
    const MOV_X8_94: u32 = 0xd280_0bc8;
    const MOV_W8_94: u32 = 0x5280_0bc8;
    const MOV_X8_139: u32 = 0xd280_1168;

    /// Issue #69: a stripped Android function stopped at its first `svc`,
    /// `__svc_0x0(...); __unknown_continuation();`.
    #[test]
    fn linux_system_calls_continue_after_the_svc() {
        // mov x8, #270; svc #0; cbnz x0, fail; mov x8, #63; svc #0; ret;
        // fail: mov w8, #94; svc #0.
        let words = [
            MOV_X8_270, SVC_0, CBNZ_X0_16, MOV_X8_63, SVC_0, A64_RET, MOV_W8_94, SVC_0,
        ];
        let before = linux_graph(&words, false, true);
        assert_eq!(before.status, AnalysisStatus::Partial);
        assert_eq!(before.warnings, ["interrupt or exception at 0x1004"]);
        assert_eq!(&*linux_record(&before, 0x1004).unwrap().flow, "trap");
        assert!(linux_record(&before, 0x1008).is_none());

        let after = linux_graph(&words, true, true);
        assert_eq!(
            after.status,
            AnalysisStatus::Complete,
            "{:?}",
            after.warnings
        );
        assert_eq!(
            after.warnings,
            [format!(
                "{LINUX_EXIT_WARNING_PREFIX}0x101c: X8 is 94, exit_group, which does not return"
            )]
        );
        for (address, flow, next) in [
            (0x1004, "next", &[0x1008][..]),
            (0x1010, "next", &[0x1014]),
            (0x101c, "trap", &[]),
        ] {
            let svc = linux_record(&after, address).unwrap();
            assert_eq!(&*svc.flow, flow, "{address:#x}");
            assert_eq!(svc.successors.as_slice(), next, "{address:#x}");
        }
        for address in (0x1000..0x1020).step_by(4) {
            assert!(linux_record(&after, address).is_some(), "{address:#x}");
        }
        // Every instruction of the earlier graph is still there.
        for block in &before.blocks {
            for instruction in &block.instructions {
                assert!(linux_record(&after, instruction.address).is_some());
            }
        }
        // A number the code computes (the svc first on its path) returns.
        let unknown = linux_graph(&[SVC_0, A64_RET], true, true);
        assert_eq!(unknown.status, AnalysisStatus::Complete);
        assert!(linux_record(&unknown, 0x1004).is_some());
    }

    #[test]
    fn linux_exit_calls_end_their_path_without_making_the_graph_partial() {
        for (mov, number, name) in [
            (MOV_X8_93, 93, "exit"),
            (MOV_W8_93, 93, "exit"),
            (MOV_X8_94, 94, "exit_group"),
            (MOV_W8_94, 94, "exit_group"),
            (MOV_X8_139, 139, "rt_sigreturn"),
        ] {
            let words = [mov, SVC_0, MOV_X0_0, A64_RET];
            let graph = linux_graph(&words, true, true);
            assert_eq!(graph.status, AnalysisStatus::Complete);
            assert_eq!(
                graph.warnings,
                [format!(
                    "{LINUX_EXIT_WARNING_PREFIX}0x1004: X8 is {number}, {name}, which does not return"
                )]
            );
            let svc = linux_record(&graph, 0x1004).unwrap();
            assert_eq!(&*svc.flow, "trap");
            assert!(svc.successors.is_empty());
            assert!(linux_record(&graph, 0x1008).is_none());
            // An image whose numbers are not Linux's (a FreeBSD OSABI)
            // continues: 93 is another call there.
            let other = linux_graph(&words, true, false);
            assert_eq!(other.status, AnalysisStatus::Complete);
            assert!(other.warnings.is_empty(), "{:?}", other.warnings);
            assert_eq!(&*linux_record(&other, 0x1004).unwrap().flow, "next");
            assert!(linux_record(&other, 0x100c).is_some());
        }
        // An svc other than #0 stays a trap.
        let other = linux_graph(&[MOV_X8_63, 0xd400_0021, A64_RET], true, true);
        assert_eq!(other.status, AnalysisStatus::Partial);
        assert_eq!(other.warnings, ["interrupt or exception at 0x1004"]);
        // musl's `_Exit`: mov x8, #94; mov x0, x1; svc #0; mov x0, x1;
        // mov x8, #93; svc #0. An instruction that writes another register
        // is read past.
        let musl = linux_graph(
            &[MOV_X8_94, 0xaa01_03e0, SVC_0, 0xaa01_03e0, MOV_X8_93, SVC_0],
            true,
            true,
        );
        assert_eq!(musl.status, AnalysisStatus::Complete);
        assert_eq!(
            musl.warnings,
            [format!(
                "{LINUX_EXIT_WARNING_PREFIX}0x1008: X8 is 94, exit_group, which does not return"
            )]
        );
        assert!(linux_record(&musl, 0x100c).is_none());
        // One that may write X8, here a load, is not: the number is not
        // known, and the call returns.
        for between in [0xf940_03e0, 0xf940_03e8, 0xf280_0008, 0xaa01_03e8] {
            // ldr x0, [sp]; ldr x8, [sp]; movk x8, #0; mov x8, x1.
            let apart = linux_graph(&[MOV_X8_93, between, SVC_0, A64_RET], true, true);
            assert!(
                apart.warnings.is_empty(),
                "{between:#x}: {:?}",
                apart.warnings
            );
            assert_eq!(&*linux_record(&apart, 0x1008).unwrap().flow, "next");
        }
    }

    #[test]
    fn linux_exit_numbers_do_not_cross_a_call_or_conditional_branch() {
        for between in [
            0x9400_0003, // bl 0x1010
            0x5400_0060, // b.eq 0x1010
        ] {
            let words = [MOV_X8_93, between, SVC_0, A64_RET, A64_RET];
            assert_eq!(linux_syscalls::x8_number(&words[..2]), None);
            let graph = linux_graph(&words, true, true);
            let svc = linux_record(&graph, 0x1008).unwrap();
            assert_eq!(&*svc.flow, "next", "{between:#x}");
            assert_eq!(svc.successors.as_slice(), [0x100c]);
            assert!(linux_record(&graph, 0x100c).is_some());
            assert!(
                !graph
                    .warnings
                    .iter()
                    .any(|warning| warning.starts_with(LINUX_EXIT_WARNING_PREFIX))
            );
        }
    }

    /// An `exit` call a branch also reaches directly, or past the MOVZ that
    /// sets X8: X8 is known only on the path that falls through from the
    /// MOVZ, so the graph says so and is partial, or the svc was first
    /// decoded from the branch and continues.
    #[test]
    fn a_linux_exit_call_that_is_a_branch_target_is_not_trusted_silently() {
        // cbz x0, svc; mov x8, #93; svc #0; ret, and cbz x0, 0x1008;
        // mov x8, #93; mov x0, #0; svc #0; ret.
        for (words, svc, setter) in [
            (
                &[0xb400_0040, MOV_X8_93, SVC_0, A64_RET][..],
                0x1008,
                0x1004,
            ),
            (
                &[0xb400_0040, MOV_X8_93, MOV_X0_0, SVC_0, A64_RET],
                0x100c,
                0x1004,
            ),
        ] {
            let graph = linux_graph(words, true, true);
            let record = linux_record(&graph, svc).unwrap();
            if &*record.flow == "trap" {
                assert_eq!(graph.status, AnalysisStatus::Partial);
                let expected = format!(
                    "system call at 0x{svc:x} is reached by a branch after X8 is set at 0x{setter:x}, so X8 is not known on every path"
                );
                assert!(graph.warnings.contains(&expected), "{:?}", graph.warnings);
            } else {
                assert_eq!(&*record.flow, "next");
                assert!(linux_record(&graph, svc + 4).is_some());
            }
        }
    }

    #[test]
    fn x8_constants_are_read_from_movz_only() {
        use linux_syscalls::{noreturn_name, x8_constant};
        assert_eq!(x8_constant(MOV_X8_93), Some(93));
        assert_eq!(x8_constant(MOV_W8_93), Some(93));
        assert_eq!(x8_constant(MOV_X8_270), Some(270));
        assert_eq!(x8_constant(0xd2a0_0ba8), Some(0x5d_0000)); // mov x8, #0x5d0000
        assert_eq!(x8_constant(0x52a0_0ba8), Some(0x5d_0000)); // mov w8, #0x5d0000
        assert_eq!(x8_constant(0x9280_0b88), None); // mov x8, #-93 (MOVN)
        assert_eq!(x8_constant(0xf280_0ba8), None); // movk x8, #93
        assert_eq!(x8_constant(0xd280_0ba9), None); // mov x9, #93
        use linux_syscalls::{keeps_x8, x8_number};
        assert_eq!(x8_number(&[MOV_X8_94, 0xaa01_03e0]), Some((94, 2)));
        assert_eq!(x8_number(&[MOV_X8_93]), Some((93, 1)));
        assert_eq!(x8_number(&[MOV_X8_93, 0xf940_03e0]), None);
        assert_eq!(x8_number(&[MOV_X0_0]), None);
        assert_eq!(x8_number(&[]), None);
        for word in [
            0xd503_201f, // nop
            0xaa01_03e0, // mov x0, x1
            0xd280_0000, // mov x0, #0
            0x9100_83e0, // add x0, sp, #0x20
            0xb900_2a61, // str w1, [x19, #0x28]
            0xa903_7fff, // stp xzr, xzr, [sp, #0x30]
            0xd53b_d040, // mrs x0, tpidr_el0
            0x320f_83e2, // mov w2, #0x20002 (orr)
        ] {
            assert!(keeps_x8(word), "{word:#x}");
        }
        for word in [
            0xaa01_03e8, // mov x8, x1
            0xf940_03e0, // ldr x0, [sp]
            0xf280_0ba8, // movk x8, #93
            0x9100_83e8, // add x8, sp, #0x20
            0xd53b_d048, // mrs x8, tpidr_el0
            0x9400_0010, // bl
            0xa9bf_7bfd, // stp x29, x30, [sp, #-16]! (writeback)
            0xd400_0001, // svc #0
        ] {
            assert!(!keeps_x8(word), "{word:#x}");
        }
        assert_eq!(noreturn_name(93), Some("exit"));
        assert_eq!(noreturn_name(94), Some("exit_group"));
        assert_eq!(noreturn_name(139), Some("rt_sigreturn"));
        assert_eq!(noreturn_name(270), None);
        assert_eq!(noreturn_name(63), None);
    }

    /// The graph of A64 `words` from 0x1000, analyzed as a Mach-O arm64
    /// function under `Current` with Darwin system calls continuing
    /// (`active`, sweep v150) or ending their path (every earlier profile).
    fn darwin_graph(words: &[u32], active: bool) -> FunctionGraph {
        struct Words(Vec<u8>);

        impl CodeSource for Words {
            fn is_executable_address(&self, address: u64) -> bool {
                (0x1000..0x1000 + self.0.len() as u64).contains(&address)
            }

            fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
                let offset = (address - 0x1000) as usize;
                Ok(self.0[offset..(offset + max_len).min(self.0.len())].to_vec())
            }
        }

        let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let _scope = darwin_syscalls::enter(active);
        analyze_with_isa(
            &Words(bytes),
            0x1000,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            InstructionSet::Aarch64,
            None,
            None,
            AnalysisProfile::Current,
        )
        .expect("the test words analyze")
    }

    fn record(graph: &FunctionGraph, address: u64) -> Option<&InstructionRecord> {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == address)
    }

    const SVC_0X80: u32 = 0xd400_1001;
    const RET: u32 = 0xd65f_03c0;
    /// `b.lo` to 8 bytes ahead: Libsyscall's test of the carry flag.
    const B_LO_8: u32 = 0x5400_0043;

    #[test]
    fn darwin_system_calls_continue_after_the_svc() {
        // close: mov x16, #6; svc #0x80; b.lo ret; mov x0, #0; ret.
        let words = [0xd280_00d0, SVC_0X80, B_LO_8, MOV_X0_0, RET];
        let before = darwin_graph(&words, false);
        assert_eq!(before.status, AnalysisStatus::Partial);
        assert_eq!(before.warnings, ["interrupt or exception at 0x1004"]);
        assert_eq!(&*record(&before, 0x1004).unwrap().flow, "trap");
        assert!(record(&before, 0x1008).is_none());

        let after = darwin_graph(&words, true);
        assert_eq!(
            after.status,
            AnalysisStatus::Complete,
            "{:?}",
            after.warnings
        );
        assert!(after.warnings.is_empty(), "{:?}", after.warnings);
        let svc = record(&after, 0x1004).unwrap();
        assert_eq!(&*svc.flow, "next");
        assert_eq!(svc.successors.as_slice(), [0x1008]);
        // Both outcomes of the carry test are reached.
        for address in [0x1008, 0x100c, 0x1010] {
            assert!(record(&after, address).is_some(), "{address:#x}");
        }
        // Every instruction of the earlier graph is still there.
        for block in &before.blocks {
            for instruction in &block.instructions {
                assert!(record(&after, instruction.address).is_some());
            }
        }

        // A Mach trap (mov x16, #-10: MOVN) and an unknown number (the svc
        // first on its path) return too.
        let trap = darwin_graph(&[0x9280_0130, SVC_0X80, RET], true);
        assert_eq!(trap.status, AnalysisStatus::Complete);
        assert!(record(&trap, 0x1008).is_some());
        let unknown = darwin_graph(&[SVC_0X80, RET], true);
        assert_eq!(unknown.status, AnalysisStatus::Complete);
        assert!(record(&unknown, 0x1004).is_some());
    }

    #[test]
    fn a_darwin_exit_call_ends_its_path_without_making_the_graph_partial() {
        // __exit: mov x16, #1 (or mov w16, #1); svc #0x80; b.lo ...; ret.
        for mov in [0xd280_0030, 0x5280_0030] {
            let graph = darwin_graph(&[mov, SVC_0X80, B_LO_8, MOV_X0_0, RET], true);
            assert_eq!(graph.status, AnalysisStatus::Complete);
            assert_eq!(
                graph.warnings,
                [format!(
                    "{DARWIN_EXIT_WARNING_PREFIX}0x1004: X16 is 1, exit, which does not return"
                )]
            );
            let svc = record(&graph, 0x1004).unwrap();
            assert_eq!(&*svc.flow, "trap");
            assert!(svc.successors.is_empty());
            assert!(record(&graph, 0x1008).is_none());
        }
        // An svc other than #0x80 stays a trap.
        let other = darwin_graph(&[0xd280_00d0, 0xd400_0001, RET], true);
        assert_eq!(other.status, AnalysisStatus::Partial);
        assert_eq!(other.warnings, ["interrupt or exception at 0x1004"]);
        // A number set two instructions before is not read: X16 counts only
        // when the instruction right before the svc sets it.
        let apart = darwin_graph(&[0xd280_0030, MOV_X0_0, SVC_0X80, RET], true);
        assert!(record(&apart, 0x100c).is_some());
        assert!(apart.warnings.is_empty());
    }

    /// An `exit` call a branch also reaches directly: X16 is known only on
    /// the path that falls into it, so the graph says so and is partial,
    /// or the svc was first decoded from the branch and continues.
    #[test]
    fn an_exit_call_that_is_a_branch_target_is_not_trusted_silently() {
        // cbz x0, svc; mov x16, #1; svc #0x80; ret.
        let graph = darwin_graph(&[0xb400_0040, 0xd280_0030, SVC_0X80, RET], true);
        let svc = record(&graph, 0x1008).unwrap();
        if &*svc.flow == "trap" {
            assert_eq!(graph.status, AnalysisStatus::Partial);
            assert!(graph.warnings.iter().any(|warning| warning
                == "system call at 0x1008 is a branch target, so X16 is not known on every path"));
        } else {
            assert_eq!(&*svc.flow, "next");
            assert!(record(&graph, 0x100c).is_some());
        }
    }

    #[test]
    fn x16_constants_are_read_from_movz_only() {
        use darwin_syscalls::x16_constant;
        assert_eq!(x16_constant(0xd280_0030), Some(1)); // mov x16, #1
        assert_eq!(x16_constant(0x5280_0030), Some(1)); // mov w16, #1
        assert_eq!(x16_constant(0xd280_00d0), Some(6)); // mov x16, #6
        assert_eq!(x16_constant(0xd2b0_0010), Some(0x8000_0000)); // mov x16, #0x80000000
        assert_eq!(x16_constant(0x9280_0130), None); // mov x16, #-10 (MOVN)
        assert_eq!(x16_constant(0xd280_0031), None); // mov x17, #1
        assert_eq!(x16_constant(0xf280_0030), None); // movk x16, #1
        assert_eq!(x16_constant(0xd280_0020), None); // mov x0, #1
    }

    #[test]
    fn callee_words_match_the_character_split() {
        let check = |text: &str| {
            let prior = text
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|word| !word.is_empty())
                .map(str::as_bytes);
            assert!(callee_words(text).eq(prior), "{text:?}");
        };
        for ch in (0..=127u8)
            .map(char::from)
            .chain(['é', '字', '💡', '\u{301}'])
        {
            check(&format!("{ch}rcx{ch}x18{ch}{ch}rdx{ch}w28{ch}"));
        }
        for text in [
            "",
            "_é…",
            "mov r8d, [rax+rcx*8]",
            "RAX_r8dX_x1_hi_w08",
            "ｒax、r８b x１２ r\u{430}x",
            "r8éx0💡rdx字w28",
        ] {
            check(text);
        }
    }

    /// A GameCube DOL whose one text section at 0x80003100 holds `words`.
    fn dol_with_text(words: &[(u32, u32)]) -> Image {
        let mut file = vec![0_u8; 0x200];
        let put = |buf: &mut [u8], offset: usize, word: u32| {
            buf[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
        };
        for (offset, word) in [
            (0x00, 0x100),
            (0x48, 0x8000_3100),
            (0x90, 0x100),
            (0xe0, 0x8000_3100),
        ] {
            put(&mut file, offset, word);
        }
        for &(address, word) in words {
            put(&mut file, 0x100 + (address - 0x8000_3100) as usize, word);
        }
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "zword-analysis-dol-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, file).unwrap();
        let image = Image::open(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        image
    }

    #[test]
    fn a_powerpc_b_with_the_entry_stack_to_a_frame_or_after_a_pop_is_a_tail_jump() {
        const LIMITS: Limits = Limits {
            max_instructions: 256,
            max_blocks: 64,
        };
        let holds = |graph: &FunctionGraph, address: u64| {
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .any(|record| record.address == address)
        };
        let tail = |graph: &FunctionGraph| {
            graph
                .warnings
                .iter()
                .any(|warning| warning.starts_with(TAIL_JUMP_WARNING_PREFIX))
        };
        // Pops its frame, then `b` to a function that opens one.
        let image = dol_with_text(&[
            (0x8000_3100, 0x9421_fff0), // stwu r1, -16(r1)
            (0x8000_3104, 0x3821_0010), // addi r1, r1, 16
            (0x8000_3108, 0x4800_0018), // b 0x80003120
            (0x8000_3120, 0x7c08_02a6), // mflr r0
            (0x8000_3124, 0x7c08_03a6), // mtlr r0
            (0x8000_3128, 0x4e80_0020), // blr
        ]);
        let graph = analyze_function(&image, 0x8000_3100, LIMITS).unwrap();
        assert!(tail(&graph));
        assert!(!holds(&graph, 0x8000_3120));
        // With the frame still allocated, the `b` reaches this function's
        // own epilogue: followed, not cut.
        let image = dol_with_text(&[
            (0x8000_3100, 0x9421_fff0), // stwu r1, -16(r1)
            (0x8000_3104, 0x4800_001c), // b 0x80003120
            (0x8000_3120, 0x3821_0010), // addi r1, r1, 16
            (0x8000_3124, 0x4e80_0020), // blr
        ]);
        let graph = analyze_function(&image, 0x8000_3100, LIMITS).unwrap();
        assert!(!tail(&graph));
        assert!(holds(&graph, 0x8000_3124));
        // A leaf's `b` to a label that opens no frame is followed too.
        let image = dol_with_text(&[
            (0x8000_3100, 0x2c03_0000), // cmpwi r3, 0
            (0x8000_3104, 0x4800_001c), // b 0x80003120
            (0x8000_3120, 0x3860_0001), // li r3, 1
            (0x8000_3124, 0x4e80_0020), // blr
        ]);
        let graph = analyze_function(&image, 0x8000_3100, LIMITS).unwrap();
        assert!(!tail(&graph));
        assert!(holds(&graph, 0x8000_3124));
    }

    #[test]
    fn gekko_instruction_text_names_paired_single_instructions() {
        // The text an `InstructionRecord` stores comes from the stream
        // decoder; on Gekko the paired-single words are not other opcodes.
        let words = [
            (0xe023_0008_u32, "psq_l"),
            (0x1022_182a, "ps_add"),
            (0xf023_0008, "psq_st"),
        ];
        let bytes: Vec<u8> = words.iter().flat_map(|(w, _)| w.to_be_bytes()).collect();
        let mut decoder = InstructionDecoder::new(
            InstructionSet::Power(crate::power::Variant::Ppc32Gekko),
            &bytes,
            0x8000_3100,
        );
        let mut formatter = None;
        for (word, mnemonic) in words {
            let text = decoder.decode().text(&mut formatter);
            assert!(
                text.starts_with(&format!("{mnemonic} ")),
                "0x{word:08x} printed as {text:?}"
            );
        }
        // Plain 32-bit PowerPC does not know them.
        let mut decoder = InstructionDecoder::new(
            InstructionSet::Power(crate::power::Variant::Ppc32),
            &bytes,
            0x8000_3100,
        );
        assert!(!decoder.decode().text(&mut formatter).starts_with("psq_l"));
    }

    #[test]
    fn r5900_table_settling_keeps_tables_that_survive_their_own_graph() {
        // Graph "generation" counts rebuilds; every table stays valid.
        let (tables, graph) = settle_r5900_tables(
            vec![1_u64, 2, 3],
            0_u32,
            |_| vec![1, 2, 3],
            |table| *table,
            |_| Ok::<_, ()>(99),
        )
        .unwrap();
        assert_eq!((tables, graph), (vec![1, 2, 3], 0));

        // One table drops once, then the rest settle on the rebuilt graph.
        let (tables, graph) = settle_r5900_tables(
            vec![1_u64, 2, 3],
            0_u32,
            |_| vec![1, 3],
            |table| *table,
            |tables| Ok::<_, ()>(tables.len() as u32),
        )
        .unwrap();
        assert_eq!((tables, graph), (vec![1, 3], 2));
    }

    #[test]
    fn r5900_table_settling_drops_every_table_when_the_cap_is_hit() {
        use std::cell::Cell;
        // Each rebuilt graph drops exactly one more table, so 16 rounds
        // cannot settle 40 tables. The final check still drops one, so no
        // table may survive and the graph is rebuilt without tables.
        let rebuilds = Cell::new(0_u32);
        let (tables, graph) = settle_r5900_tables(
            (0..40_u64).collect(),
            40_usize,
            |graph| (0..*graph as u64 - 1).collect(),
            |table| *table,
            |tables| {
                rebuilds.set(rebuilds.get() + 1);
                Ok::<_, ()>(tables.len())
            },
        )
        .unwrap();
        assert!(tables.is_empty());
        assert_eq!(graph, 0);
        assert_eq!(rebuilds.get(), R5900_TABLE_SETTLE_ROUNDS as u32 + 1);

        // If the final check on the last rebuilt graph drops nothing, the
        // tables are verified and kept.
        let (tables, graph) = settle_r5900_tables(
            (0..40_u64).collect(),
            40_usize,
            |graph| {
                let keep = (*graph as u64).max(40 - R5900_TABLE_SETTLE_ROUNDS as u64);
                (0..keep
                    .saturating_sub(1)
                    .max(40 - R5900_TABLE_SETTLE_ROUNDS as u64))
                    .collect()
            },
            |table| *table,
            |tables| Ok::<_, ()>(tables.len()),
        )
        .unwrap();
        assert_eq!(tables.len(), 40 - R5900_TABLE_SETTLE_ROUNDS);
        assert_eq!(graph, 40 - R5900_TABLE_SETTLE_ROUNDS);
    }

    #[test]
    fn x86_callee_registers_match_the_text_names() {
        let aliases: Vec<_> = X86_CALLEE_REGISTERS
            .iter()
            .map(|root| crate::callee_effects::text_names(root))
            .collect();
        let mut words: Vec<String> = [
            "", "flags", "rsp", "rip", "eax", "ax", "al", "ah", "ebx", "bl", "ebp", "bpl", "spl",
            "esi", "si", "sil", "edi", "di", "dil", "ecx", "cx", "cl", "ch", "edx", "dx", "dl",
            "dh", "mov", "qword", "ptr", "RAX", "Rcx", "r", "rd", "r8l", "r16", "r7", "r08",
            "xmm0", "rcxd", "cxx", "ｒax", "bx", "bh", "bp", "r８b",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        for root in X86_CALLEE_REGISTERS {
            for suffix in ["", "d", "w", "b", "l", "h", "x", "dd", "0"] {
                words.push(format!("{root}{suffix}"));
                words.push(format!("e{}{suffix}", &root[1..]));
                words.push(format!("{}{suffix}", &root[1..]));
            }
        }
        for word in words {
            let prior = aliases.iter().position(|names| names.contains(&word));
            assert_eq!(x86_callee_register(word.as_bytes()), prior, "{word:?}");
        }
        // Every name of every register is found, under the first register
        // that lists it.
        for names in &aliases {
            for name in names {
                let first = aliases.iter().position(|names| names.contains(name));
                assert_eq!(x86_callee_register(name.as_bytes()), first, "{name:?}");
                // A longer word containing an alias may itself name a
                // register. Compare every one-byte extension to the lists.
                for ch in (0..=127u8)
                    .filter(u8::is_ascii_alphanumeric)
                    .map(char::from)
                {
                    for word in [format!("{ch}{name}"), format!("{name}{ch}")] {
                        let prior = aliases.iter().position(|names| names.contains(&word));
                        assert_eq!(x86_callee_register(word.as_bytes()), prior, "{word:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn aarch64_callee_registers_match_the_existing_aliases() {
        let aliases: Vec<_> = (0..29)
            .map(|root| crate::callee_effects::text_names(&format!("x{root}")))
            .collect();
        let mut words: Vec<_> = [
            "", "flags", "nzcv", "sp", "lr", "fp", "xzr", "wzr", "x+1", "w-1", "x1_hi", "x１２",
            "x123", "ax1",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        for index in 0..100 {
            for prefix in ['x', 'w', 'X', 'W', 's', 'r'] {
                words.push(format!("{prefix}{index}"));
                words.push(format!("{prefix}{index:02}"));
            }
        }
        for word in words {
            let prior = aliases
                .iter()
                .position(|names| names.contains(&word))
                .map(|register| register as u32);
            assert_eq!(aarch64_callee_register(word.as_bytes()), prior, "{word:?}");
        }
    }

    struct TestCode(Vec<u8>);

    impl CodeSource for TestCode {
        fn is_executable_address(&self, address: u64) -> bool {
            address >= 0x1000 && (address - 0x1000) < self.0.len() as u64
        }

        fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
            let offset = (address - 0x1000) as usize;
            Ok(self.0[offset..(offset + max_len).min(self.0.len())].to_vec())
        }
    }

    #[test]
    fn macho_armv7_preserves_external_blx_target_without_lifting_a_callee_abi() -> Result<()> {
        use crate::ir::{ControlTarget, Effect, LiftStatus, lift_function_for_schema};

        // Thumb BLX 0x1008; bx lr. The ARM-state destination is outside
        // the proven Thumb entry window, despite real backing bytes.
        let code = TestCode(vec![
            0x00, 0xf0, 0x02, 0xe8, 0x70, 0x47, 0, 0, 0x1e, 0xff, 0x2f, 0xe1,
        ]);
        let graph = analyze_macho_armv7_entry(&code, (0x1000, 0x1006), NORETURN_PROOF_LIMITS)?;
        assert_eq!(graph.schema_version, MACHO_ARMV7_THUMB_SCHEMA);
        assert_eq!(graph.arm_mode, Some(ArmMode::Thumb));
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.call_targets, [0x1008]);
        let instructions = &graph.blocks[0].instructions;
        assert_eq!(instructions.len(), 2);
        assert_eq!(instructions[0].bytes, "00f002e8");
        assert_eq!(instructions[0].flow, "call");
        assert_eq!(instructions[0].successors[..], [0x1004]);
        assert_eq!(instructions[1].address, 0x1004);
        assert_eq!(instructions[1].flow, "return");

        let ir = lift_function_for_schema(&graph, crate::ir::NATIVE_IR_SCHEMA_VERSION);
        let call = &ir.blocks[0].instructions[0];
        assert_eq!(call.status, LiftStatus::Partial);
        assert!(call.effects.iter().any(|effect| matches!(
            effect,
            Effect::Call {
                target: ControlTarget::Direct { address: 0x1008 }
            }
        )));
        assert!(
            call.effects.iter().any(
                |effect| matches!(effect, Effect::Opaque { reason } if reason.contains("ABI"))
            )
        );
        assert!(
            call.effects
                .iter()
                .all(|effect| !matches!(effect, Effect::AbiCall { .. }))
        );
        let unmarked = FunctionGraph {
            schema_version: 2,
            ..graph
        };
        let ir = lift_function_for_schema(&unmarked, crate::ir::NATIVE_IR_SCHEMA_VERSION);
        assert_eq!(ir.blocks[0].instructions[0].status, LiftStatus::Opaque);
        Ok(())
    }

    #[test]
    fn macho_armv7_does_not_enqueue_or_decode_beyond_the_entry_window() -> Result<()> {
        // beq 0x1004, the exclusive bound; bx lr in the local fallthrough.
        let code = TestCode(vec![0x00, 0xd0, 0x70, 0x47, 0x70, 0x47]);
        let graph = analyze_macho_armv7_entry(
            &code,
            (0x1000, 0x1004),
            Limits {
                max_instructions: 8,
                max_blocks: 2,
            },
        )?;
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(
            graph
                .blocks
                .iter()
                .map(|block| block.start)
                .collect::<Vec<_>>(),
            [0x1000, 0x1002]
        );
        assert!(graph.blocks[0].instructions[0].successors.contains(&0x1004));
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| warning.contains("outside the verified Thumb entry window"))
        );
        assert!(
            !graph
                .warnings
                .iter()
                .any(|warning| warning.contains("block limit"))
        );

        // The second halfword exists in the underlying file. A Thumb32
        // instruction that crosses the proved bound still cannot be read.
        let split = TestCode(vec![0x00, 0xf0, 0x02, 0xe8]);
        let graph = analyze_macho_armv7_entry(&split, (0x1000, 0x1002), NORETURN_PROOF_LIMITS)?;
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 0);
        assert!(graph.call_targets.is_empty());
        Ok(())
    }

    fn analyze_i386(bytes: &[u8]) -> FunctionGraph {
        analyze_with_isa(
            &TestCode(bytes.to_vec()),
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 16,
            },
            InstructionSet::X86_32,
            None,
            None,
            AnalysisProfile::Direct,
        )
        .unwrap()
    }

    #[test]
    fn ppu_symbol_extent_preserves_call_and_external_fallthrough() {
        struct PpuCode(TestCode);

        impl CodeSource for PpuCode {
            fn is_executable_address(&self, address: u64) -> bool {
                self.0.is_executable_address(address)
            }

            fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
                self.0.read_code(address, max_len)
            }

            fn ppu_symbol_end(&self, entry: u64) -> Option<u64> {
                (entry == 0x1000).then_some(0x1008)
            }
        }

        let code = PpuCode(TestCode(
            [0x4800_0009_u32, 0x6000_0000, 0x4e80_0020]
                .into_iter()
                .flat_map(u32::to_be_bytes)
                .collect(),
        ));
        let graph = analyze_with_isa(
            &code,
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 16,
            },
            InstructionSet::Cell(crate::cell_decode::CellIsa::Ppu),
            None,
            None,
            AnalysisProfile::Current,
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 2);
        assert_eq!(graph.call_targets, [0x1008]);
        assert_eq!(graph.blocks[0].instructions[0].flow, "call");
        assert_eq!(graph.blocks[0].instructions[0].successors[..], [0x1004]);
        assert_eq!(graph.blocks[0].successors[..], [0x1008]);
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| warning.contains("outside the PPU symbol extent"))
        );
    }

    fn analyze_x64(code: &TestCode, entry: u64, cut: &BTreeMap<u64, String>) -> FunctionGraph {
        analyze_refined(
            code,
            entry,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            InstructionSet::X86,
            &[],
            cut,
            None,
            AnalysisProfile::Current,
        )
        .unwrap()
    }

    /// Test code that reads as the code of a PE image.
    struct PeCode(TestCode);

    impl CodeSource for PeCode {
        fn is_executable_address(&self, address: u64) -> bool {
            self.0.is_executable_address(address)
        }

        fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
            self.0.read_code(address, max_len)
        }

        fn windows_system_services(&self) -> bool {
            true
        }
    }

    #[test]
    fn system_calls_return_to_the_next_instruction_only_from_profile_v46() {
        // An ntdll stub (Windows 10 layout):
        // 0x1000: mov r10, rcx            4c 8b d1
        // 0x1003: mov eax, 0x55           b8 55 00 00 00
        // 0x1008: syscall                 0f 05
        // 0x100a: int 2Eh                 cd 2e
        // 0x100c: ret                     c3
        let bytes = vec![
            0x4c, 0x8b, 0xd1, 0xb8, 0x55, 0, 0, 0, 0x0f, 0x05, 0xcd, 0x2e, 0xc3,
        ];
        let flows = |graph: &FunctionGraph| {
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .map(|record| (record.address, record.flow.clone()))
                .collect::<Vec<_>>()
        };
        fn run(code: &impl CodeSource, profile: AnalysisProfile) -> FunctionGraph {
            analyze_refined(
                code,
                0x1000,
                Limits {
                    max_instructions: 16,
                    max_blocks: 8,
                },
                InstructionSet::X86,
                &[],
                &BTreeMap::new(),
                None,
                profile,
            )
            .unwrap()
        }
        let pe = PeCode(TestCode(bytes.clone()));
        let current = run(&pe, AnalysisProfile::Current);
        // Both kernel entries continue; the stub ends at its RET.
        assert_eq!(
            flows(&current),
            [
                (0x1000, "next".into()),
                (0x1003, "next".into()),
                (0x1008, "next".into()),
                (0x100a, "next".into()),
                (0x100c, "return".into()),
            ]
        );
        assert_eq!(current.status, AnalysisStatus::Complete);
        // Outside a PE image INT 2Eh is a plain software interrupt.
        let elf = run(&TestCode(bytes.clone()), AnalysisProfile::Current);
        assert_eq!(flows(&elf)[3], (0x100a, "trap".into()));
        assert_eq!(elf.status, AnalysisStatus::Partial);
        // Profiles up to v45 keep their shipped graphs: SYSCALL is a call
        // without a target and INT 2Eh a trap.
        let shipped = run(&pe, AnalysisProfile::PreFunctionBounds);
        let shipped_flows = flows(&shipped);
        assert_eq!(shipped_flows[2], (0x1008, "call".into()));
        assert_eq!(shipped_flows[3], (0x100a, "trap".into()));
        assert_eq!(shipped.status, AnalysisStatus::Partial);
    }

    #[test]
    fn a_jump_to_another_declared_function_is_a_tail_jump_and_not_followed() {
        // 0x1000: mov ecx, 7 ; jmp 0x1010 (e9 rel32 = 0x1010 - 0x100a = 6)
        // 0x1010: xor eax, eax ; ret      (another function, declared)
        let mut bytes = vec![0xcc; 0x20];
        bytes[..10].copy_from_slice(&[0xb9, 7, 0, 0, 0, 0xe9, 6, 0, 0, 0]);
        bytes[0x10..0x13].copy_from_slice(&[0x31, 0xc0, 0xc3]);
        let code = TestCode(bytes);
        let inlined = analyze_x64(&code, 0x1000, &BTreeMap::new());
        assert_eq!(inlined.blocks.len(), 2);
        let declared = BTreeMap::from([(0x1000, Some(0x100a)), (0x1010, Some(0x1013))]);
        let read = |address: u64| {
            code.is_executable_address(address)
                .then(|| code.read_code(address, 1).ok())
                .flatten()
        };
        let found = select_tail_jumps(&inlined, &declared, false, read, InstructionSet::X86);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 0x1005);
        assert!(found[0].1.starts_with(TAIL_JUMP_WARNING_PREFIX));
        let cut: BTreeMap<u64, String> = found.into_iter().collect();
        let graph = analyze_x64(&code, 0x1000, &cut);
        assert_eq!(graph.blocks.len(), 1);
        // The jump keeps its target as its successor; no block holds it.
        assert_eq!(graph.blocks[0].successors[..], [0x1010]);
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert!(
            graph
                .warnings
                .iter()
                .any(|w| w.starts_with(TAIL_JUMP_WARNING_PREFIX))
        );
        // Undeclared, the target is part of this function as before.
        let none = select_tail_jumps(&inlined, &BTreeMap::new(), false, read, InstructionSet::X86);
        assert!(none.is_empty());
    }

    #[test]
    fn a_declared_start_also_entered_by_a_conditional_branch_is_followed() {
        // 0x1000: test ecx, ecx ; je 0x1010 ; jmp 0x1010 â€” a cold part is
        // entered by a conditional branch too.
        let mut bytes = vec![0xcc; 0x20];
        bytes[..9].copy_from_slice(&[0x85, 0xc9, 0x74, 0x0c, 0xe9, 0x07, 0, 0, 0]);
        bytes[0x10] = 0xc3;
        let code = TestCode(bytes);
        let graph = analyze_x64(&code, 0x1000, &BTreeMap::new());
        let declared = BTreeMap::from([(0x1010, Some(0x1011))]);
        let read = |address: u64| {
            code.is_executable_address(address)
                .then(|| code.read_code(address, 1).ok())
                .flatten()
        };
        assert!(select_tail_jumps(&graph, &declared, false, read, InstructionSet::X86).is_empty());
    }

    /// Whether the jump that ends `code` (at 0x1000, entry) to the declared
    /// start 0x1040 (a `ret`) is taken as a tail jump.
    fn tail_jump_after(code: &[u8]) -> bool {
        let mut bytes = vec![0xcc; 0x48];
        bytes[..code.len()].copy_from_slice(code);
        let jump = 0x1000 + code.len() as u64;
        let rel = 0x1040 - (jump + 5);
        bytes[code.len()] = 0xe9;
        bytes[code.len() + 1..code.len() + 5].copy_from_slice(&(rel as u32).to_le_bytes());
        bytes[0x40] = 0xc3;
        let code = TestCode(bytes);
        let graph = analyze_x64(&code, 0x1000, &BTreeMap::new());
        let declared = BTreeMap::from([(0x1000, Some(jump + 5)), (0x1040, Some(0x1041))]);
        let read = |address: u64| {
            code.is_executable_address(address)
                .then(|| code.read_code(address, 1).ok())
                .flatten()
        };
        let found = select_tail_jumps(&graph, &declared, true, read, InstructionSet::X86);
        assert!(found.iter().all(|(address, _)| *address == jump));
        !found.is_empty()
    }

    #[test]
    fn only_a_jump_with_the_stack_pointer_as_at_entry_is_a_tail_jump() {
        // With this function's frame still allocated, the code at the
        // target continues this function (a separated cold part with an
        // unwind row of its own): it is followed, not cut.
        // push rbx ; sub rsp, 0x20
        assert!(!tail_jump_after(&[0x53, 0x48, 0x83, 0xec, 0x20]));
        // push rbx ; sub rsp, 0x20 ; add rsp, 0x20 (the push stays)
        assert!(!tail_jump_after(&[
            0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0xc4, 0x20
        ]));
        // push rbx ; sub rsp, 0x20 ; add rsp, 0x20 ; pop rbx
        assert!(tail_jump_after(&[
            0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0xc4, 0x20, 0x5b
        ]));
        // MSVC: push rbx ; sub rsp, 0x20 ; lea r11, [rsp+0x20] ;
        // mov rsp, r11 ; pop rbx
        assert!(tail_jump_after(&[
            0x53, 0x48, 0x83, 0xec, 0x20, 0x4c, 0x8d, 0x5c, 0x24, 0x20, 0x49, 0x8b, 0xe3, 0x5b
        ]));
        // GCC: push rbp ; mov rbp, rsp ; sub rsp, 0x10 ; leave
        assert!(tail_jump_after(&[
            0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xec, 0x10, 0xc9
        ]));
        // A call returns with the stack pointer as it was: push rbx ;
        // call 0x1046 (e8 rel32: 0x1046 - 0x1006) ; pop rbx
        assert!(tail_jump_after(&[0x53, 0xe8, 0x40, 0, 0, 0, 0x5b]));
        // An unknown write to the stack pointer: and rsp, -16
        assert!(!tail_jump_after(&[0x48, 0x83, 0xe4, 0xf0]));
        // `leave` without a known frame pointer: mov rbp, rax ; leave
        assert!(!tail_jump_after(&[0x48, 0x89, 0xc5, 0xc9]));
    }

    #[test]
    fn a_thunk_and_a_padded_pe_leaf_target_are_inferred_tail_jumps() {
        // 0x1000: ret (16 bytes of int3 after it); 0x1010: jmp 0x1000 as
        // the first instruction (eb ee: 0x1012 - 0x12).
        let mut bytes = vec![0xcc; 0x30];
        bytes[0] = 0xc3;
        bytes[0x10..0x12].copy_from_slice(&[0xeb, 0xee]);
        // 0x1020: mov eax, 1 ; jmp 0x1010 (eb e9: 0x1027 - 0x17), a start
        // 16-byte aligned right after int3 padding.
        bytes[0x20..0x27].copy_from_slice(&[0xb8, 1, 0, 0, 0, 0xeb, 0xe9]);
        let code = TestCode(bytes);
        let read = |address: u64| {
            code.is_executable_address(address)
                .then(|| code.read_code(address, 1).ok())
                .flatten()
        };
        let thunk = analyze_x64(&code, 0x1010, &BTreeMap::new());
        let found = select_tail_jumps(&thunk, &BTreeMap::new(), false, read, InstructionSet::X86);
        assert_eq!(found.len(), 1);
        assert!(
            found[0]
                .1
                .contains("inferred: the function's first instruction")
        );
        // A jump later in a PE leaf to a 16-byte aligned start after int3.
        let leaf = analyze_x64(&code, 0x1020, &BTreeMap::new());
        let found = select_tail_jumps(&leaf, &BTreeMap::new(), true, read, InstructionSet::X86);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 0x1025);
        assert!(found[0].1.contains("int3 padding"));
        // Not from an ELF function, and not when the target follows code.
        assert!(
            select_tail_jumps(&leaf, &BTreeMap::new(), false, read, InstructionSet::X86).is_empty()
        );
    }

    #[test]
    fn private_proof_traversal_omits_only_instruction_text() {
        for (isa, bytes) in [
            // A call followed by UD2 and RET.
            (
                InstructionSet::X86,
                vec![0xe8, 2, 0, 0, 0, 0x0f, 0x0b, 0xc3],
            ),
            // BL +8, BRK #1, RET.
            (
                InstructionSet::Aarch64,
                vec![2, 0, 0, 0x94, 0x20, 0, 0x20, 0xd4, 0xc0, 3, 0x5f, 0xd6],
            ),
        ] {
            let source = TestCode(bytes);
            let unchanged = BTreeMap::new();
            let cut = BTreeMap::from([(0x1000, format!("{NORETURN_WARNING_PREFIX}test call"))]);
            for noreturn in [&unchanged, &cut] {
                let mut rendered = analyze_seeded(
                    &source,
                    0x1000,
                    &[],
                    NORETURN_PROOF_LIMITS,
                    isa,
                    &[],
                    noreturn,
                    None,
                    AnalysisProfile::Current,
                )
                .unwrap();
                let private = analyze_seeded_with_text::<false, false>(
                    &source,
                    0x1000,
                    &[],
                    NORETURN_PROOF_LIMITS,
                    isa,
                    &[],
                    noreturn,
                    None,
                    AnalysisProfile::Current,
                    None,
                )
                .unwrap();
                assert!(rendered.instruction_count > 0);
                for record in rendered
                    .blocks
                    .iter_mut()
                    .flat_map(|block| &mut block.instructions)
                {
                    assert!(!record.text.is_empty());
                    record.text.clear();
                }
                assert_eq!(
                    serde_json::to_value(&rendered).unwrap(),
                    serde_json::to_value(&private).unwrap(),
                );
            }
        }
    }

    #[test]
    fn early_stack_failure_requires_a_decoded_direct_call_to_the_proven_target() {
        let slots = BTreeMap::from([(0x1006, 0x2000)]);
        let analyze = |source: &TestCode, early_stack_failure: Option<&BTreeMap<u64, u64>>| {
            traverse_for_refinement(
                source,
                0x1000,
                NORETURN_PROOF_LIMITS,
                InstructionSet::X86,
                &[],
                &BTreeMap::new(),
                None,
                AnalysisProfile::Current,
                false,
                early_stack_failure,
            )
            .unwrap()
        };
        let source = TestCode(vec![0xe8, 1, 0, 0, 0, 0xc3, 0xc3]);
        let old = analyze(&source, None);
        let new = analyze(&source, Some(&slots));
        assert_eq!(old.instruction_count, 2);
        assert_eq!(new.instruction_count, 1);
        assert_eq!(new.call_targets, vec![0x1006]);
        assert!(new.blocks[0].instructions[0].successors.is_empty());
        assert_eq!(
            new.warnings,
            vec![
                "noreturn: call at 0x1000 to 0x1006: it is the import stub of slot 0x2000, and __stack_chk_fail does not return"
            ],
        );
        let other_slots = BTreeMap::from([(0x1007, 0x2000)]);
        let other = analyze(&source, Some(&other_slots));
        assert_eq!(
            serde_json::to_value(old).unwrap(),
            serde_json::to_value(other).unwrap()
        );

        // The conditional branch independently reaches the instruction after the call.
        let shared = TestCode(vec![0x75, 5, 0xe8, 1, 0, 0, 0, 0xc3, 0xc3]);
        let shared_slots = BTreeMap::from([(0x1008, 0x2000)]);
        let shared_new = analyze(&shared, Some(&shared_slots));
        let records: Vec<_> = shared_new
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .collect();
        assert!(
            records
                .iter()
                .any(|record| record.address == 0x1007 && record.flow == "return")
        );
        assert!(
            records
                .iter()
                .any(|record| record.address == 0x1002 && record.successors.is_empty())
        );

        let clipped = TestCode(vec![0xe8, 1, 0, 0]);
        let invalid = analyze(&clipped, Some(&slots));
        assert!(
            !invalid
                .warnings
                .iter()
                .any(|warning| warning.starts_with(NORETURN_WARNING_PREFIX))
        );
    }

    #[test]
    fn deferred_x86_assembly_preserves_original_ip_and_invalid_text() {
        // The first instruction uses its original IP to render the memory
        // operand. The last byte is a truncated two-byte opcode.
        let source = TestCode(vec![0x48, 0x8b, 0x05, 0x22, 0, 0, 0, 0x0f]);
        let traverse = |defer_x86_text| {
            traverse_for_refinement(
                &source,
                0x1000,
                NORETURN_PROOF_LIMITS,
                InstructionSet::X86,
                &[],
                &BTreeMap::new(),
                None,
                AnalysisProfile::Current,
                defer_x86_text,
                None,
            )
            .unwrap()
        };
        let eager = traverse(false);
        let mut deferred = traverse(true);
        let instructions = &deferred.blocks[0].instructions;
        assert_eq!(instructions.len(), 2);
        assert!(instructions[0].text.is_empty());
        assert_eq!(instructions[1].flow, "invalid");
        assert!(!instructions[1].text.is_empty());
        assert_eq!(instructions[1].text, eager.blocks[0].instructions[1].text);

        let mut inconsistent = deferred.clone();
        inconsistent.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("00").unwrap();
        assert!(!render_retained_x86_text(&mut inconsistent));

        assert!(render_retained_x86_text(&mut deferred));
        assert_eq!(
            serde_json::to_vec(&deferred).unwrap(),
            serde_json::to_vec(&eager).unwrap()
        );
    }

    #[test]
    fn noreturn_names_leave_out_functions_that_return() {
        // Go panic helpers, as the runtime function table names them.
        for name in [
            "runtime.panicdivide",
            "runtime.panicIndex",
            "runtime.goPanicSliceAcap",
            "runtime.panicBounds64",
            "runtime.gopanic",
            "runtime.throw",
        ] {
            assert!(is_noreturn_name(name, true), "{name}");
        }
        // panicCheck1 and panicCheck2 return unless the fault is inside the
        // runtime; a closure of a noreturn function is its own function.
        for name in [
            "runtime.panicCheck1",
            "runtime.panicCheck2",
            "runtime.throw.func1",
            "runtime.panicmem.func1",
            "runtime.printpanics",
        ] {
            assert!(!is_noreturn_name(name, true), "{name}");
        }
        // Names a program gives its own helpers are import evidence only.
        for name in ["err", "errx", "verr", "verrx", "terminate"] {
            assert!(is_noreturn_name(name, false), "{name}");
            assert!(!is_noreturn_name(name, true), "{name}");
        }
        for name in ["abort", "exit", "__stack_chk_fail", "ExitProcess"] {
            assert!(is_noreturn_name(name, false), "{name}");
            assert!(is_noreturn_name(name, true), "{name}");
        }
        // The SDK does not declare FatalAppExit noreturn: its caller's
        // fallthrough is real code.
        assert!(!is_noreturn_name("FatalAppExitA", false));
        assert!(!is_noreturn_name("FatalAppExitW", false));
        assert!(is_noreturn_name("RaiseFailFastException", false));
        // core::panicking::panic_fmt does not return; the Debug
        // implementation of core::panicking::AssertKind does.
        assert!(is_noreturn_name(
            "_ZN4core9panicking9panic_fmt17h0123456789abcdefE",
            true
        ));
        assert!(!is_noreturn_name(
            "_RNvXs_NtCs1234_4core9panickingNtB5_10AssertKindNtNtB7_3fmt5Debug3fmt",
            true
        ));
    }

    #[test]
    fn thumb_it_tracks_fallthrough_and_rejects_conflicting_entry() {
        let run = |bytes: &[u8], it| {
            analyze_with_isa(
                &TestCode(bytes.to_vec()),
                0x1000,
                Limits {
                    max_instructions: 32,
                    max_blocks: 16,
                },
                InstructionSet::Arm32(ArmMode::Thumb),
                None,
                None,
                if it {
                    AnalysisProfile::PreArm32Transfers
                } else {
                    AnalysisProfile::PreThumbIt
                },
            )
            .unwrap()
        };
        let branch = [0x08, 0xbf, 0x01, 0xe0, 0x70, 0x47, 0x00, 0xbf, 0x70, 0x47];
        let old = run(&branch, false);
        assert_eq!(old.status, AnalysisStatus::Partial);
        assert_eq!(old.instruction_count, 1);
        let graph = run(&branch, true);
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.instruction_count, 4);
        assert_eq!(graph.blocks[0].instructions[0].flow, "thumb_it");
        let predicated = &graph.blocks[0].instructions[1];
        assert_eq!(predicated.flow, "conditional_branch");
        assert_eq!(predicated.successors[..], [0x1008, 0x1004]);
        assert_eq!(
            predicated.thumb_it,
            Some(ThumbItSlot {
                origin: 0x1000,
                condition: 0,
                last: true
            })
        );

        let overlap = [0x00, 0xd0, 0x08, 0xbf, 0x08, 0x46, 0x70, 0x47];
        let graph = run(&overlap, true);
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 3);
        assert_eq!(graph.blocks[0].successors[..], [0x1002]);
        assert!(
            graph
                .warnings
                .iter()
                .any(|row| row.contains("conflicting Thumb IT context"))
        );
        assert!(graph.blocks.iter().any(|block| {
            block.successors.is_empty()
                && block.instructions.last().is_some_and(|row| {
                    row.address == 0x1004
                        && row.flow == "thumb_it_conflict"
                        && row.thumb_it.is_some_and(|slot| slot.origin == 0x1002)
                })
        }));

        let nested = [0x08, 0xbf, 0x08, 0xbf, 0x70, 0x47];
        let graph = run(&nested, true);
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 2);
        assert_eq!(graph.blocks[0].instructions[1].flow, "thumb_it_invalid");
        assert!(graph.blocks[0].successors.is_empty());

        let wide_overlap = [0x01, 0xd0, 0x08, 0xbf, 0xaf, 0xf3, 0x00, 0x80, 0x70, 0x47];
        let graph = run(&wide_overlap, true);
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 2);
        assert_eq!(graph.blocks[0].successors[..], [0x1002]);
    }

    #[test]
    fn i386_go_stack_evidence_requires_an_ordinary_exact_call_target() {
        use crate::go_pclntab::{GoFunction, GoTable};

        let caller = 0x1000;
        let target = 0x1010;
        let entry = |address, table_offset, name: &str| GoFunction {
            address,
            end: address + 0x10,
            table_offset,
            name: Some(name.to_owned()),
            func_id: 0,
            func_id_offset: table_offset + 8,
            flag: 0,
            flag_offset: table_offset + 9,
            args_size: Some(12),
            args_size_offset: table_offset + 12,
            defer_return: None,
            arg_liveness: None,
        };
        let mut index = GoImageFunctions {
            table_file_offset: 0x200,
            table: GoTable {
                layout: GoPclnLayout::Go120,
                entries: vec![
                    entry(caller, 0x40, "main.caller"),
                    entry(target, 0x48, "main.callee"),
                ],
                total: 2,
                truncated: false,
                invalid_names: false,
            },
            build_id_range: None,
            recovery_non_code: Ok(Vec::new()),
            stack_abi_version: Some("go1.27.4".to_owned()),
        };
        let evidence = |index: &GoImageFunctions, address, bytes: &[u8]| {
            let isa = InstructionSet::X86_32;
            let mut decoder = InstructionDecoder::new(isa, bytes, address);
            let instruction = decoder.decode();
            go_call_evidence(
                index,
                address,
                instruction.next_ip(address),
                instruction.direct_target(address),
                isa,
                &instruction,
            )
        };
        let direct = &[0xe8, 0x0b, 0, 0, 0];
        let proof = evidence(&index, caller, direct)
            .unwrap()
            .stack_callee
            .unwrap();
        assert_eq!(
            (proof.address, proof.args_size, proof.args_size_file_offset),
            (target, 12, 0x254)
        );
        for (address, bytes) in [
            (caller, &[0xe8, 0x0c, 0, 0, 0][..]), // Into the target.
            (caller, &[0xff, 0xd0]),              // Indirect call.
            (caller, &[0x66, 0xe8, 0x0c, 0]),     // Operand-size override.
            (target - 5, &[0xe8, 0, 0, 0, 0]),    // Call to the next instruction.
        ] {
            assert!(
                evidence(&index, address, bytes)
                    .unwrap()
                    .stack_callee
                    .is_none()
            );
        }
        for flag in [1, 2, 4] {
            index.table.entries[1].flag = flag;
            assert!(
                evidence(&index, caller, direct)
                    .unwrap()
                    .stack_callee
                    .is_none()
            );
        }
        index.table.entries[1].flag = 0;
        index.table.entries[1].func_id = 1;
        assert!(
            evidence(&index, caller, direct)
                .unwrap()
                .stack_callee
                .is_none()
        );
        index.table.entries[1].func_id = 0;
        index.table.entries[1].args_size = None;
        assert!(
            evidence(&index, caller, direct)
                .unwrap()
                .stack_callee
                .is_none()
        );
        index.table.entries[1].args_size = Some(0);
        assert_eq!(
            evidence(&index, caller, direct)
                .unwrap()
                .stack_callee
                .unwrap()
                .args_size,
            0
        );
        index.stack_abi_version = None;
        assert!(
            evidence(&index, caller, direct)
                .unwrap()
                .stack_callee
                .is_none()
        );
        index.build_id_range = Some(caller..target);
        assert!(evidence(&index, caller, direct).is_none());
    }

    #[test]
    fn i386_decodes_legacy_opcodes_and_direct_control_flow() {
        let graph = analyze_i386(&[
            0x40, // inc eax (a REX prefix in 64-bit mode)
            0x75, 0x07, // jne 0x100a
            0xe8, 0x05, 0, 0, 0, // call 0x100d
            0xeb, 0x02, // jmp 0x100c
            0x90, 0x90, 0xc3, 0xc3,
        ]);
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.blocks[0].instructions[0].text, "inc eax");
        assert_eq!(graph.blocks[0].successors[..], [0x100a, 0x1003]);
        assert_eq!(graph.blocks[1].successors[..], [0x100c]);
        assert_eq!(graph.call_targets, [0x100d]);
        assert!(!graph.blocks.iter().any(|block| block.start == 0x100d));
    }

    #[test]
    fn i386_preserves_operand_width_and_rejects_unbacked_decode() {
        let narrow = analyze_i386(&[0x66, 0xe9, 0xfd, 0xef]);
        assert_eq!(narrow.status, AnalysisStatus::Partial);
        assert_eq!(narrow.blocks[0].successors[..], [1]);
        assert!(narrow.warnings[0].contains("outside file-backed executable memory"));

        let truncated = analyze_i386(&[0xe8, 0, 0, 0]);
        assert_eq!(truncated.status, AnalysisStatus::Partial);
        assert_eq!(truncated.blocks[0].instructions[0].flow, "invalid");
        assert!(truncated.call_targets.is_empty());

        let decoded =
            InstructionDecoder::new(InstructionSet::X86_32, &[0xeb, 0x0e], 0xffff_ffff - 1)
                .decode();
        assert_eq!(decoded.direct_target(0xffff_fffe), Some(0x0e));
        assert_eq!(decoded.next_ip(0xffff_fffe), 0);
    }

    #[test]
    fn rejects_table_dispatch_when_a_case_jumps_past_the_guard() {
        use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};

        let dispatch = Dispatch {
            jump_address: 0x1001,
            protected_start: 0x1001,
            compare_address: 0x1000,
            evidence: JumpTableEvidence {
                encoding: "x86_64_rip_relative_i32".to_owned(),
                selector: "edi".to_owned(),
                guard_address: 0x1000,
                alternate_guard_address: None,
                index_remap: None,
                selector_proof: None,
                reentry_guards: Vec::new(),
                default_address: Some(0x1003),
                table_address: 0x2000,
                table_file_offset: 0x2000,
                target_base: None,
                entries: [0x1003, 0x1004]
                    .into_iter()
                    .enumerate()
                    .map(|(index, target_address)| JumpTableEntry {
                        index: index as u32,
                        entry_address: 0x2000 + index as u64 * 4,
                        file_offset: 0x2000 + index as u64 * 4,
                        bytes: String::new(),
                        target_address,
                    })
                    .collect(),
                assumptions: Vec::new(),
            },
        };
        let run = |bytes| {
            analyze_with_isa(
                &TestCode(bytes),
                0x1000,
                Limits {
                    max_instructions: 32,
                    max_blocks: 16,
                },
                InstructionSet::X86,
                Some(&dispatch),
                None,
                AnalysisProfile::Direct,
            )
            .unwrap()
        };
        assert!(
            verified_dispatch(
                &run(vec![0x90, 0xff, 0xe0, 0xc3, 0xc3]),
                &dispatch,
                false,
                None,
            )
            .is_some()
        );
        let bypass = run(vec![0x90, 0xff, 0xe0, 0xc3, 0xeb, 0xfb]);
        assert_eq!(bypass.status, AnalysisStatus::Complete);
        assert!(verified_dispatch(&bypass, &dispatch, false, None).is_none());
        assert!(verified_dispatch(&bypass, &dispatch, true, None).is_none());
    }

    fn analyze_aarch64(words: &[u32]) -> FunctionGraph {
        let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        analyze_with_isa(
            &TestCode(bytes),
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 16,
            },
            InstructionSet::Aarch64,
            None,
            None,
            AnalysisProfile::Direct,
        )
        .unwrap()
    }

    #[test]
    fn aarch64_graph_tracks_signed_branches_calls_and_returns() {
        let graph = analyze_aarch64(&[
            0x9400_0004, // BL +16, direct call recorded separately
            0xb400_0040, // CBZ x0, +8
            0x17ff_ffff, // B -4
            0xd65f_03c0, // RET
            0xd503_201f, // NOP, callee is outside this graph
        ]);
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.call_targets, [0x1010]);
        assert_eq!(graph.instruction_count, 4);
        assert_eq!(graph.blocks[1].start, 0x1004);
        assert_eq!(graph.blocks[1].successors[..], [0x100c, 0x1008]);
        assert_eq!(graph.blocks[2].successors[..], [0x1004]);
        assert_eq!(graph.blocks[3].instructions[0].bytes, "c0035fd6");
        assert_eq!(graph.blocks[3].instructions[0].flow, "return");
    }

    #[test]
    fn aarch64_graph_marks_indirect_calls_and_branches_partial() {
        let graph = analyze_aarch64(&[
            0xd63f_0000, // BLR x0
            0xd61f_0020, // BR x1
            0xd65f_03c0, // RET, unreachable
        ]);
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 2);
        assert_eq!(graph.blocks[0].instructions[0].flow, "indirect_call");
        assert_eq!(graph.blocks[0].instructions[1].flow, "indirect_branch");
        assert!(graph.blocks[0].successors.is_empty());
        assert_eq!(graph.warnings.len(), 2);
    }

    #[test]
    fn aarch64_graph_preserves_unsupported_word_and_stops_path() {
        let graph = analyze_aarch64(&[0x04bf_5020, 0xd65f_03c0]); // RDVL x0, #1 (SVE); RET
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 1);
        assert_eq!(graph.blocks[0].instructions[0].bytes, "2050bf04");
        assert_eq!(graph.blocks[0].instructions[0].flow, "opaque");
    }

    #[test]
    fn nearby_branch_paths_reuse_bounded_reads() {
        use std::cell::Cell;

        struct CountedCode {
            code: TestCode,
            reads: Cell<usize>,
        }

        impl CodeSource for CountedCode {
            fn is_executable_address(&self, address: u64) -> bool {
                self.code.is_executable_address(address)
            }

            fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
                self.reads.set(self.reads.get() + 1);
                self.code.read_code(address, max_len)
            }
        }

        // Each JNE skips two NOPs. Both edges stay inside one read window.
        let mut bytes = [0x75, 2, 0x90, 0x90].repeat(128);
        bytes.push(0xc3);
        // Keep enough bytes after RET to reuse the window on the final paths.
        bytes.extend([0xcc; 15]);
        let source = CountedCode {
            code: TestCode(bytes),
            reads: Cell::new(0),
        };
        let graph = analyze_with_source(
            &source,
            0x1000,
            Limits {
                max_instructions: 512,
                max_blocks: 300,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.instruction_count, 385);
        assert_eq!(graph.blocks.len(), 257);
        assert_eq!(source.reads.get(), 1);
    }

    #[test]
    fn splits_conditional_branch_and_keeps_both_paths() {
        // test eax,eax; je +2; ret; nop; ret
        let code = TestCode(vec![0x85, 0xc0, 0x74, 0x02, 0xc3, 0x90, 0xc3]);
        let graph = analyze_with_source(
            &code,
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert!(graph.blocks.iter().any(|b| b.start == 0x1004));
        assert!(graph.blocks.iter().any(|b| b.start == 0x1006));
        assert_eq!(graph.blocks[0].successors[..], [0x1006, 0x1004]);
    }

    #[test]
    fn instruction_limit_is_explicit() {
        let code = TestCode(vec![0x90; 64]);
        let graph = analyze_with_source(
            &code,
            0x1000,
            Limits {
                max_instructions: 4,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 4);
        assert!(
            graph
                .warnings
                .iter()
                .any(|w| w.contains("instruction limit"))
        );
    }

    #[test]
    fn unconditional_jump_does_not_decode_fallthrough() {
        // jmp +2; unreachable int3; unreachable int3; ret
        let code = TestCode(vec![0xeb, 0x02, 0xcc, 0xcc, 0xc3]);
        let graph = analyze_with_source(
            &code,
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.instruction_count, 2);
        assert_eq!(graph.blocks[0].successors[..], [0x1004]);
    }

    #[test]
    fn long_straight_line_is_paged_into_bounded_blocks() {
        let mut bytes = vec![0x90; 600];
        bytes.push(0xc3);
        let graph = analyze_with_source(
            &TestCode(bytes),
            0x1000,
            Limits {
                max_instructions: 1000,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.blocks.len(), 3);
        assert!(
            graph
                .blocks
                .iter()
                .all(|block| block.instructions.len() <= MAX_INSTRUCTIONS_PER_BLOCK)
        );
        assert_eq!(graph.blocks[0].successors[..], [0x1100]);
    }

    #[test]
    fn overlapping_branch_target_is_partial() {
        // je into the middle of the following three-byte MOV.
        let code = TestCode(vec![0x74, 0x01, 0x48, 0x89, 0xc0, 0xc3]);
        let graph = analyze_with_source(
            &code,
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| warning.contains("overlap"))
        );
    }

    #[test]
    fn block_limit_keeps_entry_and_consistent_counts() {
        let mut bytes = vec![0x90; 256];
        bytes.extend_from_slice(&[0xe8, 0, 0, 0, 0]); // call after first block
        bytes.push(0xc3);
        let graph = analyze_with_source(
            &TestCode(bytes),
            0x1000,
            Limits {
                max_instructions: 1000,
                max_blocks: 1,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.blocks.len(), 1);
        assert_eq!(graph.blocks[0].start, 0x1000);
        assert_eq!(graph.instruction_count, 256);
        assert!(graph.call_targets.is_empty());
    }

    #[test]
    fn caller_limits_have_hard_ceiling() {
        let code = TestCode(vec![0xc3]);
        assert!(
            analyze_with_source(
                &code,
                0x1000,
                Limits {
                    max_instructions: HARD_MAX_INSTRUCTIONS + 1,
                    max_blocks: 1
                },
            )
            .is_err()
        );
        assert!(
            analyze_with_source(
                &code,
                0x1000,
                Limits {
                    max_instructions: 1,
                    max_blocks: HARD_MAX_BLOCKS + 1
                },
            )
            .is_err()
        );
    }

    #[test]
    fn warning_inventory_is_bounded() {
        let mut bytes = vec![0xff, 0xd0].repeat(MAX_WARNINGS + 20); // call rax
        bytes.push(0xc3);
        let graph = analyze_with_source(
            &TestCode(bytes),
            0x1000,
            Limits {
                max_instructions: 1000,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert!(graph.warnings.len() <= MAX_WARNINGS + 1);
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| warning.contains("additional warnings omitted"))
        );
    }

    fn slot_block(start: u64, words: &[u32]) -> Block {
        let instructions = words
            .iter()
            .enumerate()
            .map(|(index, word)| InstructionRecord {
                address: start + index as u64 * 4,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex(&hex(&word.to_le_bytes())).unwrap(),
                text: String::new(),
                flow: Default::default(),
                successors: smallvec::SmallVec::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            })
            .collect();
        Block {
            start,
            instructions,
            successors: smallvec::SmallVec::new(),
        }
    }

    /// The three AArch64 stub shapes, encoded by hand from the A64
    /// instruction tables (ADRP, ADD immediate, LDR unsigned offset, BR,
    /// BRAA). The slot is the page ADRP computes plus the offsets.
    #[test]
    fn aarch64_slot_jumps_follow_plt_and_mach_o_stub_shapes() {
        // adrp x16, +1 page; ldr x17, [x16, #0x18]; add x16, x16, #0x18; br x17
        // (an ELF PLT entry at 0x1000: page 0x2000, slot 0x2018).
        let adrp_x16 = 0x9000_0010 | (1 << 29);
        let ldr_x17 = 0xf940_0000 | (3 << 10) | (16 << 5) | 17;
        let add_x16 = 0x9100_0000 | (0x18 << 10) | (16 << 5) | 16;
        let br_x17 = 0xd61f_0000 | (17 << 5);
        let plt = slot_block(0x1000, &[adrp_x16, ldr_x17, add_x16, br_x17]);
        let found = aarch64_slot_jump(&plt, 3).expect("PLT slot");
        assert_eq!(found.slot_address, 0x2018);
        assert_eq!(found.load_address, 0x1004);
        assert_eq!(found.setup_address, Some(0x1000));
        // __stubs: adrp x16, +2 pages; ldr x16, [x16, #0x20]; br x16.
        let adrp = 0x9000_0010 | (2 << 29);
        let ldr_x16 = 0xf940_0000 | (4 << 10) | (16 << 5) | 16;
        let br_x16 = 0xd61f_0000 | (16 << 5);
        let stub = slot_block(0x5ff8, &[adrp, ldr_x16, br_x16]);
        // 0x5ff8 is on page 0x5000: two pages on is 0x7000, plus 0x20.
        assert_eq!(
            aarch64_slot_jump(&stub, 2).map(|found| found.slot_address),
            Some(0x7020)
        );
        // __auth_stubs: adrp x17, +1 page; add x17, x17, #0xb78;
        // ldr x16, [x17]; braa x16, x17.
        let adrp_x17 = 0x9000_0011 | (1 << 29);
        let add_x17 = 0x9100_0000 | (0xb78 << 10) | (17 << 5) | 17;
        let ldr_x16_x17 = 0xf940_0000 | (17 << 5) | 16;
        let braa = 0xd71f_0800 | (16 << 5) | 17;
        let auth = slot_block(0x3000, &[adrp_x17, add_x17, ldr_x16_x17, braa]);
        assert_eq!(
            aarch64_slot_jump(&auth, 3).map(|found| found.slot_address),
            Some(0x4b78)
        );
        // The branch must use the loaded register, and the chain must be
        // unbroken.
        let wrong = slot_block(0x1000, &[adrp_x16, ldr_x17, add_x16, br_x16]);
        assert_eq!(aarch64_slot_jump(&wrong, 3), None);
        let other = 0xaa01_03e0; // mov x0, x1
        let broken = slot_block(0x1000, &[adrp_x16, other, ldr_x17, br_x17]);
        assert_eq!(aarch64_slot_jump(&broken, 3), None);
        let mut gap = slot_block(0x1000, &[adrp_x16, ldr_x17, add_x16, br_x17]);
        gap.instructions[3].address += 4;
        assert_eq!(aarch64_slot_jump(&gap, 3), None);
    }

    /// `jmp qword ptr [rip+disp32]` with and without the BND prefix that
    /// `.plt.sec` entries carry; the slot is the next address plus disp32.
    #[test]
    fn x86_slot_jumps_accept_bnd_and_reject_other_forms() {
        let record = |address: u64, bytes: &[u8]| InstructionRecord {
            address,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::from_hex(&hex(bytes)).unwrap(),
            text: String::new(),
            flow: "indirect_branch".into(),
            successors: smallvec::SmallVec::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        };
        // 0xad94: bnd jmp [rip+0x5cb66] -> 0xad94 + 7 + 0x5cb66 = 0x67901.
        let found = x86_slot_jump(&record(0xad94, &[0xf2, 0xff, 0x25, 0x66, 0xcb, 0x05, 0x00]));
        assert_eq!(found.map(|found| found.slot_address), Some(0x67901));
        // jmp [rip-0x10] at 0x3000 -> 0x3006 - 0x10 = 0x2ff6.
        let found = x86_slot_jump(&record(0x3000, &[0xff, 0x25, 0xf0, 0xff, 0xff, 0xff]));
        assert_eq!(found.map(|found| found.slot_address), Some(0x2ff6));
        for bytes in [
            &[0xff, 0xe0][..],               // jmp rax
            &[0xff, 0x24, 0xc5, 0, 0, 0, 0], // jmp [rax*8+0]
            &[0x64, 0xff, 0x25, 0, 0, 0, 0], // fs: segment override
            &[0xff, 0x2d, 0, 0, 0, 0],       // far jump
        ] {
            assert_eq!(x86_slot_jump(&record(0x3000, bytes)), None, "{bytes:x?}");
        }
    }

    /// Go ABI evidence from runtime table rows: a flagless callee is
    /// compiled Go, an assembly callee is not unless the runtime declares it
    /// `<ABIInternal>`, morestack needs the LR copy before it, and the write
    /// barriers are named. Flags follow `internal/abi.FuncFlag`: TopFrame 1,
    /// SPWrite 2, Asm 4.
    #[test]
    fn go_abi_evidence_names_compiled_assembly_and_runtime_callees() {
        use crate::go_pclntab::{GoFunction, GoTable};
        let row = |address: u64, name: &str, flag: u8| GoFunction {
            address,
            end: address + 0x40,
            table_offset: address / 4,
            name: Some(name.to_owned()),
            func_id: 0,
            func_id_offset: address / 4 + 1,
            flag,
            flag_offset: address / 4 + 2,
            args_size: Some(0),
            args_size_offset: address / 4 + 3,
            defer_return: None,
            arg_liveness: None,
        };
        let index = GoImageFunctions {
            table_file_offset: 0x10000,
            table: GoTable {
                layout: GoPclnLayout::Go120,
                entries: vec![
                    row(0x1000, "main.caller", 0),
                    row(0x2000, "main.callee", 0),
                    row(0x3000, "runtime.morestack_noctxt", 6),
                    row(0x4000, "runtime.gcWriteBarrier2", 4),
                    row(0x5000, "runtime.memmove", 4),
                    row(0x6000, "runtime.systemstack", 6),
                    // An assembly caller and the ABI0 wrapper it calls: the
                    // wrapper is compiled code without flags whose entry
                    // takes stack arguments (Go internal ABI document).
                    row(0x7000, "runtime.cgocallback", 4),
                    row(0x8000, "runtime.cgocallbackg.abi0", 0),
                ],
                total: 8,
                truncated: false,
                invalid_names: false,
            },
            build_id_range: None,
            recovery_non_code: Ok(Vec::new()),
            stack_abi_version: None,
        };
        // bl from 0x1000 + 4 * index to each target, after `mov x3, x30`.
        let bl = |from: u64, to: u64| 0x9400_0000 | (((to - from) / 4) as u32 & 0x03ff_ffff);
        let mov_x3_x30 = 0xaa1e_03e3;
        let blr_x1 = 0xd63f_0020;
        let words = [
            bl(0x1000, 0x2000),
            bl(0x1004, 0x4000),
            bl(0x1008, 0x5000),
            bl(0x100c, 0x6000),
            mov_x3_x30,
            bl(0x1014, 0x3000),
            bl(0x1018, 0x3000), // morestack without the LR copy before it
            blr_x1,
        ];
        let mut block = slot_block(0x1000, &words);
        for (index, record) in block.instructions.iter_mut().enumerate() {
            record.flow = if index == 4 {
                "next"
            } else if index == 7 {
                "indirect_call"
            } else {
                "call"
            }
            .into();
            if index != 4 {
                record.go_call = Some(Box::new(GoCallEvidence {
                    layout: GoPclnLayout::Go120,
                    caller_entry: 0x1000,
                    caller_table_entry_file_offset: 0,
                    callee: None,
                    stack_callee: None,
                    abi: None,
                }));
            }
        }
        let mut graph = FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: String::new(),
            format: "elf".to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 8,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: words.len(),
            blocks: vec![block],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        annotate_go_abi(&mut graph, &index, InstructionSet::Aarch64);
        let abi = |position: usize| {
            graph.blocks[0].instructions[position]
                .go_call
                .as_ref()
                .and_then(|evidence| evidence.abi.as_deref())
                .cloned()
        };
        let address = |row: &Option<GoFunctionRow>| row.as_ref().map(|row| row.address);
        let callee = abi(0).expect("compiled callee");
        assert_eq!(address(&callee.compiled_callee), Some(0x2000));
        // 0x10000 + 0x2000 / 4 + 2: the flag byte of the callee's row.
        assert_eq!(
            callee
                .compiled_callee
                .as_ref()
                .map(|row| row.function_flags_file_offset),
            Some(0x10802)
        );
        let barrier = abi(1).expect("write barrier");
        assert_eq!(address(&barrier.write_barrier_callee), Some(0x4000));
        assert_eq!(barrier.compiled_callee, None);
        assert_eq!(
            address(&abi(2).expect("memmove").abi_internal_assembly_callee),
            Some(0x5000)
        );
        assert_eq!(abi(3), None, "an assembly callee without a known ABI");
        assert_eq!(
            address(&abi(5).expect("morestack").morestack_callee),
            Some(0x3000)
        );
        assert_eq!(abi(6), None, "morestack without the link register copy");
        assert_eq!(
            address(&abi(7).expect("indirect").compiled_caller),
            Some(0x1000)
        );
        // From the assembly caller, neither the flagless callee nor an
        // indirect call is ABIInternal by these rows.
        let mut block = slot_block(0x7000, &[bl(0x7000, 0x8000), blr_x1]);
        for (index, record) in block.instructions.iter_mut().enumerate() {
            record.flow = if index == 0 { "call" } else { "indirect_call" }.into();
            record.go_call = Some(Box::new(GoCallEvidence {
                layout: GoPclnLayout::Go120,
                caller_entry: 0x7000,
                caller_table_entry_file_offset: 0,
                callee: None,
                stack_callee: None,
                abi: None,
            }));
        }
        graph.entry = 0x7000;
        graph.blocks = vec![block];
        annotate_go_abi(&mut graph, &index, InstructionSet::Aarch64);
        let abi = |position: usize| {
            graph.blocks[0].instructions[position]
                .go_call
                .as_ref()
                .and_then(|evidence| evidence.abi.clone())
        };
        assert_eq!(abi(0), None, "an ABI0 wrapper called from assembly");
        assert_eq!(abi(1), None, "an indirect call from assembly");
    }
}

#[cfg(test)]
mod table_proposal_tests {
    use super::*;

    #[test]
    fn rejected_jump_table_proposals_are_bounded_and_the_stop_is_stated() {
        // Finding 2-M3: only accepted tables were counted, so every rejected
        // proposal was one more traversal of the whole function.
        let mut proposals = TableProposals::default();
        let mut traversals = 0;
        for _ in 0..10_000 {
            if !proposals.may_try() {
                break;
            }
            traversals += 1;
            proposals.rejected();
        }
        assert_eq!(traversals, MAX_REJECTED_TABLES);
        let warning = proposals.warning().expect("the stop is reported");
        assert!(
            warning.starts_with(TABLE_PROPOSALS_WARNING_PREFIX),
            "{warning}"
        );
        assert!(
            warning.contains("256 proposed tables were rejected"),
            "{warning}"
        );
        // Below the limit nothing is refused and nothing is reported: the
        // limit covers the accepted-table limit several times over.
        let mut quiet = TableProposals::default();
        for _ in 0..MAX_FUNCTION_TABLES {
            assert!(quiet.may_try());
            quiet.rejected();
        }
        assert!(quiet.may_try());
        assert_eq!(quiet.warning(), None);
    }
}

#[cfg(test)]
pub(crate) mod unoptimized_dispatch_tests {
    use super::*;
    use crate::strings::fixtures;

    const LIMITS: Limits = Limits {
        max_instructions: 256,
        max_blocks: 64,
    };

    /// GCC's dispatch without optimization, hand-assembled at 0x1000 with
    /// its table at 0x1048 in the same read-only segment:
    ///
    /// ```text
    /// 0x00  83 3f 02            cmp  dword [rdi], 2
    /// 0x03  77 2b               ja   0x30
    /// 0x05  8b 07               mov  eax, [rdi]
    /// 0x07  48 8d 14 85 0*4     lea  rdx, [rax*4+0]
    /// 0x0f  48 8d 05 d32        lea  rax, [rip+0x1048]
    /// 0x16  8b 04 02            mov  eax, [rdx+rax]
    /// 0x19  48 98               cdqe
    /// 0x1b  48 8d 15 d32        lea  rdx, [rip+0x1048]
    /// 0x22  48 01 d0            add  rax, rdx
    /// 0x25  3e ff e0            notrack jmp rax
    /// 0x28  b8 01 0 0 0  c3     case 0: mov eax, 1; ret
    /// 0x30  31 c0 c3            default: xor eax, eax; ret
    /// 0x38  b8 02 0 0 0  c3     case 1
    /// 0x40  b8 03 0 0 0  c3     case 2
    /// 0x48  e0ffffff f0ffffff f8ffffff   rows: -0x20, -0x10, -0x8
    /// ```
    pub(crate) fn code() -> Vec<u8> {
        let mut code = vec![0xcc_u8; 0x54];
        let mut put = |offset: usize, bytes: &[u8]| {
            code[offset..offset + bytes.len()].copy_from_slice(bytes);
        };
        put(0x00, &[0x83, 0x3f, 0x02, 0x77, 0x2b, 0x8b, 0x07]);
        put(0x07, &[0x48, 0x8d, 0x14, 0x85, 0, 0, 0, 0]);
        put(0x0f, &[0x48, 0x8d, 0x05]);
        put(0x12, &(0x1048_i32 - 0x1016).to_le_bytes());
        put(0x16, &[0x8b, 0x04, 0x02, 0x48, 0x98]);
        put(0x1b, &[0x48, 0x8d, 0x15]);
        put(0x1e, &(0x1048_i32 - 0x1022).to_le_bytes());
        put(0x22, &[0x48, 0x01, 0xd0, 0x3e, 0xff, 0xe0]);
        put(0x28, &[0xb8, 1, 0, 0, 0, 0xc3]);
        put(0x30, &[0x31, 0xc0, 0xc3]);
        put(0x38, &[0xb8, 2, 0, 0, 0, 0xc3]);
        put(0x40, &[0xb8, 3, 0, 0, 0, 0xc3]);
        for (row, case) in [0x28_i32, 0x38, 0x40].into_iter().enumerate() {
            put(0x48 + 4 * row, &(case - 0x48).to_le_bytes());
        }
        code
    }

    fn table_of(graph: &FunctionGraph) -> Option<&crate::jump_table::JumpTableEvidence> {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == 0x1025)
            .and_then(|record| record.jump_table.as_deref())
    }

    /// One-function commands (`Current`) on ELF x86-64 recover the table
    /// and its three cases; the profiles saved sweeps and callee reads
    /// analyze under keep the graph they had, with the jump unresolved.
    #[test]
    fn only_current_elf_x64_graphs_recover_unoptimized_dispatches() -> Result<()> {
        let scratch = fixtures::Scratch::new("unoptimized-dispatch");
        let path = fixtures::write(&scratch.0, &fixtures::elf64_code(&code()));
        let image = Image::open(&path)?;
        let graph =
            analyze_function_with_profile(&image, 0x1000, LIMITS, AnalysisProfile::Current, None)?;
        let table = table_of(&graph).expect("the unoptimized table is recovered");
        assert_eq!(table.table_address, 0x1048);
        assert_eq!(table.encoding, "x86_64_rip_relative_i32");
        assert_eq!(table.selector, "memory");
        assert_eq!(table.default_address, Some(0x1030));
        assert_eq!(
            table
                .entries
                .iter()
                .map(|row| row.target_address)
                .collect::<Vec<_>>(),
            [0x1028, 0x1038, 0x1040]
        );
        assert_eq!(table.assumptions.len(), 1);
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{:?}",
            graph.warnings
        );
        for (name, profile) in [
            ("ELF x86-64 sweeps", AnalysisProfile::PreXbeKernelImports),
            ("sweep v132", AnalysisProfile::PreUnoptimizedDispatch),
            ("callee reads", AnalysisProfile::PrePeUnwindInCode),
        ] {
            let graph = analyze_function_with_profile(&image, 0x1000, LIMITS, profile, None)?;
            assert!(table_of(&graph).is_none(), "{name}");
            assert_ne!(graph.status, AnalysisStatus::Complete, "{name}");
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod shifted_dispatch_tests {
    use super::*;
    use crate::strings::fixtures;

    const LIMITS: Limits = Limits {
        max_instructions: 256,
        max_blocks: 64,
    };
    const JUMP: u64 = 0x1018;

    /// GCC 13's `-O2` code for `switch (x >> 3)` with cases 0 to 4,
    /// hand-assembled at 0x1000 with its table at 0x1050 in the same
    /// read-only segment (`bound` is the compared constant, 0x27 for the
    /// source; `shift` the shift count):
    ///
    /// ```text
    /// 0x00  89 f8               mov  eax, edi
    /// 0x02  c1 e8 03            shr  eax, 3
    /// 0x05  83 ff 27            cmp  edi, 0x27
    /// 0x08  77 3e               ja   0x48
    /// 0x0a  48 8d 15 d32        lea  rdx, [rip+0x1050]
    /// 0x11  48 63 04 82         movsxd rax, dword [rdx+rax*4]
    /// 0x15  48 01 d0            add  rax, rdx
    /// 0x18  ff e0               jmp  rax
    /// 0x20 + 8n  b8 n+1 0 0 0 c3   case n: mov eax, n + 1; ret
    /// 0x48  31 c0 c3            default: xor eax, eax; ret
    /// 0x50  five rows: case n - 0x50
    /// ```
    ///
    /// `between`, when given, is put over the `cmp`'s place after moving the
    /// comparison and guard down: it lets a test write `edi` between the
    /// copy and the comparison.
    pub(crate) fn code(bound: u8, shift: u8) -> Vec<u8> {
        let mut code = vec![0xcc_u8; 0x64];
        let mut put = |offset: usize, bytes: &[u8]| {
            code[offset..offset + bytes.len()].copy_from_slice(bytes);
        };
        put(0x00, &[0x89, 0xf8, 0xc1, 0xe8, shift, 0x83, 0xff, bound]);
        put(0x08, &[0x77, 0x3e]);
        put(0x0a, &[0x48, 0x8d, 0x15]);
        put(0x0d, &(0x1050_i32 - 0x1011).to_le_bytes());
        put(
            0x11,
            &[0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xd0, 0xff, 0xe0],
        );
        for case in 0..5_u8 {
            put(
                0x20 + 8 * usize::from(case),
                &[0xb8, case + 1, 0, 0, 0, 0xc3],
            );
            let row = (0x20 + 8 * i32::from(case)) - 0x50;
            put(0x50 + 4 * usize::from(case), &row.to_le_bytes());
        }
        put(0x48, &[0x31, 0xc0, 0xc3]);
        code
    }

    fn table_of(graph: &FunctionGraph) -> Option<&crate::jump_table::JumpTableEvidence> {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == JUMP)
            .and_then(|record| record.jump_table.as_deref())
    }

    fn graph(code: &[u8], name: &str, profile: AnalysisProfile) -> Result<FunctionGraph> {
        let scratch = fixtures::Scratch::new(name);
        let path = fixtures::write(&scratch.0, &fixtures::elf64_code(code));
        let image = Image::open(&path)?;
        analyze_function_with_profile(&image, 0x1000, LIMITS, profile, None)
    }

    fn text(graph: &FunctionGraph) -> String {
        crate::decompile::pipeline::run(graph, &crate::decompile::pipeline::Context::current())
            .decompilation
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// `Current` reads the table GCC emits for `switch (x >> 3)`: the guard
    /// bounds `x` to `0 ..= 0x27`, and each of those values is mapped to its
    /// row, `x >> 3`, one by one. The proof says how, and the decompiler
    /// checks every value again: the switch shows `x` with a range of
    /// values per case. Sweeps v137 and v139 (`PreShiftedDispatch`) and the
    /// profiles before them keep the graph they had, with the jump
    /// unresolved.
    #[test]
    fn current_reads_a_table_indexed_by_the_shifted_bounded_value() -> Result<()> {
        let current = graph(&code(0x27, 3), "shifted-dispatch", AnalysisProfile::Current)?;
        let table = table_of(&current).expect("the shifted table is recovered");
        assert_eq!(table.table_address, 0x1050);
        assert_eq!(table.default_address, Some(0x1048));
        assert_eq!(table.selector, "rax");
        assert_eq!(
            table
                .entries
                .iter()
                .map(|row| (row.index, row.target_address))
                .collect::<Vec<_>>(),
            [
                (0, 0x1020),
                (1, 0x1028),
                (2, 0x1030),
                (3, 0x1038),
                (4, 0x1040)
            ]
        );
        assert_eq!(
            table.selector_proof,
            Some(crate::jump_table::SelectorProof::RoundedUnsigned {
                compare_address: 0x1005,
                source: "edi".to_owned(),
                input_upper_bound: 0x27,
                addend: 0,
                mask: 0xffff_fff8,
                shift: 3,
                calculation_addresses: vec![0x1000, 0x1002],
            })
        );
        assert_eq!(
            current.status,
            AnalysisStatus::Complete,
            "{:?}",
            current.warnings
        );
        let text = text(&current);
        assert!(text.contains("switch (rdi)"), "{text}");
        for (values, result) in [
            ("case 0 ... 7:", "return 1;"),
            ("case 8 ... 0xf:", "return 2;"),
            ("case 0x20 ... 0x27:", "return 5;"),
        ] {
            let at = text
                .find(values)
                .unwrap_or_else(|| panic!("{values}\n{text}"));
            assert!(text[at..].contains(result), "{text}");
        }
        assert!(!text.contains("__jump_indirect"), "{text}");
        for profile in [
            AnalysisProfile::PreShiftedDispatch,
            AnalysisProfile::PreUnoptimizedDispatch,
            AnalysisProfile::PrePeUnwindInCode,
        ] {
            let before = graph(&code(0x27, 3), "shifted-dispatch-before", profile)?;
            assert!(table_of(&before).is_none());
            assert_ne!(before.status, AnalysisStatus::Complete);
        }
        Ok(())
    }

    #[test]
    fn a_negative_short_bound_is_not_a_small_unsigned_guard() -> Result<()> {
        let bytes = code(0xff, 6);
        // cmp edi, -1 admits every u32. v145 read the immediate byte as
        // 255 and incorrectly concluded that four rows covered the jump.
        let old = graph(
            &bytes,
            "shifted-short-bound-v145",
            AnalysisProfile::PreSignedDispatch,
        )?;
        assert_eq!(table_of(&old).expect("v145 table").entries.len(), 4);
        let fresh = graph(&bytes, "shifted-short-bound-v186", AnalysisProfile::Current)?;
        assert!(table_of(&fresh).is_none());
        assert_eq!(fresh.status, AnalysisStatus::Partial);
        Ok(())
    }

    #[test]
    fn a_negative_short_bound_on_rdi_does_not_prove_a_shifted_table() -> Result<()> {
        // Widen the copy, shift and comparison. The guard admits values up
        // to u64::MAX - 7, far more than the four rows the raw byte implies.
        let mut bytes = code(0xf8, 6);
        bytes.copy_within(0x0a..0x1a, 0x0d);
        bytes[..0x0d].copy_from_slice(&[
            0x48, 0x89, 0xf8, // mov rax, rdi
            0x48, 0xc1, 0xe8, 6, // shr rax, 6
            0x48, 0x83, 0xff, 0xf8, // cmp rdi, -8
            0x77, 0x3b, // ja default
        ]);
        bytes[0x10..0x14].copy_from_slice(&(0x1050_i32 - 0x1014).to_le_bytes());
        for (profile, rows) in [
            (AnalysisProfile::PreSignedDispatch, Some(4)),
            (AnalysisProfile::Current, None),
        ] {
            let function = graph(&bytes, "shifted-wide-short-bound", profile)?;
            let jump = function
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .find(|record| record.address == JUMP + 3)
                .expect("dispatch jump");
            assert_eq!(jump.jump_table.as_ref().map(|t| t.entries.len()), rows);
            if rows.is_none() {
                assert_eq!(function.status, AnalysisStatus::Partial);
            }
        }
        Ok(())
    }

    #[test]
    fn a_negative_short_mask_keeps_the_high_selector_bits() -> Result<()> {
        let mut bytes = code(0, 0);
        // (edi & -8) >> 7 ranges from 0 to 3 when edi <= 511.
        // The raw 0xf8 used by v145 restricts it to 0 and 1.
        bytes.copy_within(0x0a..0x1a, 0x10);
        bytes[..0x10].copy_from_slice(&[
            0x89, 0xf8, // mov eax, edi
            0x83, 0xe0, 0xf8, // and eax, -8
            0xc1, 0xe8, 7, // shr eax, 7
            0x81, 0xff, 0xff, 1, 0, 0, // cmp edi, 511
            0x77, 0x38, // ja default
        ]);
        bytes[0x13..0x17].copy_from_slice(&(0x1050_i32 - 0x1017).to_le_bytes());
        for (profile, rows) in [
            (AnalysisProfile::PreSignedDispatch, 2),
            (AnalysisProfile::Current, 4),
        ] {
            let function = graph(&bytes, "shifted-short-mask", profile)?;
            let table = function
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .find_map(|record| record.jump_table.as_deref())
                .expect("shifted table");
            assert_eq!(table.entries.len(), rows);
        }
        Ok(())
    }

    /// A bound that is no multiple of the row size less one: values 0x1d
    /// to 0x1f go to the default although their row would be that of
    /// 0x18. Only the rows an admitted value reaches are read, and the
    /// switch's cases end at the bound.
    #[test]
    fn an_unaligned_bound_admits_only_the_values_it_bounds() -> Result<()> {
        let mut code = code(0x1c, 3);
        // The fifth row is no row of the table: other data.
        code[0x60..0x64].copy_from_slice(&[0xff; 4]);
        let current = graph(
            &code,
            "shifted-dispatch-unaligned",
            AnalysisProfile::Current,
        )?;
        let table = table_of(&current).expect("the shifted table is recovered");
        assert_eq!(table.entries.len(), 4);
        let text = text(&current);
        assert!(text.contains("case 0x18 ... 0x1c:"), "{text}");
        assert!(!text.contains("0x1d"), "{text}");
        Ok(())
    }

    /// Not a table: the compared register is written between the copy and
    /// the comparison, the copy is overwritten before the load, or the copy
    /// is shifted further than any row of the table.
    #[test]
    fn a_selector_that_is_not_the_bounded_value_is_refused() -> Result<()> {
        // `add edi, 1` in place of the copy's shift: `cmp` sees another x.
        let mut written = code(0x27, 3);
        written[0x02..0x05].copy_from_slice(&[0x83, 0xc7, 0x01]);
        // `mov eax, esi` in place of the shift: the row is not derived.
        let mut overwritten = code(0x27, 3);
        overwritten[0x02..0x05].copy_from_slice(&[0x89, 0xf0, 0x90]);
        // `shr eax, 1`: 0x27 >> 1 reaches rows past the five of the table.
        let wide = code(0x27, 1);
        for (name, code) in [
            ("shifted-refused-written", written),
            ("shifted-refused-overwritten", overwritten),
            ("shifted-refused-wide", wide),
        ] {
            let current = graph(&code, name, AnalysisProfile::Current)?;
            assert!(table_of(&current).is_none(), "{name}");
        }
        Ok(())
    }

    /// A plan's callee signature reads do not move with `Current`. The
    /// shifted table is what `Current` came to read after sweep v139 was
    /// planned: a v139 (or v137) plan prepared by a build whose `Current`
    /// did not read it, and resumed by one whose `Current` does, must still
    /// read the callee as the plan's analyzer (`PreShiftedDispatch`) reads
    /// it, or the resumed rows record other text and artifact ids than the
    /// first build's. Under the current-signature-reads layer a sweep reads
    /// with its plan's analyzer; a one-function command reads with
    /// `Current`; profiles before the layer keep the pinned analyzer.
    #[test]
    fn a_plans_signature_reads_keep_its_analyzer_when_current_moves() -> Result<()> {
        use crate::decompile::{callee_reads, calls::NoCallees, profile};
        let scratch = fixtures::Scratch::new("shifted-dispatch-plan-reads");
        let path = fixtures::write(&scratch.0, &fixtures::elf64_code(&code(0x27, 3)));
        let image = Image::open(&path)?;
        let read = |semantic: &'static crate::decompile::profile::SemanticProfile| {
            let shadow = profile::without_callee_types(semantic);
            let analysis = callee_reads::signature_analysis_profile(&image, shadow);
            let graph = analyze_function_with_profile(
                &image,
                0x1000,
                callee_reads::SIGNATURE_LIMITS,
                analysis,
                None,
            )
            .unwrap();
            let answer = callee_reads::body_signature(&image, 0x1000, shadow, &NoCallees);
            (analysis, graph, answer)
        };
        let latest = profile::current();
        assert!(latest.has_current_signature_reads());
        // A one-function command reads the callee as `Current` reads it now:
        // the table is recovered and the graph is complete.
        let (analysis, now, _) = read(latest);
        assert!(analysis == AnalysisProfile::Current);
        assert_eq!(now.status, AnalysisStatus::Complete);
        assert!(table_of(&now).is_some());
        {
            // The first build's `Current` read the callee as the plan's
            // analyzer reads it: with the jump unresolved, the graph is not
            // complete and answers nothing. The resumed plan reads the same.
            let _plan = callee_reads::plan_analysis(AnalysisProfile::PreShiftedDispatch);
            let (analysis, resumed, answer) = read(latest);
            assert!(analysis == AnalysisProfile::PreShiftedDispatch);
            assert_ne!(resumed.status, AnalysisStatus::Complete);
            assert!(table_of(&resumed).is_none());
            assert_eq!(answer, None);
            // A plan that analyzes under `Current` reads as commands do.
            let _current = callee_reads::plan_analysis(AnalysisProfile::Current);
            let (analysis, graph, _) = read(latest);
            assert!(analysis == AnalysisProfile::Current);
            assert_eq!(graph.status, AnalysisStatus::Complete);
        }
        // The guard is gone with its scope.
        assert!(read(latest).0 == AnalysisProfile::Current);
        // Before the layer, reads keep the pinned analyzer whatever the plan.
        let _plan = callee_reads::plan_analysis(AnalysisProfile::PreShiftedDispatch);
        assert!(
            read(profile::before_current_signature_reads()).0
                == callee_reads::pinned_analysis_profile(&image)
        );
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod pe_noreturn_closure_tests {
    use super::*;
    use crate::strings::fixtures;

    const LIMITS: Limits = Limits {
        max_instructions: 256,
        max_blocks: 64,
    };
    const BASE: u64 = 0x1_4000_0000;
    /// `configure`: its call of the chain's head at 0x1058 is followed by the
    /// code a branch reaches when the first probe fails.
    const CONFIGURE: u64 = BASE + 0x1050;
    const CALL: u64 = BASE + 0x1058;
    /// The chain from the head down: each calls the next and is followed by
    /// the next function, as GCC and Clang place them.
    const CHAIN: [u64; 5] = [
        BASE + 0x1040,
        BASE + 0x1030,
        BASE + 0x1020,
        BASE + 0x1010,
        BASE + 0x1000,
    ];

    fn rel32(from_next: u32, to: u32) -> [u8; 4] {
        (to.wrapping_sub(from_next) as i32).to_le_bytes()
    }

    /// A PE32+ x64 DLL-like image (base 0x140000000) built here:
    ///
    /// `.text` (RVA 0x1000):
    /// - 0x1000 `leave`: `sub rsp, 0x28; call [rip -> IAT ExitProcess]; nop`
    /// - 0x1010: `sub rsp, 0x28; call 0x1070; call 0x1000; nop` (reports,
    ///   then leaves: one call returns, the path ends in the second)
    /// - 0x1020, 0x1030, 0x1040: `sub rsp, 0x28; call <the one before>; nop`
    /// - 0x1050 `configure`: `sub rsp, 0x28; test ecx, ecx; js 0x105d;
    ///   call 0x1040; 0x105d: mov eax, -1; add rsp, 0x28; ret`
    /// - 0x1070: `xor eax, eax; ret`
    ///
    /// The bytes between functions are NOPs. `.rdata` (RVA 0x2000) holds
    /// the unwind information (`sub rsp, 0x28`, no flag; and a copy with
    /// `UNW_FLAG_EHANDLER` naming 0x1070), the exception directory (one row
    /// per function but the leaf at 0x1070) and the import `name` of
    /// `library` (`KERNEL32.dll!ExitProcess` for [`image`]). With
    /// `handler_at`, the row of that function names the unwind information
    /// with the handler.
    pub(crate) fn image(handler_at: Option<u64>) -> Vec<u8> {
        image_importing(handler_at, "KERNEL32.dll", "ExitProcess")
    }

    fn image_importing(handler_at: Option<u64>, library: &str, name: &str) -> Vec<u8> {
        let mut text = vec![0x90_u8; 0x80];
        let put = |bytes: &mut Vec<u8>, at: usize, value: &[u8]| {
            bytes[at..at + value.len()].copy_from_slice(value);
        };
        const SUB: [u8; 4] = [0x48, 0x83, 0xec, 0x28];
        const IAT: u32 = 0x2150;
        // leave
        put(&mut text, 0x00, &SUB);
        put(&mut text, 0x04, &[0xff, 0x15]);
        put(&mut text, 0x06, &rel32(0x100a, IAT));
        // 0x1010: report, then leave
        put(&mut text, 0x10, &SUB);
        put(&mut text, 0x14, &[0xe8]);
        put(&mut text, 0x15, &rel32(0x1019, 0x1070));
        put(&mut text, 0x19, &[0xe8]);
        put(&mut text, 0x1a, &rel32(0x101e, 0x1000));
        for (at, callee) in [(0x20_u32, 0x1010_u32), (0x30, 0x1020), (0x40, 0x1030)] {
            put(&mut text, at as usize, &SUB);
            put(&mut text, at as usize + 4, &[0xe8]);
            put(&mut text, at as usize + 5, &rel32(0x1000 + at + 9, callee));
        }
        // configure
        put(&mut text, 0x50, &SUB);
        put(&mut text, 0x54, &[0x85, 0xc9, 0x78, 0x05, 0xe8]);
        put(&mut text, 0x59, &rel32(0x105d, 0x1040));
        put(&mut text, 0x5d, &[0xb8, 0xff, 0xff, 0xff, 0xff]);
        put(&mut text, 0x62, &[0x48, 0x83, 0xc4, 0x28, 0xc3]);
        put(&mut text, 0x70, &[0x31, 0xc0, 0xc3]);

        let mut rdata = vec![0_u8; 0x200];
        // UNWIND_INFO: version 1, prolog 4, one code: UWOP_ALLOC_SMALL 0x28.
        put(
            &mut rdata,
            0x00,
            &[0x01, 0x04, 0x01, 0x00, 0x04, 0x42, 0x00, 0x00],
        );
        // The same with UNW_FLAG_EHANDLER and its handler.
        put(
            &mut rdata,
            0x10,
            &[0x09, 0x04, 0x01, 0x00, 0x04, 0x42, 0x00, 0x00],
        );
        put(&mut rdata, 0x18, &0x1070_u32.to_le_bytes());
        let rows = [
            (0x1000_u32, 0x100b_u32),
            (0x1010, 0x101f),
            (0x1020, 0x102a),
            (0x1030, 0x103a),
            (0x1040, 0x104a),
            (0x1050, 0x1067),
        ];
        for (index, (start, end)) in rows.into_iter().enumerate() {
            let unwind = if handler_at == Some(BASE + u64::from(start)) {
                0x2010_u32
            } else {
                0x2000
            };
            let at = 0x20 + 12 * index;
            put(&mut rdata, at, &start.to_le_bytes());
            put(&mut rdata, at + 4, &end.to_le_bytes());
            put(&mut rdata, at + 8, &unwind.to_le_bytes());
        }
        // Import descriptor, then a null one.
        put(&mut rdata, 0x100, &0x2140_u32.to_le_bytes()); // OriginalFirstThunk
        put(&mut rdata, 0x10c, &0x21a0_u32.to_le_bytes()); // Name
        put(&mut rdata, 0x110, &IAT.to_le_bytes()); // FirstThunk
        put(&mut rdata, 0x140, &0x2160_u64.to_le_bytes()); // ILT
        put(&mut rdata, 0x150, &0x2160_u64.to_le_bytes()); // IAT
        put(&mut rdata, 0x162, name.as_bytes());
        put(&mut rdata, 0x1a0, library.as_bytes());

        let mut bytes = fixtures::pe64_sections(&text, &rdata);
        let directories = 0x98 + 112;
        let mut directory = |index: usize, rva: u32, size: u32| {
            let at = directories + 8 * index;
            bytes[at..at + 4].copy_from_slice(&rva.to_le_bytes());
            bytes[at + 4..at + 8].copy_from_slice(&size.to_le_bytes());
        };
        directory(1, 0x2100, 40);
        directory(3, 0x2020, 12 * rows.len() as u32);
        directory(12, IAT, 16);
        bytes
    }

    fn graph(bytes: &[u8], name: &str, profile: AnalysisProfile) -> Result<FunctionGraph> {
        let scratch = fixtures::Scratch::new(name);
        let path = fixtures::write(&scratch.0, bytes);
        let image = Image::open(&path)?;
        analyze_function_with_profile(&image, CONFIGURE, LIMITS, profile, None)
    }

    fn call_falls_through(graph: &FunctionGraph) -> bool {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == CALL)
            .is_some_and(|record| !record.successors.is_empty())
    }

    /// `Current` proves the chain five calls deep: `leave` ends in the
    /// import slot of `ExitProcess`, each function above ends in a call of
    /// a proven one, and the exception directory shows that no handler
    /// covers any of them. `configure`'s call then ends its path instead
    /// of running on into the code a branch reaches. Sweep v139
    /// (`PreShiftedDispatch`) and earlier PE x64 profiles look two calls
    /// deep and keep the fallthrough they had.
    #[test]
    fn current_settles_a_pe_x64_chain_that_ends_in_an_import() -> Result<()> {
        let bytes = image(None);
        let current = graph(&bytes, "pe-noreturn-chain", AnalysisProfile::Current)?;
        assert!(!call_falls_through(&current), "{:?}", current.warnings);
        assert!(
            current
                .warnings
                .iter()
                .any(|warning| warning.starts_with(&format!(
                    "{NORETURN_WARNING_PREFIX}call at 0x{CALL:x} to 0x{:x}: every path",
                    CHAIN[0]
                ))),
            "{:?}",
            current.warnings
        );
        let text = crate::decompile::pipeline::run(
            &current,
            &crate::decompile::pipeline::Context::current(),
        )
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
        assert!(text.contains("__no_fallthrough();"), "{text}");
        assert!(!text.contains("__function_end"), "{text}");
        for profile in [
            AnalysisProfile::PreShiftedDispatch,
            AnalysisProfile::PrePeTolerantDirectory,
            AnalysisProfile::PrePeAnySizeDirectory,
        ] {
            let before = graph(&bytes, "pe-noreturn-chain-before", profile)?;
            assert!(call_falls_through(&before));
        }
        Ok(())
    }

    /// The chain may end in a call that raises: `_CxxThrowException` does
    /// not return, and where the exception directory shows that no handler
    /// covers the functions of the chain, nothing in them catches what it
    /// raises, so each of them leaves only by it.
    #[test]
    fn a_handler_free_chain_that_ends_in_a_throw_is_settled() -> Result<()> {
        let bytes = image_importing(None, "VCRUNTIME140.dll", "_CxxThrowException");
        let current = graph(&bytes, "pe-noreturn-throw", AnalysisProfile::Current)?;
        assert!(!call_falls_through(&current), "{:?}", current.warnings);
        // A handler in the chain may catch it and return.
        let bytes = image_importing(Some(CHAIN[3]), "VCRUNTIME140.dll", "_CxxThrowException");
        let current = graph(
            &bytes,
            "pe-noreturn-throw-handler",
            AnalysisProfile::Current,
        )?;
        assert!(call_falls_through(&current), "{:?}", current.warnings);
        Ok(())
    }

    /// A function of the chain whose row declares an exception handler may
    /// catch what its callee raises and return, so nothing above it is
    /// proven, and `configure`'s call keeps its fallthrough: the bytes after
    /// it are `configure`'s own, so no function end is claimed either.
    #[test]
    fn a_handler_in_the_chain_stops_the_proof() -> Result<()> {
        let bytes = image(Some(CHAIN[2]));
        let current = graph(&bytes, "pe-noreturn-handler", AnalysisProfile::Current)?;
        assert!(call_falls_through(&current), "{:?}", current.warnings);
        assert!(
            !current
                .warnings
                .iter()
                .any(|warning| warning.starts_with(FUNCTION_END_WARNING_PREFIX)),
            "{:?}",
            current.warnings
        );
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod pe_dispatch_forms_tests {
    use super::*;
    use crate::strings::fixtures;

    const LIMITS: Limits = Limits {
        max_instructions: 256,
        max_blocks: 64,
    };
    /// `adjust_sample`, the one export of each DLL in
    /// `tests/fixtures/pe_clang_switch`, built by Clang 20 for
    /// `x86_64-w64-windows-gnu`.
    const ENTRY: u64 = 0x1_8000_1000;
    /// The table base in `.rdata` (seven entries at O0 and eight at O2).
    const TABLE: u64 = 0x1_8000_2000;

    /// `-O2`: `mov eax, edx; and ecx, 7; lea rdx, [rip + T];
    /// movsxd rcx, dword ptr [rdx + 4*rcx]; add rcx, rdx; jmp rcx`, no guard.
    pub(crate) const MASKED: &[u8] =
        include_bytes!("../tests/fixtures/pe_clang_switch/switch-O2.dll");
    /// `-O0`: `sub eax, 6; ja` over the selector Clang keeps in `[rsp]`.
    pub(crate) const UNOPTIMIZED: &[u8] =
        include_bytes!("../tests/fixtures/pe_clang_switch/switch-O0.dll");

    fn table_at(graph: &FunctionGraph, jump: u64) -> Option<&crate::jump_table::JumpTableEvidence> {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == jump)
            .and_then(|record| record.jump_table.as_deref())
    }

    /// `bytes` with the one occurrence of `from` replaced by `to`.
    fn patched(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
        assert_eq!(from.len(), to.len());
        let at: Vec<usize> = bytes
            .windows(from.len())
            .enumerate()
            .filter(|(_, window)| *window == from)
            .map(|(at, _)| at)
            .collect();
        assert_eq!(at.len(), 1, "{from:02x?}");
        let mut bytes = bytes.to_vec();
        bytes[at[0]..at[0] + to.len()].copy_from_slice(to);
        bytes
    }

    fn graph_of(bytes: &[u8], profile: AnalysisProfile) -> Result<FunctionGraph> {
        let scratch = fixtures::Scratch::new("pe-dispatch-forms");
        let image = Image::open(&fixtures::write(&scratch.0, bytes))?;
        analyze_function_with_profile(&image, ENTRY, LIMITS, profile, None)
    }

    /// The profiles of saved sweeps and callee reads, which keep the graphs
    /// they had: the jump stays unresolved.
    const EARLIER: [(&str, AnalysisProfile); 3] = [
        ("sweep v124", AnalysisProfile::PrePeAnySizeDirectory),
        ("sweep v129", AnalysisProfile::PeAnySizeDirectory),
        (
            "sweeps v112 to v123, callee reads",
            AnalysisProfile::PrePeUnwindInCode,
        ),
    ];

    /// One-function commands (`Current`) read the masked table: the AND is
    /// the guard, every one of its eight values has a row, and there is no
    /// default. The profiles of saved sweeps leave the jump unresolved.
    #[test]
    fn current_pe_x64_graphs_read_a_masked_table() -> Result<()> {
        let graph = graph_of(MASKED, AnalysisProfile::Current)?;
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{:?}",
            graph.warnings
        );
        let table = table_at(&graph, 0x1_8000_1013).expect("the masked table is recovered");
        assert_eq!(table.encoding, "x86_64_rip_relative_i32");
        assert_eq!(table.selector, "ecx");
        assert_eq!(table.guard_address, 0x1_8000_1002);
        assert_eq!(table.default_address, None);
        assert_eq!(table.table_address, TABLE);
        assert!(table.assumptions.is_empty());
        // Rows 0 to 7 in the order of the source's cases, row 7 the default.
        assert_eq!(
            table
                .entries
                .iter()
                .map(|row| row.target_address - ENTRY)
                .collect::<Vec<_>>(),
            [0x15, 0x2d, 0x1f, 0x23, 0x19, 0x34, 0x3d, 0x29]
        );
        for (name, profile) in EARLIER {
            let graph = graph_of(MASKED, profile)?;
            assert!(table_at(&graph, 0x1_8000_1013).is_none(), "{name}");
            assert_ne!(graph.status, AnalysisStatus::Complete, "{name}");
        }
        Ok(())
    }

    /// A mask of other than the low bits (`and ecx, 6`) does not bound the
    /// selector to the rows, and a path into the instructions between the
    /// AND and the jump bypasses it: neither table is taken.
    #[test]
    fn a_masked_table_needs_a_low_mask_and_no_way_around_it() -> Result<()> {
        // and ecx, 7; lea rdx, [rip + ...]
        let other_mask = patched(
            MASKED,
            &[0x83, 0xe1, 0x07, 0x48, 0x8d, 0x15],
            &[0x83, 0xe1, 0x06, 0x48, 0x8d, 0x15],
        );
        let graph = graph_of(&other_mask, AnalysisProfile::Current)?;
        assert!(table_at(&graph, 0x1_8000_1013).is_none());
        // Case 0, `or eax, 0x52; ret` at 0x180001015, becomes a jump back
        // to the `lea` at 0x180001005, past the AND.
        let bypass = patched(MASKED, &[0x83, 0xc8, 0x52, 0xc3], &[0xeb, 0xee, 0xcc, 0xcc]);
        let graph = graph_of(&bypass, AnalysisProfile::Current)?;
        assert!(table_at(&graph, 0x1_8000_1013).is_none());
        assert_ne!(graph.status, AnalysisStatus::Complete);
        Ok(())
    }

    /// The jump of `bytes`' function stays unresolved under the profile of
    /// one-function commands: the graph keeps no table and is not complete,
    /// and the text has no switch (the jump prints as an indirect jump, or
    /// as an indirect tail call where it is in tail position).
    fn assert_unresolved(bytes: &[u8], case: &str) -> Result<()> {
        let graph = graph_of(bytes, AnalysisProfile::Current)?;
        assert!(table_at(&graph, 0x1_8000_1013).is_none(), "{case}");
        assert_ne!(graph.status, AnalysisStatus::Complete, "{case}");
        let text = crate::decompile::pipeline::run(
            &graph,
            &crate::decompile::pipeline::Context::current(),
        )
        .decompilation
        .text();
        assert!(!text.contains("switch ("), "{case}: {text}");
        assert!(!text.contains("case "), "{case}: {text}");
        Ok(())
    }

    /// The row load must step through the table by its row size: the same
    /// load with another SIB scale (`[rdx + rcx]`, `[rdx + 2*rcx]`,
    /// `[rdx + 8*rcx]` over rows of four bytes) reads other bytes than the
    /// rows, and the jump stays unresolved (a case of PR #55).
    #[test]
    fn a_masked_table_needs_its_row_size_as_the_scale() -> Result<()> {
        // movsxd rcx, dword ptr [rdx + 4*rcx]: SIB 0x8a, scale 4.
        for (sib, scale) in [(0x0a, 1), (0x4a, 2), (0xca, 8)] {
            let bytes = patched(MASKED, &[0x48, 0x63, 0x0c, 0x8a], &[0x48, 0x63, 0x0c, sib]);
            assert_unresolved(&bytes, &format!("scale {scale}"))?;
        }
        Ok(())
    }

    /// Every row must lead to executable code outside the dispatch: one row
    /// that leads into the table itself (`.rdata`) or past the image is
    /// enough to leave the jump unresolved, rather than a switch of the
    /// other rows (a case of PR #55).
    #[test]
    fn a_masked_table_with_a_row_outside_code_is_not_taken() -> Result<()> {
        // Rows 0 and 1, and rows 6 and 7, of the table at 0x180002000: each
        // a signed offset from the table (0xfffff015 is 0x180001015).
        let first = [0x15, 0xf0, 0xff, 0xff, 0x2d, 0xf0, 0xff, 0xff];
        let last = [0x3d, 0xf0, 0xff, 0xff, 0x29, 0xf0, 0xff, 0xff];
        for (case, from, to) in [
            (
                "row 0 at the table",
                first,
                [0x00, 0x00, 0x00, 0x00, 0x2d, 0xf0, 0xff, 0xff],
            ),
            (
                "row 7 past the image",
                last,
                [0x3d, 0xf0, 0xff, 0xff, 0x00, 0x00, 0x00, 0x10],
            ),
        ] {
            assert_unresolved(&patched(MASKED, &from, &to), case)?;
        }
        Ok(())
    }

    /// `Current` (sweep v139, one-function commands) reads the masked table
    /// of an image whose exception directory is larger than the readers of
    /// sweep v124 read in full too; sweep v138 (`PrePeTolerantDirectory`)
    /// analyzed such an image as v129 does, without the dispatch forms
    /// (PR #54 closing the gap issue #16 left).
    #[test]
    fn current_reads_a_masked_table_whatever_the_directory_size() -> Result<()> {
        // Data directory 3, the exception directory, of the DLL's headers,
        // declared with more rows than the readers of v124 read in full, at
        // an address no section holds (so it covers neither the code nor
        // the table).
        const EXCEPTION_DIRECTORY: usize = 0x118;
        let rows = u32::try_from(crate::image::PE_X64_LEGACY_EXCEPTION_ROWS + 1)?;
        let mut large = MASKED.to_vec();
        assert_eq!(large[EXCEPTION_DIRECTORY..EXCEPTION_DIRECTORY + 8], [0; 8]);
        large[EXCEPTION_DIRECTORY..EXCEPTION_DIRECTORY + 4]
            .copy_from_slice(&0x10_0000_u32.to_le_bytes());
        large[EXCEPTION_DIRECTORY + 4..EXCEPTION_DIRECTORY + 8]
            .copy_from_slice(&(rows * 12).to_le_bytes());
        let scratch = fixtures::Scratch::new("pe-dispatch-forms-large");
        let image = Image::open(&fixtures::write(&scratch.0, &large))?;
        assert!(image.pe_x64_large_exception_directory());
        let current =
            analyze_function_with_profile(&image, ENTRY, LIMITS, AnalysisProfile::Current, None)?;
        assert!(table_at(&current, 0x1_8000_1013).is_some());
        for profile in [
            AnalysisProfile::PrePeTolerantDirectory,
            AnalysisProfile::PeAnySizeDirectory,
        ] {
            let graph = analyze_function_with_profile(&image, ENTRY, LIMITS, profile, None)?;
            assert!(table_at(&graph, 0x1_8000_1013).is_none());
        }
        // On the image as built, sweep v138 reads it as `Current` does.
        let graph = graph_of(MASKED, AnalysisProfile::PrePeTolerantDirectory)?;
        assert!(table_at(&graph, 0x1_8000_1013).is_some());
        Ok(())
    }

    /// One-function commands read Clang's unoptimized PE x64 table: the
    /// `sub eax, 6` guard and the selector reloaded from the frame slot the
    /// guard's block stored it to, which the evidence names as its
    /// assumption. The profiles of saved sweeps leave the jump unresolved.
    #[test]
    fn current_pe_x64_graphs_read_an_unoptimized_table() -> Result<()> {
        let graph = graph_of(UNOPTIMIZED, AnalysisProfile::Current)?;
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{:?}",
            graph.warnings
        );
        let table = table_at(&graph, 0x1_8000_1030).expect("the unoptimized table is recovered");
        assert_eq!(table.encoding, "x86_64_rip_relative_i32");
        assert_eq!(table.selector, "memory");
        assert_eq!(table.default_address, Some(0x1_8000_1096));
        assert_eq!(table.table_address, TABLE);
        assert_eq!(table.entries.len(), 7);
        assert_eq!(table.assumptions.len(), 1);
        assert!(table.assumptions[0].contains("frame slot"));
        for (name, profile) in EARLIER {
            let graph = graph_of(UNOPTIMIZED, profile)?;
            assert!(table_at(&graph, 0x1_8000_1030).is_none(), "{name}");
            assert_ne!(graph.status, AnalysisStatus::Complete, "{name}");
        }
        Ok(())
    }
}
