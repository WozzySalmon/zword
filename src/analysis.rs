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
use crate::image::{GoImageFunctions, Image};
use crate::pe_import_calls::{self, PeImportTransfer};
pub use crate::thumb_it::ThumbItSlot;
use crate::thumb_it::{ThumbItState, ThumbItStep};

const READ_CHUNK: usize = 16 * 1024;
const MAX_CACHED_WINDOWS: usize = 4;
const MAX_X86_INSTRUCTION_BYTES: u64 = 15;
const MAX_INSTRUCTIONS_PER_BLOCK: usize = 256;
const HARD_MAX_INSTRUCTIONS: usize = 250_000;
const HARD_MAX_BLOCKS: usize = 20_000;
const MAX_WARNINGS: usize = 128;
/// Prefix of the warning that records why a call has no fallthrough edge.
pub const NORETURN_WARNING_PREFIX: &str = "noreturn: ";
/// Prefix of the warning that records why a direct jump's target is not
/// traversed: it is the start of another function.
pub const TAIL_JUMP_WARNING_PREFIX: &str = "tail jump: ";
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
            crate::sparc::SPARC32_ARCHITECTURE | crate::sparc::SPARC64_ARCHITECTURE
                if format == "elf" =>
            {
                crate::sparc::Variant::for_architecture(architecture).map(Self::Sparc)
            }
            crate::avr::ARCHITECTURE if format == "elf" => Some(Self::Avr),
            architecture if format == "elf" && crate::xtensa::is_xtensa(architecture) => {
                Some(Self::Xtensa)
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
            Self::X86 | Self::X86_32 => MAX_X86_INSTRUCTION_BYTES as usize,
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
            _ => true,
        }
    }

    pub(crate) fn address_space_end(self) -> u64 {
        match self {
            Self::X86_32 | Self::Arm32(_) | Self::MipsI | Self::R5900 => 1 << 32,
            Self::Cell(isa) => isa.address_space_end(),
            Self::Riscv(xlen) => xlen.address_space_end(),
            Self::Power(variant) => variant.address_space_end(),
            Self::Sparc(variant) => variant.address_space_end(),
            Self::Avr => crate::avr::PROGRAM_END,
            Self::Xtensa => 1 << 32,
            Self::Mips(variant) => variant.address_space_end(),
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

pub(crate) fn observed_arm_mode(image: &Image, address: u64) -> Option<ArmMode> {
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
                (image.info.entry == Some(address))
                    .then(|| image.arm32_entry_mode())
                    .flatten()
            }),
    }
}

pub(crate) enum DecodedInstruction {
    X86(iced_x86::Instruction),
    Aarch64(Result<ArmInstruction, ArmDecodeError>, usize),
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
}

impl DecodedInstruction {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::X86(instruction) => instruction.len(),
            Self::Aarch64(_, size) => *size,
            Self::Arm32(instruction) => instruction.len(),
            Self::MipsI(_, len) | Self::R5900(_, len, _) => *len,
            Self::Cell(_, len, _) => *len,
            Self::Riscv(compact) => usize::from(compact.len),
            Self::Power(compact) => usize::from(compact.len),
            Self::Sparc(compact) => usize::from(compact.len),
            Self::Avr(compact) => usize::from(compact.len),
            Self::Xtensa(compact) => usize::from(compact.len),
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
            Self::Aarch64(..) => address.wrapping_add(self.len() as u64),
            Self::Cell(_, len, isa) => {
                address.wrapping_add(*len as u64) & (isa.address_space_end() - 1)
            }
            Self::Riscv(compact) => compact.next_ip(address),
            Self::Power(compact) => compact.next_ip(address),
            Self::Sparc(compact) => compact.next_ip(address),
            Self::Avr(compact) => compact.next_ip(address),
            Self::Xtensa(compact) => compact.next_ip(address),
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
                Some(instruction.near_branch_target())
            }
            Self::Aarch64(Ok(instruction), _) => aarch64::direct_target(address, instruction),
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

impl<'a> InstructionDecoder<'a> {
    pub(crate) fn new(isa: InstructionSet, bytes: &'a [u8], ip: u64) -> Self {
        Self::with_arm32_profile(isa, bytes, ip, DecodeProfile::Parallel)
    }

    fn with_arm32_profile(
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
            InstructionSet::Aarch64 => Self::Aarch64 {
                remaining: bytes,
                ip,
                position: 0,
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
            | Self::Xtensa { remaining, .. } => !remaining.is_empty(),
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
            | Self::Xtensa { position, .. } => *position,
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
            | Self::Xtensa { ip, .. } => *ip,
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
            } => {
                let len = remaining.len().min(aarch64::INSTRUCTION_BYTES);
                let (bytes, rest) = remaining.split_at(len);
                *remaining = rest;
                *position += len;
                *ip = ip.wrapping_add(len as u64);
                DecodedInstruction::Aarch64(aarch64::decode(bytes), len)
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
    /// Original file bytes, encoded as lower-case hexadecimal.
    pub bytes: String,
    pub text: String,
    pub flow: String,
    /// Explicit instruction-level successors, including targets not recovered locally.
    pub successors: Vec<u64>,
    /// Predicate supplied by the contiguous Thumb IT instruction at the origin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thumb_it: Option<ThumbItSlot>,
    /// File-backed evidence for inferred destinations of an indirect jump.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jump_table: Option<crate::jump_table::JumpTableEvidence>,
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
    pub successors: Vec<u64>,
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
    /// Reachable traversal status only; tail jumps may cross function boundaries.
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
mod macho_cleanup;
mod mips_delay;
mod pe_seh;
mod sparc_delay;
pub(crate) use go_recovery::MAX_INSTRUCTIONS as MAX_GO_RECOVERY_INSTRUCTIONS;
pub(crate) use macho_cleanup::MAX_CLEANUP_ROWS;
pub(crate) use macho_cleanup::supported_personality as supported_macho_lsda_personality;
pub use macho_cleanup::{
    ExceptionCallSite, ExceptionCleanup, ExceptionCleanupEvidence, GoPanicRecoveryEvidence,
    MachoLsdaPersonalityEvidence, MachoLsdaTypeTableEvidence, PeExceptionScopeEvidence,
    PeExceptionScopeWitness, PeExceptionTermination, PeFh4Catch, PeFh4Evidence, PeFh4UnwindAction,
};
pub(crate) use mips_delay::{
    BEFORE_SLOT as MIPS_BEFORE_SLOT, LOCAL_CALL as MIPS_LOCAL_CALL, SLOT_END as MIPS_SLOT_END,
};
#[cfg(test)]
pub(crate) use pe_seh::HANDLER_KINDS_IN_CURRENT;
pub(crate) use pe_seh::HANDLER_PROVENANCE_PREFIX;
pub(crate) use pe_seh::{CONTINUATION_ENTRY_WARNING, DETACHED_WARNING_PREFIX};
pub(crate) use sparc_delay::{BEFORE_SLOT as SPARC_BEFORE_SLOT, SLOT_END as SPARC_SLOT_END};

trait CodeSource {
    fn is_executable_address(&self, address: u64) -> bool;
    fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>>;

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
}

impl CodeSource for Image {
    fn windows_system_services(&self) -> bool {
        self.info.format == "pe"
    }

    fn is_executable_address(&self, address: u64) -> bool {
        self.is_executable_address(address)
    }

    fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
        self.read_code(address, max_len)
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
        let bytes = source.read_code(cursor, READ_CHUNK)?;
        if windows.len() >= cache_capacity {
            windows.pop_back();
        }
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

#[derive(Clone, Copy)]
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
    /// From sweep v124 for PE32+ x64, and one-function commands: PE x64
    /// unwind records are also read from read-only code where no loader
    /// write reaches them (analyzer `+reachable-disassembly-pe-unwind-in-code-v1`).
    /// A PE i386 function is analyzed as under `I386Abi`.
    Current,
    /// Sweep v120 for PE i386 inputs, and one-function commands on them
    /// (`Current`): the graphs of v70
    /// (`PreXbeKernelImports`) with import slots and callee stack evidence
    /// for 32-bit calls (`crate::x86_32_abi::annotate`).
    I386Abi,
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
        .filter(|_| isa != InstructionSet::X86_32)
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

pub(crate) fn analyze_function_with_profile(
    image: &Image,
    entry: u64,
    limits: Limits,
    profile: AnalysisProfile,
    inferred_arm_mode: Option<ArmMode>,
) -> Result<FunctionGraph> {
    // One-function commands analyze a PE i386 function as sweep v120 does
    // (tester report H6): `Current` and `PreXbeKernelImports` build the
    // same PE i386 graph, and `I386Abi` adds its import slots and callee
    // stack evidence. No sweep analyzes a PE i386 image under `Current` or
    // `PrePeUnwindInCode` (which is `Current` outside PE x64).
    if matches!(
        profile,
        AnalysisProfile::Current | AnalysisProfile::PrePeUnwindInCode
    ) && image.info.format == "pe"
        && image.info.architecture == "i386"
    {
        return analyze_function_with_profile(
            image,
            entry,
            limits,
            AnalysisProfile::I386Abi,
            inferred_arm_mode,
        );
    }
    // Only `Current` reads PE x64 unwind records in read-only code. Sweeps
    // v112 to v123 arrive as `PrePeUnwindInCode` and keep every other rule
    // of `Current`.
    let unwind_in_code = matches!(profile, AnalysisProfile::Current);
    let profile = match profile {
        AnalysisProfile::PrePeUnwindInCode => AnalysisProfile::Current,
        profile => profile,
    };
    // Earlier PE x64 sweeps reach this function as `PreXbeKernelImports` or
    // an older profile and keep the reader they were made with. Sweep v92
    // uses the by-kind reader with the original continuation rules.
    let pe_handler_kinds = matches!(
        profile,
        AnalysisProfile::Current | AnalysisProfile::PrePeFh4Rethrows
    ) && pe_seh::HANDLER_KINDS_IN_CURRENT;
    analyze_function_as(
        image,
        entry,
        limits,
        profile,
        inferred_arm_mode,
        pe_handler_kinds,
        matches!(profile, AnalysisProfile::Current),
        unwind_in_code,
    )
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
        false,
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
    unwind_in_code: bool,
) -> Result<FunctionGraph> {
    if matches!(profile, AnalysisProfile::I386Abi) {
        let mut graph = analyze_function_as(
            image,
            entry,
            limits,
            AnalysisProfile::PreXbeKernelImports,
            inferred_arm_mode,
            pe_handler_kinds,
            prove_fh4_rethrows,
            unwind_in_code,
        )?;
        crate::x86_32_abi::annotate(image, &mut graph);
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
    let isa = if isa.arm_mode().is_some() {
        let observed = observed_arm_mode(image, entry);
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
        let analyze = |defer_x86_text| {
            let graph = traverse_for_refinement(
                image,
                entry,
                limits,
                isa,
                &[],
                &BTreeMap::new(),
                go,
                decode_profile,
                defer_x86_text,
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
                defer_x86_text,
                early_stack_failure,
                // Only `Current` recovers PowerPC ELF switch tables: sweep
                // v104 arrives as `PrePeUnwindInCode` (`unwind_in_code` is
                // false) and keeps its graphs. DOL graphs always do.
                unwind_in_code || image.info.format == crate::dol::FORMAT,
            )
        };
        // The Intel Mach-O sweep can discard most of the preliminary
        // instruction records. Their bytes and control flow still guide
        // refinement, but nothing there reads their assembly text.
        let defer_x86_text = isa == InstructionSet::X86 && image.info.format == "macho";
        let mut graph = analyze(defer_x86_text)?;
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
    if function_bounds {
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
    if !matches!(isa, InstructionSet::X86 | InstructionSet::Aarch64) {
        return;
    }
    use crate::ir::CallConvention;
    let convention = match (image.info.format.as_str(), image.info.architecture.as_str()) {
        ("pe", "x86_64") => CallConvention::MicrosoftX64,
        ("elf" | "macho", "x86_64") => CallConvention::SysvAmd64,
        ("elf" | "macho" | "pe", "aarch64") => CallConvention::Aapcs64,
        _ => return,
    };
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
    if targets.is_empty() {
        return;
    }

    // Only registers named by the caller can be read after a call. Flags
    // are implicit; they count even when no instruction spells their names.
    let words = || {
        instructions().flat_map(|record| {
            record
                .text
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|word| !word.is_empty())
        })
    };
    let (arm, x86) = match image.info.architecture.as_str() {
        "aarch64" => (
            words()
                .filter_map(aarch64_callee_register)
                .fold(0_u32, |named, register| named | (1 << register)),
            BTreeSet::new(),
        ),
        "x86_64" => {
            // One bit per candidate named, then the set of their roots:
            // every word of the function's text is looked up, so the
            // lookup is a search of one sorted table.
            let found = words()
                .filter_map(x86_callee_register)
                .fold(0_u32, |named, register| named | (1 << register));
            let named = X86_CALLEE_REGISTERS
                .iter()
                .enumerate()
                .filter(|(register, _)| found & (1 << register) != 0)
                .map(|(_, root)| *root)
                .collect();
            (0, named)
        }
        _ => return,
    };
    let named = |root: &str| {
        matches!(root, "flags" | "nzcv")
            || x86.contains(root)
            || (root.starts_with('x')
                && aarch64_callee_register(root).is_some_and(|register| arm & (1 << register) != 0))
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
        kept.insert(
            target,
            summary
                .kept
                .iter()
                .filter(|root| named(root))
                .map(|root| (*root).to_owned())
                .collect::<Vec<_>>(),
        );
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
        written.insert(target, outputs);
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

/// The x86-64 registers a callee may hand back unchanged outside the
/// convention's preserved set, in the order their names are tried.
const X86_CALLEE_REGISTERS: [&str; 15] = [
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "r8", "r9", "r10", "r11", "r12", "r13", "r14",
    "r15",
];

/// The register of [`X86_CALLEE_REGISTERS`], by position, that `word`
/// names in an instruction's text: the first whose
/// [`crate::callee_effects::text_names`] list it.
fn x86_callee_register(word: &str) -> Option<usize> {
    /// The names sorted, each with its register, and the shortest and
    /// longest name's length.
    static NAMES: std::sync::OnceLock<(Vec<(String, usize)>, usize, usize)> =
        std::sync::OnceLock::new();
    let (names, shortest, longest) = NAMES.get_or_init(|| {
        let mut names: Vec<(String, usize)> = Vec::new();
        for (register, root) in X86_CALLEE_REGISTERS.iter().enumerate() {
            for name in crate::callee_effects::text_names(root) {
                if !names.iter().any(|(known, _)| *known == name) {
                    names.push((name, register));
                }
            }
        }
        names.sort();
        let lengths = || names.iter().map(|(name, _)| name.len());
        let (shortest, longest) = (lengths().min().unwrap_or(0), lengths().max().unwrap_or(0));
        (names, shortest, longest)
    });
    if word.len() < *shortest || word.len() > *longest {
        return None;
    }
    names
        .binary_search_by(|(name, _)| name.as_str().cmp(word))
        .ok()
        .map(|at| names[at].1)
}

/// The caller's exact lowercase register spellings, with no leading zero.
fn aarch64_callee_register(word: &str) -> Option<u32> {
    match word.as_bytes() {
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
        let instruction =
            Decoder::with_ip(64, bytes, record.address, DecoderOptions::NONE).decode();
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
    let instruction = Decoder::with_ip(64, bytes, record.address, DecoderOptions::NONE).decode();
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
    defer_x86_text: bool,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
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
            defer_x86_text,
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
        .then_some(image);
    let mut noreturn = BTreeMap::new();
    let mut tables: Vec<crate::jump_table::Dispatch> = Vec::new();
    let mut proposals = TableProposals::default();
    for _ in 0..MAX_REFINEMENTS {
        let mut changed = false;
        for (address, evidence) in noreturn_calls(image, &graph, isa, depth) {
            changed |= noreturn.insert(address, evidence).is_none();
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
    // Last, on the graph that is returned: the checks above read the
    // warnings of the graphs they verify.
    if let Some(warning) = proposals.warning() {
        push_warning(&mut graph.warnings, warning);
    }
    Ok(graph)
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
        InstructionSet::Power(crate::power::Variant::Ppc32 | crate::power::Variant::Ppc32Gekko)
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
        let opens = read_word(target).is_some_and(|first| {
            first == MFLR_R0 || (first >> 16 == 0x9421 && first & 0x8000 != 0)
        });
        let thunk = record.address == graph.entry;
        if !(opens || popped || thunk) {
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
    if record.bytes.len() != 8 {
        return None;
    }
    let mut raw = [0_u8; 4];
    for (slot, pair) in raw.iter_mut().zip(record.bytes.as_bytes().chunks_exact(2)) {
        *slot = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(u32::from_le_bytes(raw))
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
                Some(bytes) => {
                    Decoder::with_ip(64, bytes, record.address, DecoderOptions::NONE).decode()
                }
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
            crate::jump_table::infer_all(image, graph, extended, pe_profile)
        }
        ("elf" | "macho" | "pe", "aarch64") => {
            let mut tables = crate::aarch64_jump_table::infer_all(image, graph, bounded_dispatch);
            if bounded_dispatch {
                tables.extend(crate::aarch64_jump_table::infer_bounded_absolute(
                    image, graph, extended,
                ));
            }
            tables
        }
        ("elf", crate::riscv::RV64_ARCHITECTURE | crate::riscv::RV32_ARCHITECTURE) => {
            crate::riscv_jump_table::infer_all(image, graph)
        }
        ("elf", crate::power::PPC32_ARCHITECTURE) if power_switches => {
            crate::power_jump_table::infer_all(image, graph)
        }
        (crate::dol::FORMAT, crate::power::PPC32_ARCHITECTURE) => {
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
    if !(1..=buffer.len()).contains(&size) || record.bytes.len() != size * 2 {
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
                                format!("call at 0x{address:x} to 0x{target:x}: {reason}"),
                                true,
                            ));
                        }
                        let (mut reason, needs_call_site) =
                            noreturn_target(image, target, isa, depth)?;
                        if needs_call_site {
                            let next = address.checked_add(u64::from(record.size))?;
                            reason = format!("{reason}, and {}", dead_fallthrough(image, isa, next)?);
                        }
                        Some((
                            format!("call at 0x{address:x} to 0x{target:x}: {reason}"),
                            !needs_call_site,
                        ))
                    })
                }
                "indirect_call" => {
                    pe_import_calls::find_slot(isa, block, index).and_then(|slot| {
                        image.noreturn_slot_name(slot.slot_address).map(|name| {
                            (
                                format!(
                                    "call at 0x{address:x} through import slot 0x{:x}: {name} does not return",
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
                // never stands for that function on its own.
                let strong = strong && !raises_catchable(&evidence);
                found.push((
                    address,
                    format!("{NORETURN_WARNING_PREFIX}{evidence}"),
                    strong,
                ));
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
    if let Some(name) = image.noreturn_names().entries.get(&target) {
        return Some((format!("{name} does not return"), false));
    }
    if let Some((slot, name)) = import_stub(image, target, isa) {
        return Some((noreturn_import_reason(slot, &name), false));
    }
    if depth == 0 {
        return None;
    }
    proves_no_return(image, target, isa, depth - 1).map(|proof| {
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
    })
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
    /// Padding skipped: one alignment unit of either architecture.
    const MAX_PADDING: u64 = 16;
    if !image.is_executable_address(next) {
        return Some(format!("no executable byte follows the call at 0x{next:x}"));
    }
    let extents = image.function_extents();
    let bytes = image.read_code(next, MAX_PADDING as usize + 15).ok()?;
    let mut offset = 0_u64;
    while offset <= MAX_PADDING {
        let cursor = next.checked_add(offset)?;
        if extents.contains_key(&cursor) {
            return Some(format!(
                "a declared function starts at 0x{cursor:x}, after the call"
            ));
        }
        let rest = bytes.get(offset as usize..)?;
        match isa {
            InstructionSet::X86 | InstructionSet::X86_32 => {
                let DecodedInstruction::X86(instruction) =
                    InstructionDecoder::new(isa, rest, cursor).decode()
                else {
                    return None;
                };
                match instruction.mnemonic() {
                    Mnemonic::Int3 | Mnemonic::Ud2 => {
                        return Some(format!("a trap follows the call at 0x{cursor:x}"));
                    }
                    Mnemonic::Nop if instruction.len() != 0 => offset += instruction.len() as u64,
                    _ => return None,
                }
            }
            InstructionSet::Aarch64 => {
                let word = u32::from_le_bytes(rest.get(..4)?.try_into().ok()?);
                // UDF #imm16, or BRK #imm16.
                if word >> 16 == 0 || word & 0xffe0_001f == 0xd420_0000 {
                    return Some(format!("a trap follows the call at 0x{cursor:x}"));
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
                    return Some(format!("a trap follows the call at 0x{cursor:x}"));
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
            | InstructionSet::Mips(_) => {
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

/// The import slot a stub at `target` jumps through.
fn stub_slot(image: &Image, target: u64, isa: InstructionSet) -> Option<u64> {
    if !image.is_executable_address(target) {
        return None;
    }
    let bytes = image.read_code(target, 20).ok()?;
    let slot = match isa {
        InstructionSet::X86 => {
            let mut decoder = Decoder::with_ip(64, &bytes, target, DecoderOptions::NONE);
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
/// The recursion ends because every nested examination has a smaller depth.
fn proves_no_return(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    depth: u32,
) -> Option<NoReturnProof> {
    // Under an ARM64X scope the answer also depends on the code map and the
    // instruction set, which the remembered key then carries.
    let key = if hybrid_scope::active() {
        depth | 1 << 31 | u32::from(isa == InstructionSet::X86) << 30
    } else {
        depth
    };
    if let Some(known) = image.noreturn_proof(target, key) {
        return known;
    }
    let proof = (|| {
        if isa.arm_mode().is_some() || !isa.is_aligned(target) {
            return None;
        }
        // These private graphs are inspected only for bytes, flow and
        // edges. A published graph always uses the rendering traversal.
        let analyze = |noreturn: &BTreeMap<u64, String>| {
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
        };
        let mut graph = analyze(&BTreeMap::new()).ok()?;
        let strengths = noreturn_calls_with_strength(image, &graph, isa, depth);
        let all_strong = strengths.iter().all(|(_, _, strong)| *strong);
        let noreturn: BTreeMap<u64, String> = strengths
            .into_iter()
            .map(|(address, evidence, _)| (address, evidence))
            .collect();
        if !noreturn.is_empty() {
            graph = analyze(&noreturn).ok()?;
        }
        let explained = graph.warnings.iter().all(|warning| {
            warning.starts_with(NORETURN_WARNING_PREFIX)
                || warning.starts_with("unresolved indirect call at")
                || warning.starts_with("interrupt or exception at")
        });
        let closed = graph.blocks.iter().all(|block| {
            block.successors.iter().all(|successor| {
                graph
                    .blocks
                    .binary_search_by_key(successor, |block| block.start)
                    .is_ok()
            }) && block.instructions.iter().all(|record| {
                match record.flow.as_str() {
                    "next" | "call" | "indirect_call" | "conditional_branch" | "branch" => true,
                    // UD2 and INT 29h (__fastfail) on x86; UDF and BRK #1 on
                    // AArch64. A breakpoint can be continued and proves nothing.
                    "trap" => match isa {
                        InstructionSet::X86 | InstructionSet::X86_32 => {
                            matches!(record.bytes.as_str(), "0f0b" | "cd29")
                        }
                        InstructionSet::Aarch64 => {
                            record.bytes == "200020d4" || record.bytes.ends_with("0000")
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
                            matches!(record.bytes.as_str(), "000000" | "6df0")
                        }
                        InstructionSet::Mips(_) => false,
                        // UNIMP (C.UNIMP, or CSRRW zero, cycle, zero) is
                        // illegal by definition; EBREAK can be continued.
                        InstructionSet::Riscv(_) => {
                            matches!(record.bytes.as_str(), "0000" | "731000c0")
                        }
                        // `trap` (tw 31,0,0) in either byte order.
                        InstructionSet::Power(_) => {
                            matches!(record.bytes.as_str(), "7fe00008" | "0800e07f")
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
            && image.unwind_facts().without_handlers.contains(&target)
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
    })();
    image.record_noreturn_proof(target, key, proof);
    proof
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
    reentry_image: Option<&Image>,
) -> Option<Vec<crate::jump_table::ReentryGuardEvidence>> {
    let acceptable = graph.status == AnalysisStatus::Complete
        || (relaxed
            && graph.warnings.iter().all(|warning| {
                warning.starts_with(NORETURN_WARNING_PREFIX)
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
                let image = reentry_image?;
                if owner.is_none() {
                    let range = image.pe_x64_unwind_owner_extent(graph.entry)?;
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
        record.text = instruction.text(&mut formatter);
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
    defer_x86_text: bool,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
) -> Result<FunctionGraph> {
    if defer_x86_text {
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

/// The ordered index answers overlap queries and controls artifact order.
/// Keeping only slot numbers in it avoids shifting whole instruction records
/// during tree insertions. Decoding appends records until the final Thumb
/// pruning pass, which clears dead slots without changing surviving indexes.
#[derive(Default)]
struct DecodedInstructions {
    slots: BTreeMap<u64, usize>,
    records: Vec<Option<InstructionRecord>>,
}

impl DecodedInstructions {
    fn insert(&mut self, record: InstructionRecord) {
        match self.slots.entry(record.address) {
            std::collections::btree_map::Entry::Occupied(entry) => {
                self.records[*entry.get()] = Some(record);
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(self.records.len());
                self.records.push(Some(record));
            }
        }
    }

    fn into_sorted(self) -> impl Iterator<Item = (u64, InstructionRecord)> {
        let Self { slots, mut records } = self;
        slots.into_iter().map(move |(address, slot)| {
            (
                address,
                records[slot].take().expect("live instruction slot"),
            )
        })
    }

    fn get(&self, address: &u64) -> Option<&InstructionRecord> {
        self.records[*self.slots.get(address)?].as_ref()
    }

    fn get_mut(&mut self, address: &u64) -> Option<&mut InstructionRecord> {
        self.records[*self.slots.get(address)?].as_mut()
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_seeded_with_text<const RENDER_TEXT: bool, const DEFER_X86_TEXT: bool>(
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
    // Iced initializes its x86 formatting tables on first use.
    let mut formatter = None;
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
    let enable_thumb_it = arm_mode == Some(ArmMode::Thumb)
        && matches!(
            profile,
            AnalysisProfile::Current
                | AnalysisProfile::PreArm32Transfers
                | AnalysisProfile::PreArm32Parallel
        );
    let arm32_profile = match profile {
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
            let mut advanced = false;
            let mut stop_path = false;

            while decoder.can_decode() {
                let position = decoder.position();
                let current = decoder.ip();
                // Refresh the buffer before decoding a potentially split instruction.
                if bytes.len() - position < max_instruction_bytes
                    && ((!matches!(isa, InstructionSet::X86_32 | InstructionSet::Arm32(_)))
                        || position != 0)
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
                    && let Some((&owner, _)) = decoded
                        .slots
                        .range(current.saturating_add(1)..current.saturating_add(length as u64))
                        .next()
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
                let mut successors = Vec::new();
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
                            if let Some(target) = instruction.direct_target(current).or_else(|| {
                                power_return_site(&instruction, &bytes[position..], current)
                            }) {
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
                                jump_table = Some(dispatch.evidence.clone());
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
                    bytes: hex(source_bytes),
                    text: if RENDER_TEXT && (!DEFER_X86_TEXT || original_flow.is_none()) {
                        instruction.text(&mut formatter)
                    } else {
                        String::new()
                    },
                    flow: label.to_owned(),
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
    Ok(finalize(
        entry,
        extra_entries,
        decoded.into_sorted(),
        leaders,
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
        instruction.flow = "thumb_it_conflict".to_owned();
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
        .filter_map(|(&addr, &slot)| {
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
    for &slot in decoded.slots.values() {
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
            instruction.flow = "thumb_it_conflict".to_owned();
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
    mut warnings: Vec<String>,
    mut partial: bool,
    limits: Limits,
) -> FunctionGraph {
    let mut blocks = Vec::new();
    let mut current = Vec::new();
    let mut expected_next = None;

    for (address, record) in decoded {
        let starts_new =
            !current.is_empty() && (leaders.contains(&address) || expected_next != Some(address));
        if starts_new {
            push_block(&mut blocks, &mut current);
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
        current.push(record);
        if terminal {
            push_block(&mut blocks, &mut current);
            expected_next = None;
        } else if current.len() == MAX_INSTRUCTIONS_PER_BLOCK {
            push_block(&mut blocks, &mut current);
        }
    }
    push_block(&mut blocks, &mut current);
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
    if let Some((&start, &slot)) = decoded.slots.range(..=address).next_back() {
        let instruction = decoded.records[slot]
            .as_ref()
            .expect("live instruction slot");
        if start != address && address < start.saturating_add(instruction.size as u64) {
            return Some(start);
        }
    }
    None
}

fn push_warning(warnings: &mut Vec<String>, message: String) {
    if warnings.len() < MAX_WARNINGS {
        warnings.push(message);
    } else if warnings.len() == MAX_WARNINGS {
        warnings.push("additional warnings omitted after limit".to_owned());
    }
}

fn push_block(blocks: &mut Vec<Block>, current: &mut Vec<InstructionRecord>) {
    if current.is_empty() {
        return;
    }
    // Keep the assembly buffer for the next block and size the retained
    // allocation to this block's instruction count.
    let instructions: Vec<_> = current.drain(..).collect();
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
mod tests {
    use super::*;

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
            "xmm0", "rcxd", "cxx", "ｒax",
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
            assert_eq!(x86_callee_register(&word), prior, "{word:?}");
        }
        // Every name of every register is found, under the first register
        // that lists it.
        for names in &aliases {
            for name in names {
                let first = aliases.iter().position(|names| names.contains(name));
                assert_eq!(x86_callee_register(name), first, "{name:?}");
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
            assert_eq!(aarch64_callee_register(&word), prior, "{word:?}");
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
        assert_eq!(instructions[0].successors, [0x1004]);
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
        assert_eq!(graph.blocks[0].instructions[0].successors, [0x1004]);
        assert_eq!(graph.blocks[0].successors, [0x1008]);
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
                (0x1000, "next".to_owned()),
                (0x1003, "next".to_owned()),
                (0x1008, "next".to_owned()),
                (0x100a, "next".to_owned()),
                (0x100c, "return".to_owned()),
            ]
        );
        assert_eq!(current.status, AnalysisStatus::Complete);
        // Outside a PE image INT 2Eh is a plain software interrupt.
        let elf = run(&TestCode(bytes.clone()), AnalysisProfile::Current);
        assert_eq!(flows(&elf)[3], (0x100a, "trap".to_owned()));
        assert_eq!(elf.status, AnalysisStatus::Partial);
        // Profiles up to v45 keep their shipped graphs: SYSCALL is a call
        // without a target and INT 2Eh a trap.
        let shipped = run(&pe, AnalysisProfile::PreFunctionBounds);
        let shipped_flows = flows(&shipped);
        assert_eq!(shipped_flows[2], (0x1008, "call".to_owned()));
        assert_eq!(shipped_flows[3], (0x100a, "trap".to_owned()));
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
        assert_eq!(graph.blocks[0].successors, [0x1010]);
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
        inconsistent.blocks[0].instructions[0].bytes = "00".to_owned();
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
        assert_eq!(predicated.successors, [0x1008, 0x1004]);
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
        assert_eq!(graph.blocks[0].successors, [0x1002]);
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
        assert_eq!(graph.blocks[0].successors, [0x1002]);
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
        assert_eq!(graph.blocks[0].successors, [0x100a, 0x1003]);
        assert_eq!(graph.blocks[1].successors, [0x100c]);
        assert_eq!(graph.call_targets, [0x100d]);
        assert!(!graph.blocks.iter().any(|block| block.start == 0x100d));
    }

    #[test]
    fn i386_preserves_operand_width_and_rejects_unbacked_decode() {
        let narrow = analyze_i386(&[0x66, 0xe9, 0xfd, 0xef]);
        assert_eq!(narrow.status, AnalysisStatus::Partial);
        assert_eq!(narrow.blocks[0].successors, [1]);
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
        assert_eq!(graph.blocks[1].successors, [0x100c, 0x1008]);
        assert_eq!(graph.blocks[2].successors, [0x1004]);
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
        assert_eq!(graph.blocks[0].successors, vec![0x1006, 0x1004]);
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
        assert_eq!(graph.blocks[0].successors, vec![0x1004]);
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
        assert_eq!(graph.blocks[0].successors, vec![0x1100]);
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
                bytes: hex(&word.to_le_bytes()),
                text: String::new(),
                flow: String::new(),
                successors: Vec::new(),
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
            successors: Vec::new(),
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
            bytes: hex(bytes),
            text: String::new(),
            flow: "indirect_branch".to_owned(),
            successors: Vec::new(),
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
            .to_owned();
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
            record.flow = if index == 0 { "call" } else { "indirect_call" }.to_owned();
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
