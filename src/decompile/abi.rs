//! Calling-convention tables and a pure parameter-location assigner.
//!
//! Everything here is plain data: no IR, SSA or HIR types. A consumer hands
//! [`assign`] an [`AbiModel`] and the *kinds* of a call's parameters and gets
//! back, per parameter, the register(s) or stack slot the convention puts it
//! in. Nothing in this module looks at code bytes, so every answer is a rule
//! of the published convention applied to the prototype it was given; it says
//! nothing about whether a particular function actually follows that
//! convention. Where the prototype does not carry enough information for the
//! rule (a by-value aggregate of unknown size, `long double` on a platform
//! where compilers disagree) the location is [`Place::Unknown`] and every
//! location that depends on it is marked `certain: false`. Where the
//! compilers that implement a convention are known to place an argument
//! differently (each such rule says so in a comment: a 128-bit integer with
//! one System V register left, i386 `__fastcall` after a 64-bit or aggregate
//! argument, a two-register value at `x7` in a Windows arm64 variadic call),
//! the documented placement is returned with `certain: false`, or no
//! placement at all, and the assignment is `Partial`.
//!
//! Sources, by table:
//! - System V AMD64: "System V Application Binary Interface, AMD64
//!   Architecture Processor Supplement", section 3.2.3.
//! - Microsoft x64: Microsoft Learn, "x64 calling convention" and "x64 ABI
//!   conventions".
//! - AAPCS64: Arm IHI 0055 "Procedure Call Standard for the Arm 64-bit
//!   Architecture", section 6.8 (rules C.1-C.17); Apple, "Writing ARM64 code
//!   for Apple platforms"; Microsoft Learn, "Overview of ARM64 ABI
//!   conventions".
//! - i386: Microsoft Learn, "Argument passing and naming conventions"
//!   (`__cdecl`, `__stdcall`, `__fastcall`, `__thiscall`).
//! - AAPCS32: Arm IHI 0042 "Procedure Call Standard for the Arm Architecture",
//!   section 6 (base and VFP variants).
//! - MIPS O32: "System V Application Binary Interface, MIPS RISC Processor
//!   Supplement", chapter 3. This profile covers word-sized scalar integers
//!   and pointers only.
//! - Go: "Go internal ABI specification" (ABIInternal), amd64 and arm64
//!   architecture sections.
//! - PowerPC: "64-Bit ELF V2 ABI Specification: Power Architecture"
//!   (OpenPOWER), section 2.2; "64-bit PowerPC ELF Application Binary
//!   Interface Supplement 1.9" (ELFv1), section 3.2; "System V Application
//!   Binary Interface, PowerPC Processor Supplement" (32-bit), chapter 3.
//!   These profiles cover scalar integers up to the register width and
//!   `float`/`double`.
//! - RISC-V LP64D: "RISC-V ABIs Specification" (psABI), "Integer Calling
//!   Convention" and "Hardware Floating-point Calling Convention". This
//!   profile covers scalar integers up to 8 bytes and `float`/`double`.
//!
//! Register names are the root names the lifters in `crate::ir` use
//! (`rdi`, `xmm0`, `x0`, `v0`, `eax`, ...). The unit tests at the bottom
//! compare these tables with `crate::ir::CallConvention` so the two cannot
//! drift apart.

/// C data model: the width of `long` and of pointers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataModel {
    /// 64-bit `long` and pointers (Linux, BSD, macOS on 64-bit targets).
    Lp64,
    /// 32-bit `long`, 64-bit pointers (64-bit Windows).
    Llp64,
    /// 32-bit `long` and pointers.
    Ilp32,
    /// 32-bit `int` and pointers with 64-bit `long` (PlayStation 2 EE-GCC
    /// and the Sony SDK headers: `sizeof(long) == 8` on 64-bit GPRs).
    Ilp32Long64,
}

impl DataModel {
    pub const fn pointer_bytes(self) -> u8 {
        match self {
            Self::Lp64 | Self::Llp64 => 8,
            Self::Ilp32 | Self::Ilp32Long64 => 4,
        }
    }

    pub const fn long_bytes(self) -> u8 {
        match self {
            Self::Lp64 | Self::Ilp32Long64 => 8,
            Self::Llp64 | Self::Ilp32 => 4,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Lp64 => "lp64",
            Self::Llp64 => "llp64",
            Self::Ilp32 => "ilp32",
            Self::Ilp32Long64 => "ilp32_long64",
        }
    }
}

/// Convention keyword written on a declaration (`__stdcall`, ...).
///
/// `C` is "no keyword, or `__cdecl`": the platform's default C convention.
/// The keywords only select a different convention on i386; see
/// [`AbiId::for_declared`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeclaredConvention {
    C,
    Stdcall,
    Fastcall,
    Thiscall,
    Vectorcall,
    /// `__attribute__((ms_abi))`.
    MsAbi,
    /// `__attribute__((sysv_abi))`.
    SysvAbi,
}

impl DeclaredConvention {
    pub const fn name(self) -> &'static str {
        match self {
            Self::C => "c",
            Self::Stdcall => "stdcall",
            Self::Fastcall => "fastcall",
            Self::Thiscall => "thiscall",
            Self::Vectorcall => "vectorcall",
            Self::MsAbi => "ms_abi",
            Self::SysvAbi => "sysv_abi",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AbiId {
    SysvAmd64,
    MicrosoftX64,
    /// AAPCS64 as used by Linux, BSD and Android.
    Aapcs64,
    /// AAPCS64 with Apple's stack packing and variadic rules.
    Aapcs64Darwin,
    /// AAPCS64 with Microsoft's variadic rule.
    Aapcs64Windows,
    I386Cdecl,
    I386Stdcall,
    I386Fastcall,
    I386Thiscall,
    /// AAPCS32 base variant: floating-point values travel in core registers.
    Aapcs32,
    /// AAPCS32 VFP variant (`-mfloat-abi=hard`).
    Aapcs32Vfp,
    /// Scalar integer subset of the MIPS O32 convention.
    MipsO32,
    GoInternalAmd64,
    GoInternalArm64,
    /// Scalar subset of the RISC-V LP64D convention.
    RiscvLp64d,
    /// Scalar subset of the 64-bit ELFv2 PowerPC ABI.
    Ppc64ElfV2,
    /// Scalar subset of the 64-bit ELFv1 PowerPC ABI.
    Ppc64ElfV1,
    /// Scalar subset of the System V 32-bit PowerPC ABI.
    Ppc32Sysv,
    /// Integer subset of the SPARC V8 System V ABI.
    Sparc32,
    /// Integer subset of the SPARC V9 System V ABI.
    Sparc64,
    /// Scalar integer subset of MIPS O32 for MIPS32/MIPS64 code
    /// (`mips32_*` roots; either byte order).
    Mips32O32,
    /// Scalar subset of MIPS N32 (either byte order).
    MipsN32,
    /// Scalar subset of MIPS N64 (either byte order).
    MipsN64,
    /// PlayStation 2 Emotion Engine (R5900) EABI64.
    R5900Eabi64,
    /// Scalar subset of the Xbox 360 ABI.
    Xbox360,
}

impl AbiId {
    pub const ALL: [AbiId; 25] = [
        Self::SysvAmd64,
        Self::MicrosoftX64,
        Self::Aapcs64,
        Self::Aapcs64Darwin,
        Self::Aapcs64Windows,
        Self::I386Cdecl,
        Self::I386Stdcall,
        Self::I386Fastcall,
        Self::I386Thiscall,
        Self::Aapcs32,
        Self::Aapcs32Vfp,
        Self::MipsO32,
        Self::GoInternalAmd64,
        Self::GoInternalArm64,
        Self::RiscvLp64d,
        Self::Ppc64ElfV2,
        Self::Ppc64ElfV1,
        Self::Ppc32Sysv,
        Self::Sparc32,
        Self::Sparc64,
        Self::Mips32O32,
        Self::MipsN32,
        Self::MipsN64,
        Self::R5900Eabi64,
        Self::Xbox360,
    ];

    pub const fn model(self) -> &'static AbiModel {
        match self {
            Self::SysvAmd64 => &SYSV_AMD64,
            Self::MicrosoftX64 => &MICROSOFT_X64,
            Self::Aapcs64 => &AAPCS64,
            Self::Aapcs64Darwin => &AAPCS64_DARWIN,
            Self::Aapcs64Windows => &AAPCS64_WINDOWS,
            Self::I386Cdecl => &I386_CDECL,
            Self::I386Stdcall => &I386_STDCALL,
            Self::I386Fastcall => &I386_FASTCALL,
            Self::I386Thiscall => &I386_THISCALL,
            Self::Aapcs32 => &AAPCS32,
            Self::Aapcs32Vfp => &AAPCS32_VFP,
            Self::MipsO32 => &MIPS_O32,
            Self::GoInternalAmd64 => &GO_INTERNAL_AMD64,
            Self::GoInternalArm64 => &GO_INTERNAL_ARM64,
            Self::RiscvLp64d => &RISCV_LP64D,
            Self::Ppc64ElfV2 => &PPC64_ELFV2,
            Self::Ppc64ElfV1 => &PPC64_ELFV1,
            Self::Ppc32Sysv => &PPC32_SYSV,
            Self::Sparc32 => &SPARC32,
            Self::Sparc64 => &SPARC64,
            Self::Mips32O32 => &MIPS32_O32,
            Self::MipsN32 => &MIPS_N32,
            Self::MipsN64 => &MIPS_N64,
            Self::R5900Eabi64 => &R5900_EABI64,
            Self::Xbox360 => &XBOX360,
        }
    }

    pub const fn name(self) -> &'static str {
        self.model().name
    }

    /// Default C convention for a loaded image, using the same format and
    /// architecture strings as `crate::ir` (`"pe"`, `"elf"`, `"macho"`;
    /// `"x86_64"`, `"x86"`, `"aarch64"`, `"arm"`). `None` when this module has
    /// no table for the pair (`"aarch64_ilp32"` among them: every AArch64
    /// table here has a 64-bit data model).
    ///
    /// 32-bit Arm needs more than the pair to be exact. Windows on Arm always
    /// passes floating-point arguments in VFP registers, so `"pe"` gives
    /// [`AbiId::Aapcs32Vfp`]. An ELF image may be built for either variant and
    /// says which in its header flags: `"elf"` gives the base variant here,
    /// and a caller that has the flags must use
    /// [`AbiId::aapcs32_for_elf_flags`] instead. The two variants differ only
    /// for floating-point arguments and results.
    pub fn default_for(format: &str, architecture: &str) -> Option<Self> {
        let arm64 = matches!(architecture, "aarch64" | "arm64" | "arm64e");
        let arm32 = matches!(architecture, "arm" | "arm32" | "thumb");
        match (format, architecture) {
            ("elf" | "macho", "x86_64") => Some(Self::SysvAmd64),
            ("pe", "x86_64") => Some(Self::MicrosoftX64),
            ("elf", _) if arm64 => Some(Self::Aapcs64),
            ("macho", _) if arm64 => Some(Self::Aapcs64Darwin),
            // Raw Apple firmware views (iBoot, SEP) are built for the Apple ABI.
            ("raw_firmware", _) if arm64 => Some(Self::Aapcs64Darwin),
            ("raw_firmware", _) if arm32 => Some(Self::Aapcs32),
            ("pe", _) if arm64 => Some(Self::Aapcs64Windows),
            ("elf" | "pe" | "macho", "x86" | "i386") => Some(Self::I386Cdecl),
            ("pe", _) if arm32 => Some(Self::Aapcs32Vfp),
            ("elf" | "macho", _) if arm32 => Some(Self::Aapcs32),
            ("elf" | "ps-x-exe", "mipsel") => Some(Self::MipsO32),
            ("elf", crate::mips::R5900_ARCHITECTURE) => Some(Self::R5900Eabi64),
            ("elf", crate::riscv::RV64_ARCHITECTURE) => Some(Self::RiscvLp64d),
            ("pe", crate::power::XENON_ARCHITECTURE) => Some(Self::Xbox360),
            ("elf", crate::power::PPC64LE_ARCHITECTURE) => Some(Self::Ppc64ElfV2),
            ("elf", crate::power::PPC64_ARCHITECTURE) => Some(Self::Ppc64ElfV1),
            ("elf" | crate::dol::FORMAT, crate::power::PPC32_ARCHITECTURE) => Some(Self::Ppc32Sysv),
            ("elf", crate::sparc::SPARC32_ARCHITECTURE) => Some(Self::Sparc32),
            ("elf", crate::sparc::SPARC64_ARCHITECTURE) => Some(Self::Sparc64),
            ("elf", architecture) => {
                crate::mips64::Variant::for_architecture(architecture).map(|variant| match variant
                    .abi
                {
                    crate::mips64::Abi::O32 => Self::Mips32O32,
                    crate::mips64::Abi::N32 => Self::MipsN32,
                    crate::mips64::Abi::N64 => Self::MipsN64,
                })
            }
            _ => None,
        }
    }

    /// AAPCS32 variant of a 32-bit Arm ELF image from its `e_flags`:
    /// `EF_ARM_ABI_FLOAT_HARD` (0x400) selects the VFP variant, anything else
    /// the base variant.
    pub const fn aapcs32_for_elf_flags(e_flags: u32) -> Self {
        const EF_ARM_ABI_FLOAT_HARD: u32 = 0x400;
        if e_flags & EF_ARM_ABI_FLOAT_HARD != 0 {
            Self::Aapcs32Vfp
        } else {
            Self::Aapcs32
        }
    }

    /// Convention a declaration with `declared` uses when the platform's
    /// default C convention is `self`.
    ///
    /// The i386 keywords are accepted and ignored on every other target, as
    /// the compilers do. `ms_abi` / `sysv_abi` switch between the two x86-64
    /// conventions. `__vectorcall` has no table here, so it yields `None`
    /// on the x86 targets where it would change argument locations.
    pub fn for_declared(self, declared: DeclaredConvention) -> Option<Self> {
        let i386 = matches!(
            self,
            Self::I386Cdecl | Self::I386Stdcall | Self::I386Fastcall | Self::I386Thiscall
        );
        let amd64 = matches!(self, Self::SysvAmd64 | Self::MicrosoftX64);
        match declared {
            DeclaredConvention::C => Some(if i386 { Self::I386Cdecl } else { self }),
            DeclaredConvention::Stdcall => Some(if i386 { Self::I386Stdcall } else { self }),
            DeclaredConvention::Fastcall => Some(if i386 { Self::I386Fastcall } else { self }),
            DeclaredConvention::Thiscall => Some(if i386 { Self::I386Thiscall } else { self }),
            DeclaredConvention::Vectorcall => (!i386 && !amd64).then_some(self),
            DeclaredConvention::MsAbi => Some(if amd64 { Self::MicrosoftX64 } else { self }),
            DeclaredConvention::SysvAbi => Some(if amd64 { Self::SysvAmd64 } else { self }),
        }
    }
}

/// How stack-passed arguments are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StackPacking {
    /// Every argument starts on a `stack_slot` boundary and occupies whole
    /// slots.
    Slots,
    /// Arguments keep their natural size and alignment (Apple arm64, Go).
    Natural,
}

/// Where unnamed arguments of a variadic call go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VariadicRule {
    /// Same registers and stack slots as named arguments.
    SameAsNamed,
    /// Same as named, and `register` carries an upper bound on the number of
    /// vector registers used (System V AMD64 `al`).
    SameAsNamedWithVectorCount { register: &'static str },
    /// A floating-point argument in a register slot is passed in both the
    /// vector register and the integer register of that slot (Win64).
    DuplicateFloatInInteger,
    /// Every unnamed argument is passed on the stack in a `stack_slot`-sized
    /// slot, even while argument registers remain (Apple arm64).
    UnnamedOnStack,
    /// A variadic function uses no vector argument registers at all:
    /// floating-point values, named or not, use the integer rules (Windows
    /// arm64, and AAPCS32 VFP falling back to the base variant).
    FloatsAsIntegers,
    /// The convention does not allow variadic functions; compilers switch to
    /// `fallback` (i386 `__stdcall` / `__fastcall` / `__thiscall` to
    /// `__cdecl`).
    Fallback(AbiId),
    /// The language has no C-style variadic calls at this level (Go passes a
    /// slice).
    NotApplicable,
}

/// A calling convention as tables.
///
/// `stack_arg_base` and `shadow` locate stack arguments relative to the
/// stack pointer **at callee entry**: the first stack-passed argument is at
/// `entry_sp + stack_arg_base + shadow`. Relative to the stack pointer
/// **immediately before the call instruction** the same byte is at
/// `call_sp + stack_arg_base - return_address_bytes + shadow`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbiModel {
    pub id: AbiId,
    pub name: &'static str,
    pub data_model: DataModel,
    /// Integer/pointer argument registers in assignment order.
    pub int_args: &'static [&'static str],
    /// Floating-point/vector argument registers in assignment order.
    pub fp_args: &'static [&'static str],
    /// Integer return registers, low part first.
    pub int_ret: &'static [&'static str],
    /// Floating-point return registers in order.
    pub fp_ret: &'static [&'static str],
    /// Registers a callee must return with their entry value, whole.
    pub preserved: &'static [&'static str],
    /// Registers of which only the low `bits` are preserved.
    pub partially_preserved: &'static [(&'static str, u16)],
    /// Register that carries the address of a memory return value when that
    /// address is not an ordinary first argument (AAPCS64 `x8`).
    pub indirect_result: Option<&'static str>,
    /// Inputs a callee may read that are not positional arguments: the
    /// System V vector count and static chain, the AAPCS64 indirect result
    /// address, Go's closure context.
    pub extra_inputs: &'static [&'static str],
    pub stack_pointer: &'static str,
    /// Bytes the call instruction itself pushes (the return address).
    pub return_address_bytes: u8,
    pub stack_arg_base: i32,
    pub stack_slot: u8,
    /// Bytes of caller-allocated home space below the first stack argument
    /// (Win64: 32, MIPS O32: 16).
    pub shadow: u8,
    /// The callee removes its stack arguments (`ret N`).
    pub callee_pops: bool,
    /// Argument position, not class, selects the register: position `i` uses
    /// `int_args[i]` or `fp_args[i]` (Win64).
    pub paired_slots: bool,
    pub stack_packing: StackPacking,
    pub variadic: VariadicRule,
}

const X86_64_SYSV_PRESERVED: &[&str] = &["rsp", "rbx", "rbp", "r12", "r13", "r14", "r15"];
const AAPCS64_INT_ARGS: &[&str] = &["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"];
const AAPCS64_FP_ARGS: &[&str] = &["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"];
const AAPCS64_PRESERVED: &[&str] = &[
    "sp", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28", "x29",
];
const AAPCS64_PARTIAL: &[(&str, u16)] = &[
    ("v8", 64),
    ("v9", 64),
    ("v10", 64),
    ("v11", 64),
    ("v12", 64),
    ("v13", 64),
    ("v14", 64),
    ("v15", 64),
];
const I386_PRESERVED: &[&str] = &["esp", "ebx", "esi", "edi", "ebp"];
const AAPCS32_INT_ARGS: &[&str] = &["r0", "r1", "r2", "r3"];
const AAPCS32_PRESERVED: &[&str] = &["sp", "r4", "r5", "r6", "r7", "r8", "r10", "r11"];
const AAPCS32_VFP_SINGLES: &[&str] = &[
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14",
    "s15",
];
const AAPCS32_VFP_DOUBLES: &[&str] = &["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7"];

pub static SYSV_AMD64: AbiModel = AbiModel {
    id: AbiId::SysvAmd64,
    name: "sysv_amd64",
    data_model: DataModel::Lp64,
    int_args: &["rdi", "rsi", "rdx", "rcx", "r8", "r9"],
    fp_args: &[
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
    ],
    int_ret: &["rax", "rdx"],
    fp_ret: &["xmm0", "xmm1"],
    preserved: X86_64_SYSV_PRESERVED,
    partially_preserved: &[],
    indirect_result: None,
    // rax: `al` vector count of a variadic call; r10: static chain.
    extra_inputs: &["rax", "r10"],
    stack_pointer: "rsp",
    return_address_bytes: 8,
    stack_arg_base: 8,
    stack_slot: 8,
    shadow: 0,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::SameAsNamedWithVectorCount { register: "al" },
};

pub static MICROSOFT_X64: AbiModel = AbiModel {
    id: AbiId::MicrosoftX64,
    name: "microsoft_x64",
    data_model: DataModel::Llp64,
    int_args: &["rcx", "rdx", "r8", "r9"],
    fp_args: &["xmm0", "xmm1", "xmm2", "xmm3"],
    int_ret: &["rax"],
    fp_ret: &["xmm0"],
    preserved: &[
        "rsp", "rbx", "rbp", "rdi", "rsi", "r12", "r13", "r14", "r15", "xmm6", "xmm7", "xmm8",
        "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
    ],
    partially_preserved: &[],
    indirect_result: None,
    extra_inputs: &[],
    stack_pointer: "rsp",
    return_address_bytes: 8,
    stack_arg_base: 8,
    stack_slot: 8,
    shadow: 32,
    callee_pops: false,
    paired_slots: true,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::DuplicateFloatInInteger,
};

pub static AAPCS64: AbiModel = AbiModel {
    id: AbiId::Aapcs64,
    name: "aapcs64",
    data_model: DataModel::Lp64,
    int_args: AAPCS64_INT_ARGS,
    fp_args: AAPCS64_FP_ARGS,
    int_ret: &["x0", "x1"],
    fp_ret: &["v0", "v1", "v2", "v3"],
    preserved: AAPCS64_PRESERVED,
    partially_preserved: AAPCS64_PARTIAL,
    indirect_result: Some("x8"),
    extra_inputs: &["x8"],
    stack_pointer: "sp",
    return_address_bytes: 0,
    stack_arg_base: 0,
    stack_slot: 8,
    shadow: 0,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::SameAsNamed,
};

pub static AAPCS64_DARWIN: AbiModel = AbiModel {
    id: AbiId::Aapcs64Darwin,
    name: "aapcs64_darwin",
    data_model: DataModel::Lp64,
    stack_packing: StackPacking::Natural,
    variadic: VariadicRule::UnnamedOnStack,
    ..AAPCS64
};

pub static AAPCS64_WINDOWS: AbiModel = AbiModel {
    id: AbiId::Aapcs64Windows,
    name: "aapcs64_windows",
    data_model: DataModel::Llp64,
    variadic: VariadicRule::FloatsAsIntegers,
    ..AAPCS64
};

pub static I386_CDECL: AbiModel = AbiModel {
    id: AbiId::I386Cdecl,
    name: "i386_cdecl",
    data_model: DataModel::Ilp32,
    int_args: &[],
    fp_args: &[],
    int_ret: &["eax", "edx"],
    fp_ret: &["st0"],
    preserved: I386_PRESERVED,
    partially_preserved: &[],
    indirect_result: None,
    extra_inputs: &[],
    stack_pointer: "esp",
    return_address_bytes: 4,
    stack_arg_base: 4,
    stack_slot: 4,
    shadow: 0,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::SameAsNamed,
};

pub static I386_STDCALL: AbiModel = AbiModel {
    id: AbiId::I386Stdcall,
    name: "i386_stdcall",
    callee_pops: true,
    variadic: VariadicRule::Fallback(AbiId::I386Cdecl),
    ..I386_CDECL
};

pub static I386_FASTCALL: AbiModel = AbiModel {
    id: AbiId::I386Fastcall,
    name: "i386_fastcall",
    int_args: &["ecx", "edx"],
    callee_pops: true,
    variadic: VariadicRule::Fallback(AbiId::I386Cdecl),
    ..I386_CDECL
};

pub static I386_THISCALL: AbiModel = AbiModel {
    id: AbiId::I386Thiscall,
    name: "i386_thiscall",
    int_args: &["ecx"],
    callee_pops: true,
    variadic: VariadicRule::Fallback(AbiId::I386Cdecl),
    ..I386_CDECL
};

pub static AAPCS32: AbiModel = AbiModel {
    id: AbiId::Aapcs32,
    name: "aapcs32",
    data_model: DataModel::Ilp32,
    int_args: AAPCS32_INT_ARGS,
    fp_args: &[],
    int_ret: &["r0", "r1"],
    fp_ret: &[],
    preserved: AAPCS32_PRESERVED,
    partially_preserved: &[],
    indirect_result: None,
    extra_inputs: &[],
    stack_pointer: "sp",
    return_address_bytes: 0,
    stack_arg_base: 0,
    stack_slot: 4,
    shadow: 0,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::SameAsNamed,
};

pub static AAPCS32_VFP: AbiModel = AbiModel {
    id: AbiId::Aapcs32Vfp,
    name: "aapcs32_vfp",
    // Single-precision view of the sixteen VFP argument slots; a double
    // occupies the aligned pair `s(2k)`, `s(2k+1)` and is reported as `d(k)`.
    fp_args: AAPCS32_VFP_SINGLES,
    fp_ret: &["s0", "s1", "s2", "s3"],
    partially_preserved: &[
        ("d8", 64),
        ("d9", 64),
        ("d10", 64),
        ("d11", 64),
        ("d12", 64),
        ("d13", 64),
        ("d14", 64),
        ("d15", 64),
    ],
    variadic: VariadicRule::FloatsAsIntegers,
    ..AAPCS32
};

pub static MIPS_O32: AbiModel = AbiModel {
    id: AbiId::MipsO32,
    name: "mips_o32",
    data_model: DataModel::Ilp32,
    int_args: &["mips_r4", "mips_r5", "mips_r6", "mips_r7"],
    fp_args: &[],
    int_ret: &["mips_r2"],
    fp_ret: &[],
    // PIC permits a callee to change GP. The link is new at the call site.
    preserved: &[
        "mips_r16", "mips_r17", "mips_r18", "mips_r19", "mips_r20", "mips_r21", "mips_r22",
        "mips_r23", "mips_r29", "mips_r30",
    ],
    partially_preserved: &[],
    indirect_result: None,
    extra_inputs: &[],
    stack_pointer: "mips_r29",
    return_address_bytes: 0,
    stack_arg_base: 0,
    stack_slot: 4,
    shadow: 16,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::SameAsNamed,
};

pub static RISCV_LP64D: AbiModel = AbiModel {
    id: AbiId::RiscvLp64d,
    name: "riscv_lp64",
    data_model: DataModel::Lp64,
    int_args: &["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"],
    fp_args: &["fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7"],
    int_ret: &["a0", "a1"],
    fp_ret: &["fa0", "fa1"],
    // gp and tp are not allocatable: no callee changes them.
    preserved: &[
        "sp", "gp", "tp", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
        "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9", "fs10", "fs11",
    ],
    partially_preserved: &[],
    indirect_result: None,
    extra_inputs: &[],
    stack_pointer: "sp",
    return_address_bytes: 0,
    stack_arg_base: 0,
    stack_slot: 8,
    shadow: 0,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    // Variadic floating-point arguments use the integer convention.
    variadic: VariadicRule::FloatsAsIntegers,
};

/// MIPS O32 for MIPS32/MIPS64 code ("MIPS ELF ABI Supplement", SYSV ABI
/// MIPS Processor Supplement, chapter 3): `$a0-$a3`, a 16-byte home area at
/// the bottom of the caller's frame, then 4-byte stack slots.
pub static MIPS32_O32: AbiModel = AbiModel {
    id: AbiId::Mips32O32,
    name: "mips32_o32",
    data_model: DataModel::Ilp32,
    int_args: &["mips32_r4", "mips32_r5", "mips32_r6", "mips32_r7"],
    fp_args: &["mips32_f12", "mips32_f14"],
    int_ret: &["mips32_r2", "mips32_r3"],
    fp_ret: &["mips32_f0"],
    preserved: &[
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
        "mips32_f20",
        "mips32_f21",
        "mips32_f22",
        "mips32_f23",
        "mips32_f24",
        "mips32_f25",
        "mips32_f26",
        "mips32_f27",
        "mips32_f28",
        "mips32_f29",
        "mips32_f30",
        "mips32_f31",
    ],
    partially_preserved: &[],
    indirect_result: None,
    // `$t9`: the callee's own address at a PIC entry.
    extra_inputs: &["mips32_r25"],
    stack_pointer: "mips32_r29",
    return_address_bytes: 0,
    stack_arg_base: 0,
    stack_slot: 4,
    shadow: 16,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::SameAsNamed,
};

/// MIPS N64 ("MIPSpro N32 ABI Handbook" and the N64 supplement): eight
/// argument slots, each either `$a0-$a7` or `$f12-$f19` by position, then
/// 8-byte stack slots at 0(`$sp`).
pub static MIPS_N64: AbiModel = AbiModel {
    id: AbiId::MipsN64,
    name: "mips_n64",
    data_model: DataModel::Lp64,
    int_args: &[
        "mips64_r4",
        "mips64_r5",
        "mips64_r6",
        "mips64_r7",
        "mips64_r8",
        "mips64_r9",
        "mips64_r10",
        "mips64_r11",
    ],
    fp_args: &[
        "mips64_f12",
        "mips64_f13",
        "mips64_f14",
        "mips64_f15",
        "mips64_f16",
        "mips64_f17",
        "mips64_f18",
        "mips64_f19",
    ],
    int_ret: &["mips64_r2", "mips64_r3"],
    fp_ret: &["mips64_f0", "mips64_f2"],
    preserved: &[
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
        "mips64_f24",
        "mips64_f25",
        "mips64_f26",
        "mips64_f27",
        "mips64_f28",
        "mips64_f29",
        "mips64_f30",
        "mips64_f31",
    ],
    partially_preserved: &[],
    indirect_result: None,
    extra_inputs: &["mips64_r25"],
    stack_pointer: "mips64_r29",
    return_address_bytes: 0,
    stack_arg_base: 0,
    stack_slot: 8,
    shadow: 0,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::FloatsAsIntegers,
};

/// PlayStation 2 Emotion Engine (R5900) EABI64: 8 integer argument registers
/// (`$a0-$a7` = `$4-$11`), 8 single-precision float argument registers
/// (`$f12-$f19`), `$v0-$v1`/`$f0` return registers, and `$s0-$s7`, `$gp`, `$sp`,
/// `$fp`, `$f20-$f31` callee-saved.
pub static R5900_EABI64: AbiModel = AbiModel {
    id: AbiId::R5900Eabi64,
    name: "r5900_eabi64",
    data_model: DataModel::Ilp32Long64,
    int_args: &[
        "r5900_r4",
        "r5900_r5",
        "r5900_r6",
        "r5900_r7",
        "r5900_r8",
        "r5900_r9",
        "r5900_r10",
        "r5900_r11",
    ],
    fp_args: &[
        "r5900_f12",
        "r5900_f13",
        "r5900_f14",
        "r5900_f15",
        "r5900_f16",
        "r5900_f17",
        "r5900_f18",
        "r5900_f19",
    ],
    int_ret: &["r5900_r2", "r5900_r3"],
    fp_ret: &["r5900_f0"],
    preserved: &[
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
    ],
    partially_preserved: &[],
    indirect_result: None,
    extra_inputs: &[],
    stack_pointer: "r5900_r29",
    return_address_bytes: 0,
    stack_arg_base: 0,
    stack_slot: 8,
    shadow: 0,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::SameAsNamed,
};

/// MIPS N32: N64's registers and slots with 32-bit pointers; the even
/// FPRs `$f20-$f30` are preserved.
pub static MIPS_N32: AbiModel = AbiModel {
    id: AbiId::MipsN32,
    name: "mips_n32",
    data_model: DataModel::Ilp32,
    preserved: &[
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
        "mips64_f20",
        "mips64_f22",
        "mips64_f24",
        "mips64_f26",
        "mips64_f28",
        "mips64_f30",
    ],
    ..MIPS_N64
};

/// ELFv2: the caller's frame has a 32-byte linkage area, then the
/// parameter save area, whose first eight doublewords mirror r3-r10.
pub static PPC64_ELFV2: AbiModel = AbiModel {
    id: AbiId::Ppc64ElfV2,
    name: "ppc64_elfv2",
    data_model: DataModel::Lp64,
    int_args: &[
        "ppc_r3", "ppc_r4", "ppc_r5", "ppc_r6", "ppc_r7", "ppc_r8", "ppc_r9", "ppc_r10",
    ],
    fp_args: &[
        "ppc_f1", "ppc_f2", "ppc_f3", "ppc_f4", "ppc_f5", "ppc_f6", "ppc_f7", "ppc_f8", "ppc_f9",
        "ppc_f10", "ppc_f11", "ppc_f12", "ppc_f13",
    ],
    int_ret: &["ppc_r3", "ppc_r4"],
    fp_ret: &["ppc_f1", "ppc_f2"],
    preserved: &[
        "ppc_r1", "ppc_r2", "ppc_r13", "ppc_r14", "ppc_r15", "ppc_r16", "ppc_r17", "ppc_r18",
        "ppc_r19", "ppc_r20", "ppc_r21", "ppc_r22", "ppc_r23", "ppc_r24", "ppc_r25", "ppc_r26",
        "ppc_r27", "ppc_r28", "ppc_r29", "ppc_r30", "ppc_r31", "ppc_f14", "ppc_f15", "ppc_f16",
        "ppc_f17", "ppc_f18", "ppc_f19", "ppc_f20", "ppc_f21", "ppc_f22", "ppc_f23", "ppc_f24",
        "ppc_f25", "ppc_f26", "ppc_f27", "ppc_f28", "ppc_f29", "ppc_f30", "ppc_f31",
    ],
    partially_preserved: &[],
    indirect_result: None,
    // r12: the callee's own address at its global entry point.
    extra_inputs: &["ppc_r12"],
    stack_pointer: "ppc_r1",
    return_address_bytes: 0,
    stack_arg_base: 32,
    stack_slot: 8,
    shadow: 64,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::FloatsAsIntegers,
};

/// ELFv1: as ELFv2 with a 48-byte linkage area.
pub static PPC64_ELFV1: AbiModel = AbiModel {
    id: AbiId::Ppc64ElfV1,
    name: "ppc64_elfv1",
    extra_inputs: &[],
    stack_arg_base: 48,
    ..PPC64_ELFV2
};

/// Xbox 360: 64-bit registers and argument slots with 32-bit pointers. The
/// arguments' home slots (r3-r10) start 16 bytes above the caller's stack
/// pointer and the stack arguments follow them; a floating-point argument
/// uses up the integer register of its position.
pub static XBOX360: AbiModel = AbiModel {
    id: AbiId::Xbox360,
    name: "xbox360",
    data_model: DataModel::Ilp32,
    int_ret: &["ppc_r3"],
    fp_ret: &["ppc_f1"],
    extra_inputs: &[],
    stack_arg_base: 16,
    ..PPC64_ELFV2
};

/// System V 32-bit PowerPC: an 8-byte linkage area (back chain and LR
/// save word), then the stack arguments.
pub static PPC32_SYSV: AbiModel = AbiModel {
    id: AbiId::Ppc32Sysv,
    name: "ppc32_sysv",
    data_model: DataModel::Ilp32,
    int_args: &[
        "ppc32_r3",
        "ppc32_r4",
        "ppc32_r5",
        "ppc32_r6",
        "ppc32_r7",
        "ppc32_r8",
        "ppc32_r9",
        "ppc32_r10",
    ],
    fp_args: &[
        "ppc_f1", "ppc_f2", "ppc_f3", "ppc_f4", "ppc_f5", "ppc_f6", "ppc_f7", "ppc_f8",
    ],
    int_ret: &["ppc32_r3", "ppc32_r4"],
    fp_ret: &["ppc_f1"],
    preserved: &[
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
        "ppc_f14",
        "ppc_f15",
        "ppc_f16",
        "ppc_f17",
        "ppc_f18",
        "ppc_f19",
        "ppc_f20",
        "ppc_f21",
        "ppc_f22",
        "ppc_f23",
        "ppc_f24",
        "ppc_f25",
        "ppc_f26",
        "ppc_f27",
        "ppc_f28",
        "ppc_f29",
        "ppc_f30",
        "ppc_f31",
    ],
    partially_preserved: &[],
    indirect_result: None,
    extra_inputs: &[],
    stack_pointer: "ppc32_r1",
    return_address_bytes: 0,
    stack_arg_base: 8,
    stack_slot: 4,
    shadow: 0,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::SameAsNamed,
};

/// SPARC V8: integer arguments in %o0-%o5 (the callee's %i0-%i5 after its
/// `save`), then the stack at %sp+92; the words at %sp+68..92 are the
/// home slots of the register arguments and %sp+64 holds the hidden
/// struct-return pointer. Floating-point values travel in integer
/// registers and are not modelled here.
pub static SPARC32: AbiModel = AbiModel {
    id: AbiId::Sparc32,
    name: "sparc32",
    data_model: DataModel::Ilp32,
    int_args: &[
        "sparc32_o0",
        "sparc32_o1",
        "sparc32_o2",
        "sparc32_o3",
        "sparc32_o4",
        "sparc32_o5",
    ],
    fp_args: &[],
    int_ret: &["sparc32_o0", "sparc32_o1"],
    fp_ret: &[],
    preserved: &[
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
        "sparc32_wsave_i0",
        "sparc32_wsave_i1",
        "sparc32_wsave_i2",
        "sparc32_wsave_i3",
        "sparc32_wsave_i4",
        "sparc32_wsave_i5",
        "sparc32_wsave_i6",
        "sparc32_wsave_i7",
        "sparc32_wsave_l0",
        "sparc32_wsave_l1",
        "sparc32_wsave_l2",
        "sparc32_wsave_l3",
        "sparc32_wsave_l4",
        "sparc32_wsave_l5",
        "sparc32_wsave_l6",
        "sparc32_wsave_l7",
        "sparc32_g2",
        "sparc32_g3",
        "sparc32_g6",
        "sparc32_g7",
    ],
    partially_preserved: &[],
    indirect_result: None,
    extra_inputs: &[],
    stack_pointer: "sparc32_sp",
    return_address_bytes: 0,
    stack_arg_base: 68,
    stack_slot: 4,
    shadow: 24,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::SameAsNamed,
};

/// SPARC V9: integer arguments in %o0-%o5, then the stack. zword's
/// `sparc_sp` holds the unbiased stack pointer (%sp + 2047), so the
/// 128-byte register save area and the six home doublewords put the first
/// stack-only argument at offset 176.
pub static SPARC64: AbiModel = AbiModel {
    id: AbiId::Sparc64,
    name: "sparc64",
    data_model: DataModel::Lp64,
    int_args: &[
        "sparc_o0", "sparc_o1", "sparc_o2", "sparc_o3", "sparc_o4", "sparc_o5",
    ],
    fp_args: &[],
    int_ret: &["sparc_o0", "sparc_o1", "sparc_o2", "sparc_o3"],
    fp_ret: &[],
    preserved: &[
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
        "sparc_wsave_i0",
        "sparc_wsave_i1",
        "sparc_wsave_i2",
        "sparc_wsave_i3",
        "sparc_wsave_i4",
        "sparc_wsave_i5",
        "sparc_wsave_i6",
        "sparc_wsave_i7",
        "sparc_wsave_l0",
        "sparc_wsave_l1",
        "sparc_wsave_l2",
        "sparc_wsave_l3",
        "sparc_wsave_l4",
        "sparc_wsave_l5",
        "sparc_wsave_l6",
        "sparc_wsave_l7",
        "sparc_g2",
        "sparc_g3",
        "sparc_g6",
        "sparc_g7",
    ],
    partially_preserved: &[],
    indirect_result: None,
    extra_inputs: &[],
    stack_pointer: "sparc_sp",
    return_address_bytes: 0,
    stack_arg_base: 128,
    stack_slot: 8,
    shadow: 48,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Slots,
    variadic: VariadicRule::SameAsNamed,
};

pub static GO_INTERNAL_AMD64: AbiModel = AbiModel {
    id: AbiId::GoInternalAmd64,
    name: "go_internal_amd64",
    data_model: DataModel::Lp64,
    int_args: &["rax", "rbx", "rcx", "rdi", "rsi", "r8", "r9", "r10", "r11"],
    fp_args: &[
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",
        "xmm11", "xmm12", "xmm13", "xmm14",
    ],
    // Results reuse the argument sequences from the start.
    int_ret: &["rax", "rbx", "rcx", "rdi", "rsi", "r8", "r9", "r10", "r11"],
    fp_ret: &[
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",
        "xmm11", "xmm12", "xmm13", "xmm14",
    ],
    // Go has no callee-saved registers; these are the fixed-role registers a
    // call leaves intact: stack pointer, frame pointer and the current
    // goroutine.
    preserved: &["rsp", "rbp", "r14"],
    partially_preserved: &[],
    indirect_result: None,
    // rdx: closure context pointer.
    extra_inputs: &["rdx"],
    stack_pointer: "rsp",
    return_address_bytes: 8,
    stack_arg_base: 8,
    stack_slot: 8,
    shadow: 0,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Natural,
    variadic: VariadicRule::NotApplicable,
};

pub static GO_INTERNAL_ARM64: AbiModel = AbiModel {
    id: AbiId::GoInternalArm64,
    name: "go_internal_arm64",
    data_model: DataModel::Lp64,
    int_args: &[
        "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
        "x14", "x15",
    ],
    fp_args: &[
        "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
        "v14", "v15",
    ],
    int_ret: &[
        "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
        "x14", "x15",
    ],
    fp_ret: &[
        "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
        "v14", "v15",
    ],
    // Platform register, current goroutine and frame pointer.
    preserved: &["sp", "x18", "x28", "x29"],
    partially_preserved: &[],
    indirect_result: None,
    // x26: closure context pointer.
    extra_inputs: &["x26"],
    stack_pointer: "sp",
    // `bl` pushes nothing; the caller leaves one word at 0(SP) for the
    // callee's saved link register, so stack arguments start at 8(SP).
    return_address_bytes: 0,
    stack_arg_base: 8,
    stack_slot: 8,
    shadow: 0,
    callee_pops: false,
    paired_slots: false,
    stack_packing: StackPacking::Natural,
    variadic: VariadicRule::NotApplicable,
};

/// What a by-value aggregate is made of, as far as the conventions care.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Composition {
    Unknown,
    /// No floating-point members.
    Integers,
    /// Homogeneous floating-point aggregate: `count` (1..=4) members of
    /// `member_bytes` (4 or 8) and nothing else.
    HomogeneousFloat {
        count: u8,
        member_bytes: u8,
    },
    /// Integer and floating-point members, not homogeneous. For aggregates of
    /// at most 16 bytes, `sse_eightbytes[i]` says whether eightbyte `i`
    /// contains only floating-point members (System V class SSE).
    Mixed {
        sse_eightbytes: [bool; 2],
    },
}

impl Composition {
    /// `(count, member_bytes)` of a well-formed homogeneous floating-point
    /// aggregate: one to four `float` or `double` members.
    fn homogeneous(self) -> Option<(u8, u8)> {
        match self {
            Self::HomogeneousFloat {
                count: count @ 1..=4,
                member_bytes: member_bytes @ (4 | 8),
            } => Some((count, member_bytes)),
            _ => None,
        }
    }
}

/// A by-value struct or union parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Aggregate {
    /// `sizeof`; `None` when the prototype source did not record a layout.
    pub bytes: Option<u32>,
    /// `alignof`; 0 when unknown.
    pub align: u8,
    pub composition: Composition,
}

impl Aggregate {
    pub const UNKNOWN: Self = Self {
        bytes: None,
        align: 0,
        composition: Composition::Unknown,
    };
}

/// The properties of a parameter or result that decide where it travels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    /// Integer, pointer, enum or boolean of 1..=16 bytes.
    Integer {
        bytes: u8,
    },
    /// IEEE float of 4, 8 or 16 bytes.
    Float {
        bytes: u8,
    },
    /// C `long double`, whose representation is platform-specific.
    LongDouble,
    Aggregate(Aggregate),
    /// The source could not classify the type.
    Unknown,
}

/// Up to four registers, lowest-addressed part first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegList {
    names: [&'static str; 4],
    len: u8,
}

impl RegList {
    const fn new() -> Self {
        Self {
            names: [""; 4],
            len: 0,
        }
    }

    fn one(name: &'static str) -> Self {
        let mut list = Self::new();
        list.push(name);
        list
    }

    fn push(&mut self, name: &'static str) {
        if let Some(slot) = self.names.get_mut(usize::from(self.len)) {
            *slot = name;
            self.len += 1;
        }
    }

    pub fn as_slice(&self) -> &[&'static str] {
        &self.names[..usize::from(self.len)]
    }

    pub fn len(&self) -> usize {
        usize::from(self.len)
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A stack-passed value. Both offsets name the same bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackSlot {
    /// Offset from the stack pointer immediately before the call instruction
    /// (where a caller stores an outgoing argument).
    pub call_sp_offset: i32,
    /// Offset from the stack pointer at the callee's first instruction (where
    /// a callee loads an incoming argument).
    pub entry_sp_offset: i32,
    /// Bytes reserved for the value, including padding to the slot size.
    pub bytes: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Regs(RegList),
    Stack(StackSlot),
    /// The first part is in registers and the rest on the stack (AAPCS32).
    RegsAndStack(RegList, StackSlot),
    /// The same value is passed in a vector register and an integer register
    /// (a floating-point argument in the variadic part of a Win64 call).
    Duplicated {
        fp: &'static str,
        int: &'static str,
    },
    /// The convention's rule needs information the prototype did not carry.
    Unknown,
}

impl Place {
    pub fn registers(&self) -> &[&'static str] {
        match self {
            Self::Regs(list) | Self::RegsAndStack(list, _) => list.as_slice(),
            _ => &[],
        }
    }

    pub fn stack(&self) -> Option<StackSlot> {
        match self {
            Self::Stack(slot) | Self::RegsAndStack(_, slot) => Some(*slot),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Passing {
    /// The place holds the value.
    Direct,
    /// The place holds the address of a caller-made copy.
    Reference,
    /// The place is known but the aggregate's size, which decides between
    /// the two, is not.
    DirectOrReference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamLoc {
    pub place: Place,
    pub passing: Passing,
    /// False when this location depends on an earlier parameter or a result
    /// whose own location could not be determined.
    pub certain: bool,
}

impl ParamLoc {
    const UNKNOWN: Self = Self {
        place: Place::Unknown,
        passing: Passing::Direct,
        certain: false,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetLoc {
    Void,
    Regs(RegList),
    /// The caller passes the address of the result buffer in `pointer`; the
    /// callee also returns that address in `returned_in` when the convention
    /// says so.
    Memory {
        pointer: Place,
        returned_in: Option<&'static str>,
    },
    /// Go result that did not fit in registers.
    Stack(StackSlot),
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignStatus {
    Complete,
    /// At least one location is unknown or uncertain.
    Partial,
    /// The request cannot be expressed in this convention at all.
    Unsupported(&'static str),
}

/// A call as the assigner sees it.
#[derive(Debug, Clone, Copy)]
pub struct CallShape<'a> {
    /// Kinds of the arguments, left to right. For a variadic call site this
    /// may include the unnamed arguments actually passed.
    pub params: &'a [ParamKind],
    /// Result kinds. C conventions take zero (void) or one; Go may take more.
    pub results: &'a [ParamKind],
    /// Index of the first unnamed argument of a variadic function (equal to
    /// `params.len()` when only the named ones are known); `None` for a
    /// non-variadic function.
    pub variadic_from: Option<usize>,
}

impl<'a> CallShape<'a> {
    pub const fn fixed(params: &'a [ParamKind], results: &'a [ParamKind]) -> Self {
        Self {
            params,
            results,
            variadic_from: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    /// The convention the locations follow. Differs from the requested one
    /// only for a variadic function under a convention with a
    /// [`VariadicRule::Fallback`].
    pub abi: AbiId,
    pub params: Vec<ParamLoc>,
    pub results: Vec<RetLoc>,
    /// Bytes of stack-passed arguments, rounded up to the slot size, not
    /// counting shadow space. `None` when a stack-passed size is unknown.
    pub stack_arg_bytes: Option<u32>,
    /// Bytes the callee removes on return (`ret N`).
    pub callee_pop_bytes: Option<u32>,
    /// The `N` of an i386 `_name@N` (`__stdcall`) or `@name@N`
    /// (`__fastcall`) decoration: the declared parameters, each rounded up
    /// to four bytes, including register-passed ones and not including a
    /// hidden result pointer. `None` under every other convention and when a
    /// parameter size is unknown.
    pub decoration_bytes: Option<u32>,
    /// Register and value of the vector-register count a variadic System V
    /// call must set (an upper bound is allowed by the ABI; this is the exact
    /// count for the given arguments).
    pub vector_count: Option<(&'static str, u8)>,
    pub status: AssignStatus,
}

/// Maximum arguments [`assign`] accepts. Calls with more are answered with
/// [`AssignStatus::Unsupported`] instead of an allocation proportional to
/// hostile input.
pub const MAX_PARAMS: usize = 4096;

/// Assign every parameter and result of `shape` to its location under
/// `model`, which must be one of the statics in this module (`AbiId::model`).
/// Pure: the answer depends only on the arguments.
pub fn assign(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    // The per-convention rules below index the register tables, so a
    // caller-built model whose tables differ from the published ones is
    // refused instead of being half-applied.
    if model != model.id.model() {
        return unsupported(model.id, shape, "not one of the built-in models");
    }
    if shape.params.len() > MAX_PARAMS || shape.results.len() > MAX_PARAMS {
        return unsupported(model.id, shape, "too many parameters");
    }
    if let Some(first) = shape.variadic_from
        && first > shape.params.len()
    {
        return unsupported(model.id, shape, "variadic_from is past the parameter list");
    }
    let (model, fell_back) = match (shape.variadic_from, model.variadic) {
        (Some(_), VariadicRule::Fallback(other)) => (other.model(), true),
        (Some(_), VariadicRule::NotApplicable) => {
            return unsupported(model.id, shape, "convention has no variadic calls");
        }
        _ => (model, false),
    };
    // A malformed homogeneous aggregate is treated as one of unknown
    // composition, so the rules below only ever see one to four `float` or
    // `double` members.
    let sanitize = |kind: &ParamKind| match *kind {
        ParamKind::Aggregate(aggregate)
            if matches!(aggregate.composition, Composition::HomogeneousFloat { .. })
                && aggregate.composition.homogeneous().is_none() =>
        {
            ParamKind::Aggregate(Aggregate {
                composition: Composition::Unknown,
                ..aggregate
            })
        }
        other => other,
    };
    let params: Vec<ParamKind> = shape.params.iter().map(sanitize).collect();
    let results: Vec<ParamKind> = shape.results.iter().map(sanitize).collect();
    let shape = &CallShape {
        params: &params,
        results: &results,
        variadic_from: shape.variadic_from,
    };
    let go = matches!(model.id, AbiId::GoInternalAmd64 | AbiId::GoInternalArm64);
    if !go && shape.results.len() > 1 {
        return unsupported(model.id, shape, "C conventions return at most one value");
    }
    let mut out = match model.id {
        AbiId::SysvAmd64 => sysv_amd64(model, shape),
        AbiId::MicrosoftX64 => microsoft_x64(model, shape),
        AbiId::Aapcs64 | AbiId::Aapcs64Darwin | AbiId::Aapcs64Windows => aapcs64(model, shape),
        AbiId::I386Cdecl | AbiId::I386Stdcall | AbiId::I386Fastcall | AbiId::I386Thiscall => {
            i386(model, shape, fell_back)
        }
        AbiId::Aapcs32 | AbiId::Aapcs32Vfp => aapcs32(model, shape),
        AbiId::MipsO32 => mips_o32(model, shape),
        AbiId::GoInternalAmd64 | AbiId::GoInternalArm64 => go_internal(model, shape),
        AbiId::RiscvLp64d => riscv_lp64d(model, shape),
        AbiId::Ppc64ElfV2 | AbiId::Ppc64ElfV1 | AbiId::Ppc32Sysv | AbiId::Xbox360 => {
            power(model, shape)
        }
        AbiId::Sparc32 | AbiId::Sparc64 => sparc(model, shape),
        AbiId::Mips32O32 => mips_o32(model, shape),
        AbiId::MipsN32 | AbiId::MipsN64 => mips_n64(model, shape),
        AbiId::R5900Eabi64 => r5900_eabi(model, shape),
    };
    let incomplete = out.params.iter().any(|param| {
        !param.certain
            || param.place == Place::Unknown
            || param.passing == Passing::DirectOrReference
    }) || out.results.contains(&RetLoc::Unknown);
    if incomplete && out.status == AssignStatus::Complete {
        out.status = AssignStatus::Partial;
    }
    out
}

fn unsupported(abi: AbiId, shape: &CallShape<'_>, reason: &'static str) -> Assignment {
    Assignment {
        abi,
        params: vec![ParamLoc::UNKNOWN; shape.params.len().min(MAX_PARAMS)],
        results: vec![RetLoc::Unknown; shape.results.len().min(MAX_PARAMS)],
        stack_arg_bytes: None,
        callee_pop_bytes: None,
        decoration_bytes: None,
        vector_count: None,
        status: AssignStatus::Unsupported(reason),
    }
}

fn align_up(value: u32, align: u32) -> u32 {
    let align = align.max(1);
    value.div_ceil(align).saturating_mul(align)
}

/// Stack allocator shared by the conventions. `next` is the offset of the
/// next free byte in the stack-argument area, which starts at
/// `entry_sp + stack_arg_base + shadow`.
struct Stack<'a> {
    model: &'a AbiModel,
    next: u32,
    /// False once a stack-passed size was unknown: later offsets are guesses.
    known: bool,
}

impl<'a> Stack<'a> {
    fn new(model: &'a AbiModel) -> Self {
        Self {
            model,
            next: 0,
            known: true,
        }
    }

    fn slot_at(&self, offset: u32, bytes: u32) -> StackSlot {
        let area = i64::from(self.model.stack_arg_base) + i64::from(self.model.shadow);
        let entry = area.saturating_add(i64::from(offset));
        let entry = i32::try_from(entry).unwrap_or(i32::MAX);
        StackSlot {
            call_sp_offset: entry.saturating_sub(i32::from(self.model.return_address_bytes)),
            entry_sp_offset: entry,
            bytes,
        }
    }

    /// Reserve `bytes` aligned to `align`, both rounded up to the slot size
    /// under [`StackPacking::Slots`].
    fn push(&mut self, bytes: u32, align: u32) -> StackSlot {
        let slot = u32::from(self.model.stack_slot);
        let (bytes, align) = match self.model.stack_packing {
            StackPacking::Slots => (align_up(bytes, slot), align.max(slot)),
            StackPacking::Natural => (bytes, align.max(1)),
        };
        let offset = align_up(self.next, align);
        self.next = offset.saturating_add(bytes);
        self.slot_at(offset, bytes)
    }

    fn total(&self) -> Option<u32> {
        self.known
            .then(|| align_up(self.next, u32::from(self.model.stack_slot)))
    }
}

fn direct(place: Place, certain: bool) -> ParamLoc {
    ParamLoc {
        place,
        passing: Passing::Direct,
        certain,
    }
}

fn mips_o32(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    if shape
        .params
        .iter()
        .chain(shape.results)
        .any(|kind| !matches!(kind, ParamKind::Integer { bytes: 1 | 2 | 4 }))
    {
        return unsupported(
            model.id,
            shape,
            "MIPS O32 model covers only word-sized scalar integers and pointers",
        );
    }
    let mut stack = Stack::new(model);
    let params = shape
        .params
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let place = if let Some(&register) = model.int_args.get(index) {
                Place::Regs(RegList::one(register))
            } else {
                Place::Stack(stack.push(4, 4))
            };
            direct(place, true)
        })
        .collect();
    let results = shape
        .results
        .iter()
        .map(|_| RetLoc::Regs(RegList::one(model.int_ret[0])))
        .collect();
    finish(model, params, results, &stack)
}

/// Scalar arguments of MIPS N32 and N64: argument `i` (of the first eight)
/// travels in `$a<i>`, or in `$f<12+i>` when it is a named `float` or
/// `double`; later arguments take 8-byte stack slots.
fn mips_n64(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    let width = model.data_model.pointer_bytes().max(8);
    let scalar = |kind: &ParamKind| match kind {
        ParamKind::Integer { bytes } => (1..=8).contains(bytes),
        ParamKind::Float { bytes: 4 | 8 } => true,
        _ => false,
    };
    if !shape.params.iter().chain(shape.results).all(scalar) {
        return unsupported(
            model.id,
            shape,
            "MIPS N32/N64 model covers only scalar integers up to 8 bytes, float and double",
        );
    }
    let mut stack = Stack::new(model);
    let params = shape
        .params
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            let named = shape.variadic_from.is_none_or(|first| index < first);
            let place = match kind {
                ParamKind::Float { .. } if named && index < model.fp_args.len() => {
                    Place::Regs(RegList::one(model.fp_args[index]))
                }
                _ if index < model.int_args.len() => {
                    Place::Regs(RegList::one(model.int_args[index]))
                }
                _ => Place::Stack(stack.push(u32::from(width), u32::from(width))),
            };
            direct(place, true)
        })
        .collect();
    let results = shape
        .results
        .iter()
        .map(|kind| {
            RetLoc::Regs(RegList::one(match kind {
                ParamKind::Float { .. } => model.fp_ret[0],
                _ => model.int_ret[0],
            }))
        })
        .collect();
    finish(model, params, results, &stack)
}

/// Scalar arguments of PlayStation 2 R5900 EABI64 (single-float COP1):
/// integers of up to 8 bytes, 64-bit `double` (passed in GPRs by EE-GCC),
/// and unnamed variadic arguments consume `$a0..$a7` with their own counter;
/// named single-precision `float` arguments consume `$f12..$f19` with a
/// separate counter; overflow uses 8-byte stack slots.
fn r5900_eabi(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    let width = model.data_model.pointer_bytes().max(8);
    let scalar = |kind: &ParamKind| match kind {
        ParamKind::Integer { bytes } => (1..=8).contains(bytes),
        ParamKind::Float { bytes: 4 | 8 } => true,
        _ => false,
    };
    if !shape.params.iter().chain(shape.results).all(scalar) {
        return unsupported(
            model.id,
            shape,
            "R5900 EABI64 model covers only scalar integers up to 8 bytes, float and double",
        );
    }
    let mut gpr = 0_usize;
    let mut fpr = 0_usize;
    let mut stack = Stack::new(model);
    let params = shape
        .params
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            let named = shape.variadic_from.is_none_or(|first| index < first);
            let place = match kind {
                ParamKind::Float { bytes: 4 } if named => {
                    if fpr < model.fp_args.len() {
                        let reg = model.fp_args[fpr];
                        fpr += 1;
                        Place::Regs(RegList::one(reg))
                    } else {
                        Place::Stack(stack.push(u32::from(width), u32::from(width)))
                    }
                }
                _ => {
                    if gpr < model.int_args.len() {
                        let reg = model.int_args[gpr];
                        gpr += 1;
                        Place::Regs(RegList::one(reg))
                    } else {
                        Place::Stack(stack.push(u32::from(width), u32::from(width)))
                    }
                }
            };
            direct(place, true)
        })
        .collect();
    let results = shape
        .results
        .iter()
        .map(|kind| {
            RetLoc::Regs(RegList::one(match kind {
                ParamKind::Float { bytes: 4 } => model.fp_ret[0],
                _ => model.int_ret[0],
            }))
        })
        .collect();
    finish(model, params, results, &stack)
}

/// Scalar arguments of the RISC-V LP64D convention: integers of up to 8
/// bytes in `a0..a7`, `float` and `double` in `fa0..fa7` while they last
/// (named arguments only), then in `a0..a7`, then in 8-byte stack slots.
fn riscv_lp64d(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    let scalar = |kind: &ParamKind| {
        matches!(
            kind,
            ParamKind::Integer { bytes: 1..=8 } | ParamKind::Float { bytes: 4 | 8 }
        )
    };
    if !shape.params.iter().chain(shape.results).all(scalar) {
        return unsupported(
            model.id,
            shape,
            "RISC-V LP64D model covers only scalar integers up to 8 bytes, float and double",
        );
    }
    let mut stack = Stack::new(model);
    let mut gpr = 0usize;
    let mut fpr = 0usize;
    let params = shape
        .params
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            let named = shape.variadic_from.is_none_or(|first| index < first);
            let place = match kind {
                ParamKind::Float { .. } if named && fpr < model.fp_args.len() => {
                    fpr += 1;
                    Place::Regs(RegList::one(model.fp_args[fpr - 1]))
                }
                _ if gpr < model.int_args.len() => {
                    gpr += 1;
                    Place::Regs(RegList::one(model.int_args[gpr - 1]))
                }
                _ => Place::Stack(stack.push(8, 8)),
            };
            direct(place, true)
        })
        .collect();
    let results = shape
        .results
        .iter()
        .map(|kind| {
            RetLoc::Regs(RegList::one(match kind {
                ParamKind::Float { .. } => model.fp_ret[0],
                _ => model.int_ret[0],
            }))
        })
        .collect();
    finish(model, params, results, &stack)
}

/// Scalar arguments of the PowerPC conventions: integers of up to the
/// register width in r3-r10, `float` and `double` in the FP argument
/// registers while they last (named arguments only), then stack slots. On
/// the 64-bit ABIs every argument also takes a parameter-save doubleword,
/// so a floating-point argument consumes the next integer register slot.
fn power(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    let width = if model.id == AbiId::Xbox360 {
        8
    } else {
        model.data_model.pointer_bytes()
    };
    let wide = width == 8;
    let scalar = |kind: &ParamKind| match kind {
        ParamKind::Integer { bytes } => (1..=width).contains(bytes),
        ParamKind::Float { bytes: 4 | 8 } => true,
        _ => false,
    };
    if !shape.params.iter().chain(shape.results).all(scalar) {
        return unsupported(
            model.id,
            shape,
            "PowerPC model covers only scalar integers up to the register width, float and double",
        );
    }
    let mut stack = Stack::new(model);
    let mut gpr = 0usize;
    let mut fpr = 0usize;
    let params = shape
        .params
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            let named = shape.variadic_from.is_none_or(|first| index < first);
            let place = match kind {
                ParamKind::Float { bytes } if named && fpr < model.fp_args.len() => {
                    fpr += 1;
                    if wide {
                        gpr += 1;
                    }
                    let _ = bytes;
                    Place::Regs(RegList::one(model.fp_args[fpr - 1]))
                }
                _ if gpr < model.int_args.len() => {
                    // The 64-bit parameter save area's first eight
                    // doublewords mirror r3-r10 (the model's `shadow`).
                    gpr += 1;
                    Place::Regs(RegList::one(model.int_args[gpr - 1]))
                }
                ParamKind::Float { bytes: 8 } if !wide => Place::Stack(stack.push(8, 8)),
                _ => Place::Stack(stack.push(u32::from(width), u32::from(width))),
            };
            direct(place, true)
        })
        .collect();
    let results = shape
        .results
        .iter()
        .map(|kind| {
            RetLoc::Regs(RegList::one(match kind {
                ParamKind::Float { .. } => model.fp_ret[0],
                _ => model.int_ret[0],
            }))
        })
        .collect();
    finish(model, params, results, &stack)
}

/// Integer and pointer arguments of the SPARC conventions: %o0-%o5, then
/// stack slots of the register width.
fn sparc(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    let width = model.data_model.pointer_bytes();
    let integer = |kind: &ParamKind| matches!(kind, ParamKind::Integer { bytes } if (1..=width).contains(bytes));
    if !shape.params.iter().chain(shape.results).all(integer) {
        return unsupported(
            model.id,
            shape,
            "SPARC model covers only integer and pointer values up to the register width",
        );
    }
    let mut stack = Stack::new(model);
    let mut gpr = 0usize;
    let params = shape
        .params
        .iter()
        .map(|_| {
            let place = if gpr < model.int_args.len() {
                gpr += 1;
                Place::Regs(RegList::one(model.int_args[gpr - 1]))
            } else {
                Place::Stack(stack.push(u32::from(width), u32::from(width)))
            };
            direct(place, true)
        })
        .collect();
    let results = shape
        .results
        .iter()
        .map(|_| RetLoc::Regs(RegList::one(model.int_ret[0])))
        .collect();
    finish(model, params, results, &stack)
}

fn finish(
    model: &AbiModel,
    params: Vec<ParamLoc>,
    results: Vec<RetLoc>,
    stack: &Stack<'_>,
) -> Assignment {
    Assignment {
        abi: model.id,
        params,
        results,
        stack_arg_bytes: stack.total(),
        callee_pop_bytes: if model.callee_pops {
            stack.total()
        } else {
            Some(0)
        },
        decoration_bytes: None,
        vector_count: None,
        status: AssignStatus::Complete,
    }
}

fn sysv_amd64(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    let mut gpr = 0usize;
    let mut sse = 0usize;
    let mut stack = Stack::new(model);
    let mut certain = true;
    let results = match shape.results.first() {
        None => vec![RetLoc::Void],
        Some(kind) => {
            let ret = sysv_return(model, kind);
            match ret {
                // The hidden result pointer takes the first integer register.
                RetLoc::Memory { .. } => gpr = 1,
                // Whether a hidden pointer shifts the integer arguments is
                // unknown.
                RetLoc::Unknown => certain = false,
                _ => {}
            }
            vec![ret]
        }
    };
    let mut params = Vec::with_capacity(shape.params.len());
    for kind in shape.params {
        // Eightbyte classes of a register-passed value: true = SSE.
        let mut classes: Option<([bool; 2], usize)> = None;
        // Stack size and alignment when the value is class MEMORY.
        let mut memory: Option<(u32, u32)> = None;
        match *kind {
            ParamKind::Integer { bytes: 1..=8 } => classes = Some(([false, false], 1)),
            ParamKind::Integer { bytes: 9..=16 } => {
                classes = Some(([false, false], 2));
                memory = Some((16, 16));
            }
            ParamKind::Float { bytes: 4 | 8 | 16 } => {
                // binary128 is class SSE and uses one vector register.
                classes = Some(([true, true], 1));
                if matches!(kind, ParamKind::Float { bytes: 16 }) {
                    memory = Some((16, 16));
                }
            }
            // Class X87: always in memory.
            ParamKind::LongDouble => memory = Some((16, 16)),
            ParamKind::Aggregate(aggregate) => match aggregate.bytes {
                Some(bytes @ 1..=16) => {
                    let count = if bytes > 8 { 2 } else { 1 };
                    classes = match aggregate.composition {
                        Composition::Integers => Some(([false, false], count)),
                        Composition::HomogeneousFloat { .. } => Some(([true, true], count)),
                        Composition::Mixed { sse_eightbytes } => Some((sse_eightbytes, count)),
                        Composition::Unknown => None,
                    };
                    if classes.is_some() {
                        memory = Some((bytes, u32::from(aggregate.align)));
                    }
                }
                Some(bytes) if bytes > 16 => memory = Some((bytes, u32::from(aggregate.align))),
                _ => {}
            },
            _ => {}
        }
        let Some((bytes, align)) = memory.or(classes.map(|_| (8, 8))) else {
            params.push(ParamLoc::UNKNOWN);
            certain = false;
            stack.known = false;
            continue;
        };
        if matches!(kind, ParamKind::Integer { bytes: 9..=16 }) && gpr + 1 == model.int_args.len() {
            // A 128-bit integer with one integer register left. The psABI
            // passes all of it on the stack and leaves the register for the
            // next integer argument, which is what GCC does. clang 17 and
            // later pass it on the stack too but then never use that
            // register; clang 16 and earlier split it between the register
            // and the stack. The psABI placement is reported, marked
            // uncertain from here on. (A 16-byte struct in the same position
            // is not affected: both compilers follow the psABI.)
            certain = false;
            stack.known = false;
        }
        if let Some((sse_classes, count)) = classes {
            let need_sse = sse_classes[..count].iter().filter(|class| **class).count();
            let need_gpr = count - need_sse;
            if gpr + need_gpr <= model.int_args.len() && sse + need_sse <= model.fp_args.len() {
                let mut list = RegList::new();
                for class in &sse_classes[..count] {
                    if *class {
                        list.push(model.fp_args[sse]);
                        sse += 1;
                    } else {
                        list.push(model.int_args[gpr]);
                        gpr += 1;
                    }
                }
                params.push(direct(Place::Regs(list), certain));
                continue;
            }
        }
        params.push(direct(Place::Stack(stack.push(bytes, align)), certain));
    }
    let mut out = finish(model, params, results, &stack);
    if shape.variadic_from.is_some() {
        out.vector_count = Some(("al", u8::try_from(sse).unwrap_or(u8::MAX)));
    }
    out
}

fn sysv_return(model: &AbiModel, kind: &ParamKind) -> RetLoc {
    let memory = RetLoc::Memory {
        pointer: Place::Regs(RegList::one(model.int_args[0])),
        returned_in: Some(model.int_ret[0]),
    };
    let regs = |sse_classes: [bool; 2], count: usize| {
        let (mut gpr, mut sse) = (0, 0);
        let mut list = RegList::new();
        for class in &sse_classes[..count] {
            if *class {
                list.push(model.fp_ret[sse]);
                sse += 1;
            } else {
                list.push(model.int_ret[gpr]);
                gpr += 1;
            }
        }
        RetLoc::Regs(list)
    };
    match *kind {
        ParamKind::Integer { bytes: 1..=8 } => regs([false, false], 1),
        ParamKind::Integer { bytes: 9..=16 } => regs([false, false], 2),
        ParamKind::Float { bytes: 4 | 8 | 16 } => regs([true, true], 1),
        ParamKind::LongDouble => RetLoc::Regs(RegList::one("st0")),
        ParamKind::Aggregate(aggregate) => match (aggregate.bytes, aggregate.composition) {
            (Some(bytes), _) if bytes > 16 => memory,
            (Some(bytes @ 1..=16), composition) => {
                let count = if bytes > 8 { 2 } else { 1 };
                match composition {
                    Composition::Integers => regs([false, false], count),
                    Composition::HomogeneousFloat { .. } => regs([true, true], count),
                    Composition::Mixed { sse_eightbytes } => regs(sse_eightbytes, count),
                    Composition::Unknown => RetLoc::Unknown,
                }
            }
            _ => RetLoc::Unknown,
        },
        _ => RetLoc::Unknown,
    }
}

fn microsoft_x64(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    let mut stack = Stack::new(model);
    let mut position = 0usize;
    // Position `i` owns the 8 bytes at `call_sp + 8 * i`; the first four are
    // the register home space.
    let slot_place = |position: usize, float: bool, duplicate: bool| -> Place {
        match (model.int_args.get(position), model.fp_args.get(position)) {
            (Some(int), Some(fp)) if float && duplicate => Place::Duplicated { fp, int },
            (_, Some(fp)) if float => Place::Regs(RegList::one(fp)),
            (Some(int), _) => Place::Regs(RegList::one(int)),
            _ => {
                let offset = u32::try_from(position - model.int_args.len())
                    .unwrap_or(u32::MAX)
                    .saturating_mul(8);
                let area = Stack::new(model);
                Place::Stack(area.slot_at(offset, 8))
            }
        }
    };
    let mut certain = true;
    let results = match shape.results.first() {
        None => vec![RetLoc::Void],
        Some(kind) => vec![match *kind {
            ParamKind::Integer { bytes: 1..=8 } => RetLoc::Regs(RegList::one(model.int_ret[0])),
            ParamKind::Float { bytes: 4 | 8 } => RetLoc::Regs(RegList::one(model.fp_ret[0])),
            ParamKind::Aggregate(Aggregate {
                bytes: Some(1 | 2 | 4 | 8),
                ..
            }) => RetLoc::Regs(RegList::one(model.int_ret[0])),
            ParamKind::Aggregate(Aggregate { bytes: Some(_), .. }) => {
                position = 1;
                RetLoc::Memory {
                    pointer: slot_place(0, false, false),
                    returned_in: Some(model.int_ret[0]),
                }
            }
            // An aggregate of unknown size may or may not take the first
            // slot; 128-bit integers and `long double` differ by compiler.
            _ => {
                certain = false;
                RetLoc::Unknown
            }
        }],
    };
    let mut params = Vec::with_capacity(shape.params.len());
    for (index, kind) in shape.params.iter().enumerate() {
        let unnamed = shape.variadic_from.is_some_and(|first| index >= first);
        let (float, passing, known) = match *kind {
            ParamKind::Integer { bytes: 1..=8 } => (false, Passing::Direct, true),
            ParamKind::Float { bytes: 4 | 8 } => (true, Passing::Direct, true),
            ParamKind::Integer { bytes: 9..=16 } | ParamKind::Float { bytes: 16 } => {
                (false, Passing::Reference, true)
            }
            ParamKind::Aggregate(Aggregate {
                bytes: Some(1 | 2 | 4 | 8),
                ..
            }) => (false, Passing::Direct, true),
            ParamKind::Aggregate(Aggregate { bytes: Some(_), .. }) => {
                (false, Passing::Reference, true)
            }
            // One slot either way; MSVC passes `long double` as a double and
            // MinGW passes the address of an 80-bit value.
            ParamKind::Aggregate(_) | ParamKind::LongDouble => {
                (false, Passing::DirectOrReference, true)
            }
            _ => (false, Passing::Direct, false),
        };
        if !known {
            // Still exactly one slot, so later positions stay certain.
            params.push(ParamLoc::UNKNOWN);
            position += 1;
            continue;
        }
        let place = slot_place(position, float, unnamed);
        params.push(ParamLoc {
            place,
            passing,
            certain,
        });
        position += 1;
    }
    let stack_positions = position.saturating_sub(model.int_args.len());
    stack.next = u32::try_from(stack_positions)
        .unwrap_or(u32::MAX)
        .saturating_mul(8);
    stack.known = certain;
    finish(model, params, results, &stack)
}

fn aapcs64(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    let darwin = model.id == AbiId::Aapcs64Darwin;
    let floats_as_integers =
        shape.variadic_from.is_some() && model.variadic == VariadicRule::FloatsAsIntegers;
    let mut ngrn = 0usize;
    let mut nsrn = 0usize;
    let mut stack = Stack::new(model);
    let mut certain = true;
    let results = match shape.results.first() {
        None => vec![RetLoc::Void],
        Some(kind) => {
            let int = |count: usize| {
                let mut list = RegList::new();
                model.int_ret[..count]
                    .iter()
                    .for_each(|reg| list.push(*reg));
                RetLoc::Regs(list)
            };
            let memory = RetLoc::Memory {
                pointer: Place::Regs(RegList::one("x8")),
                returned_in: None,
            };
            vec![match *kind {
                ParamKind::Integer { bytes: 1..=8 } => int(1),
                ParamKind::Integer { bytes: 9..=16 } => int(2),
                ParamKind::Float { bytes: 4 | 8 | 16 } | ParamKind::LongDouble => {
                    RetLoc::Regs(RegList::one(model.fp_ret[0]))
                }
                ParamKind::Aggregate(aggregate) => match (aggregate.bytes, aggregate.composition) {
                    (Some(_), Composition::HomogeneousFloat { count, .. })
                        if (1..=4).contains(&count) =>
                    {
                        let mut list = RegList::new();
                        model.fp_ret[..usize::from(count)]
                            .iter()
                            .for_each(|reg| list.push(*reg));
                        RetLoc::Regs(list)
                    }
                    (Some(bytes), Composition::Integers | Composition::Mixed { .. }) => match bytes
                    {
                        1..=8 => int(1),
                        9..=16 => int(2),
                        _ => memory,
                    },
                    // Too large for any homogeneous aggregate: four
                    // quad-precision or four 16-byte vector members are 64
                    // bytes.
                    (Some(bytes), Composition::Unknown) if bytes > 64 => memory,
                    _ => RetLoc::Unknown,
                },
                _ => RetLoc::Unknown,
            }]
        }
    };
    let mut params = Vec::with_capacity(shape.params.len());
    for (index, kind) in shape.params.iter().enumerate() {
        let unnamed = shape.variadic_from.is_some_and(|first| index >= first);
        let mut kind = *kind;
        if kind == ParamKind::LongDouble {
            // binary128 under the standard PCS; a double on Apple and
            // Windows.
            kind = ParamKind::Float {
                bytes: if model.id == AbiId::Aapcs64 { 16 } else { 8 },
            };
        }
        if floats_as_integers {
            kind = match kind {
                ParamKind::Float { bytes } => ParamKind::Integer { bytes },
                ParamKind::Aggregate(Aggregate {
                    bytes,
                    align,
                    composition: Composition::HomogeneousFloat { .. },
                }) => ParamKind::Aggregate(Aggregate {
                    bytes,
                    align,
                    composition: Composition::Integers,
                }),
                other => other,
            };
        }
        let mut passing = Passing::Direct;
        // (size, natural alignment, integer registers, vector registers,
        //  16-byte aligned).
        let layout: Option<(u32, u32, usize, usize, bool)> = match kind {
            ParamKind::Integer {
                bytes: bytes @ 1..=8,
            } => Some((
                u32::from(bytes),
                u32::from(bytes).next_power_of_two(),
                1,
                0,
                false,
            )),
            ParamKind::Integer { bytes: 9..=16 } => Some((16, 16, 2, 0, true)),
            ParamKind::Float {
                bytes: bytes @ (4 | 8),
            } => Some((u32::from(bytes), u32::from(bytes), 0, 1, false)),
            ParamKind::Float { bytes: 16 } => Some((16, 16, 0, 1, true)),
            ParamKind::Aggregate(aggregate) => match (aggregate.bytes, aggregate.composition) {
                (
                    Some(bytes),
                    Composition::HomogeneousFloat {
                        count,
                        member_bytes,
                    },
                ) if (1..=4).contains(&count) && bytes > 0 => {
                    Some((bytes, u32::from(member_bytes), 0, usize::from(count), false))
                }
                (Some(bytes @ 1..=16), Composition::Integers | Composition::Mixed { .. }) => {
                    let wide = aggregate.align == 16;
                    let unit = if wide { 16 } else { 8 };
                    // Passed as one or two doublewords (or one 16-byte
                    // unit), so on the stack it takes its size rounded up to
                    // that unit even where scalars are packed at their
                    // natural size (Apple): the argument after a 12-byte
                    // struct is at +16, not +12.
                    Some((
                        align_up(bytes, unit),
                        unit,
                        if bytes > 8 { 2 } else { 1 },
                        0,
                        wide,
                    ))
                }
                (Some(bytes), Composition::Integers | Composition::Mixed { .. }) if bytes > 16 => {
                    passing = Passing::Reference;
                    Some((8, 8, 1, 0, false))
                }
                // An aggregate of unknown composition may be homogeneous
                // (members in vector registers) up to four 16-byte members.
                (Some(bytes), Composition::Unknown) if bytes > 64 => {
                    passing = Passing::Reference;
                    Some((8, 8, 1, 0, false))
                }
                _ => None,
            },
            _ => None,
        };
        let Some((bytes, natural, need_int, need_fp, wide)) = layout else {
            params.push(ParamLoc::UNKNOWN);
            certain = false;
            stack.known = false;
            continue;
        };
        let to_stack = |stack: &mut Stack<'_>, variadic_slot: bool| {
            if darwin && variadic_slot {
                // Unnamed arguments occupy whole 8-byte slots.
                let offset = align_up(stack.next, natural.max(8));
                let padded = align_up(bytes, 8);
                stack.next = offset.saturating_add(padded);
                stack.slot_at(offset, padded)
            } else {
                stack.push(bytes, natural)
            }
        };
        if unnamed && model.variadic == VariadicRule::UnnamedOnStack {
            let slot = to_stack(&mut stack, true);
            params.push(ParamLoc {
                place: Place::Stack(slot),
                passing,
                certain,
            });
            continue;
        }
        if need_fp > 0 {
            if nsrn + need_fp <= model.fp_args.len() {
                let mut list = RegList::new();
                model.fp_args[nsrn..nsrn + need_fp]
                    .iter()
                    .for_each(|reg| list.push(*reg));
                nsrn += need_fp;
                params.push(direct(Place::Regs(list), certain));
            } else {
                nsrn = model.fp_args.len();
                params.push(direct(Place::Stack(to_stack(&mut stack, false)), certain));
            }
            continue;
        }
        if wide {
            ngrn = ngrn.next_multiple_of(2);
        }
        if floats_as_integers && need_int == 2 && ngrn + 1 == model.int_args.len() {
            // A two-register value of a Windows variadic function with only
            // x7 left. Microsoft documents the arguments as laid out on an
            // imaginary stack whose first 64 bytes are loaded into x0-x7,
            // which splits the value between x7 and the first stack slot;
            // clang (checked with 18.1) passes all of it on the stack. The
            // compilers disagree, so the location is not claimed, and the
            // stack offsets after it differ by 8 between the two.
            ngrn = model.int_args.len();
            params.push(ParamLoc::UNKNOWN);
            certain = false;
            stack.known = false;
            continue;
        }
        if ngrn + need_int <= model.int_args.len() {
            let mut list = RegList::new();
            model.int_args[ngrn..ngrn + need_int]
                .iter()
                .for_each(|reg| list.push(*reg));
            ngrn += need_int;
            params.push(ParamLoc {
                place: Place::Regs(list),
                passing,
                certain,
            });
        } else {
            // A value that needs two registers is never split; a single
            // register request can only fail when none is left.
            if need_int > 1 {
                ngrn = model.int_args.len();
            }
            params.push(ParamLoc {
                place: Place::Stack(to_stack(&mut stack, false)),
                passing,
                certain,
            });
        }
    }
    finish(model, params, results, &stack)
}

fn i386(model: &AbiModel, shape: &CallShape<'_>, fell_back: bool) -> Assignment {
    // The Microsoft-only keywords return small aggregates in registers; plain
    // cdecl is also the System V i386 convention, which never does and makes
    // the callee pop the hidden pointer, so cdecl aggregate returns stay
    // unknown.
    let microsoft_only = model.id != AbiId::I386Cdecl;
    let mut stack = Stack::new(model);
    let mut certain = true;
    let mut next_register = 0usize;
    let results = match shape.results.first() {
        None => vec![RetLoc::Void],
        Some(kind) => {
            let int = |count: usize| {
                let mut list = RegList::new();
                model.int_ret[..count]
                    .iter()
                    .for_each(|reg| list.push(*reg));
                RetLoc::Regs(list)
            };
            vec![match *kind {
                ParamKind::Integer { bytes: 1..=4 } => int(1),
                ParamKind::Integer { bytes: 5..=8 } => int(2),
                ParamKind::Float { bytes: 4 | 8 } | ParamKind::LongDouble => {
                    RetLoc::Regs(RegList::one(model.fp_ret[0]))
                }
                ParamKind::Aggregate(Aggregate {
                    bytes: Some(bytes), ..
                }) if microsoft_only && !fell_back => match bytes {
                    1 | 2 | 4 => int(1),
                    8 => int(2),
                    _ => {
                        // The hidden result pointer is passed like a leading
                        // pointer argument. Under fastcall that makes it the
                        // first register argument (ecx), and the first
                        // integer parameter moves to edx. Under stdcall it is
                        // the first stack slot; under thiscall `this` keeps
                        // ecx and the pointer is the first stack slot.
                        let pointer = match (model.id, model.int_args.first()) {
                            (AbiId::I386Fastcall, Some(register)) => {
                                next_register = 1;
                                Place::Regs(RegList::one(register))
                            }
                            _ => Place::Stack(stack.push(4, 4)),
                        };
                        RetLoc::Memory {
                            pointer,
                            returned_in: Some(model.int_ret[0]),
                        }
                    }
                },
                _ => {
                    certain = false;
                    stack.known = false;
                    RetLoc::Unknown
                }
            }]
        }
    };
    // The `N` of `_name@N` / `@name@N`: every declared parameter rounded up
    // to a 4-byte slot. It counts register-passed parameters and does not
    // count a hidden result pointer, so it does not depend on where each
    // parameter ends up.
    let mut decoration = Some(0u32);
    // A 64-bit integer or an aggregate ahead of a register candidate is where
    // fastcall compilers part ways. Microsoft ("the first two DWORD or
    // smaller arguments found in the argument list") skips it and keeps both
    // registers for later arguments; GCC passes it on the stack too but
    // counts it against the two registers, so `f(long long, int, int)` has
    // both ints on the stack. Everything up to the next register candidate
    // is the same either way; from that candidate on, the locations are the
    // Microsoft placement, marked uncertain.
    let mut compiler_dependent = false;
    let mut params = Vec::with_capacity(shape.params.len());
    for kind in shape.params {
        let bytes = match *kind {
            ParamKind::Integer { bytes: 1..=4 } => Some(4),
            ParamKind::Integer { bytes: 5..=8 } => Some(8),
            ParamKind::Float {
                bytes: bytes @ (4 | 8),
            } => Some(u32::from(bytes)),
            ParamKind::Aggregate(Aggregate {
                bytes: Some(bytes), ..
            }) if bytes > 0 => Some(bytes),
            // 12 bytes under System V i386, 8 under MSVC.
            _ => None,
        };
        decoration = decoration
            .zip(bytes)
            .map(|(total, bytes)| total.saturating_add(align_up(bytes, 4)));
        if matches!(kind, ParamKind::Integer { bytes: 1..=4 })
            && let Some(reg) = model.int_args.get(next_register)
        {
            if compiler_dependent {
                certain = false;
                stack.known = false;
            }
            next_register += 1;
            params.push(direct(Place::Regs(RegList::one(reg)), certain));
            continue;
        }
        let registers_left = next_register < model.int_args.len();
        // `this` is the only register argument of thiscall even when it is
        // not first in line for a register, so a non-register first argument
        // does not shift it; fastcall keeps scanning for register candidates.
        if model.id == AbiId::I386Thiscall {
            next_register = model.int_args.len();
        }
        match bytes {
            Some(bytes) => {
                params.push(direct(Place::Stack(stack.push(bytes, 4)), certain));
                if model.id == AbiId::I386Fastcall
                    && registers_left
                    && matches!(kind, ParamKind::Integer { .. } | ParamKind::Aggregate(_))
                {
                    compiler_dependent = true;
                }
            }
            None => {
                params.push(ParamLoc::UNKNOWN);
                certain = false;
                stack.known = false;
            }
        }
    }
    let mut out = finish(model, params, results, &stack);
    if !fell_back && matches!(model.id, AbiId::I386Stdcall | AbiId::I386Fastcall) {
        out.decoration_bytes = decoration;
    }
    out
}

fn aapcs32(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    let vfp = model.id == AbiId::Aapcs32Vfp && shape.variadic_from.is_none();
    let mut ncrn = 0usize;
    let mut stack = Stack::new(model);
    // Bit `i` set: `s(i)` is allocated.
    let mut vfp_used = 0u16;
    let mut vfp_closed = false;
    let mut certain = true;
    let core = |from: usize, count: usize| {
        let mut list = RegList::new();
        model.int_args[from..from + count]
            .iter()
            .for_each(|reg| list.push(*reg));
        list
    };
    let results = match shape.results.first() {
        None => vec![RetLoc::Void],
        Some(kind) => {
            // The result address is passed as the first core-register
            // argument (rule A.4). Nothing in the standard makes the callee
            // hand it back: r0 is an ordinary scratch register on return.
            let memory = |ncrn: &mut usize| {
                *ncrn = 1;
                RetLoc::Memory {
                    pointer: Place::Regs(RegList::one("r0")),
                    returned_in: None,
                }
            };
            vec![match *kind {
                ParamKind::Integer { bytes: 1..=4 } => RetLoc::Regs(core(0, 1)),
                ParamKind::Integer { bytes: 5..=8 } => RetLoc::Regs(core(0, 2)),
                ParamKind::Float { bytes: 4 } if vfp => RetLoc::Regs(RegList::one("s0")),
                ParamKind::Float { bytes: 8 } | ParamKind::LongDouble if vfp => {
                    RetLoc::Regs(RegList::one("d0"))
                }
                ParamKind::Float { bytes: 4 } => RetLoc::Regs(core(0, 1)),
                ParamKind::Float { bytes: 8 } | ParamKind::LongDouble => RetLoc::Regs(core(0, 2)),
                ParamKind::Aggregate(aggregate) => match (aggregate.bytes, aggregate.composition) {
                    (
                        Some(_),
                        Composition::HomogeneousFloat {
                            count,
                            member_bytes,
                        },
                    ) if vfp && (1..=4).contains(&count) => {
                        let names: &[&'static str] = if member_bytes == 8 {
                            AAPCS32_VFP_DOUBLES
                        } else {
                            AAPCS32_VFP_SINGLES
                        };
                        let mut list = RegList::new();
                        names[..usize::from(count)]
                            .iter()
                            .for_each(|reg| list.push(*reg));
                        RetLoc::Regs(list)
                    }
                    (Some(_), Composition::Unknown) if vfp => {
                        certain = false;
                        RetLoc::Unknown
                    }
                    (Some(1..=4), _) => RetLoc::Regs(core(0, 1)),
                    (Some(_), _) => memory(&mut ncrn),
                    (None, _) => {
                        certain = false;
                        RetLoc::Unknown
                    }
                },
                _ => {
                    certain = false;
                    RetLoc::Unknown
                }
            }]
        }
    };
    let mut params = Vec::with_capacity(shape.params.len());
    for kind in shape.params {
        let mut kind = *kind;
        if kind == ParamKind::LongDouble {
            kind = ParamKind::Float { bytes: 8 };
        }
        // VFP co-processor candidates.
        if vfp {
            let candidate: Option<(usize, usize, bool)> = match kind {
                ParamKind::Float { bytes: 4 } => Some((1, 1, false)),
                ParamKind::Float { bytes: 8 } => Some((1, 2, true)),
                ParamKind::Aggregate(Aggregate {
                    bytes: Some(_),
                    composition:
                        Composition::HomogeneousFloat {
                            count,
                            member_bytes,
                        },
                    ..
                }) if (1..=4).contains(&count) => Some((
                    usize::from(count),
                    usize::from(member_bytes / 4).max(1),
                    member_bytes == 8,
                )),
                ParamKind::Aggregate(Aggregate {
                    composition: Composition::Unknown,
                    ..
                }) => {
                    params.push(ParamLoc::UNKNOWN);
                    certain = false;
                    stack.known = false;
                    continue;
                }
                _ => None,
            };
            if let Some((count, singles_each, double)) = candidate {
                let width = count * singles_each;
                let step = singles_each;
                let found = (!vfp_closed)
                    .then(|| {
                        (0..=16usize.saturating_sub(width))
                            .step_by(step)
                            .find(|start| {
                                (*start..start + width).all(|bit| vfp_used & (1 << bit) == 0)
                            })
                    })
                    .flatten();
                if let Some(start) = found {
                    let mut list = RegList::new();
                    for member in 0..count {
                        let first = start + member * singles_each;
                        list.push(if double {
                            AAPCS32_VFP_DOUBLES[first / 2]
                        } else {
                            AAPCS32_VFP_SINGLES[first]
                        });
                    }
                    (start..start + width).for_each(|bit| vfp_used |= 1 << bit);
                    params.push(direct(Place::Regs(list), certain));
                } else {
                    vfp_closed = true;
                    let bytes = u32::try_from(width * 4).unwrap_or(u32::MAX);
                    let align = if double { 8 } else { 4 };
                    params.push(direct(Place::Stack(stack.push(bytes, align)), certain));
                }
                continue;
            }
        }
        // Core registers and stack: (bytes, alignment).
        let layout: Option<(u32, u32)> = match kind {
            ParamKind::Integer { bytes: 1..=4 } | ParamKind::Float { bytes: 4 } => Some((4, 4)),
            ParamKind::Integer { bytes: 5..=8 } | ParamKind::Float { bytes: 8 } => Some((8, 8)),
            ParamKind::Aggregate(Aggregate {
                bytes: Some(bytes),
                align,
                ..
            }) if bytes > 0 => Some((align_up(bytes, 4), if align == 8 { 8 } else { 4 })),
            _ => None,
        };
        let Some((bytes, align)) = layout else {
            params.push(ParamLoc::UNKNOWN);
            certain = false;
            stack.known = false;
            continue;
        };
        let words = usize::try_from(bytes / 4).unwrap_or(usize::MAX);
        if align == 8 {
            ncrn = ncrn.next_multiple_of(2);
        }
        let aggregate = matches!(kind, ParamKind::Aggregate(_));
        if ncrn < 4 && ncrn.saturating_add(words) <= 4 {
            params.push(direct(Place::Regs(core(ncrn, words)), certain));
            ncrn += words;
        } else if ncrn < 4 && aggregate && stack.next == 0 {
            // C.5: split between the remaining core registers and the stack.
            let in_regs = 4 - ncrn;
            let regs = core(ncrn, in_regs);
            ncrn = 4;
            let rest = bytes - u32::try_from(in_regs * 4).unwrap_or(0);
            let slot = stack.push(rest, 4);
            params.push(direct(Place::RegsAndStack(regs, slot), certain));
        } else {
            ncrn = 4;
            params.push(direct(Place::Stack(stack.push(bytes, align)), certain));
        }
    }
    finish(model, params, results, &stack)
}

fn go_internal(model: &AbiModel, shape: &CallShape<'_>) -> Assignment {
    let mut stack = Stack::new(model);
    let mut certain = true;
    let mut assign_sequence = |kinds: &[ParamKind], stack: &mut Stack<'_>| -> Vec<Place> {
        let (mut ni, mut nfp) = (0usize, 0usize);
        let mut places = Vec::with_capacity(kinds.len());
        for kind in kinds {
            let place = match *kind {
                ParamKind::Integer {
                    bytes: bytes @ 1..=8,
                } => match model.int_args.get(ni) {
                    Some(reg) => {
                        ni += 1;
                        Place::Regs(RegList::one(reg))
                    }
                    None => {
                        let bytes = u32::from(bytes).next_power_of_two();
                        Place::Stack(stack.push(bytes, bytes))
                    }
                },
                ParamKind::Float {
                    bytes: bytes @ (4 | 8),
                } => match model.fp_args.get(nfp) {
                    Some(reg) => {
                        nfp += 1;
                        Place::Regs(RegList::one(reg))
                    }
                    None => Place::Stack(stack.push(u32::from(bytes), u32::from(bytes))),
                },
                // Go assigns an aggregate field by field, all in registers or
                // all on the stack; the field list is not part of ParamKind.
                _ => {
                    certain = false;
                    stack.known = false;
                    Place::Unknown
                }
            };
            places.push(place);
        }
        places
    };
    let param_places = assign_sequence(shape.params, &mut stack);
    // Stack results follow the stack arguments, pointer-aligned.
    stack.next = align_up(stack.next, 8);
    let argument_bytes = stack.total();
    let result_places = assign_sequence(shape.results, &mut stack);
    let params_certain = certain;
    let params = param_places
        .into_iter()
        .scan(true, |so_far, place| {
            let this = *so_far;
            if place == Place::Unknown {
                *so_far = false;
            }
            Some(ParamLoc {
                place,
                passing: Passing::Direct,
                certain: this && place != Place::Unknown,
            })
        })
        .collect::<Vec<_>>();
    let results = if shape.results.is_empty() {
        vec![RetLoc::Void]
    } else {
        result_places
            .into_iter()
            .map(|place| match place {
                Place::Regs(list) => RetLoc::Regs(list),
                // A stack result's offset depends on every stack argument.
                Place::Stack(slot) if params_certain || argument_bytes.is_some() => {
                    RetLoc::Stack(slot)
                }
                _ => RetLoc::Unknown,
            })
            .collect()
    };
    let mut out = finish(model, params, results, &stack);
    out.stack_arg_bytes = argument_bytes;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::CallConvention;

    fn ir_pairs() -> [(CallConvention, &'static AbiModel); 17] {
        [
            (CallConvention::Sparc32, &SPARC32),
            (CallConvention::Sparc64, &SPARC64),
            (CallConvention::RiscvLp64, &RISCV_LP64D),
            (CallConvention::Ppc64ElfV2, &PPC64_ELFV2),
            (CallConvention::Ppc64ElfV1, &PPC64_ELFV1),
            (CallConvention::Ppc32Sysv, &PPC32_SYSV),
            (CallConvention::Mips32O32, &MIPS32_O32),
            (CallConvention::MipsN32, &MIPS_N32),
            (CallConvention::MipsN64, &MIPS_N64),
            (CallConvention::R5900Eabi64, &R5900_EABI64),
            (CallConvention::Xbox360, &XBOX360),
            (CallConvention::SysvAmd64, &SYSV_AMD64),
            (CallConvention::MicrosoftX64, &MICROSOFT_X64),
            (CallConvention::Aapcs64, &AAPCS64),
            (CallConvention::MipsO32, &MIPS_O32),
            (CallConvention::GoInternalAmd64, &GO_INTERNAL_AMD64),
            (CallConvention::GoInternalArm64, &GO_INTERNAL_ARM64),
        ]
    }

    /// `ir.rs` lists a convention's candidate inputs as: stack pointer,
    /// integer argument registers in order, the extra inputs, then (only for
    /// Go on amd64, the one convention whose lifter models vector arguments)
    /// the vector argument registers.
    #[test]
    fn input_registers_agree_with_ir_call_conventions() {
        for (convention, model) in ir_pairs() {
            let mut expected = vec![model.stack_pointer];
            expected.extend_from_slice(model.int_args);
            expected.extend_from_slice(model.extra_inputs);
            if convention == CallConvention::GoInternalAmd64 {
                expected.extend_from_slice(model.fp_args);
            }
            assert_eq!(
                convention.input_registers(),
                expected.as_slice(),
                "{}",
                model.name
            );
            assert_eq!(convention.name(), model.name);
        }
    }

    #[test]
    fn preserved_registers_agree_with_ir_call_conventions() {
        let mut universe: Vec<String> = [
            "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "sp", "eax", "esp",
        ]
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
        universe.extend((8..16).map(|n| format!("r{n}")));
        universe.extend((0..32).map(|n| format!("xmm{n}")));
        universe.extend((0..31).map(|n| format!("x{n}")));
        universe.extend((0..32).map(|n| format!("v{n}")));
        universe.extend((0..32).map(|n| format!("mips_r{n}")));
        universe.extend((0..32).map(|n| format!("ppc_r{n}")));
        universe.extend((0..32).map(|n| format!("ppc32_r{n}")));
        universe.extend((0..32).map(|n| format!("ppc_f{n}")));
        for prefix in ["sparc_", "sparc32_"] {
            universe.extend(
                crate::sparc_ir::NAMES64
                    .gpr
                    .iter()
                    .chain(&crate::sparc_ir::NAMES64.wsave_i)
                    .chain(&crate::sparc_ir::NAMES64.wsave_l)
                    .map(|name| format!("{prefix}{}", &name["sparc_".len()..])),
            );
        }
        for prefix in [
            "mips32_r", "mips32_f", "mips64_r", "mips64_f", "r5900_r", "r5900_f",
        ] {
            universe.extend((0..32).map(|n| format!("{prefix}{n}")));
        }
        universe.extend(
            crate::riscv::INTEGER_NAMES
                .iter()
                .chain(&crate::riscv::FLOAT_NAMES)
                .map(|name| (*name).to_owned()),
        );
        for (convention, model) in ir_pairs() {
            for register in &universe {
                assert_eq!(
                    convention.preserves_register(register),
                    model.preserved.contains(&register.as_str()),
                    "{} {register}",
                    model.name
                );
            }
        }
    }

    #[test]
    fn every_id_resolves_to_its_own_model() {
        for id in AbiId::ALL {
            assert_eq!(id.model().id, id);
            // N32, PS2 EABI64 and Xbox 360: 32-bit pointers in 8-byte
            // argument slots.
            if matches!(id, AbiId::MipsN32 | AbiId::R5900Eabi64 | AbiId::Xbox360) {
                continue;
            }
            assert_eq!(
                id.model().data_model.pointer_bytes() == 4,
                id.model().stack_slot == 4
            );
        }
    }

    #[test]
    fn mips_o32_scalars_observe_the_four_word_home_area() {
        let word = ParamKind::Integer { bytes: 4 };
        let byte = ParamKind::Integer { bytes: 1 };
        let shape = CallShape {
            params: &[word, byte, word, word, word, byte],
            results: &[word],
            variadic_from: None,
        };
        let assigned = assign(&MIPS_O32, &shape);
        assert_eq!(assigned.status, AssignStatus::Complete);
        for (parameter, register) in assigned.params.iter().zip(MIPS_O32.int_args) {
            assert_eq!(parameter.place.registers(), &[*register]);
        }
        assert_eq!(
            assigned.params[4].place.stack(),
            Some(StackSlot {
                call_sp_offset: 16,
                entry_sp_offset: 16,
                bytes: 4,
            })
        );
        assert_eq!(
            assigned.params[5].place.stack().unwrap().entry_sp_offset,
            20
        );
        assert_eq!(assigned.results, [RetLoc::Regs(RegList::one("mips_r2"))]);
        assert_eq!(assigned.stack_arg_bytes, Some(8));
    }

    #[test]
    fn mips_o32_unsupported_types_do_not_assign_later_arguments() {
        let word = ParamKind::Integer { bytes: 4 };
        for kind in [
            ParamKind::Unknown,
            ParamKind::Integer { bytes: 8 },
            ParamKind::Float { bytes: 4 },
            ParamKind::Aggregate(Aggregate::UNKNOWN),
        ] {
            let assigned = assign(
                &MIPS_O32,
                &CallShape {
                    params: &[kind, word],
                    results: &[word],
                    variadic_from: None,
                },
            );
            assert!(matches!(assigned.status, AssignStatus::Unsupported(_)));
            assert_eq!(assigned.params, [ParamLoc::UNKNOWN; 2]);
        }
    }

    #[test]
    fn r5900_eabi64_has_32_bit_pointers_and_64_bit_long() {
        let model = AbiId::R5900Eabi64.model().data_model;
        assert_eq!(model, DataModel::Ilp32Long64);
        assert_eq!(model.pointer_bytes(), 4);
        assert_eq!(model.long_bytes(), 8);
        assert_eq!(model.name(), "ilp32_long64");
        use crate::decompile::protos::IntKind;
        assert_eq!(IntKind::Int.bytes(model), 4);
        assert_eq!(IntKind::Long.bytes(model), 8);
        assert_eq!(IntKind::UnsignedLong.bytes(model), 8);
        assert_eq!(IntKind::LongLong.bytes(model), 8);
        assert_eq!(IntKind::IntPtr.bytes(model), 4);
        // Other 32-bit models keep a 32-bit `long`.
        assert_eq!(DataModel::Ilp32.long_bytes(), 4);
        assert_eq!(AbiId::MipsO32.model().data_model.long_bytes(), 4);
    }

    #[test]
    fn r5900_eabi_uses_separate_gpr_fpr_counters_and_puts_doubles_in_gprs() {
        let f32_p = ParamKind::Float { bytes: 4 };
        let f64_p = ParamKind::Float { bytes: 8 };
        let i32_p = ParamKind::Integer { bytes: 4 };
        // void f(float x, int a, float y, double d, ... /* float v */) -> float
        let assigned = assign(
            &R5900_EABI64,
            &CallShape {
                params: &[f32_p, i32_p, f32_p, f64_p, f32_p],
                results: &[f32_p],
                variadic_from: Some(4),
            },
        );
        assert_eq!(assigned.status, AssignStatus::Complete);
        assert_eq!(assigned.params[0].place.registers(), &["r5900_f12"]);
        assert_eq!(assigned.params[1].place.registers(), &["r5900_r4"]);
        assert_eq!(assigned.params[2].place.registers(), &["r5900_f13"]);
        assert_eq!(assigned.params[3].place.registers(), &["r5900_r5"]);
        assert_eq!(assigned.params[4].place.registers(), &["r5900_r6"]);
        assert_eq!(assigned.results, [RetLoc::Regs(RegList::one("r5900_f0"))]);

        // Returning double goes in $v0 (r5900_r2), not $f0.
        let double_ret = assign(
            &R5900_EABI64,
            &CallShape {
                params: &[f64_p],
                results: &[f64_p],
                variadic_from: None,
            },
        );
        assert_eq!(double_ret.params[0].place.registers(), &["r5900_r4"]);
        assert_eq!(double_ret.results, [RetLoc::Regs(RegList::one("r5900_r2"))]);
    }
}
