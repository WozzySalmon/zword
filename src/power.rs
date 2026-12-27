//! PowerPC ELF images: 32-bit big-endian (`ppc`), 64-bit big-endian
//! (`ppc64`, ELFv1 or ELFv2) and 64-bit little-endian (`ppc64le`, ELFv2).
//!
//! The decoder (`decode.rs`) is a pure function of the instruction words.
//! This module reads the words in the image's byte order, maps decoder flow
//! to the analysis' control-flow kinds, and recognizes linker call stubs.
//! Cell OS executables (`cell_ppu`) have their own module and profiles.

use iced_x86::FlowControl;

#[path = "power/decode.rs"]
pub(crate) mod decode;

pub(crate) use decode::{Flow, Insn, Op};

pub(crate) const PPC32_ARCHITECTURE: &str = "ppc";
pub(crate) const PPC64_ARCHITECTURE: &str = "ppc64";
pub(crate) const PPC64LE_ARCHITECTURE: &str = "ppc64le";
/// The Xbox 360 processor (Xenon), in PE images of machine 0x1f2: 64-bit
/// registers, 32-bit addresses, big-endian, with VMX128.
pub(crate) const XENON_ARCHITECTURE: &str = "ppc64_xenon";
/// `IMAGE_FILE_MACHINE_POWERPCBE`.
pub(crate) const PE_MACHINE_XENON: u16 = 0x1f2;
/// ELF `e_machine` values.
pub(crate) const EM_PPC: u16 = 20;
pub(crate) const EM_PPC64: u16 = 21;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Variant {
    /// 32-bit big-endian, System V PowerPC ABI.
    Ppc32,
    /// 32-bit big-endian Gekko/Broadway (GameCube/Wii DOL) with paired-single
    /// instructions on opcodes 4, 56, 57, 60, and 61.
    Ppc32Gekko,
    /// 64-bit big-endian.
    Ppc64,
    /// 64-bit little-endian, ELFv2.
    Ppc64Le,
    /// Xbox 360: 64-bit big-endian registers, 32-bit addresses, VMX128.
    Xenon,
}

impl Variant {
    pub(crate) fn for_architecture(architecture: &str) -> Option<Self> {
        match architecture {
            PPC32_ARCHITECTURE => Some(Self::Ppc32),
            PPC64_ARCHITECTURE => Some(Self::Ppc64),
            PPC64LE_ARCHITECTURE => Some(Self::Ppc64Le),
            XENON_ARCHITECTURE => Some(Self::Xenon),
            _ => None,
        }
    }

    /// The architecture name of a supported ELF header: machine, class
    /// (1 = 32-bit, 2 = 64-bit) and data encoding (1 = little-endian).
    pub(crate) fn for_elf(machine: u16, class: u8, endian: u8) -> Option<Self> {
        match (machine, class, endian) {
            (EM_PPC, 1, 2) => Some(Self::Ppc32),
            (EM_PPC64, 2, 2) => Some(Self::Ppc64),
            (EM_PPC64, 2, 1) => Some(Self::Ppc64Le),
            _ => None,
        }
    }

    /// Recognize a PowerPC ELF header (at least 20 bytes). Cell OS images
    /// (OSABI 0x66) are not this variant.
    pub(crate) fn for_elf_header(header: &[u8]) -> Option<Self> {
        if header.len() < 20 || !header.starts_with(b"\x7fELF") || header[7] == 0x66 {
            return None;
        }
        let machine = if header[5] == 1 {
            u16::from_le_bytes([header[18], header[19]])
        } else {
            u16::from_be_bytes([header[18], header[19]])
        };
        Self::for_elf(machine, header[4], header[5])
    }

    pub(crate) const fn architecture(self) -> &'static str {
        match self {
            Self::Ppc32 | Self::Ppc32Gekko => PPC32_ARCHITECTURE,
            Self::Ppc64 => PPC64_ARCHITECTURE,
            Self::Ppc64Le => PPC64LE_ARCHITECTURE,
            Self::Xenon => XENON_ARCHITECTURE,
        }
    }

    pub(crate) const fn wide(self) -> bool {
        !matches!(self, Self::Ppc32 | Self::Ppc32Gekko)
    }

    pub(crate) const fn is_gekko(self) -> bool {
        matches!(self, Self::Ppc32Gekko)
    }

    pub(crate) const fn little_endian(self) -> bool {
        matches!(self, Self::Ppc64Le)
    }

    /// One past the highest address.
    pub(crate) const fn address_space_end(self) -> u64 {
        match self {
            Self::Ppc32 | Self::Ppc32Gekko | Self::Xenon => 1 << 32,
            _ => u64::MAX,
        }
    }

    pub(crate) fn wrap(self, address: u64) -> u64 {
        match self {
            Self::Ppc32 | Self::Ppc32Gekko | Self::Xenon => address & 0xffff_ffff,
            _ => address,
        }
    }

    pub(crate) fn word(self, bytes: [u8; 4]) -> u32 {
        if self.little_endian() {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        }
    }
}

/// Decode the instruction at `address`. The length is 4, 8 for a Power10
/// prefixed instruction whose suffix is present, or the remaining length
/// when fewer than 4 bytes are left.
pub(crate) fn decode(variant: Variant, address: u64, bytes: &[u8]) -> (Option<Insn>, usize) {
    let Some(first) = bytes.first_chunk::<4>() else {
        return (None, bytes.len().max(1));
    };
    if !address.is_multiple_of(4) {
        return (None, 4);
    }
    let word = variant.word(*first);
    // A prefixed instruction must not cross a 64-byte boundary.
    let next = bytes
        .get(4..8)
        .filter(|_| address % 64 != 60)
        .map(|next| variant.word(next.try_into().expect("four bytes")));
    let decoded = if variant == Variant::Xenon {
        decode::decode_xenon(word, address)
    } else {
        decode::decode_with_gekko(word, next, address, variant.wide(), variant.is_gekko())
    };
    match decoded {
        Some(instruction) => {
            let len = usize::from(instruction.len);
            (Some(instruction), len)
        }
        None => (None, 4),
    }
}

pub(crate) fn flow_control(flow: Flow) -> FlowControl {
    match flow {
        Flow::Next => FlowControl::Next,
        Flow::Branch => FlowControl::UnconditionalBranch,
        Flow::Conditional => FlowControl::ConditionalBranch,
        // A conditional trap continues when its condition fails; the trap
        // itself stays an opaque effect of the instruction.
        Flow::ConditionalTrap => FlowControl::Next,
        Flow::Call => FlowControl::Call,
        Flow::IndirectBranch => FlowControl::IndirectBranch,
        Flow::IndirectCall => FlowControl::IndirectCall,
        Flow::Return => FlowControl::Return,
        Flow::Trap => FlowControl::Exception,
        // The kernel returns to the next instruction (as RISC-V `ecall`).
        Flow::Syscall => FlowControl::Next,
    }
}

/// A compact copy of one decode for the analysis' instruction stream; the
/// text is decoded again from the stored words.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Compact {
    pub address: u64,
    pub words: [u32; 2],
    pub len: u8,
    pub variant: Variant,
    /// The bytes held at least one whole word.
    pub complete: bool,
    pub decoded: bool,
    flow: FlowControl,
    pub target: Option<u64>,
}

impl Compact {
    pub(crate) fn decode(variant: Variant, address: u64, bytes: &[u8]) -> Self {
        let (decoded, len) = decode(variant, address, bytes);
        let len = len.clamp(1, bytes.len().max(1));
        let mut words = [0; 2];
        for (index, chunk) in bytes.chunks_exact(4).take(len / 4).enumerate() {
            words[index] = variant.word(chunk.try_into().expect("four bytes"));
        }
        Self {
            address,
            words,
            len: len as u8,
            variant,
            complete: bytes.len() >= 4,
            decoded: decoded.is_some(),
            flow: decoded.map_or(FlowControl::Next, |i| flow_control(i.flow)),
            target: decoded.and_then(|i| i.target),
        }
    }

    pub(crate) fn flow(&self) -> Option<FlowControl> {
        self.decoded.then_some(self.flow)
    }

    pub(crate) fn unknown_flow(&self) -> bool {
        !self.decoded && self.complete
    }

    pub(crate) fn next_ip(&self, address: u64) -> u64 {
        self.variant.wrap(address.wrapping_add(u64::from(self.len)))
    }

    pub(crate) fn instruction(&self) -> Option<Insn> {
        if !self.decoded {
            return None;
        }
        let next = (self.len == 8).then_some(self.words[1]);
        decode::decode_with_gekko(
            self.words[0],
            next,
            self.address,
            self.variant.wide(),
            self.variant.is_gekko(),
        )
    }

    pub(crate) fn text(&self) -> String {
        match self.instruction() {
            Some(instruction) => instruction.to_string(),
            None if self.complete => format!("unrecognized {} word", self.variant.architecture()),
            None => format!("truncated {} word", self.variant.architecture()),
        }
    }
}

/// Whether two words are an ELFv2 global entry's TOC setup from r12:
/// `addis r2,r12,hi ; addi r2,r2,lo`, or the large-model
/// `ld r2,-8(r12) ; add r2,r2,r12`. A call through the local entry point
/// lands right after them.
pub(crate) fn is_global_entry_setup(words: [u32; 2]) -> bool {
    (words[0] & 0xffff_0000 == 0x3c4c_0000 && words[1] & 0xffff_0000 == 0x3842_0000)
        || words == [0xe84c_fff8, 0x7c42_6214]
}

/// For 64-bit code: the global entry point of a function whose local entry
/// point is `target`, when the two words before `target` are the TOC setup
/// (`before` holds those 8 bytes in file order). Inferred from the code
/// pattern the ELFv2 ABI prescribes.
pub(crate) fn global_entry(variant: Variant, target: u64, before: &[u8]) -> Option<u64> {
    if !variant.wide() || before.len() != 8 || target < 8 {
        return None;
    }
    let words = [
        variant.word(before[..4].try_into().ok()?),
        variant.word(before[4..].try_into().ok()?),
    ];
    is_global_entry_setup(words).then(|| target - 8)
}

/// A call target in `image`, moved from an ELFv2 local entry point to its
/// global entry point when the TOC setup precedes it (see
/// [`global_entry`]); any other target is returned as is.
pub(crate) fn call_target(image: &crate::image::Image, variant: Variant, target: u64) -> u64 {
    if !variant.wide() || image.is_power_elfv1() || target < 8 {
        return target;
    }
    image
        .read_code(target - 8, 8)
        .ok()
        .and_then(|bytes| global_entry(variant, target, &bytes))
        .unwrap_or(target)
}

/// Standard 32-bit PowerPC non-leaf function prologue at the start of `bytes`:
/// - `stwu r1, -N(r1)` (negative 8-byte-aligned frame `>= 8`, covering EABI
///   CodeWarrior/ProDG 8-byte frames) followed within three instructions by
///   `mflr r0`, or
/// - `mflr r0` followed by `stwu r1, -N(r1)` or `stw r0, 4(r1); stwu r1, -N(r1)`.
///
/// Note: shrink-wrapped functions that branch before setting up a stack frame
/// may yield a speculative candidate at the frame setup rather than the entry.
/// Returns the byte offset of the second landmark instruction so the scanner
/// advances past it and does not emit a duplicate candidate inside the frame.
pub(crate) fn frame_sequence(variant: Variant, bytes: &[u8]) -> Option<usize> {
    if !matches!(variant, Variant::Ppc32 | Variant::Ppc32Gekko) || bytes.len() < 8 {
        return None;
    }
    let word = |index: usize| -> Option<u32> {
        let start = index * 4;
        Some(variant.word(bytes.get(start..start + 4)?.try_into().ok()?))
    };
    let is_stwu_sp_neg = |w: u32| (w & 0xffff_8007) == 0x9421_8000 && (w & 0xffff) <= 0xfff8;
    const MFLR_R0: u32 = 0x7c08_02a6;
    const STW_R0_4_R1: u32 = 0x9001_0004;

    let w0 = word(0)?;
    if is_stwu_sp_neg(w0) {
        for index in 1..=3 {
            if word(index) == Some(MFLR_R0) {
                return Some(index * 4);
            }
        }
        return None;
    }
    if w0 == MFLR_R0 {
        let w1 = word(1)?;
        if is_stwu_sp_neg(w1) {
            return Some(4);
        }
        if w1 == STW_R0_4_R1 && word(2).is_some_and(is_stwu_sp_neg) {
            return Some(8);
        }
    }
    None
}

/// The instruction words of a record's hex bytes (file order), for the
/// lifter and scanners.
pub(crate) fn record_words(variant: Variant, hex: &str) -> Option<(u32, Option<u32>)> {
    let mut raw = [0_u8; 8];
    let len = crate::ir::decode_hex_into(hex, &mut raw)?;
    match len {
        4 => Some((variant.word(raw[..4].try_into().ok()?), None)),
        8 => Some((
            variant.word(raw[..4].try_into().ok()?),
            Some(variant.word(raw[4..8].try_into().ok()?)),
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_words_in_each_byte_order() {
        let be = 0x3884_ffff_u32.to_be_bytes();
        let le = 0x3884_ffff_u32.to_le_bytes();
        let (a, len) = decode(Variant::Ppc64, 0x1000, &be);
        assert_eq!(len, 4);
        assert_eq!(a.unwrap().to_string(), "addi r4, r4, -1");
        let (b, _) = decode(Variant::Ppc64Le, 0x1000, &le);
        assert_eq!(b.unwrap().to_string(), "addi r4, r4, -1");
        assert!(decode(Variant::Ppc32, 0x1002, &be).0.is_none());
        assert_eq!(decode(Variant::Ppc32, 0x1000, &be[..2]).1, 2);
    }

    #[test]
    fn prefixed_instructions_take_eight_bytes_and_respect_the_boundary() {
        let mut bytes = Vec::new();
        bytes.extend(0x0600_aaaa_u32.to_le_bytes());
        bytes.extend(0x38c0_aaaa_u32.to_le_bytes());
        let (i, len) = decode(Variant::Ppc64Le, 0x1000, &bytes);
        assert_eq!(len, 8);
        assert_eq!(i.unwrap().mnemonic, "pli");
        // At offset 60 of a 64-byte block the suffix would cross it.
        assert!(decode(Variant::Ppc64Le, 0x103c, &bytes).0.is_none());
        let compact = Compact::decode(Variant::Ppc64Le, 0x1000, &bytes);
        assert_eq!(compact.len, 8);
        assert_eq!(compact.text(), "pli r6, 2863311530");
    }

    #[test]
    fn gekko_refuses_64_bit_and_later_isa_instructions() {
        for (word, mnemonic) in [
            (0xe864_0000_u32, "ld"), // ld r3, 0(r4)
            (0x7c64_281e, "isel"),   // isel r3, r4, r5, 0
            (0xf864_0000, "std"),    // std r3, 0(r4)
            (0x7c64_0074, "cntlzd"), // cntlzd r4, r3
        ] {
            let bytes = word.to_be_bytes();
            let (plain, _) = decode(Variant::Ppc64, 0x1000, &bytes);
            assert!(
                plain.is_some_and(|i| i.mnemonic.starts_with(mnemonic)),
                "0x{word:08x} on 64-bit PowerPC"
            );
            assert!(
                decode(Variant::Ppc32Gekko, 0x8000_1000, &bytes).0.is_none(),
                "{mnemonic} must not decode on Gekko"
            );
        }
        // The 32-bit base set still decodes.
        let (lwz, _) = decode(
            Variant::Ppc32Gekko,
            0x8000_1000,
            &0x8064_0008_u32.to_be_bytes(),
        );
        assert_eq!(lwz.unwrap().to_string(), "lwz r3, 8(r4)");
    }

    #[test]
    fn recognizes_headers() {
        let mut header = [0_u8; 20];
        header[..4].copy_from_slice(b"\x7fELF");
        header[4] = 2;
        header[5] = 1;
        header[18] = 21;
        assert_eq!(Variant::for_elf_header(&header), Some(Variant::Ppc64Le));
        header[5] = 2;
        header[18] = 0;
        header[19] = 21;
        assert_eq!(Variant::for_elf_header(&header), Some(Variant::Ppc64));
        header[7] = 0x66;
        assert_eq!(Variant::for_elf_header(&header), None);
        header[7] = 0;
        header[4] = 1;
        header[19] = 20;
        assert_eq!(Variant::for_elf_header(&header), Some(Variant::Ppc32));
        header[5] = 1;
        assert_eq!(Variant::for_elf_header(&header), None);
    }

    #[test]
    fn maps_local_entry_points_to_global_entries() {
        // addis r2,r12,2 ; addi r2,r2,-27152 before 0x1010_02e8.
        let before: Vec<u8> = [0x3c4c_0002_u32, 0x3842_95f0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert_eq!(
            global_entry(Variant::Ppc64Le, 0x1001_02e8, &before),
            Some(0x1001_02e0)
        );
        // Other words, or 32-bit code, keep the target.
        assert_eq!(global_entry(Variant::Ppc64Le, 0x1001_02e8, &[0; 8]), None);
        assert_eq!(global_entry(Variant::Ppc32, 0x1001_02e8, &before), None);
    }

    #[test]
    fn recognizes_ppc32_non_leaf_frame_prologues() {
        let encode =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_be_bytes()).collect() };
        // stwu r1, -0x20(r1); mflr r0
        let stwu_mflr = encode(&[0x9421_ffe0, 0x7c08_02a6]);
        assert_eq!(frame_sequence(Variant::Ppc32, &stwu_mflr), Some(4));
        assert_eq!(frame_sequence(Variant::Ppc64, &stwu_mflr), None);
        // stwu r1, -0x40(r1); stmw r29, 0x34(r1); mflr r0
        let stwu_stmw_mflr = encode(&[0x9421_ffc0, 0xbfa1_0034, 0x7c08_02a6]);
        assert_eq!(frame_sequence(Variant::Ppc32, &stwu_stmw_mflr), Some(8));
        // mflr r0; stw r0, 4(r1); stwu r1, -0x18(r1)
        let mflr_stw_stwu = encode(&[0x7c08_02a6, 0x9001_0004, 0x9421_ffe8]);
        assert_eq!(frame_sequence(Variant::Ppc32, &mflr_stw_stwu), Some(8));
        // 8-byte EABI frame (CodeWarrior / ProDG): stwu r1, -8(r1); mflr r0
        let eabi_8 = encode(&[0x9421_fff8, 0x7c08_02a6]);
        assert_eq!(frame_sequence(Variant::Ppc32, &eabi_8), Some(4));
        assert_eq!(frame_sequence(Variant::Ppc32Gekko, &eabi_8), Some(4));
        // Positive stack adjustment or unaligned frame is rejected.
        let positive = encode(&[0x9421_0020, 0x7c08_02a6]);
        assert_eq!(frame_sequence(Variant::Ppc32, &positive), None);
        let unaligned = encode(&[0x9421_ffec, 0x7c08_02a6]);
        assert_eq!(frame_sequence(Variant::Ppc32, &unaligned), None);
    }
}
