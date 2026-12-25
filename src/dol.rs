//! GameCube and Wii `.dol` executable headers.
//!
//! A `.dol` file begins with a 256-byte big-endian header:
//! - `0x00..0x1c`: 7 text section file offsets (`0` = unused)
//! - `0x1c..0x48`: 11 data section file offsets (`0` = unused)
//! - `0x48..0x64`: 7 text section load addresses
//! - `0x64..0x90`: 11 data section load addresses
//! - `0x90..0xac`: 7 text section byte sizes (`0` = unused)
//! - `0xac..0xd8`: 11 data section byte sizes (`0` = unused)
//! - `0xd8..0xdc`: BSS virtual address
//! - `0xdc..0xe0`: BSS byte size
//! - `0xe0..0xe4`: entry point virtual address
//! - `0xe4..0x100`: 28 bytes of zero padding
//!
//! The format carries no magic signature and no symbol table. Structural
//! validation (zero padding, bounded file offsets, aligned code sections,
//! non-overlapping virtual mappings, and an entry instruction inside a
//! declared text section in GameCube/Wii effective memory) distinguishes
//! `.dol` executables from raw binary data.

use std::fmt;

pub(crate) const HEADER_SIZE: usize = 0x100;
pub(crate) const FORMAT: &str = "dol";
pub(crate) const ARCHITECTURE: &str = crate::power::PPC32_ARCHITECTURE;

const TEXT_SLOTS: usize = 7;
const DATA_SLOTS: usize = 11;
const TEXT_OFFSETS_AT: usize = 0x00;
const DATA_OFFSETS_AT: usize = 0x1c;
const TEXT_ADDRESSES_AT: usize = 0x48;
const DATA_ADDRESSES_AT: usize = 0x64;
const TEXT_SIZES_AT: usize = 0x90;
const DATA_SIZES_AT: usize = 0xac;
const BSS_ADDRESS_AT: usize = 0xd8;
const BSS_SIZE_AT: usize = 0xdc;
const ENTRY_AT: usize = 0xe0;
const PADDING_AT: usize = 0xe4;

/// Cached (MEM1/MEM2) and uncached effective address windows where GameCube
/// and Wii boot loaders enter `.dol` code.
const CACHED_RAM_START: u64 = 0x8000_0000;
const CACHED_RAM_END: u64 = 0x9400_0000;
const UNCACHED_RAM_START: u64 = 0xc000_0000;
const UNCACHED_RAM_END: u64 = 0xd400_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParseError {
    Malformed(&'static str),
    Unsupported(&'static str),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(reason) => write!(f, "malformed DOL executable: {reason}"),
            Self::Unsupported(reason) => write!(f, "unsupported DOL executable: {reason}"),
        }
    }
}

impl std::error::Error for ParseError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Section {
    pub index: usize,
    pub file_offset: u64,
    pub address: u64,
    pub size: u64,
    pub executable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Header {
    pub entry: u64,
    pub bss_address: u64,
    pub bss_size: u64,
    pub sections: Vec<Section>,
}

fn word(header: &[u8], at: usize) -> Option<u64> {
    let bytes: [u8; 4] = header.get(at..at + 4)?.try_into().ok()?;
    Some(u64::from(u32::from_be_bytes(bytes)))
}

fn valid_entry_window(entry: u64) -> bool {
    (CACHED_RAM_START..CACHED_RAM_END).contains(&entry)
        || (UNCACHED_RAM_START..UNCACHED_RAM_END).contains(&entry)
}

/// Validate and decode a 256-byte `.dol` header against `file_size`.
pub(crate) fn parse(header: &[u8], file_size: u64) -> Result<Header, ParseError> {
    use ParseError::{Malformed, Unsupported};

    if header.len() < HEADER_SIZE || file_size < HEADER_SIZE as u64 {
        return Err(Malformed("truncated 256-byte header"));
    }
    if header[PADDING_AT..HEADER_SIZE]
        .iter()
        .any(|&byte| byte != 0)
    {
        return Err(Malformed("non-zero header padding"));
    }

    let mut sections = Vec::new();
    let mut text_count = 0_usize;
    let mut parse_slots = |count: usize,
                           offsets_at: usize,
                           addresses_at: usize,
                           sizes_at: usize,
                           executable: bool|
     -> Result<(), ParseError> {
        for slot in 0..count {
            let file_offset =
                word(header, offsets_at + 4 * slot).ok_or(Malformed("truncated header"))?;
            let address =
                word(header, addresses_at + 4 * slot).ok_or(Malformed("truncated header"))?;
            let size = word(header, sizes_at + 4 * slot).ok_or(Malformed("truncated header"))?;
            if size == 0 {
                // Dolphin and decomp-toolkit skip zero-sized slots even when
                // DOL patchers leave stale offsets or addresses behind.
                continue;
            }
            if file_offset < HEADER_SIZE as u64 {
                return Err(Malformed(
                    "section file offset overlaps the 256-byte header",
                ));
            }
            let file_end = file_offset
                .checked_add(size)
                .ok_or(Malformed("section file extent overflows"))?;
            if file_end > file_size {
                return Err(Malformed("section payload extends beyond the file"));
            }
            if address == 0 {
                return Err(Malformed("section load address is zero"));
            }
            let memory_end = address
                .checked_add(size)
                .ok_or(Malformed("section virtual extent overflows"))?;
            if memory_end > 1_u64 << 32 {
                return Err(Malformed("section wraps the 32-bit address space"));
            }
            if executable {
                if !file_offset.is_multiple_of(4)
                    || !address.is_multiple_of(4)
                    || !size.is_multiple_of(4)
                {
                    return Err(Malformed("text section must be 4-byte aligned"));
                }
                text_count += 1;
            } else if !file_offset.is_multiple_of(4) || !address.is_multiple_of(4) {
                return Err(Malformed(
                    "data section offset and address must be 4-byte aligned",
                ));
            }
            sections.push(Section {
                index: slot,
                file_offset,
                address,
                size,
                executable,
            });
        }
        Ok(())
    };

    parse_slots(
        TEXT_SLOTS,
        TEXT_OFFSETS_AT,
        TEXT_ADDRESSES_AT,
        TEXT_SIZES_AT,
        true,
    )?;
    parse_slots(
        DATA_SLOTS,
        DATA_OFFSETS_AT,
        DATA_ADDRESSES_AT,
        DATA_SIZES_AT,
        false,
    )?;

    if text_count == 0 {
        return Err(Malformed("header declares no text sections"));
    }

    let mut ranges: Vec<(u64, u64)> = sections
        .iter()
        .map(|section| (section.address, section.address + section.size))
        .collect();
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(Malformed("declared sections overlap in virtual memory"));
    }

    let bss_address = word(header, BSS_ADDRESS_AT).ok_or(Malformed("truncated header"))?;
    let bss_size = word(header, BSS_SIZE_AT).ok_or(Malformed("truncated header"))?;
    if bss_size != 0 {
        if bss_address == 0 {
            return Err(Malformed("BSS section load address is zero"));
        }
        let bss_end = bss_address
            .checked_add(bss_size)
            .ok_or(Malformed("BSS virtual extent overflows"))?;
        if bss_end > 1_u64 << 32 {
            return Err(Malformed("BSS section wraps the 32-bit address space"));
        }
    }

    let entry = word(header, ENTRY_AT).ok_or(Malformed("truncated header"))?;
    if entry == 0 || !entry.is_multiple_of(4) {
        return Err(Malformed(
            "entry address must be non-zero and 4-byte aligned",
        ));
    }
    if !valid_entry_window(entry) {
        return Err(Unsupported(
            "entry address is outside standard GameCube/Wii effective memory",
        ));
    }
    let entry_in_text = sections.iter().any(|section| {
        section.executable
            && entry >= section.address
            && entry
                .checked_add(4)
                .is_some_and(|end| end <= section.address + section.size)
    });
    if !entry_in_text {
        return Err(Unsupported(
            "entry instruction does not lie inside a declared text section",
        ));
    }

    Ok(Header {
        entry,
        bss_address,
        bss_size,
        sections,
    })
}

/// Structural probe for `.dol` executables, which have no magic bytes.
///
/// This is the only way a file is recognized as a DOL: a header that fails
/// [`parse`] is some other file, so its [`ParseError`] is not reported as an
/// image error (a near miss is indistinguishable from raw data). The error
/// names the failed rule for tests and diagnostics.
pub(crate) fn probe(header: &[u8], file_size: u64) -> Option<Header> {
    parse(header, file_size).ok()
}

/// How far [`small_data_bases`] follows `__start` and the helpers it calls.
const SDA_SCAN_INSTRUCTIONS: usize = 96;

/// The small-data bases a GameCube/Wii program sets up before `main`:
/// `r13` (`_SDA_BASE_`, for `.sdata`/`.sbss`) and `r2` (`_SDA2_BASE_`, for
/// `.sdata2`/`.sbss2`). CodeWarrior's `__start` (the DOL entry) loads them
/// with `lis`/`ori` (or `lis`/`addi`) pairs, directly or in a helper it
/// calls first (`__init_registers`). `read_word` reads one big-endian
/// instruction word.
///
/// The entry is decoded straight through, following each `bl` one level
/// deep, until a return, a branch or an instruction this reader does not
/// follow. Every other register is cleared when an instruction may write
/// it. A base is kept only when `in_memory` accepts it (some mapped byte
/// within the signed 16-bit reach of the base).
pub(crate) fn small_data_bases(
    entry: u64,
    read_word: impl Fn(u64) -> Option<u32>,
    in_memory: impl Fn(u64) -> bool,
) -> (Option<u64>, Option<u64>) {
    let mut registers: [Option<u64>; 32] = [None; 32];
    let mut budget = SDA_SCAN_INSTRUCTIONS;
    scan_small_data(entry, 0, &read_word, &mut registers, &mut budget);
    let keep = |value: Option<u64>| value.filter(|&base| in_memory(base));
    (keep(registers[13]), keep(registers[2]))
}

fn scan_small_data(
    start: u64,
    depth: u32,
    read_word: &impl Fn(u64) -> Option<u32>,
    registers: &mut [Option<u64>; 32],
    budget: &mut usize,
) -> bool {
    let mut pc = start;
    while *budget > 0 {
        *budget -= 1;
        let Some(word) = read_word(pc) else {
            return false;
        };
        let rt = ((word >> 21) & 31) as usize;
        let ra = ((word >> 16) & 31) as usize;
        let simm = i64::from(word as u16 as i16);
        let ui = u64::from(word & 0xffff);
        let wrap = |value: u64| value & 0xffff_ffff;
        match word >> 26 {
            // addi / addis (li / lis with rA = 0)
            14 | 15 => {
                let shift = if word >> 26 == 15 { 16 } else { 0 };
                let base = if ra == 0 { Some(0) } else { registers[ra] };
                registers[rt] = base.map(|base| wrap(base.wrapping_add_signed(simm << shift)));
            }
            // ori / oris rA, rS, UI
            24 | 25 => {
                let shift = if word >> 26 == 25 { 16 } else { 0 };
                registers[ra] = registers[rt].map(|value| value | (ui << shift));
            }
            // b / bl
            18 => {
                let link = word & 1 != 0;
                if !link || word & 2 != 0 || depth > 0 {
                    return false;
                }
                let offset = i64::from(((word & 0x03ff_fffc) << 6) as i32 >> 6);
                let target = wrap(pc.wrapping_add_signed(offset));
                let returned = scan_small_data(target, depth + 1, read_word, registers, budget);
                // A call may change every volatile register; r2 and r13
                // are dedicated by the EABI. If the helper stopped early
                // (nested call, branch, or unmodeled op), stop scanning the
                // caller too so later instructions are not scanned with
                // stale register state.
                for register in [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] {
                    registers[register] = None;
                }
                if !returned {
                    return false;
                }
            }
            // Loads: the destination (and the base of an update form).
            32..=35 | 40..=43 | 46 | 48..=51 => {
                if !matches!(word >> 26, 48..=51) {
                    registers[rt] = None;
                }
                if word >> 26 & 1 == 1 && word >> 26 != 46 {
                    registers[ra] = None;
                }
                if word >> 26 == 46 {
                    for register in rt..32 {
                        registers[register] = None;
                    }
                }
            }
            // Stores: the base of an update form.
            36..=39 | 44 | 45 | 47 | 52..=55 => {
                if word >> 26 & 1 == 1 && word >> 26 != 47 {
                    registers[ra] = None;
                }
            }
            31 => match (word >> 1) & 0x3ff {
                // mfspr (mflr etc.): the destination.
                339 => registers[rt] = None,
                // mtspr, sync, isync-like barriers: nothing.
                467 | 598 => {}
                // or rA, rS, rB (mr when rS = rB)
                444 => {
                    let rb = ((word >> 11) & 31) as usize;
                    registers[ra] = if rt == rb { registers[rt] } else { None };
                }
                _ => return false,
            },
            // blr returns from a helper; anything else ends the scan.
            19 if word == 0x4e80_0020 => return true,
            // isync
            19 if word == 0x4c00_012c => {}
            _ => return false,
        }
        pc = wrap(pc.wrapping_add(4));
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(header: &mut [u8], at: usize, value: u32) {
        header[at..at + 4].copy_from_slice(&value.to_be_bytes());
    }

    fn minimal_fixture() -> [u8; HEADER_SIZE] {
        let mut header = [0_u8; HEADER_SIZE];
        // .text0 at file 0x100, VA 0x80003100, size 0x40
        put(&mut header, TEXT_OFFSETS_AT, 0x100);
        put(&mut header, TEXT_ADDRESSES_AT, 0x8000_3100);
        put(&mut header, TEXT_SIZES_AT, 0x40);
        // .data0 at file 0x140, VA 0x80003200, size 0x20
        put(&mut header, DATA_OFFSETS_AT, 0x140);
        put(&mut header, DATA_ADDRESSES_AT, 0x8000_3200);
        put(&mut header, DATA_SIZES_AT, 0x20);
        // BSS at 0x80003300, size 0x100
        put(&mut header, BSS_ADDRESS_AT, 0x8000_3300);
        put(&mut header, BSS_SIZE_AT, 0x100);
        // Entry at 0x80003100
        put(&mut header, ENTRY_AT, 0x8000_3100);
        header
    }

    #[test]
    fn small_data_bases_follow_init_registers() {
        // __start: bl __init_registers; li r3, 0; bl other; blr
        // __init_registers: lis r13,0x8001; addi r13,r13,-0x8000;
        //   lis r2,0x8000; ori r2,r2,0x6000; blr
        // other: li r13, 0; blr (a call changes only volatile registers,
        //   but the scan follows it and sees the write)
        let words: &[(u64, u32)] = &[
            (0x8000_3100, 0x4800_0021),
            (0x8000_3104, 0x3860_0000),
            (0x8000_3108, 0x4800_0039),
            (0x8000_310c, 0x4e80_0020),
            (0x8000_3120, 0x3da0_8001),
            (0x8000_3124, 0x39ad_8000),
            (0x8000_3128, 0x3c40_8000),
            (0x8000_312c, 0x6042_6000),
            (0x8000_3130, 0x4e80_0020),
            (0x8000_3140, 0x3860_0001),
            (0x8000_3144, 0x4e80_0020),
        ];
        let read = |address: u64| {
            words
                .iter()
                .find(|(at, _)| *at == address)
                .map(|(_, word)| *word)
        };
        let near = |base: u64| (0x8000_0000..0x8001_0000).contains(&base);
        assert_eq!(
            small_data_bases(0x8000_3100, read, near),
            (Some(0x8000_8000), Some(0x8000_6000))
        );
        // A base outside every section is dropped.
        assert_eq!(
            small_data_bases(0x8000_3100, read, |base| base == 0x8000_6000),
            (None, Some(0x8000_6000))
        );
        // Without the helper (an unknown first word) nothing is known.
        assert_eq!(small_data_bases(0x8000_3000, read, near), (None, None));
    }

    #[test]
    fn dol_header_parses_text_data_bss_and_vm_sections() {
        let mut header = minimal_fixture();
        // Add an extra virtual-memory text section (.text1 at 0x7f004000).
        put(&mut header, TEXT_OFFSETS_AT + 4, 0x160);
        put(&mut header, TEXT_ADDRESSES_AT + 4, 0x7f00_4000);
        put(&mut header, TEXT_SIZES_AT + 4, 0x20);

        let parsed = parse(&header, 0x180).unwrap();
        assert_eq!(parsed.entry, 0x8000_3100);
        assert_eq!(parsed.bss_address, 0x8000_3300);
        assert_eq!(parsed.bss_size, 0x100);
        assert_eq!(parsed.sections.len(), 3);
        assert!(parsed.sections[0].executable);
        assert_eq!(parsed.sections[1].address, 0x7f00_4000);
        assert!(parsed.sections[1].executable);
        assert!(!parsed.sections[2].executable);
        assert!(probe(&header, 0x180).is_some());
    }

    #[test]
    fn dol_rejects_malformed_and_unsupported_headers() {
        let valid = minimal_fixture();
        assert!(matches!(
            parse(&valid[..64], 64),
            Err(ParseError::Malformed(_))
        ));
        assert!(matches!(
            parse(&valid, 0x15f),
            Err(ParseError::Malformed(_))
        ));

        let mut dirty_pad = valid;
        dirty_pad[PADDING_AT] = 1;
        assert!(matches!(
            parse(&dirty_pad, 0x160),
            Err(ParseError::Malformed(_))
        ));

        let mut unaligned_text = valid;
        put(&mut unaligned_text, TEXT_ADDRESSES_AT, 0x8000_3102);
        assert!(matches!(
            parse(&unaligned_text, 0x160),
            Err(ParseError::Malformed(_))
        ));

        let mut overlapping = valid;
        put(&mut overlapping, DATA_ADDRESSES_AT, 0x8000_3120);
        assert!(matches!(
            parse(&overlapping, 0x160),
            Err(ParseError::Malformed(_))
        ));

        let mut outside_entry = valid;
        put(&mut outside_entry, ENTRY_AT, 0x8000_3140);
        assert!(matches!(
            parse(&outside_entry, 0x160),
            Err(ParseError::Unsupported(_))
        ));

        let mut low_entry = valid;
        put(&mut low_entry, TEXT_ADDRESSES_AT, 0x0001_0000);
        put(&mut low_entry, ENTRY_AT, 0x0001_0000);
        assert!(matches!(
            parse(&low_entry, 0x160),
            Err(ParseError::Unsupported(_))
        ));

        assert!(probe(&[0_u8; HEADER_SIZE], HEADER_SIZE as u64).is_none());
    }

    #[test]
    fn dol_image_info_subtracts_declared_sections_from_enclosing_bss() {
        let mut header = minimal_fixture();
        // Metrowerks-style BSS spanning [0x80003180, 0x80003300), enclosing .data0 [0x80003200, 0x80003220).
        put(&mut header, BSS_ADDRESS_AT, 0x8000_3180);
        put(&mut header, BSS_SIZE_AT, 0x180);
        let parsed = parse(&header, 0x160).unwrap();
        let info = crate::image::dol_image_info(&parsed);
        let bss_ranges: Vec<(u64, u64)> = info
            .segments
            .iter()
            .filter(|s| s.file_size == 0)
            .map(|s| (s.address, s.address + s.memory_size))
            .collect();
        assert_eq!(
            bss_ranges,
            vec![(0x8000_3180, 0x8000_3200), (0x8000_3220, 0x8000_3300)]
        );
    }
}
