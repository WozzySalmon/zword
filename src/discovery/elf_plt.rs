use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use object::LittleEndian;
use object::elf;
use object::read::{
    ReadCache, ReadRef,
    elf::{FileHeader, ProgramHeader, SectionHeader},
};

use super::{CandidateEvidence, ElfPltResolverEvidence, ElfPltStubEvidence, matches_plt_resolver};
use crate::image::{Image, MappedBytes};

const PLT_BYTES: u64 = 16;
const RELA_BYTES: u64 = 24;
const SYMBOL_BYTES: u64 = 24;
const MAX_PLT_SLOTS: u64 = 4096;
const MAX_NAME_BYTES: u64 = 256;
const MAX_SECTION_ROWS: u16 = 4096;
const MAX_SECTION_NAME_BYTES: u64 = 256 * 1024;

#[derive(Clone, Copy)]
struct Region {
    address: u64,
    offset: u64,
    size: u64,
}

impl Region {
    fn new(section: &elf::SectionHeader64<LittleEndian>) -> Self {
        Self {
            address: section.sh_addr(LittleEndian),
            offset: section.sh_offset(LittleEndian),
            size: section.sh_size(LittleEndian),
        }
    }

    fn read(self, image: &Image, offset: u64, size: u64) -> Result<MappedBytes> {
        ensure!(
            offset.checked_add(size).is_some_and(|end| end <= self.size),
            "read exceeds the ELF PLT section bounds"
        );
        let address = self
            .address
            .checked_add(offset)
            .context("ELF address overflow")?;
        let bytes = image.read_mapped_bytes(address, usize::try_from(size)?)?;
        ensure!(
            bytes.source_index == 0 && self.offset.checked_add(offset) == Some(bytes.file_offset),
            "ELF PLT section and LOAD file offsets disagree"
        );
        Ok(bytes)
    }
}

struct Layout {
    plt: Region,
    relocations: Region,
    got: Region,
    symbols: Region,
    strings: Region,
}

pub(crate) struct Sections {
    layout: Option<Layout>,
}

pub(crate) fn is_orbis_elf_file(path: &Path) -> bool {
    File::open(path)
        .ok()
        .and_then(|mut file| read_sections(&mut file).ok().flatten())
        .is_some()
}

pub(crate) fn read_sections(file: &mut (impl Read + Seek)) -> Result<Option<Sections>> {
    let cache = ReadCache::new(file);
    let data = &cache;
    let Ok(header) = elf::FileHeader64::<LittleEndian>::parse(data) else {
        return Ok(None);
    };
    let endian = LittleEndian;
    if !header.is_little_endian()
        || header.e_machine(endian) != elf::EM_X86_64
        || !matches!(header.e_type(endian), elf::ET_EXEC | elf::ET_DYN)
        || !(1..=MAX_SECTION_ROWS).contains(&header.e_shnum(endian))
        || !(1..=1024).contains(&header.e_phnum(endian))
    {
        return Ok(None);
    }
    let sections = header.section_headers(endian, data)?;
    let strings_index = header.section_strings_index(endian, data)?;
    if sections.get(strings_index.0).is_none_or(|section| {
        section.sh_type(endian) != elf::SHT_STRTAB
            || section.sh_size(endian) > MAX_SECTION_NAME_BYTES
    }) {
        return Ok(None);
    }
    let strings = header.section_strings(endian, data, sections)?;
    let (mut param, mut plt, mut relocations, mut got) = (None, None, None, None);
    for (index, section) in sections.iter().enumerate() {
        let entry = match section.name(endian, strings)? {
            b".data.sce_process_param" => &mut param,
            b".plt" => &mut plt,
            b".rela.plt" => &mut relocations,
            b".got.plt" => &mut got,
            _ => continue,
        };
        if entry.replace((index, section)).is_some() {
            return Ok(None);
        }
    }
    let Some((_, param)) = param.filter(|(_, section)| {
        section.sh_type(endian) == elf::SHT_PROGBITS
            && section
                .sh_flags(endian)
                .contains(elf::SHF_ALLOC | elf::SHF_WRITE)
            && !section
                .sh_flags(endian)
                .intersects(elf::SHF_EXECINSTR | elf::SHF_COMPRESSED)
    }) else {
        return Ok(None);
    };
    let param = Region::new(param);
    if param.size < 0x38 {
        return Ok(None);
    }
    let marker = data
        .read_bytes_at(param.offset, 16)
        .map_err(|()| anyhow::anyhow!("Orbis process parameter header is outside the file"))?;
    let declared = read_u64(marker, 0);
    if &marker[8..12] != b"ORBI"
        || !(0x38..=param.size).contains(&declared)
        || u64::from(read_u32(marker, 12)) > (declared - 0x38) / 8
        || data
            .len()
            .ok()
            .zip(param.offset.checked_add(declared))
            .is_none_or(|(file_len, end)| end > file_len)
    {
        return Ok(None);
    }
    // The section marker selects the raw OpenOrbis layout only when it is
    // actually part of writable, non-executable memory in the recorded LOADs.
    if !header.program_headers(endian, data)?.iter().any(|load| {
        load.p_type(endian) == elf::PT_LOAD
            && load.p_flags(endian).contains(elf::PF_R | elf::PF_W)
            && !load.p_flags(endian).contains(elf::PF_X)
            && param
                .address
                .checked_sub(load.p_vaddr(endian))
                .is_some_and(|delta| {
                    load.p_offset(endian).checked_add(delta) == Some(param.offset)
                        && delta.checked_add(declared).is_some_and(|end| {
                            end <= load.p_filesz(endian).min(load.p_memsz(endian))
                        })
                })
    }) {
        return Ok(None);
    }

    let layout = (|| {
        let (_, plt) = plt?;
        let (_, relocations) = relocations?;
        let (got_index, got) = got?;
        let symbols = sections.get(relocations.link(endian).0)?;
        let strings = sections.get(symbols.link(endian).0)?;
        let has_flags = |section: &elf::SectionHeader64<_>, required, disallowed| {
            section.sh_flags(endian).contains(required)
                && !section
                    .sh_flags(endian)
                    .intersects(disallowed | elf::SHF_COMPRESSED)
        };
        (plt.sh_type(endian) == elf::SHT_PROGBITS
            && has_flags(plt, elf::SHF_ALLOC | elf::SHF_EXECINSTR, elf::SHF_WRITE)
            && plt.sh_addr(endian).is_multiple_of(PLT_BYTES)
            && got.sh_type(endian) == elf::SHT_PROGBITS
            && has_flags(got, elf::SHF_ALLOC | elf::SHF_WRITE, elf::SHF_EXECINSTR)
            && relocations.sh_type(endian) == elf::SHT_RELA
            && has_flags(
                relocations,
                elf::SHF_ALLOC,
                elf::SHF_WRITE | elf::SHF_EXECINSTR,
            )
            && relocations.sh_entsize(endian) == RELA_BYTES
            && relocations.info_link(endian).0 == got_index
            && symbols.sh_type(endian) == elf::SHT_DYNSYM
            && has_flags(symbols, elf::SHF_ALLOC, elf::SHF_WRITE | elf::SHF_EXECINSTR)
            && symbols.sh_entsize(endian) == SYMBOL_BYTES
            && strings.sh_type(endian) == elf::SHT_STRTAB
            && has_flags(strings, elf::SHF_ALLOC, elf::SHF_WRITE | elf::SHF_EXECINSTR))
        .then(|| Layout {
            plt: Region::new(plt),
            relocations: Region::new(relocations),
            got: Region::new(got),
            symbols: Region::new(symbols),
            strings: Region::new(strings),
        })
    })();
    Ok(Some(Sections { layout }))
}

/// A `.plt`, `.plt.sec` or `.plt.got` section header of an x86-64 ELF64
/// image, as observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StubSection {
    pub address: u64,
    pub offset: u64,
    pub size: u64,
    /// Bytes per entry: `sh_entsize` when it is 8 or 16, else 16.
    pub stride: u64,
}

/// Sections larger than this are not read for import stubs.
const MAX_STUB_SECTION_BYTES: u64 = 4 * 1024 * 1024;

/// The executable `.plt`, `.plt.sec` and `.plt.got` sections of a
/// little-endian x86-64 ELF64 executable or shared object. A section table
/// that cannot be read, or names one of them twice, gives none.
pub(crate) fn read_stub_sections(file: &mut (impl Read + Seek)) -> Result<Vec<StubSection>> {
    let cache = ReadCache::new(file);
    let data = &cache;
    let Ok(header) = elf::FileHeader64::<LittleEndian>::parse(data) else {
        return Ok(Vec::new());
    };
    let endian = LittleEndian;
    if !header.is_little_endian()
        || header.e_machine(endian) != elf::EM_X86_64
        || !matches!(header.e_type(endian), elf::ET_EXEC | elf::ET_DYN)
        || !(1..=MAX_SECTION_ROWS).contains(&header.e_shnum(endian))
    {
        return Ok(Vec::new());
    }
    let Ok(sections) = header.section_headers(endian, data) else {
        return Ok(Vec::new());
    };
    let Ok(strings_index) = header.section_strings_index(endian, data) else {
        return Ok(Vec::new());
    };
    if sections.get(strings_index.0).is_none_or(|section| {
        section.sh_type(endian) != elf::SHT_STRTAB
            || section.sh_size(endian) > MAX_SECTION_NAME_BYTES
    }) {
        return Ok(Vec::new());
    }
    let Ok(strings) = header.section_strings(endian, data, sections) else {
        return Ok(Vec::new());
    };
    let mut found: Vec<(&[u8], StubSection)> = Vec::new();
    for section in sections {
        let Ok(name) = section.name(endian, strings) else {
            continue;
        };
        if !matches!(name, b".plt" | b".plt.sec" | b".plt.got") {
            continue;
        }
        let flags = section.sh_flags(endian);
        let stride = match section.sh_entsize(endian) {
            8 => 8,
            _ => 16,
        };
        let size = section.sh_size(endian);
        let address = section.sh_addr(endian);
        if section.sh_type(endian) != elf::SHT_PROGBITS
            || !flags.contains(elf::SHF_ALLOC | elf::SHF_EXECINSTR)
            || flags.intersects(elf::SHF_WRITE | elf::SHF_COMPRESSED)
            || size == 0
            || size > MAX_STUB_SECTION_BYTES
            || !size.is_multiple_of(stride)
            || !address.is_multiple_of(stride)
        {
            continue;
        }
        if found.iter().any(|(seen, _)| *seen == name) {
            return Ok(Vec::new());
        }
        found.push((
            name,
            StubSection {
                address,
                offset: section.sh_offset(endian),
                size,
                stride,
            },
        ));
    }
    Ok(found.into_iter().map(|(_, section)| section).collect())
}

/// The import stubs of the PLT sections of an x86-64 ELF image: each entry
/// whose first jump, after an optional `endbr64` and `bnd` prefix, is
/// `jmp [rip+disp32]` through a GOT slot that a `JUMP_SLOT` or `GLOB_DAT`
/// relocation binds to a named symbol. The jump bytes and the relocation are
/// observed; that the entry is the import's stub is inferred from them.
/// Entries that jump elsewhere (the lazy-binding header and, beside
/// `.plt.sec`, the lazy `.plt` trampolines) give no seed.
pub(super) fn import_stubs(image: &Image) -> Result<Vec<Seed>> {
    let sections = image.elf_stub_sections()?;
    if sections.is_empty() {
        return Ok(Vec::new());
    }
    let slots = image.import_slots();
    if slots.is_empty() {
        return Ok(Vec::new());
    }
    let mut seeds = Vec::new();
    for section in sections {
        // Whole entries per read; a mapped read is bounded.
        const READ_BYTES: u64 = 4096;
        let mut read_at = 0;
        while read_at < section.size {
            let length = (section.size - read_at).min(READ_BYTES);
            let Ok(bytes) =
                image.read_mapped_bytes(section.address + read_at, usize::try_from(length)?)
            else {
                break;
            };
            if bytes.source_index != 0 || bytes.file_offset != section.offset + read_at {
                break;
            }
            seed_entries(image, slots, section, read_at, &bytes.bytes, &mut seeds);
            read_at += length;
        }
    }
    Ok(seeds)
}

fn seed_entries(
    image: &Image,
    slots: &std::collections::BTreeMap<u64, crate::image::ImportSlot>,
    section: StubSection,
    read_at: u64,
    bytes: &[u8],
    seeds: &mut Vec<Seed>,
) {
    {
        // Each read covers whole entries: 4096 is a multiple of 8 and 16.
        for (index, entry) in bytes.chunks_exact(section.stride as usize).enumerate() {
            let delta = read_at + index as u64 * section.stride;
            let address = section.address + delta;
            let Some(slot) = stub_jump_slot(address, entry) else {
                continue;
            };
            let Some(bound) = slots.get(&slot) else {
                continue;
            };
            let (Some((name, name_file_offset)), Some(symbol_file_offset)) =
                (bound.name.as_ref(), bound.symbol_file_offset)
            else {
                continue;
            };
            if !image.is_executable_address(address)
                || !image.is_executable_address(address + section.stride - 1)
            {
                continue;
            }
            seeds.push(Seed {
                address,
                name: Some(format!("{name}@plt")),
                evidence: CandidateEvidence::ElfPltStub {
                    witness: Box::new(ElfPltStubEvidence {
                        stub_file_offset: section.offset + delta,
                        got_slot: slot,
                        got_slot_file_offset: bound.slot_file_offset,
                        relocation_file_offset: bound.binding_file_offset,
                        symbol_file_offset,
                        name_file_offset: *name_file_offset,
                    }),
                },
            });
        }
    }
}

/// The slot an x86-64 PLT entry's first instruction jumps through:
/// `[endbr64] [bnd] jmp [rip+disp32]` at the entry's start.
fn stub_jump_slot(address: u64, entry: &[u8]) -> Option<u64> {
    let mut at = 0;
    if entry.starts_with(&[0xf3, 0x0f, 0x1e, 0xfa]) {
        at = 4;
    }
    if entry.get(at) == Some(&0xf2) {
        at += 1;
    }
    if entry.get(at..at + 2) != Some(&[0xff, 0x25]) || entry.len() < at + 6 {
        return None;
    }
    let next = address.checked_add(at as u64 + 6)?;
    relative_target(next, entry, at + 2)
}

pub(super) struct Seed {
    pub address: u64,
    pub name: Option<String>,
    pub evidence: CandidateEvidence,
}

pub(super) struct Plt {
    pub seeds: Vec<Seed>,
    pub unverified_slots: bool,
}

pub(super) fn discover(image: &Image) -> Result<Option<Plt>> {
    let Some(Sections {
        layout: Some(layout),
    }) = image.orbis_plt_sections()?
    else {
        return Ok(None);
    };
    let Some((dynamic, 1)) = image.elf_dynamic_bytes()? else {
        return Ok(None);
    };
    let tags = [
        (elf::DT_PLTGOT, layout.got.address),
        (elf::DT_JMPREL, layout.relocations.address),
        (elf::DT_PLTRELSZ, layout.relocations.size),
        (elf::DT_PLTREL, elf::DT_RELA.0 as u64),
        (elf::DT_SYMTAB, layout.symbols.address),
        (elf::DT_SYMENT, SYMBOL_BYTES),
        (elf::DT_STRTAB, layout.strings.address),
        (elf::DT_STRSZ, layout.strings.size),
    ];
    let mut seen = [false; 8];
    let mut terminated = false;
    for row in dynamic.chunks_exact(16) {
        let tag = read_u64(row, 0);
        if tag == elf::DT_NULL.0 as u64 {
            terminated = true;
            break;
        }
        if let Some((index, (_, value))) = tags
            .iter()
            .enumerate()
            .find(|(_, (expected, _))| tag == expected.0 as u64)
        {
            ensure!(
                read_u64(row, 8) == *value,
                "ELF section and PLT dynamic tags disagree"
            );
            seen[index] = true;
        }
    }
    let slots = layout.relocations.size / RELA_BYTES;
    ensure!(
        terminated
            && seen.into_iter().all(|present| present)
            && (1..=MAX_PLT_SLOTS).contains(&slots)
            && layout.relocations.size.is_multiple_of(RELA_BYTES)
            && layout.plt.size == (slots + 1) * PLT_BYTES
            && layout.got.size >= (slots + 3) * 8
            && layout.symbols.size.is_multiple_of(SYMBOL_BYTES),
        "ELF PLT metadata does not describe a supported classic layout"
    );
    let resolver = layout.plt.read(image, 0, PLT_BYTES)?;
    let got_header = layout.got.read(image, 0, 24)?;
    let resolver_end = resolver.address.checked_add(PLT_BYTES - 1);
    ensure!(
        image.is_executable_address(resolver.address)
            && resolver_end.is_some_and(|end| image.is_executable_address(end))
            && matches_plt_resolver(&resolver.bytes, resolver.address, got_header.address)
            && resolver.bytes[12..] == [0x0f, 0x1f, 0x40, 0x00],
        "ELF PLT resolver does not match its original GOT addresses"
    );
    let mut seeds = Vec::with_capacity(slots as usize + 1);
    for index in 0..slots {
        if let Some(seed) = layout.slot(image, resolver.address, index)? {
            seeds.push(seed);
        }
    }
    let unverified_slots = seeds.len() < slots as usize;
    if !seeds.is_empty() {
        seeds.insert(
            0,
            Seed {
                address: resolver.address,
                name: None,
                evidence: CandidateEvidence::ElfPltResolver {
                    witness: Box::new(ElfPltResolverEvidence {
                        got: got_header.address,
                        got_file_offset: got_header.file_offset,
                        resolver_file_offset: resolver.file_offset,
                    }),
                },
            },
        );
    }
    Ok(Some(Plt {
        seeds,
        unverified_slots,
    }))
}

impl Layout {
    fn slot(&self, image: &Image, resolver: u64, index: u64) -> Result<Option<Seed>> {
        let stub = self.plt.read(image, (index + 1) * PLT_BYTES, PLT_BYTES)?;
        let relocation = self
            .relocations
            .read(image, index * RELA_BYTES, RELA_BYTES)?;
        let got = self.got.read(image, (index + 3) * 8, 8)?;
        let relocation_info = read_u64(&relocation.bytes, 8);
        let symbol_index = relocation_info >> 32;
        let code = &stub.bytes;
        let Some(stub_end) = stub.address.checked_add(PLT_BYTES) else {
            return Ok(None);
        };
        if !image.is_executable_address(stub.address)
            || !image.is_executable_address(stub_end - 1)
            || code[..2] != [0xff, 0x25]
            || code[6] != 0x68
            || u64::from(read_u32(code, 7)) != index
            || code[11] != 0xe9
            || relative_target(stub.address + 6, code, 2) != Some(got.address)
            || relative_target(stub_end, code, 12) != Some(resolver)
            || read_u64(&got.bytes, 0) != stub.address + 6
            || read_u64(&relocation.bytes, 0) != got.address
            || relocation_info as u32 != elf::R_X86_64_JUMP_SLOT.0
            || read_u64(&relocation.bytes, 16) != 0
            || !(1..self.symbols.size / SYMBOL_BYTES).contains(&symbol_index)
        {
            return Ok(None);
        }
        let symbol = self
            .symbols
            .read(image, symbol_index * SYMBOL_BYTES, SYMBOL_BYTES)?;
        let info = symbol.bytes[4];
        if info & 0xf != elf::STT_FUNC.0
            || ![elf::STB_GLOBAL.0, elf::STB_WEAK.0].contains(&(info >> 4))
            || symbol.bytes[6..8] != [0, 0]
            || read_u64(&symbol.bytes, 8) != 0
        {
            return Ok(None);
        }
        let name_offset = u64::from(read_u32(&symbol.bytes, 0));
        let Some(size) = self
            .strings
            .size
            .checked_sub(name_offset)
            .filter(|size| *size != 0)
        else {
            return Ok(None);
        };
        let name = self
            .strings
            .read(image, name_offset, size.min(MAX_NAME_BYTES))?;
        let Some(text) = name
            .bytes
            .split_inclusive(|byte| *byte == 0)
            .next()
            .and_then(|bytes| bytes.strip_suffix(&[0]))
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .filter(|name| !name.is_empty() && !name.chars().any(char::is_control))
        else {
            return Ok(None);
        };
        Ok(Some(Seed {
            address: stub.address,
            name: Some(format!("{text}@plt")),
            evidence: CandidateEvidence::ElfPltStub {
                witness: Box::new(ElfPltStubEvidence {
                    stub_file_offset: stub.file_offset,
                    got_slot: got.address,
                    got_slot_file_offset: got.file_offset,
                    relocation_file_offset: relocation.file_offset,
                    symbol_file_offset: symbol.file_offset,
                    name_file_offset: name.file_offset,
                }),
            },
        }))
    }
}

fn relative_target(next: u64, bytes: &[u8], offset: usize) -> Option<u64> {
    next.checked_add_signed(i64::from(read_u32(bytes, offset) as i32))
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("four byte field"),
    )
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("eight byte field"),
    )
}

#[cfg(test)]
#[path = "elf_plt_stub_tests.rs"]
mod stub_tests;

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::discovery::{DiscoveryLimits, DiscoveryPolicy, discover_with_policy};

    #[test]
    fn orbis_direct_jump_import_needs_matching_code_and_relocation() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "zword-elf-plt-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let original = fixture();
        for (offset, is_orbis, verify) in [
            (None, true, true),
            (Some(0x308), false, false), // Process parameter magic
            (Some(0x208), true, false),  // DT_PLTGOT disagrees with .got.plt
            (Some(0x137), true, false),  // Wrong PLT relocation ordinal
            (Some(0x298), true, false),  // Wrong relocation type
            (Some(0x2f8), true, false),  // Wrong initial GOT target
        ] {
            let mut bytes = original.clone();
            if let Some(offset) = offset {
                bytes[offset] ^= 1;
            }
            File::create(&path).unwrap().write_all(&bytes).unwrap();
            assert_eq!(is_orbis_elf_file(&path), is_orbis);
            let image = Image::open(&path).unwrap();
            let legacy = discover_with_policy(
                &image,
                limits,
                DiscoveryPolicy {
                    xbe_exports: false,
                    elf_plt: false,
                    r5900_frames: false,
                    objc_tail_stubs: false,
                    pe_hybrid_code_map: false,
                    stub_sections_and_padding: false,
                    user_starts: Vec::new(),
                    pe_any_size_runtime_table: false,
                    pe_tolerant_runtime_table: false,
                    pe_bounded_guard_config: false,
                    arm32_elf_core: false,
                    arm32_thumb_calls: false,
                    arm32_literal_pools: false,
                    arm32_raw_tables: false,
                    macho_metadata_starts: false,
                    macho_unwind_starts: false,
                    macho_unwind_libunwind_rows: false,
                    macho_prelinked_sections: false,
                    fileset_starts: None,
                    elf_unwind_row_interiors: false,
                    power_seeds: false,
                },
            );
            assert!(
                legacy
                    .candidates
                    .iter()
                    .all(|candidate| candidate.address != 0x1030)
            );
            let result = discover_with_policy(
                &image,
                limits,
                DiscoveryPolicy {
                    xbe_exports: false,
                    elf_plt: true,
                    r5900_frames: false,
                    objc_tail_stubs: false,
                    pe_hybrid_code_map: false,
                    stub_sections_and_padding: false,
                    user_starts: Vec::new(),
                    pe_any_size_runtime_table: false,
                    pe_tolerant_runtime_table: false,
                    pe_bounded_guard_config: false,
                    arm32_elf_core: false,
                    arm32_thumb_calls: false,
                    arm32_literal_pools: false,
                    arm32_raw_tables: false,
                    macho_metadata_starts: false,
                    macho_unwind_starts: false,
                    macho_unwind_libunwind_rows: false,
                    macho_prelinked_sections: false,
                    fileset_starts: None,
                    elf_unwind_row_interiors: false,
                    power_seeds: false,
                },
            );
            let resolver = result
                .candidates
                .iter()
                .find(|candidate| candidate.address == 0x1020);
            let import = result
                .candidates
                .iter()
                .find(|candidate| candidate.address == 0x1030);
            assert_eq!(resolver.is_some(), verify);
            assert_eq!(import.is_some(), verify);
            if let Some(import) = import {
                assert_eq!(import.name.as_deref(), Some("memcpy@plt"));
                assert_eq!(
                    import.evidence,
                    [CandidateEvidence::ElfPltStub {
                        witness: Box::new(ElfPltStubEvidence {
                            stub_file_offset: 0x130,
                            got_slot: 0x20f8,
                            got_slot_file_offset: 0x2f8,
                            relocation_file_offset: 0x290,
                            symbol_file_offset: 0x2c0,
                            name_file_offset: 0x2d9,
                        }),
                    }]
                );
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    fn fixture() -> Vec<u8> {
        let mut bytes = vec![0; 0x600];
        fn put16(bytes: &mut [u8], start: usize, value: u16) {
            bytes[start..start + 2].copy_from_slice(&value.to_le_bytes());
        }
        fn put32(bytes: &mut [u8], start: usize, value: u32) {
            bytes[start..start + 4].copy_from_slice(&value.to_le_bytes());
        }
        fn put64(bytes: &mut [u8], start: usize, value: u64) {
            bytes[start..start + 8].copy_from_slice(&value.to_le_bytes());
        }
        bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put16(&mut bytes, 16, elf::ET_DYN.0);
        put16(&mut bytes, 18, elf::EM_X86_64.0);
        put32(&mut bytes, 20, 1);
        put64(&mut bytes, 24, 0x1000);
        put64(&mut bytes, 32, 64);
        put64(&mut bytes, 40, 0x400);
        for (offset, value) in [(52, 64), (54, 56), (56, 3), (58, 64), (60, 8), (62, 7)] {
            put16(&mut bytes, offset, value);
        }
        for (index, (kind, flags, address, offset, size)) in [
            (elf::PT_LOAD, elf::PF_R | elf::PF_X, 0x1000, 0x100, 0x40),
            (elf::PT_LOAD, elf::PF_R | elf::PF_W, 0x2000, 0x200, 0x150),
            (elf::PT_DYNAMIC, elf::PF_R | elf::PF_W, 0x2000, 0x200, 0x90),
        ]
        .into_iter()
        .enumerate()
        {
            let start = 64 + index * 56;
            put32(&mut bytes, start, kind.0);
            put32(&mut bytes, start + 4, flags.0);
            put64(&mut bytes, start + 8, offset);
            put64(&mut bytes, start + 16, address);
            put64(&mut bytes, start + 32, size);
            put64(&mut bytes, start + 40, size);
            put64(&mut bytes, start + 48, 8);
        }
        bytes[0x100..0x105].copy_from_slice(&[0xe9, 0x2b, 0, 0, 0]); // jmp to the stub
        bytes[0x120..0x130].copy_from_slice(&[
            0xff, 0x35, 0xc2, 0x10, 0, 0, 0xff, 0x25, 0xc4, 0x10, 0, 0, 0x0f, 0x1f, 0x40, 0,
        ]);
        bytes[0x130..0x140].copy_from_slice(&[
            0xff, 0x25, 0xc2, 0x10, 0, 0, 0x68, 0, 0, 0, 0, 0xe9, 0xe0, 0xff, 0xff, 0xff,
        ]);
        for (index, (tag, value)) in [
            (elf::DT_PLTGOT, 0x20e0),
            (elf::DT_JMPREL, 0x2090),
            (elf::DT_PLTRELSZ, RELA_BYTES),
            (elf::DT_PLTREL, elf::DT_RELA.0 as u64),
            (elf::DT_SYMTAB, 0x20a8),
            (elf::DT_SYMENT, SYMBOL_BYTES),
            (elf::DT_STRTAB, 0x20d8),
            (elf::DT_STRSZ, 8),
        ]
        .into_iter()
        .enumerate()
        {
            put64(&mut bytes, 0x200 + index * 16, tag.0 as u64);
            put64(&mut bytes, 0x208 + index * 16, value);
        }
        put64(&mut bytes, 0x290, 0x20f8);
        put64(
            &mut bytes,
            0x298,
            (1 << 32) | u64::from(elf::R_X86_64_JUMP_SLOT.0),
        );
        put32(&mut bytes, 0x2c0, 1);
        bytes[0x2c4] = (elf::STB_GLOBAL.0 << 4) | elf::STT_FUNC.0;
        bytes[0x2d8..0x2e0].copy_from_slice(b"\0memcpy\0");
        put64(&mut bytes, 0x2f8, 0x1036);
        put64(&mut bytes, 0x300, 0x50);
        bytes[0x308..0x30c].copy_from_slice(b"ORBI");
        put32(&mut bytes, 0x30c, 3);

        let section_names =
            b"\0.plt\0.rela.plt\0.got.plt\0.dynsym\0.dynstr\0.data.sce_process_param\0.shstrtab\0";
        bytes[0x350..0x350 + section_names.len()].copy_from_slice(section_names);
        for (index, (kind, flags, address, offset, size, link, info, entsize)) in [
            (
                elf::SHT_PROGBITS,
                elf::SHF_ALLOC | elf::SHF_EXECINSTR,
                0x1020,
                0x120,
                0x20,
                0,
                0,
                0,
            ),
            (elf::SHT_RELA, elf::SHF_ALLOC, 0x2090, 0x290, 24, 4, 3, 24),
            (
                elf::SHT_PROGBITS,
                elf::SHF_ALLOC | elf::SHF_WRITE,
                0x20e0,
                0x2e0,
                32,
                0,
                0,
                0,
            ),
            (elf::SHT_DYNSYM, elf::SHF_ALLOC, 0x20a8, 0x2a8, 48, 5, 1, 24),
            (elf::SHT_STRTAB, elf::SHF_ALLOC, 0x20d8, 0x2d8, 8, 0, 0, 0),
            (
                elf::SHT_PROGBITS,
                elf::SHF_ALLOC | elf::SHF_WRITE,
                0x2100,
                0x300,
                0x50,
                0,
                0,
                0,
            ),
            (
                elf::SHT_STRTAB,
                elf::SectionFlags(0),
                0,
                0x350,
                section_names.len() as u64,
                0,
                0,
                0,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let start = 0x400 + (index + 1) * 64;
            let name_start = section_names
                .iter()
                .enumerate()
                .filter(|(_, byte)| **byte == 0)
                .nth(index)
                .unwrap()
                .0
                + 1;
            put32(&mut bytes, start, name_start as u32);
            put32(&mut bytes, start + 4, kind.0);
            put64(&mut bytes, start + 8, flags.0);
            put64(&mut bytes, start + 16, address);
            put64(&mut bytes, start + 24, offset);
            put64(&mut bytes, start + 32, size);
            put32(&mut bytes, start + 40, link);
            put32(&mut bytes, start + 44, info);
            put64(&mut bytes, start + 48, 8);
            put64(&mut bytes, start + 56, entsize);
        }
        bytes
    }
}
