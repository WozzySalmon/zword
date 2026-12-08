//! C++ class recovery (batch 10b, track `cpp`).
//!
//! What the image states about its C++ classes is read as observed
//! metadata:
//!
//! - MSVC RTTI in PE x86-64 images ([`msvc`]): complete object locators,
//!   type descriptors with decorated names, class hierarchy descriptors and
//!   base class arrays; a vftable is the table after a pointer to a locator.
//! - Itanium C++ ABI RTTI in ELF, Mach-O and MinGW PE images
//!   ([`itanium`]): `typeinfo` objects (`__class_type_info`,
//!   `__si_class_type_info`, `__vmi_class_type_info`) found from the
//!   relocations, binds or MinGW pseudo-relocations that bind their first
//!   word, or from `_ZTI` symbols; vtables found from their offset-to-top
//!   and typeinfo words.
//!
//! What is inferred is marked so: where a vtable ends (the first word that
//! is not a code pointer), vtables without RTTI found from code that stores
//! a table address (`vtable_store`), constructors and destructors found
//! from those stores, `Class::slot_N` names, and the class of a virtual
//! call's object ([`virtual_calls`]).
//!
//! The model is a function of the image and its function index (and, for
//! constructors, its reference index). One process builds it once per
//! binary and keeps it ([`model_for`]); it is also kept in the store, keyed
//! by those inputs, so that a later process reads it instead of building
//! it again ([`persist`]).

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::{Arc, Mutex, OnceLock},
};

use crate::{
    function_index::{FunctionIndex, NameKind},
    image::Image,
    quick_refs::{QuickRefs, RefKind},
};

pub mod demangle;
mod itanium;
mod msvc;
pub mod persist;
pub mod present;
#[cfg(test)]
mod tests;
pub mod tools;
pub mod virtual_calls;

/// Data bytes read from the image in all.
pub const MAX_DATA_BYTES: usize = 64 * 1024 * 1024;
/// Classes kept.
pub const MAX_CLASSES: usize = 200_000;
/// Vtables kept.
pub const MAX_VTABLES: usize = 200_000;
/// Slots read per vtable.
pub const MAX_SLOTS: usize = 1024;
/// Bases read per class.
pub const MAX_BASES: usize = 64;
/// Longest type name string read.
pub const MAX_NAME_BYTES: usize = 1024;
/// Relocations of an ELF image read.
const MAX_RELOCATIONS: usize = 4_000_000;
/// Binary models one process keeps.
const MAX_CACHED_MODELS: usize = 8;
const READ_WINDOW: usize = 64 * 1024;

/// The C++ ABI whose RTTI the image holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Abi {
    Msvc,
    Itanium,
    None,
}

/// Where a class, a vtable or a name came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// MSVC RTTI structures (observed).
    MsvcRtti,
    /// Itanium RTTI structures (observed).
    ItaniumRtti,
    /// A symbol of the image (observed).
    Symbol,
    /// Code that stores the table's address into an object (inferred).
    VtableStore,
}

impl Source {
    pub fn inferred(self) -> bool {
        self == Source::VtableStore
    }
}

/// One base of a class, as its RTTI states it.
#[derive(Debug, Clone)]
pub struct Base {
    /// The base's name as shown.
    pub name: String,
    /// The base's index in [`ClassModel::classes`] when it is known.
    pub class: Option<usize>,
    /// Offset of the base subobject (MSVC `mdisp`; Itanium offset). For a
    /// virtual base: MSVC `vdisp` (the offset inside the virtual base
    /// table), Itanium the offset of the virtual base offset in the vtable
    /// (negative).
    pub offset: i64,
    pub virtual_base: bool,
    pub public: bool,
    /// A direct base (MSVC base class arrays also list indirect bases).
    pub direct: bool,
    /// The address of the RTTI structure that states it.
    pub evidence: u64,
}

/// One C++ class.
#[derive(Debug, Clone)]
pub struct Class {
    /// Demangled name, or the raw name when it is not decoded.
    pub name: String,
    /// Decorated (MSVC) or mangled (Itanium) name as read.
    pub raw_name: Option<String>,
    pub demangled: bool,
    pub source: Source,
    /// Type descriptor (MSVC) or typeinfo object (Itanium).
    pub type_info: Option<u64>,
    /// Itanium typeinfo kind: `class`, `si_class`, `vmi_class`; MSVC
    /// `single`, `multiple`, `virtual` from the hierarchy attributes.
    pub kind: Option<&'static str>,
    /// MSVC class hierarchy descriptor.
    pub hierarchy: Option<u64>,
    pub bases: Vec<Base>,
    /// Bases left unread (bounds or unreadable entries).
    pub bases_partial: bool,
    /// Indices into [`ClassModel::vtables`].
    pub vtables: Vec<usize>,
    pub derived: Vec<usize>,
    /// `(function, source)`: observed from a symbol, or inferred.
    pub constructors: Vec<(u64, Source)>,
    pub destructors: Vec<(u64, Source)>,
    /// Functions whose symbol names them as members: `(address, name)`.
    pub methods: Vec<(u64, String)>,
}

/// What a vtable slot holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotTarget {
    /// A code address.
    Code(u64),
    /// An import bound by the loader (`__cxa_pure_virtual`, a function of
    /// another module).
    Import(String),
    /// A zero word between code pointers (GCC writes 0 for the destructor
    /// slots of an abstract class).
    Null,
}

#[derive(Debug, Clone)]
pub struct Vtable {
    /// The address point: the first slot.
    pub address: u64,
    pub class: Option<usize>,
    /// Offset of the subobject this table serves (MSVC locator `offset`,
    /// Itanium `-offset_to_top`).
    pub offset: i64,
    /// MSVC complete object locator; Itanium typeinfo slot address.
    pub header: Option<u64>,
    pub slots: Vec<SlotTarget>,
    /// Why the slots end: `non_code_word`, `next_table`, `slot_bound`,
    /// `unreadable`.
    pub end: &'static str,
    pub source: Source,
    /// Functions that write the address point (from the reference index).
    pub stores: Vec<u64>,
}

impl Vtable {
    /// The name of the class this table belongs to.
    pub fn class_name<'a>(&self, model: &'a ClassModel) -> std::borrow::Cow<'a, str> {
        match self.class {
            Some(class) => model.classes[class].name.as_str().into(),
            None => format!("vtable_{:x}", self.address).into(),
        }
    }
}

/// Every class and vtable of one image.
#[derive(Debug, Clone)]
pub struct ClassModel {
    pub format: String,
    pub architecture: String,
    pub abi: Abi,
    pub classes: Vec<Class>,
    pub vtables: Vec<Vtable>,
    /// Function -> `(vtable, slot)` for every code slot.
    pub slot_functions: HashMap<u64, Vec<(usize, usize)>>,
    /// Address point -> vtable.
    pub by_address: BTreeMap<u64, usize>,
    pub by_name: HashMap<String, usize>,
    pub partial_reasons: Vec<String>,
    /// The constructor layer (reference index) was applied.
    pub stores_read: bool,
    /// Classes whose RTTI was reached only as a base of another class.
    pub base_only: usize,
    /// An image format or architecture whose RTTI is not read.
    pub unsupported: Option<String>,
}

impl ClassModel {
    fn empty(image: &Image) -> Self {
        Self {
            format: image.info.format.clone(),
            architecture: image.info.architecture.clone(),
            abi: Abi::None,
            classes: Vec::new(),
            vtables: Vec::new(),
            slot_functions: HashMap::new(),
            by_address: BTreeMap::new(),
            by_name: HashMap::new(),
            partial_reasons: Vec::new(),
            stores_read: false,
            base_only: 0,
            unsupported: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.classes.is_empty() && self.vtables.is_empty()
    }

    pub fn partial(&self) -> bool {
        !self.partial_reasons.is_empty()
    }

    fn reason(&mut self, reason: impl Into<String>) {
        let reason = reason.into();
        if self.partial_reasons.len() < 16 && !self.partial_reasons.contains(&reason) {
            self.partial_reasons.push(reason);
        }
    }

    /// The class named `name` (demangled or raw).
    pub fn class(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }

    /// Width in bytes of a vtable slot / pointer for this model's architecture.
    pub fn pointer_bytes(&self) -> u64 {
        if self.architecture == "i386" { 4 } else { 8 }
    }

    /// The class of a vtable or type descriptor at `address`, or the class
    /// whose vtables contain `address`.
    pub fn class_at(&self, address: u64) -> Option<usize> {
        if let Some(class) = self
            .classes
            .iter()
            .position(|class| class.type_info == Some(address) || class.hierarchy == Some(address))
        {
            return Some(class);
        }
        let (_, &table) = self.by_address.range(..=address).next_back()?;
        let vtable = &self.vtables[table];
        let end = vtable
            .address
            .saturating_add(self.pointer_bytes() * vtable.slots.len().max(1) as u64);
        (address < end).then_some(vtable.class).flatten()
    }

    /// The vtable of class `class` that serves the subobject at `offset`.
    pub fn vtable_of(&self, class: usize, offset: i64) -> Option<&Vtable> {
        self.classes[class]
            .vtables
            .iter()
            .map(|&table| &self.vtables[table])
            .find(|table| table.offset == offset)
    }

    /// Classes derived from `class`, directly or not (bounded), in order.
    pub fn descendants(&self, class: usize, limit: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        let mut work = vec![class];
        while let Some(next) = work.pop() {
            for &derived in &self.classes[next].derived {
                if seen.insert(derived) {
                    if out.len() == limit {
                        return out;
                    }
                    out.push(derived);
                    work.push(derived);
                }
            }
        }
        out
    }

    /// The `Class::slot_N` name of a slot.
    pub fn slot_name(&self, table: usize, slot: usize) -> String {
        format!("{}::slot_{slot}", self.vtables[table].class_name(self))
    }

    fn finish(&mut self) {
        self.classes.truncate(MAX_CLASSES);
        self.vtables.truncate(MAX_VTABLES);
        // Link bases to classes by name, then derived lists.
        let names: HashMap<String, usize> = self
            .classes
            .iter()
            .enumerate()
            .map(|(index, class)| (class.name.clone(), index))
            .collect();
        for class in &mut self.classes {
            for base in &mut class.bases {
                if base.class.is_none() {
                    base.class = names.get(&base.name).copied();
                }
            }
        }
        // A set of the links already made: with many classes sharing one
        // base, searching its derived list per class was quadratic (P2-M16).
        let mut linked: HashSet<(usize, usize)> = self
            .classes
            .iter()
            .enumerate()
            .flat_map(|(base, class)| class.derived.iter().map(move |&derived| (base, derived)))
            .collect();
        for index in 0..self.classes.len() {
            let direct: Vec<usize> = self.classes[index]
                .bases
                .iter()
                .filter(|base| base.direct)
                .filter_map(|base| base.class)
                .filter(|&base| base != index)
                .collect();
            for base in direct {
                #[cfg(test)]
                scan_work(1);
                if linked.insert((base, index)) {
                    self.classes[base].derived.push(index);
                }
            }
        }
        for class in &mut self.classes {
            class.vtables.clear();
        }
        self.vtables.sort_by_key(|table| table.address);
        self.vtables.dedup_by_key(|table| table.address);
        self.by_address.clear();
        self.slot_functions.clear();
        for (index, table) in self.vtables.iter().enumerate() {
            self.by_address.insert(table.address, index);
            if let Some(class) = table.class {
                self.classes[class].vtables.push(index);
            }
            for (slot, target) in table.slots.iter().enumerate() {
                if let SlotTarget::Code(function) = target {
                    let held = self.slot_functions.entry(*function).or_default();
                    if held.len() < 64 {
                        held.push((index, slot));
                    }
                }
            }
        }
        self.by_name = names;
        for class in &self.classes {
            if let Some(raw) = &class.raw_name {
                let index = self.by_name[&class.name];
                self.by_name.entry(raw.clone()).or_insert(index);
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// List entries compared, or set probes made, while linking classes on
    /// this thread.
    pub(crate) static SCAN_WORK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn scan_work(steps: usize) {
    SCAN_WORK.with(|work| work.set(work.get() + steps as u64));
}

/// The image's data, with pointer values as the loader would write them.
pub(crate) struct Data {
    blocks: Vec<(u64, Vec<u8>)>,
    /// ELF RELATIVE relocations: slot -> addend.
    relative: HashMap<u64, u64>,
    /// Slots the loader binds to a named symbol (of another module, or
    /// exported by this one).
    bound: HashMap<u64, String>,
    /// Bound slots whose symbol this image defines: the value written.
    defined: HashMap<u64, u64>,
    fixups: Option<Arc<crate::macho_fixups::FixupTable>>,
    /// Executable ranges, ascending and merged.
    code: Vec<(u64, u64)>,
    /// Pointer width in bytes (4 for i386, 8 for 64-bit targets).
    pub(crate) pointer_bytes: u64,
    pub complete: bool,
}

impl Data {
    fn read(image: &Image) -> Self {
        let pointer_bytes = if image.info.architecture == "i386" {
            4
        } else {
            8
        };
        let mut code: Vec<(u64, u64)> = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.executable)
            .map(|segment| {
                (
                    segment.address,
                    segment.address.saturating_add(segment.memory_size),
                )
            })
            .collect();
        code.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(code.len());
        for (start, end) in code {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        let mut data = Data {
            blocks: Vec::new(),
            relative: HashMap::new(),
            bound: HashMap::new(),
            defined: HashMap::new(),
            fixups: None,
            code: merged,
            pointer_bytes,
            complete: true,
        };
        let mut read = 0usize;
        for (index, segment) in image.info.segments.iter().enumerate() {
            if !segment.readable
                || segment.executable
                || matches!(
                    segment.name.as_deref(),
                    Some(".rsrc" | ".reloc" | ".pdata" | ".xdata" | ".eh_frame")
                )
                || segment
                    .name
                    .as_deref()
                    .is_some_and(|name| name.starts_with(".debug"))
            {
                continue;
            }
            let backed = segment.file_size.min(segment.memory_size);
            let mut bytes = Vec::new();
            let mut delta = 0u64;
            while delta < backed {
                if read >= MAX_DATA_BYTES {
                    data.complete = false;
                    break;
                }
                let Ok(chunk) = image.read_data_chunk(index, delta, READ_WINDOW) else {
                    break;
                };
                if chunk.is_empty() {
                    break;
                }
                read += chunk.len();
                delta += chunk.len() as u64;
                bytes.extend_from_slice(&chunk);
            }
            if bytes.is_empty() {
                continue;
            }
            // A segment address is a header field. Every reader of a block
            // computes `start + len` and rounds `start` up to a word, so a
            // block that reaches the top of the address space is left out
            // here rather than checked at each use.
            if segment
                .address
                .checked_add(bytes.len() as u64)
                .and_then(|end| end.checked_add(8))
                .is_none()
            {
                data.complete = false;
                continue;
            }
            data.blocks.push((segment.address, bytes));
        }
        data.blocks.sort_by_key(|(address, _)| *address);
        // Overlapping blocks (sections inside segments) keep the first.
        let mut kept: Vec<(u64, Vec<u8>)> = Vec::with_capacity(data.blocks.len());
        for (start, bytes) in std::mem::take(&mut data.blocks) {
            if let Some((last, last_bytes)) = kept.last()
                && start < last.saturating_add(last_bytes.len() as u64)
            {
                continue;
            }
            kept.push((start, bytes));
        }
        data.blocks = kept;
        match image.info.format.as_str() {
            "elf" => {
                match image.elf_relative_relocations(MAX_RELOCATIONS) {
                    Ok((rows, more)) => {
                        if more {
                            data.complete = false;
                        }
                        data.relative = rows.into_iter().collect();
                    }
                    Err(_) => data.complete = false,
                }
                match elf_symbol_relocations(image) {
                    Some((bound, defined, complete)) => {
                        data.complete &= complete;
                        data.bound = bound;
                        data.defined = defined;
                    }
                    None => data.complete = false,
                }
            }
            "macho" => data.fixups = image.macho_fixups(),
            _ => {}
        }
        data
    }

    pub(crate) fn bytes(&self, address: u64, length: usize) -> Option<&[u8]> {
        let position = self
            .blocks
            .partition_point(|(start, _)| *start <= address)
            .checked_sub(1)?;
        let (start, bytes) = &self.blocks[position];
        let at = usize::try_from(address - start).ok()?;
        bytes.get(at..at.checked_add(length)?)
    }

    pub(crate) fn raw64(&self, address: u64) -> Option<u64> {
        Some(u64::from_le_bytes(self.bytes(address, 8)?.try_into().ok()?))
    }

    pub(crate) fn raw_pointer(&self, address: u64) -> Option<u64> {
        if self.pointer_bytes == 4 {
            self.u32(address).map(u64::from)
        } else {
            self.raw64(address)
        }
    }

    pub(crate) fn u32(&self, address: u64) -> Option<u32> {
        Some(u32::from_le_bytes(self.bytes(address, 4)?.try_into().ok()?))
    }

    pub(crate) fn i32(&self, address: u64) -> Option<i32> {
        self.u32(address).map(|value| value as i32)
    }

    /// The name of the symbol the loader binds the slot to.
    pub(crate) fn bound(&self, address: u64) -> Option<&str> {
        if let Some(name) = self.bound.get(&address) {
            return Some(name);
        }
        let table = self.fixups.as_ref()?;
        let fixup = table.at(address)?;
        match fixup.target {
            crate::macho_fixups::FixupTarget::Bind { import, .. } => {
                let name = table.import(import)?.name.as_deref()?;
                Some(name.strip_prefix('_').unwrap_or(name))
            }
            _ => None,
        }
    }

    /// Whether the loader writes a pointer into the slot.
    pub(crate) fn relocated(&self, address: u64) -> bool {
        self.relative.contains_key(&address)
            || self.bound.contains_key(&address)
            || self
                .fixups
                .as_ref()
                .is_some_and(|table| table.at(address).is_some())
    }

    /// The pointer the slot holds once loaded, when it is not a bind.
    pub(crate) fn pointer(&self, address: u64) -> Option<u64> {
        if let Some(&addend) = self.relative.get(&address) {
            return Some(addend);
        }
        if let Some(&value) = self.defined.get(&address) {
            return Some(value);
        }
        if self.bound.contains_key(&address) {
            return None;
        }
        if let Some(table) = &self.fixups
            && let Some(fixup) = table.at(address)
        {
            return match fixup.target {
                crate::macho_fixups::FixupTarget::Rebase { target, .. } => Some(target),
                _ => None,
            };
        }
        self.raw_pointer(address)
    }

    pub(crate) fn is_code(&self, address: u64) -> bool {
        // Mach-O maps headers and constants in the executable segment: only
        // sections that declare instructions hold code.
        if let Some(table) = &self.fixups
            && !table.sections.is_empty()
        {
            return table.is_instruction_address(address);
        }
        let position = self.code.partition_point(|&(start, _)| start <= address);
        position > 0 && address < self.code[position - 1].1
    }

    pub(crate) fn contains(&self, address: u64) -> bool {
        self.bytes(address, 1).is_some()
    }

    /// A NUL-terminated string at `address`, from the data blocks or the
    /// image (Mach-O keeps type names in `__TEXT`).
    pub(crate) fn c_string(&self, image: &Image, address: u64) -> Option<String> {
        let mut bytes = Vec::new();
        if self.contains(address) {
            for offset in 0..MAX_NAME_BYTES as u64 {
                match *self.bytes(address.checked_add(offset)?, 1)?.first()? {
                    0 => return String::from_utf8(bytes).ok(),
                    byte => bytes.push(byte),
                }
            }
            return None;
        }
        let read = image.read_mapped_prefix(address, MAX_NAME_BYTES).ok()?;
        let end = read.bytes.iter().position(|&byte| byte == 0)?;
        String::from_utf8(read.bytes[..end].to_vec()).ok()
    }

    /// Every pointer-aligned word address of the data, with its block.
    pub(crate) fn words(&self) -> impl Iterator<Item = u64> + '_ {
        let step = self.pointer_bytes;
        self.blocks.iter().flat_map(move |(start, bytes)| {
            let first = start.next_multiple_of(step);
            let end = start + bytes.len() as u64;
            (first..end.saturating_sub(step - 1)).step_by(step as usize)
        })
    }
}

/// Slots of a little-endian ELF64 image that a dynamic relocation binds to
/// a named symbol's address (`R_X86_64_64`, `R_X86_64_GLOB_DAT`,
/// `R_AARCH64_ABS64`, `R_AARCH64_GLOB_DAT`), from `DT_RELA` and `DT_JMPREL`.
/// The flag is false when a bound cut the read. `None` for an image whose
/// dynamic table cannot be read; an image without one has no binds.
#[allow(clippy::type_complexity)]
fn elf_symbol_relocations(
    image: &Image,
) -> Option<(HashMap<u64, String>, HashMap<u64, u64>, bool)> {
    const RELA: u64 = 24;
    const SYMBOL: u64 = 24;
    const MAX_NAME: usize = 512;
    let mut bound = HashMap::new();
    let mut defined = HashMap::new();
    let Ok(dynamic) = image.elf_dynamic_bytes() else {
        return None;
    };
    let Some((dynamic, _)) = dynamic else {
        return Some((bound, defined, true));
    };
    let wanted: &[u64] = match image.info.architecture.as_str() {
        "x86_64" => &[1, 6],
        "aarch64" => &[257, 1025],
        _ => return Some((bound, defined, true)),
    };
    let word = |bytes: &[u8], at: usize| -> Option<u64> {
        Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
    };
    let mut tags: HashMap<u64, u64> = HashMap::new();
    for row in dynamic.chunks_exact(16) {
        let (Some(tag), Some(value)) = (word(row, 0), word(row, 8)) else {
            break;
        };
        if tag == 0 {
            break;
        }
        tags.entry(tag).or_insert(value);
    }
    let (Some(&symbols), Some(&strings), Some(&strings_size)) =
        (tags.get(&6), tags.get(&5), tags.get(&10))
    else {
        return Some((bound, defined, true));
    };
    let mut names: HashMap<u64, Option<(String, u64)>> = HashMap::new();
    let mut complete = true;
    let mut remaining = MAX_RELOCATIONS as u64;
    let tables = [
        (tags.get(&7), tags.get(&8), true),
        (tags.get(&23), tags.get(&2), tags.get(&20) == Some(&7)),
    ];
    for (address, size, rela) in tables {
        let (Some(&address), Some(&size), true) = (address, size, rela) else {
            continue;
        };
        let rows = size / RELA;
        if rows > remaining {
            complete = false;
        }
        let rows = rows.min(remaining);
        remaining -= rows;
        let mut row = 0;
        while row < rows {
            // The image reads at most 4 KiB at once.
            let batch = (rows - row).min(170);
            let Some(start) = address.checked_add(row * RELA) else {
                complete = false;
                break;
            };
            let Ok(read) = image.read_mapped_bytes(start, (batch * RELA) as usize) else {
                complete = false;
                break;
            };
            for entry in read.bytes.chunks_exact(RELA as usize) {
                let (Some(slot), Some(info)) = (word(entry, 0), word(entry, 8)) else {
                    continue;
                };
                let symbol = info >> 32;
                if symbol == 0 || !wanted.contains(&(info & 0xffff_ffff)) {
                    continue;
                }
                let name = names.entry(symbol).or_insert_with(|| {
                    let row = symbols.checked_add(symbol.checked_mul(SYMBOL)?)?;
                    let read = image.read_mapped_bytes(row, SYMBOL as usize).ok()?;
                    let offset =
                        u64::from(u32::from_le_bytes(read.bytes.get(..4)?.try_into().ok()?));
                    let section = u16::from_le_bytes(read.bytes.get(6..8)?.try_into().ok()?);
                    let value = if section == 0 {
                        0
                    } else {
                        word(&read.bytes, 8)?
                    };
                    if offset >= strings_size {
                        return None;
                    }
                    let length = ((strings_size - offset) as usize).min(MAX_NAME);
                    let read = image
                        .read_mapped_bytes(strings.checked_add(offset)?, length)
                        .ok()?;
                    let end = read.bytes.iter().position(|&byte| byte == 0)?;
                    Some((String::from_utf8(read.bytes[..end].to_vec()).ok()?, value))
                });
                if let Some((name, value)) = name {
                    bound.insert(slot, name.clone());
                    if *value != 0 {
                        let addend = word(entry, 16).unwrap_or(0);
                        defined.insert(slot, value.wrapping_add(addend));
                    }
                }
            }
            row += batch;
        }
    }
    Some((bound, defined, complete))
}

/// Names of the index, read once: data symbols, imports, functions.
pub(crate) struct Symbols {
    /// Data names by address.
    pub data: HashMap<u64, Vec<String>>,
    /// Import slot names by address (ELF symbol relocations, PE IAT).
    pub imports: HashMap<u64, String>,
    /// Function names by address (raw, as the tables spell them).
    pub functions: Vec<(u64, String)>,
}

impl Symbols {
    fn read(index: &FunctionIndex, macho: bool) -> Self {
        let mut data: HashMap<u64, Vec<String>> = HashMap::new();
        let mut imports = HashMap::new();
        let mut functions = Vec::new();
        for ordinal in 0..index.name_count() {
            let name = index.name(ordinal);
            if name.inferred_from.is_some() || name.name.is_empty() {
                continue;
            }
            let text = if macho {
                name.name.strip_prefix('_').unwrap_or(name.name)
            } else {
                name.name
            };
            match name.kind {
                NameKind::Import => {
                    imports
                        .entry(name.address)
                        .or_insert_with(|| text.to_owned());
                }
                NameKind::Data => {
                    let row = data.entry(name.address).or_default();
                    if row.len() < 4 {
                        row.push(text.to_owned());
                    }
                }
                NameKind::Function => {
                    if name.function.is_some() {
                        functions.push((name.address, text.to_owned()));
                    }
                }
                NameKind::ImportThunk => {}
            }
        }
        Self {
            data,
            imports,
            functions,
        }
    }
}

/// Build the model of `image`. `index` gives symbol and import names;
/// `refs`, when given, gives the code that stores vtable addresses
/// (constructors, destructors, vtables without RTTI).
pub fn build(image: &Image, index: &FunctionIndex, refs: Option<&QuickRefs>) -> ClassModel {
    let mut model = ClassModel::empty(image);
    let supported = matches!(
        (image.info.format.as_str(), image.info.architecture.as_str()),
        ("pe" | "elf" | "macho", "x86_64") | ("elf" | "macho", "aarch64") | ("pe", "i386")
    );
    if !supported {
        model.unsupported = Some(format!(
            "C++ RTTI is read from PE (x86-64, i386), ELF and Mach-O (x86-64, AArch64) images; \
             this is {} {}",
            image.info.format, image.info.architecture
        ));
        return model;
    }
    let macho = image.info.format == "macho";
    let symbols = Symbols::read(index, macho);
    let mut data = Data::read(image);
    if !data.complete {
        model.reason(format!(
            "data read up to {MAX_DATA_BYTES} bytes or the relocation tables were cut"
        ));
    }
    // Import names of data slots (ELF R_*_64 against a symbol, PE IAT).
    for (&address, name) in &symbols.imports {
        data.bound.entry(address).or_insert_with(|| name.clone());
    }
    if image.info.format == "pe" {
        let base = image.pe_discovery_exports(1).ok().map(|(base, _)| base);
        if data.pointer_bytes == 4 {
            msvc::read(image, &data, base.unwrap_or(0), &mut model);
        } else if let Some(base) = base {
            msvc::read(image, &data, base, &mut model);
        }
        if model.classes.is_empty() && data.pointer_bytes == 8 {
            itanium::mingw_pseudo_relocations(&mut data, &symbols, base.unwrap_or(0));
            model.vtables.clear();
            itanium::read(image, &data, &symbols, &mut model);
        }
    } else {
        itanium::read(image, &data, &symbols, &mut model);
    }
    model.finish();
    itanium::symbol_members(&symbols, &mut model);
    if let Some(refs) = refs {
        stores(image, &data, refs, index, &mut model);
        model.finish();
    }
    model
}

/// Code that writes vtable addresses: constructors and destructors of the
/// classes, and vtables without RTTI.
fn stores(
    image: &Image,
    data: &Data,
    refs: &QuickRefs,
    index: &FunctionIndex,
    model: &mut ClassModel,
) {
    model.stores_read = true;
    let containing = |address: u64| match index.containing(address) {
        crate::function_index::Containing::Inside(function) => Some(function.address),
        _ => None,
    };
    // Every address code computes in the data: a table without RTTI ends
    // where another referenced address begins.
    let mut referenced = BTreeSet::new();
    for ordinal in 0..refs.len() {
        let row = refs.row(ordinal);
        if row.kind == RefKind::DataAddress && data.contains(row.target) {
            referenced.insert(row.target);
        }
    }
    let mut tried = BTreeSet::new();
    for ordinal in 0..refs.len() {
        let row = refs.row(ordinal);
        if row.kind != RefKind::DataAddress || !data.contains(row.target) {
            continue;
        }
        if tried.contains(&row.target) && !model.by_address.contains_key(&row.target) {
            continue;
        }
        let Some(function) = containing(row.source) else {
            continue;
        };
        if let Some(&table) = model.by_address.get(&row.target) {
            let stores = &mut model.vtables[table].stores;
            if !stores.contains(&function) && stores.len() < 256 {
                stores.push(function);
            }
            continue;
        }
        // A table without RTTI: at least two code pointers, not preceded
        // by a locator or typeinfo word of a table already known.
        let word = data.pointer_bytes;
        if !row.target.is_multiple_of(word)
            || model.vtables.len() >= MAX_VTABLES
            || !stored_after(image, row.source, row.size)
        {
            continue;
        }
        tried.insert(row.target);
        let mut slots = Vec::new();
        let mut end = "non_code_word";
        for slot in 0..MAX_SLOTS as u64 {
            let at = row.target + word * slot;
            if slot > 0 && (model.by_address.contains_key(&at) || referenced.contains(&at)) {
                end = "next_table";
                break;
            }
            match data.pointer(at) {
                Some(value) if data.is_code(value) => slots.push(SlotTarget::Code(value)),
                _ => break,
            }
        }
        if slots.len() < 2 {
            continue;
        }
        // Part of a table group RTTI already explains (its header words).
        let span = row.target..row.target + word * slots.len() as u64 + 4 * word;
        if model.by_address.range(span).next().is_some() {
            continue;
        }
        let table = model.vtables.len();
        model.vtables.push(Vtable {
            address: row.target,
            class: None,
            offset: 0,
            header: None,
            slots,
            end,
            source: Source::VtableStore,
            stores: vec![function],
        });
        model.by_address.insert(row.target, table);
    }
    // Constructors and destructors of each class: a function that writes
    // one of its address points and is in one of its slots destroys.
    for class in 0..model.classes.len() {
        let mut in_slots = BTreeSet::new();
        let mut writers = BTreeSet::new();
        for &table in &model.classes[class].vtables {
            for target in &model.vtables[table].slots {
                if let SlotTarget::Code(function) = target {
                    in_slots.insert(*function);
                }
            }
            writers.extend(model.vtables[table].stores.iter().copied());
        }
        let known: BTreeSet<u64> = model.classes[class]
            .constructors
            .iter()
            .chain(&model.classes[class].destructors)
            .map(|(address, _)| *address)
            .collect();
        for function in writers {
            if known.contains(&function) {
                continue;
            }
            let entry = (function, Source::VtableStore);
            if in_slots.contains(&function) {
                model.classes[class].destructors.push(entry);
            } else if model.classes[class].constructors.len() < 256 {
                model.classes[class].constructors.push(entry);
            }
        }
    }
}

/// Whether the address that the instruction at `source` computes is
/// stored to memory by the next instructions: x86-64 `lea r, [rip+X]`
/// followed by `mov [m], r` (with at most one register load between, as
/// unoptimised code reloads the object pointer), or AArch64 `add xD, ...`
/// followed within three instructions by `str xD, [...]`. Decoded from the
/// code bytes; what is stored there being an object's vtable pointer is
/// still inferred.
fn stored_after(image: &Image, source: u64, size: u8) -> bool {
    match image.info.architecture.as_str() {
        "x86_64" => {
            let Ok(bytes) = image.read_code(source, 7 + 4 + 8) else {
                return false;
            };
            if bytes.len() < 10 || bytes[1] != 0x8d || bytes[0] & 0xf8 != 0x48 {
                return false;
            }
            let register = ((bytes[0] & 4) << 1) | ((bytes[2] >> 3) & 7);
            let store = |at: usize| -> bool {
                let (Some(&rex), Some(&opcode), Some(&modrm)) =
                    (bytes.get(at), bytes.get(at + 1), bytes.get(at + 2))
                else {
                    return false;
                };
                rex & 0xf8 == 0x48
                    && opcode == 0x89
                    && modrm >> 6 != 3
                    && (((rex & 4) << 1) | ((modrm >> 3) & 7)) == register
            };
            let next = usize::from(size).max(7);
            if store(next) {
                return true;
            }
            // One register load between: `mov r, [m + disp8]` or `mov r, r`.
            match (bytes.get(next), bytes.get(next + 1), bytes.get(next + 2)) {
                (Some(&rex), Some(&0x8b), Some(&modrm)) if rex & 0xf8 == 0x48 => {
                    let length = match modrm >> 6 {
                        3 => 3,
                        1 if modrm & 7 != 4 => 4,
                        0 if modrm & 7 != 4 && modrm & 7 != 5 => 3,
                        _ => return false,
                    };
                    // The load must not overwrite the computed address.
                    ((rex & 4) << 1) | ((modrm >> 3) & 7) != register && store(next + length)
                }
                _ => false,
            }
        }
        "i386" => {
            let Ok(bytes) = image.read_code(source, 16) else {
                return false;
            };
            // Direct store of an immediate address: `mov dword ptr [m], imm32` (C7 /0).
            if bytes.len() >= 6
                && bytes[0] == 0xc7
                && (bytes[1] >> 3) & 7 == 0
                && bytes[1] >> 6 != 3
            {
                return true;
            }
            // Load of an immediate address `mov reg, imm32` (B8..=BF) followed by
            // `mov [m], reg` (89 /r).
            if bytes.len() >= 7 && (0xb8..=0xbf).contains(&bytes[0]) {
                let register = bytes[0] - 0xb8;
                let next = usize::from(size).max(5);
                if let (Some(&0x89), Some(&modrm)) = (bytes.get(next), bytes.get(next + 1)) {
                    return modrm >> 6 != 3 && ((modrm >> 3) & 7) == register;
                }
            }
            false
        }
        "aarch64" => {
            let Ok(bytes) = image.read_code(source, 20) else {
                return false;
            };
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect();
            // The address register: the destination of the first ADD
            // (immediate, 64-bit) in the window.
            let Some(register) = words
                .iter()
                .take(2)
                .find(|&&word| word & 0xff80_0000 == 0x9100_0000)
                .map(|&word| word & 31)
            else {
                return false;
            };
            words.iter().skip(1).any(|&word| {
                (word & 0xffc0_0000 == 0xf900_0000 || word & 0xffe0_0c00 == 0xf800_0000)
                    && word & 31 == register
            })
        }
        _ => false,
    }
}

type CacheKey = (String, String, bool);

fn cache() -> &'static Mutex<Vec<(CacheKey, Arc<ClassModel>)>> {
    static CACHE: OnceLock<Mutex<Vec<(CacheKey, Arc<ClassModel>)>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// The model of a binary, built once per process for its function index
/// (and reference index, when given).
pub fn model_for(
    binary_id: &str,
    image: &Image,
    index: &FunctionIndex,
    refs: Option<&QuickRefs>,
) -> Arc<ClassModel> {
    let key = (
        binary_id.to_owned(),
        index.index_id().to_owned(),
        refs.is_some(),
    );
    {
        let cache = cache().lock().unwrap_or_else(|error| error.into_inner());
        if let Some((_, model)) = cache.iter().find(|(known, _)| *known == key) {
            return model.clone();
        }
        // A model built with stores also answers a call without them.
        if !key.2
            && let Some((_, model)) = cache
                .iter()
                .find(|(known, _)| known.0 == key.0 && known.1 == key.1)
        {
            return model.clone();
        }
    }
    let model = Arc::new(build(image, index, refs));
    let mut cache = cache().lock().unwrap_or_else(|error| error.into_inner());
    if cache.len() >= MAX_CACHED_MODELS {
        cache.remove(0);
    }
    cache.push((key, model.clone()));
    model
}

/// The model this process holds for exactly this function index and
/// reference-index state.
pub(crate) fn cached_exact(
    binary_id: &str,
    index_id: &str,
    with_refs: bool,
) -> Option<Arc<ClassModel>> {
    let cache = cache().lock().unwrap_or_else(|error| error.into_inner());
    cache
        .iter()
        .rev()
        .find(|(known, _)| known.0 == binary_id && known.1 == index_id && known.2 == with_refs)
        .map(|(_, model)| model.clone())
}

/// Keep a model read from the store, as [`model_for`] keeps one it built.
pub(crate) fn remember(binary_id: &str, index_id: &str, with_refs: bool, model: Arc<ClassModel>) {
    let key = (binary_id.to_owned(), index_id.to_owned(), with_refs);
    let mut cache = cache().lock().unwrap_or_else(|error| error.into_inner());
    if cache.iter().any(|(known, _)| *known == key) {
        return;
    }
    if cache.len() >= MAX_CACHED_MODELS {
        cache.remove(0);
    }
    cache.push((key, model));
}

/// The model this process built last for the binary, whatever its index.
pub fn latest_model(binary_id: &str) -> Option<Arc<ClassModel>> {
    let cache = cache().lock().unwrap_or_else(|error| error.into_inner());
    cache
        .iter()
        .rev()
        .find(|(known, _)| known.0 == binary_id)
        .map(|(_, model)| model.clone())
}

/// The model already built in this process for the binary, if any.
pub fn cached_model(binary_id: &str, index_id: &str) -> Option<Arc<ClassModel>> {
    let cache = cache().lock().unwrap_or_else(|error| error.into_inner());
    cache
        .iter()
        .rev()
        .find(|(known, _)| known.0 == binary_id && known.1 == index_id)
        .map(|(_, model)| model.clone())
}
