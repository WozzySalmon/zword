//! Names and declared prototypes of call targets, read from the tables of
//! the pinned binary.
//!
//! Every name here is an observed table entry or follows from one by a
//! decoded instruction:
//! - ELF `.symtab` / `.dynsym` function symbols and Mach-O defined symbols
//!   name function starts; Go's pclntab names every Go function.
//! - PE exports name the exported entry points.
//! - An ELF relocation, a PE import table entry or the Mach-O indirect
//!   symbol table names an import slot.
//! - A stub whose first instruction jumps through a named import slot (an
//!   ELF PLT entry, a PE import thunk) and a Mach-O `__stubs` /
//!   `__auth_stubs` entry bound by the indirect symbol table take the
//!   imported name. The jump is decoded; nothing about the stub is assumed.
//!
//! - A jump (`jmp rel32`) to a named start takes that start's name, through
//!   chains of such jumps; an MSVC delay-load thunk (`lea rax, [row];
//!   jmp <tail merge>`) takes the name of the delay-load import whose row
//!   it loads, once the tail merge is decoded as that module's.
//!
//! Some names are inferred, and are answered separately
//! (`CalleeSource::inferred_name`, with `CalleeSource::name_evidence`): a
//! function a PE vtable slot holds is called `<class>::vfunc_<slot>` (see
//! [`find_vtables`]); the table and the slot are observed, that the table
//! is a vtable is not. `main` follows from `__libc_start_main`'s argument.
//! Statically linked run-time routines are named from their code by the
//! rules of `crate::libid`.
//!
//! Prototypes come from the embedded prototype database and are only used
//! for library calls: imports, their stubs, and the exports of a PE image.
//!
//! The answers are a function of the binary and of this module's version
//! and the prototype database alone, so [`source_digest`] names them for a
//! cache key.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::{Path, PathBuf},
    rc::Rc,
    sync::{Arc, Mutex, OnceLock},
};

use sha2::{Digest, Sha256};

use crate::{
    image::{Image, OwnedSnapshot, input::CaptureReader},
    nav_format::{self, Source, ViewOrigin},
};

use super::abi::{AbiId, AssignStatus, Place};
use super::calls::{self, Callee, CalleeSource, ObjcArcRegister, Prototype};
use super::darwin_stack_check;
use super::protos::{self, Family};

/// Names the name sources and their rules. A change to either is a new
/// version, and a new digest. v4 was taken by three separate batch 5
/// tracks (RTTI vtable names, argument reads, Go names and Mach-O stubs);
/// v5 is their combination, so a store written by any one track's build
/// is not served as the combined build's output. v6 (unreleased with
/// profile 36): a CFG dispatch is named by the target its register holds
/// when a table names it, an ordinal import of a dotted library is one
/// identifier, a function's own name is printed above its definition, and
/// Mach-O thread-local variable descriptors name their thunk slot. v7
/// (unreleased with profile 36): chains of jumps to import thunks and
/// exports, MSVC delay-load thunks, run-time routines identified from
/// their code (`crate::libid`, inferred), calls through an imported
/// function-pointer variable, and a function's own table name in its
/// definition. Archived profiles keep this v7 digest; an opt-in semantic
/// profile uses v11 for fixed signatures and their explicit evidence labels
/// on observed libobjc ARC and Darwin libSystem imports.
pub const CALLEE_NAMES_VERSION: &str = "callee-names-v7";
const ARC_CONTRACT_NAMES_VERSION: &str = "callee-names-v11";
/// Symbol rows read in all.
const MAX_SYMBOL_ROWS: usize = 1_000_000;
/// Name text kept from the symbol tables in all.
const MAX_SYMBOL_TEXT: usize = 64 * 1024 * 1024;
/// Mach-O stubs and pointers read in all.
const MAX_BINDINGS: usize = 1_000_000;
/// PE exports read.
const MAX_EXPORTS: usize = 65_536;
/// Executable bytes scanned for import thunks in all.
const MAX_THUNK_SCAN_BYTES: usize = 64 * 1024 * 1024;
/// Bytes the image reads at once, its bound on one code read.
const SCAN_WINDOW: usize = 64 * 1024;
/// Bytes consecutive windows share: longer than any pattern looked for.
const WINDOW_OVERLAP: usize = 32;
/// Images whose names one process keeps.
const MAX_CACHED_IMAGES: usize = 8;
/// Longest printed name.
const MAX_NAME_BYTES: usize = 160;

/// Digest of everything that decides the answers besides the binary: this
/// module's version and the prototype database.
pub fn source_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let mut hasher = Sha256::new();
        hasher.update(CALLEE_NAMES_VERSION.as_bytes());
        hasher.update([0]);
        hasher.update(protos::PROTO_DB_DIGEST.as_bytes());
        format!("sha256:{:x}", hasher.finalize())
    })
}

fn arc_contract_source_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let mut hasher = Sha256::new();
        hasher.update(ARC_CONTRACT_NAMES_VERSION.as_bytes());
        hasher.update([0]);
        hasher.update(protos::PROTO_DB_DIGEST.as_bytes());
        format!("sha256:{:x}", hasher.finalize())
    })
}

/// The names a library-types profile reads add the image's entry signature
/// (`entry_signature`) and the built-in rows of `library_types::known`;
/// bump the suffix when either changes.
pub(crate) fn source_digest_for_profile(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_return_types(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_return_types)
    {
        return digest;
    }
    // The return-types layer also reads the image's callers
    // (`CalleeSource::unread_result`).
    static RETURN_TYPES_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = RETURN_TYPES_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0return-types/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the return-types layer: the names layer's sources and
/// those before it.
fn source_digest_before_return_types(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_names(profile);
    if !super::profile::profile(profile).is_some_and(super::profile::SemanticProfile::has_names) {
        return digest;
    }
    // The names layer also asks what the image holds at an address
    // (`CalleeSource::address_name`, `super::names`).
    static NAMES_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> = OnceLock::new();
    let mut digests = NAMES_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0names/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the names layer: the callee-types layer's and those
/// before it.
fn source_digest_before_names(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_callee_types(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_callee_types)
    {
        return digest;
    }
    // The callee-types layer also reads the text of the image's own
    // callees (`CalleeSource::body_signature`).
    static CALLEE_TYPES_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = CALLEE_TYPES_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0callee-types/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the callee-types layer: the sources of the
/// readable-structure layer and those before it.
fn source_digest_before_callee_types(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_structure(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_readable_structure)
    {
        return digest;
    }
    // The readable-structure layer also reads the image's function starts
    // (`CalleeSource::function_start`) and its log-format strings.
    static STRUCTURE_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = STRUCTURE_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b" readable-structure/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the readable-structure layer: the names, strings,
/// data names, library types and resource notes of the profiles that read
/// them.
fn source_digest_before_structure(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_resources(profile);
    if super::profile::base_profile_id(profile) == super::profile::PE_I386_IMPORT_THUNKS_PROFILE {
        return pe32_thunk_digest(digest);
    }
    if super::profile::base_profile_id(profile) != super::profile::PE_RESOURCE_CALLS_PROFILE {
        return digest;
    }
    // Row 82 also asks for the image's resources (`resource_calls`).
    static RESOURCE_DIGESTS: Mutex<Vec<(&'static str, &'static str)>> = Mutex::new(Vec::new());
    let mut digests = RESOURCE_DIGESTS
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some((_, derived)) = digests.iter().find(|(base, _)| *base == digest) {
        return derived;
    }
    let mut hasher = Sha256::new();
    hasher.update(digest.as_bytes());
    hasher.update(b"\0pe-resource-calls/v1");
    // At most one per base digest, of which there are four.
    let derived: &'static str = Box::leak(format!("sha256:{:x}", hasher.finalize()).into());
    digests.push((digest, derived));
    derived
}

/// Row 84 also names the PE32 i386 import thunks a direct call reaches
/// (`CalleeSource::pe32_import_thunk`).
fn pe32_thunk_digest(digest: &'static str) -> &'static str {
    static DIGESTS: Mutex<Vec<(&'static str, &'static str)>> = Mutex::new(Vec::new());
    let mut digests = DIGESTS.lock().unwrap_or_else(|error| error.into_inner());
    if let Some((_, derived)) = digests.iter().find(|(base, _)| *base == digest) {
        return derived;
    }
    let mut hasher = Sha256::new();
    hasher.update(digest.as_bytes());
    hasher.update([0]);
    hasher.update(b"pe32-import-thunks/v1");
    let derived: &'static str = Box::leak(format!("sha256:{:x}", hasher.finalize()).into());
    digests.push((digest, derived));
    derived
}

/// The digest before resource notes: the names, and the strings,
/// data names and library types of the profiles that read them.
fn source_digest_before_resources(profile: super::profile::ProfileId) -> &'static str {
    let base = literal_source_digest_for_profile(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_library_types)
    {
        return base;
    }
    static DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> = OnceLock::new();
    let mut digests = DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    digests.entry(base).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(base.as_bytes());
        hasher.update(b"\0library-types/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before library types: the names, and for a constant-literal
/// profile the strings and data names `literals` reads.
fn literal_source_digest_for_profile(profile: super::profile::ProfileId) -> &'static str {
    let digest = names_digest_for_profile(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::renders_constant_literals)
    {
        return digest;
    }
    // The strings and data names `literals` reads decide its text too.
    static LITERAL_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> = OnceLock::new();
    let mut digests = LITERAL_DIGESTS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0constant-literals/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

fn names_digest_for_profile(profile: super::profile::ProfileId) -> &'static str {
    let base = if super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_objc_arc_contracts)
    {
        arc_contract_source_digest()
    } else {
        source_digest()
    };
    if !super::profile::uses_darwin_stack_check_sources(profile) {
        return base;
    }
    static LEGACY_DIGEST: OnceLock<String> = OnceLock::new();
    static ARC_DIGEST: OnceLock<String> = OnceLock::new();
    let slot = if base == source_digest() {
        &LEGACY_DIGEST
    } else {
        &ARC_DIGEST
    };
    slot.get_or_init(|| {
        let mut hasher = Sha256::new();
        hasher.update(base.as_bytes());
        hasher.update(b"\0darwin-arm64-stack-check/v2");
        format!("sha256:{:x}", hasher.finalize())
    })
}

/// Where a name was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NameSource {
    /// Go's runtime function table.
    GoRuntime,
    /// A defined symbol with external binding.
    Symbol,
    /// A PE export.
    Export,
    /// A routine the PE load configuration directory points to.
    LoadConfig,
    /// A defined symbol with local binding.
    LocalSymbol,
    /// A stub that jumps through a named import slot, or a Mach-O stub the
    /// indirect symbol table binds.
    ImportStub,
    /// An import slot.
    ImportSlot,
    /// Objective-C metadata: a method IMP (`-[Class sel]`) or an
    /// `objc_msgSend$sel` stub (see `crate::objc`); or Swift metadata: a
    /// type metadata access function or the entry point (`crate::swift`).
    ObjcMetadata,
    /// A statically linked run-time routine identified from its code by a
    /// rule of `crate::libid` (MSVC start-up and exit registration, sized
    /// `operator delete`, the UCRT's inline printf wrappers, GCC's
    /// `crtstuff` routines). Inferred: it labels the function only, and the
    /// rule is kept as its evidence.
    Identified,
    /// A start whose first instruction is `jmp rel32` to a named start (an
    /// import thunk, an export, or another such jump): it takes the name
    /// of what it reaches. The jump is decoded; that the start is only a
    /// thunk is not, so a routine identified from its code by
    /// `crate::libid` keeps its own name (MSVC's sized `operator delete`
    /// is one jump to the unsized one, which jumps to `free`).
    JumpThunk,
    /// A slot of a PE virtual function table (see [`vtable_slots`]): the
    /// table and the slot are observed data, that the table is a vtable is
    /// inferred. The weakest source; it names a call target only and never
    /// makes the address a function start for tail-call decisions.
    VtableSlot,
    /// `main` inferred from the argument an ELF entry point hands to
    /// `__libc_start_main`. Like a vtable slot, it labels the function
    /// only.
    EntryArgument,
}

impl NameSource {
    /// A name the image's code suggests rather than one a table states.
    fn inferred(self) -> bool {
        matches!(
            self,
            NameSource::VtableSlot | NameSource::EntryArgument | NameSource::Identified
        )
    }

    /// Whether the name is the function's own, read from a table that
    /// names it (a symbol, an export, Go's function table, Objective-C
    /// metadata, the load configuration), rather than the name of what a
    /// stub forwards to or one inferred from code.
    fn defines(self) -> bool {
        matches!(
            self,
            NameSource::GoRuntime
                | NameSource::Symbol
                | NameSource::Export
                | NameSource::LoadConfig
                | NameSource::LocalSymbol
                | NameSource::ObjcMetadata
        )
    }
}

#[derive(Debug, Clone)]
struct Entry {
    /// The name as printed.
    name: Box<str>,
    /// The name as the table spells it, for the prototype lookup.
    raw: Box<str>,
    library: Option<Box<str>>,
    source: NameSource,
}

/// The names of one image's call targets.
#[derive(Debug, Default)]
pub struct CalleeNames {
    format: String,
    architecture: String,
    functions: HashMap<u64, Entry>,
    slots: HashMap<u64, Entry>,
    objc_arc_registers: HashMap<u64, ObjcArcRegister>,
    darwin_stack_checks: BTreeSet<u64>,
    /// Objective-C selector-reference slots and their selectors.
    objc_selectors: HashMap<u64, Box<str>>,
    /// Objective-C class- and super-reference slots and the class named.
    objc_classes: HashMap<u64, Box<str>>,
    /// A table was unreadable or a bound was reached: a missing name is
    /// then not evidence that the target has none.
    pub partial: bool,
    pub warnings: Vec<String>,
    /// What the image's own functions read of their argument registers,
    /// for a binary opened from a store (see `callee_reads`).
    reads: Option<super::callee_reads::StoredReads>,
    /// The bytes of the image's read-only string sections, for
    /// `CalleeSource::string_at`.
    strings: StringSections,
    /// The image's log-format string sections (Mach-O `__oslogstring`),
    /// for the readable-structure layer's literals only.
    log_strings: StringSections,
    /// Data objects symbol tables name, by address.
    data: HashMap<u64, Box<str>>,
    /// The cache view of a dyld image, and the targets outside the image
    /// resolved through it so far.
    dyld: Option<DyldView>,
    dyld_resolved: Mutex<HashMap<u64, Option<String>>>,
    /// The `crate::libid` rule that named each identified routine.
    identified: HashMap<u64, &'static str>,
    /// MSVC delay-load tail-merge routines (see `Builder::pe_delay_thunks`):
    /// a jump to one with the address of a delay-load import's address
    /// table row in rax reaches that import.
    delay_merges: std::collections::HashSet<u64>,
    /// The address table rows of delay-load imports.
    delay_rows: std::collections::HashSet<u64>,
    /// Decoded delay-load thunks: entry to (tail merge, row).
    delay_thunks: HashMap<u64, (u64, u64)>,
    /// Control Flow Guard dispatch routines and thunks, and their slots, in
    /// an image whose load configuration names none (see
    /// `Builder::pe_guard_without_load_config`). Only semantic row 81 and
    /// later read them; earlier rows keep the names they printed.
    guard_dispatch_starts: BTreeSet<u64>,
    guard_dispatch_slots: BTreeSet<u64>,
    /// PE32 i386 import thunks (`Builder::pe32_thunks`). Only semantic row
    /// 84 reads them; earlier rows keep the names they printed.
    pe32_thunks: HashMap<u64, calls::Pe32ImportThunk>,
    /// Routines of the Microsoft x64 C runtime recognised from their code
    /// (`Builder::msvc_x64_helpers`). Only the use-types layer reads them
    /// (`CalleeSource::msvc_x64_helper`); the names every other profile
    /// prints stay as they were.
    msvc_x64_helpers: HashMap<u64, calls::MsvcX64Helper>,
    /// Import slots of data objects (ELF `STT_OBJECT` imports): the slot
    /// holds the variable's address, so a call through the pointer the
    /// variable holds is a call through the variable.
    data_slots: HashMap<u64, Box<str>>,
    /// `(start, end)` of the data objects `data` names whose symbol gives a
    /// size, ascending: an address inside one is an offset into it
    /// (`literals`).
    data_extents: Vec<(u64, u64)>,
    /// PE exports at non-executable addresses (data the module exports),
    /// for `literals` only: `data_name` answers as it did before.
    data_exports: HashMap<u64, Box<str>>,
    /// The image's entry point and the reserved prototype row of its
    /// documented signature (`library_types::DRIVER_ENTRY_ROW`,
    /// `EFI_ENTRY_ROW`), read from the PE optional header: the entry
    /// address and the subsystem field are observed.
    entry_signature: Option<(u64, u32)>,
    /// The function a driver's `GsDriverEntry` calls with its own
    /// parameters (`forwarded_driver_entry`).
    forwarded_entry: Option<u64>,
    /// The store and binary of a stored PE image, whose resources and
    /// linked `.mui` file `CalleeSource::resource_note` reads on first use.
    resources: Option<(PathBuf, String)>,
    resource_index: OnceLock<Option<super::resource_calls::ResourceIndex>>,
    /// The store and binary whose published function index gives the
    /// image's function starts (`CalleeSource::function_start`), read on
    /// first use.
    /// Function starts the image's runtime tables declare (PE exception
    /// directory rows that are no fragment, Mach-O `LC_FUNCTION_STARTS`),
    /// ascending: observed, for `CalleeSource::function_start`.
    runtime_starts: Vec<u64>,
    /// What the image holds at an address, for the names layer
    /// (`CalleeSource::address_name`).
    address_book: super::names::AddressBook,
    /// Mach-O `__got` slots and the import the loader binds each to
    /// (`LiteralSource::import_pointer`). Only the use-types layer reads
    /// them; earlier rows keep the text they printed.
    import_pointers: HashMap<u64, super::literals::ImportPointer>,
    /// The image's constant data (`LiteralSource::read_only_value`). Only
    /// the use-types layer reads it.
    constant_data: ConstantData,
    mips_gp: Option<u64>,
    power_small_data: (Option<u64>, Option<u64>),
}

/// Bytes of constant data kept per image.
const MAX_CONSTANT_DATA_BYTES: usize = 4 * 1024 * 1024;

/// File bytes no run can find changed: sections of constants in a segment
/// mapped without write access that no fixup writes into
/// (`macho_layer_facts`), `(start, bytes)` ascending.
#[derive(Debug, Default)]
struct ConstantData {
    blocks: Vec<(u64, Vec<u8>)>,
    /// `[start, end)` of every segment of the image, ascending.
    image: Vec<(u64, u64)>,
}

impl ConstantData {
    /// The little-endian value of `bits` at `address`; none when it reads
    /// as an address of the image (see `LiteralSource::read_only_value`).
    fn value(&self, address: u64, bits: u16) -> Option<u128> {
        let bytes = match bits {
            8 => 1,
            16 => 2,
            32 => 4,
            64 => 8,
            _ => return None,
        };
        let position = self
            .blocks
            .partition_point(|(start, _)| *start <= address)
            .checked_sub(1)?;
        let (start, block) = &self.blocks[position];
        let at = usize::try_from(address - start).ok()?;
        let read = block.get(at..at.checked_add(bytes)?)?;
        let mut word = [0_u8; 8];
        word[..bytes].copy_from_slice(read);
        let value = u64::from_le_bytes(word);
        let mapped = value >= super::literals::MIN_ADDRESS
            && self
                .image
                .partition_point(|&(start, _)| start <= value)
                .checked_sub(1)
                .is_some_and(|index| value < self.image[index].1);
        (!mapped).then_some(u128::from(value))
    }
}

/// The Mach-O facts the use-types layer reads: the `__got` slots dyld
/// binds to an import, and the image's constant data.
///
/// A `__got` entry (a section of non-lazy symbol pointers in `__DATA` or
/// `__DATA_CONST`) the fixups bind, unauthenticated and with no addend, to
/// a named import holds that symbol's address once dyld has applied the
/// fixups, which is before any code of the image runs. A lazy pointer is
/// not one (it holds its stub helper until the first call), nor is an
/// authenticated pointer (it holds a signed address).
///
/// Constant data is a `__TEXT` section of literals or constants (`__const`,
/// `__literal4`, `__literal8`, `__literal16`): the segment is mapped
/// without write access from the file, and no fixup may write into the
/// section. The fixups must be decoded completely (or the image declare
/// none), and an encrypted image's file bytes are not what runs.
fn macho_layer_facts(
    image: &Image,
) -> (HashMap<u64, super::literals::ImportPointer>, ConstantData) {
    use crate::macho_fixups::{FixupStatus, FixupTarget};
    let mut pointers = HashMap::new();
    let mut data = ConstantData::default();
    if image.info.encryption.is_some() {
        return (pointers, data);
    }
    let Some(fixups) = image.macho_fixups() else {
        return (pointers, data);
    };
    if !matches!(fixups.status, FixupStatus::Complete | FixupStatus::Absent) {
        return (pointers, data);
    }
    let range = |section: &crate::macho_fixups::FixupSection| {
        Some(section.address..section.address.checked_add(section.size)?)
    };
    // Section types (`flags & SECTION_TYPE`): regular, 4- and 8-byte
    // literals, non-lazy symbol pointers and 16-byte literals.
    const S_REGULAR: u32 = 0;
    const S_4BYTE_LITERALS: u32 = 3;
    const S_8BYTE_LITERALS: u32 = 4;
    const S_NON_LAZY_SYMBOL_POINTERS: u32 = 6;
    const S_16BYTE_LITERALS: u32 = 0xe;
    for section in &fixups.sections {
        if section.name != "__got"
            || section.flags & 0xff != S_NON_LAZY_SYMBOL_POINTERS
            || !matches!(section.segment.as_str(), "__DATA_CONST" | "__DATA")
        {
            continue;
        }
        let Some(range) = range(section) else {
            continue;
        };
        for fixup in fixups.overlapping(range.clone()) {
            let FixupTarget::Bind { import, addend: 0 } = fixup.target else {
                continue;
            };
            if fixup.width != 8
                || fixup.auth.is_some()
                || !range.contains(&fixup.location)
                || !(fixup.location - range.start).is_multiple_of(8)
            {
                continue;
            }
            let Some(import) = fixups.import(import).filter(|import| import.addend == 0) else {
                continue;
            };
            let Some(raw) = import.name.as_deref().filter(|raw| !raw.is_empty()) else {
                continue;
            };
            pointers.insert(
                fixup.location,
                super::literals::ImportPointer {
                    name: display_name(raw, "macho"),
                    raw: raw.to_owned(),
                    library: import.library.clone(),
                },
            );
        }
    }
    let mut kept = 0_usize;
    for section in &fixups.sections {
        if section.segment != "__TEXT"
            || !(section.name == "__const" || section.name.starts_with("__literal"))
            || !matches!(
                section.flags & 0xff,
                S_REGULAR | S_4BYTE_LITERALS | S_8BYTE_LITERALS | S_16BYTE_LITERALS
            )
        {
            continue;
        }
        let (Some(range), Ok(size)) = (range(section), usize::try_from(section.size)) else {
            continue;
        };
        // The segment that maps the whole section from the file.
        let backed = image.info.segments.iter().any(|segment| {
            segment.readable
                && !segment.writable
                && segment.address <= range.start
                && segment
                    .address
                    .checked_add(segment.file_size.min(segment.memory_size))
                    .is_some_and(|end| range.end <= end)
        });
        if !backed
            || size == 0
            || kept.saturating_add(size) > MAX_CONSTANT_DATA_BYTES
            || fixups.overlapping(range.clone()).next().is_some()
        {
            continue;
        }
        // In the windows the image reads mapped bytes at once.
        let mut bytes = Vec::with_capacity(size);
        while bytes.len() < size {
            let want = (size - bytes.len()).min(crate::image::MAX_MAPPED_BYTE_READ);
            match image.read_mapped_bytes(range.start + bytes.len() as u64, want) {
                Ok(read) if read.bytes.len() == want => bytes.extend_from_slice(&read.bytes),
                _ => break,
            }
        }
        if bytes.len() == size {
            kept += size;
            data.blocks.push((range.start, bytes));
        }
    }
    data.blocks.sort_by_key(|block| block.0);
    if !data.blocks.is_empty() {
        data.image = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.memory_size > 0)
            .filter_map(|segment| {
                Some((
                    segment.address,
                    segment.address.checked_add(segment.memory_size)?,
                ))
            })
            .collect();
        data.image.sort_unstable();
    }
    (pointers, data)
}

/// Rows of the image's runtime function tables read for
/// `CalleeNames::runtime_starts`.
const MAX_RUNTIME_STARTS: usize = 1 << 20;

/// The function starts the image's runtime tables declare, ascending:
/// PE exception directory rows that are no chained fragment, and Mach-O
/// `LC_FUNCTION_STARTS`. An unreadable or truncated table gives what was
/// read.
fn runtime_starts(image: &Image) -> Vec<u64> {
    let Ok(Some(starts)) = image.runtime_function_starts(MAX_RUNTIME_STARTS) else {
        return Vec::new();
    };
    let mut starts: Vec<u64> = starts
        .entries
        .iter()
        .filter(|start| !start.fragment)
        .map(|start| start.address)
        .collect();
    starts.sort_unstable();
    starts.dedup();
    starts
}

/// The entry signature a 64-bit PE image's subsystem declares: native (1)
/// for a kernel-mode driver's `DriverEntry`; EFI application, boot service
/// driver, runtime driver or ROM (10 to 13) for `EFI_IMAGE_ENTRY_POINT`.
fn entry_signature(image: &Image) -> Option<(u64, u32)> {
    if image.info.format != "pe"
        || !matches!(image.info.architecture.as_str(), "x86_64" | "aarch64")
    {
        return None;
    }
    let entry = image.info.entry?;
    let row = match image.pe_subsystem()? {
        1 => super::library_types::DRIVER_ENTRY_ROW,
        10..=13 => super::library_types::EFI_ENTRY_ROW,
        _ => return None,
    };
    Some((entry, row))
}

/// The driver's own `DriverEntry` behind the x86-64 `GsDriverEntry` the
/// WDK links as the image entry: the entry's bytes are exactly
///
/// ```text
/// mov [rsp+8], rbx; push rdi; sub rsp, 0x20; mov rbx, rdx; mov rdi, rcx
/// call <security cookie init>; mov rdx, rbx; mov rcx, rdi; call <target>
/// mov rbx, [rsp+0x30]; add rsp, 0x20; pop rdi; ret
/// ```
///
/// so `<target>` is called with the entry's own rcx and rdx (observed in
/// the decoded bytes; that the target is the driver's `DriverEntry` is the
/// WDK's convention).
fn forwarded_driver_entry(image: &Image, entry: u64) -> Option<u64> {
    const TEMPLATE: [Option<u8>; 41] = {
        let known: [u8; 41] = [
            0x48, 0x89, 0x5c, 0x24, 0x08, 0x57, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0xda, 0x48,
            0x8b, 0xf9, 0xe8, 0, 0, 0, 0, 0x48, 0x8b, 0xd3, 0x48, 0x8b, 0xcf, 0xe8, 0, 0, 0, 0,
            0x48, 0x8b, 0x5c, 0x24, 0x30, 0x48, 0x83, 0xc4, 0x20,
        ];
        let mut template = [None; 41];
        let mut index = 0;
        while index < 41 {
            if !matches!(index, 17..=20 | 28..=31) {
                template[index] = Some(known[index]);
            }
            index += 1;
        }
        template
    };
    let bytes = image.read_code(entry, 43).ok()?;
    if bytes.len() < 43
        || bytes[41..43] != [0x5f, 0xc3]
        || TEMPLATE
            .iter()
            .zip(&bytes)
            .any(|(want, byte)| want.is_some_and(|want| want != *byte))
    {
        return None;
    }
    let displacement = i32::from_le_bytes(bytes[28..32].try_into().ok()?);
    entry
        .checked_add(32)?
        .checked_add_signed(i64::from(displacement))
}

/// Whether a symbol row names a data object at an address a constant can
/// hold. An ELF `STT_TLS` symbol's value is an offset into the thread-local
/// template (ELF gABI, "Symbol Values"), not an address, so it names no
/// constant argument.
fn data_symbol(macho: bool, kind: &str, executable: bool) -> bool {
    if macho {
        kind == "section_defined" && !executable
    } else {
        kind == "object"
    }
}

/// Bytes of read-only string sections kept per image.
const MAX_STRING_SECTION_BYTES: usize = 8 * 1024 * 1024;
/// Data symbols kept per image.
const MAX_DATA_SYMBOLS: usize = 1 << 20;
/// Longest string, in characters, printed as a literal.
pub const MAX_LITERAL_CHARS: usize = 256;

/// The sections whose bytes are NUL-terminated strings or hold them:
/// ELF `.rodata`, Mach-O `__cstring`, PE `.rdata`. `(address, bytes)`,
/// ascending.
///
/// A sweep that reads a paged verified capture does not keep a second copy
/// of these sections: `captured` then lists them as `(address, file offset,
/// length)`, ascending, and a string is read from `capture` when asked for.
#[derive(Debug, Default)]
pub struct StringSections {
    blocks: Vec<(u64, Vec<u8>)>,
    /// Whether UTF-16 strings are looked for: on PE only, where `wchar_t`
    /// is UTF-16 and `L"..."` spells one. ELF's `wchar_t` is 32 bits and
    /// `.rodata`/`__cstring` hold byte strings, where a run of one-letter
    /// strings (`"r\0w\0\0"`) would read as a wide one.
    wide: bool,
    captured: Vec<(u64, u64, usize)>,
    capture: Option<CaptureReader>,
    /// `(start, end)` of the sections that hold nothing but NUL-terminated
    /// strings (Mach-O `__cstring`, ELF merged-string sections): any byte
    /// of one starts a string, a tail the linker shares included.
    pure: Vec<(u64, u64)>,
}

/// Bytes of a section that deciding on the string at one address can read:
/// two before it and the longest wide literal with its last unit after.
const STRING_WINDOW_BYTES: usize = 2 * MAX_LITERAL_CHARS + 4;

impl StringSections {
    fn block(&self, address: u64) -> Option<(usize, &[u8])> {
        let position = self
            .blocks
            .partition_point(|(start, _)| *start <= address)
            .checked_sub(1)?;
        let (start, bytes) = &self.blocks[position];
        let at = usize::try_from(address - start).ok()?;
        (at < bytes.len()).then_some((at, bytes.as_slice()))
    }

    /// The string that starts at `address`: the bytes before it end a
    /// string (a NUL) or the section starts there, and its characters are
    /// printable ASCII or tab, newline and carriage return up to a NUL, at
    /// least two and at most [`MAX_LITERAL_CHARS`] of them. A UTF-16 string
    /// is tried first when the second byte is zero.
    pub fn string_at(&self, address: u64) -> Option<(String, bool)> {
        if let Some((at, bytes)) = self.block(address) {
            return Self::string_in(bytes, at, address, self.wide);
        }
        // The same decision over the part of a captured section it reads.
        let capture = self.capture.as_ref()?;
        let position = self
            .captured
            .partition_point(|(start, ..)| *start <= address)
            .checked_sub(1)?;
        let (start, offset, len) = self.captured[position];
        let at = usize::try_from(address - start)
            .ok()
            .filter(|at| *at < len)?;
        let first = at - at.min(2);
        let end = len.min(first + STRING_WINDOW_BYTES);
        let mut window = [0_u8; STRING_WINDOW_BYTES];
        let window = &mut window[..end - first];
        // A read that fails answers "no string" here and marks the capture
        // as failed (`Image::capture_failure`): the sweep records nothing
        // that was rendered once that mark is set.
        capture
            .read_exact_at(offset.checked_add(first as u64)?, window)
            .ok()?;
        Self::string_in(window, at - first, address, self.wide)
    }

    /// Up to `max` bytes of a read-only string section from `address` on,
    /// with the byte before it (none at the section's start), for
    /// `literals`. The bytes are observed; what they spell is decided
    /// there. A captured section is read here, at most `max + 1` bytes.
    pub(crate) fn window(&self, address: u64, max: usize) -> Option<super::literals::StringWindow> {
        let pure = self
            .pure
            .iter()
            .any(|&(start, end)| (start..end).contains(&address));
        if let Some((at, bytes)) = self.block(address) {
            return Some(super::literals::StringWindow {
                previous: at.checked_sub(1).map(|before| bytes[before]),
                bytes: bytes[at..bytes.len().min(at.saturating_add(max))].to_vec(),
                pure,
                wide: self.wide,
            });
        }
        let capture = self.capture.as_ref()?;
        let position = self
            .captured
            .partition_point(|(start, ..)| *start <= address)
            .checked_sub(1)?;
        let (start, offset, len) = self.captured[position];
        let at = usize::try_from(address - start)
            .ok()
            .filter(|at| *at < len)?;
        let first = at - at.min(1);
        let end = len.min(at.saturating_add(max));
        let mut window = vec![0_u8; end - first];
        capture
            .read_exact_at(offset.checked_add(first as u64)?, &mut window)
            .ok()?;
        let previous = (at > 0).then(|| window[0]);
        if at > 0 {
            window.remove(0);
        }
        Some(super::literals::StringWindow {
            previous,
            bytes: window,
            pure,
            wide: self.wide,
        })
    }

    /// [`StringSections::string_at`] for the string at `bytes[at]`, where
    /// `bytes` is its section or the part of it from at most two bytes
    /// before `at` on.
    fn string_in(bytes: &[u8], at: usize, address: u64, wide: bool) -> Option<(String, bool)> {
        let text = |byte: u8| matches!(byte, 0x20..=0x7e | b'\t' | b'\n' | b'\r');
        if wide && bytes.get(at + 1) == Some(&0) && address % 2 == 0 {
            if at >= 2 && bytes[at - 2..at] != [0, 0] {
                return None;
            }
            let mut out = String::new();
            let mut index = at;
            loop {
                let unit = u16::from_le_bytes([*bytes.get(index)?, *bytes.get(index + 1)?]);
                if unit == 0 {
                    break;
                }
                let byte = u8::try_from(unit).ok().filter(|&byte| text(byte))?;
                out.push(byte as char);
                if out.len() > MAX_LITERAL_CHARS {
                    return None;
                }
                index += 2;
            }
            return (out.len() >= 2).then_some((out, true));
        }
        if at >= 1 && bytes[at - 1] != 0 {
            return None;
        }
        let end = at
            + bytes[at..]
                .iter()
                .take(MAX_LITERAL_CHARS + 1)
                .position(|&b| b == 0)?;
        let run = &bytes[at..end];
        (run.len() >= 2 && run.iter().all(|&byte| text(byte)))
            .then(|| (String::from_utf8_lossy(run).into_owned(), false))
    }
}

/// A name as a C-like identifier: characters of C identifiers, `::` between
/// the parts of a qualified name and `~` that starts a destructor's part.
/// Every other character becomes one `_`, so a name from the image can
/// neither end a comment nor start another token.
pub fn c_identifier(name: &str) -> String {
    let mut out = String::new();
    let bytes = name.as_bytes();
    let mut index = 0;
    while index < bytes.len() && out.len() < MAX_NAME_BYTES {
        let byte = bytes[index];
        if byte.is_ascii_alphanumeric() || byte == b'_' {
            out.push(byte as char);
        } else if byte == b':'
            && bytes.get(index + 1) == Some(&b':')
            && !out.is_empty()
            && !out.ends_with(':')
            && index + 2 < bytes.len()
        {
            out.push_str("::");
            index += 1;
        } else if byte == b'~' && (out.is_empty() || out.ends_with("::")) {
            out.push('~');
        } else if !out.ends_with('_') {
            out.push('_');
        }
        index += 1;
    }
    while out.ends_with(':') {
        out.pop();
    }
    while out.len() > 1 && out.ends_with('_') && !name.ends_with('_') {
        out.pop();
    }
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}

/// Longest printed Go name: generic instantiations spell their type
/// arguments in the name.
const MAX_GO_NAME_CHARS: usize = 1024;

/// A Go function name as a C identifier: every character that may not
/// appear in one becomes one `_`, and nothing else changes. Runs are not
/// merged, so a pointer receiver stays distinct from a value receiver
/// (`go/token.(*FileSet).file` is `go_token___FileSet__file`,
/// `time.Time.Date` is `time_Time_Date`) and the spelling is the one a
/// character-by-character rule gives every tool. Characters are Unicode
/// scalar values: Go identifiers may use any letter.
pub fn go_identifier(name: &str) -> String {
    let mut out: String = name
        .chars()
        .take(MAX_GO_NAME_CHARS)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}

/// Go's symbol table names an assembly function with the stack calling
/// convention `name.abi0` where the function table says `name`; a wrapper
/// with the register convention may carry `name` itself. Where a symbol
/// at the same start spells the function table's name with such a suffix,
/// the Go name takes the suffix too, so the two functions keep distinct
/// names. `candidates` is sorted by address.
fn go_abi_suffixes(candidates: &mut [(u64, NameSource, String, Option<String>)], format: &str) {
    let mut start = 0;
    while start < candidates.len() {
        let address = candidates[start].0;
        let mut end = start;
        while end < candidates.len() && candidates[end].0 == address {
            end += 1;
        }
        let suffixed = candidates[start..end]
            .iter()
            .find_map(|(_, source, raw, _)| {
                if !matches!(source, NameSource::Symbol | NameSource::LocalSymbol) {
                    return None;
                }
                let name = match format {
                    "macho" => raw.strip_prefix('_').unwrap_or(raw),
                    _ => raw.as_str(),
                };
                name.strip_suffix(".abi0").map(|base| (base, name))
            });
        if let Some((base, name)) = suffixed {
            let name = name.to_owned();
            let base = base.to_owned();
            for candidate in &mut candidates[start..end] {
                if candidate.1 == NameSource::GoRuntime && candidate.2 == base {
                    candidate.2 = name.clone();
                }
            }
        }
        start = end;
    }
}

/// The printed form of a table name: the Mach-O extra underscore and an ELF
/// symbol version removed, and a decorated C++ name shown qualified.
pub fn display_name(raw: &str, format: &str) -> String {
    let mut name = raw;
    // A dyld cache view names a target in another image `image!symbol`
    // (`dyld_code::resolve_target`), which is kept: it says which image
    // the call leaves for. A selector stub of the cache's `__objc_stubs`
    // (`libobjc.A.dylib!_objc_msgSend$count`) is printed as the stub, as in
    // a standalone image: the selector is the information.
    if format == "macho"
        && let Some((image, symbol)) = name.split_once('!')
        && !image.is_empty()
        && symbol.starts_with("_objc_msgSend$")
        && symbol.len() > "_objc_msgSend$".len()
    {
        name = symbol;
    }
    if format == "macho"
        && let Some(rest) = name.strip_prefix('_')
    {
        name = rest;
    }
    if !name.starts_with('?')
        && let Some((base, _)) = name.split_once('@')
        && !base.is_empty()
    {
        name = base;
    }
    if let Some(qualified) = crate::demangle_msvc::qualified_name(name) {
        return c_identifier(&qualified);
    }
    if let Some((text, _)) = crate::symbols::demangle(name) {
        return c_identifier(&text);
    }
    // `_ZL<length><name>`: an entity with internal linkage, which some
    // demanglers reject; the `L` only says the symbol is file-local.
    if let Some(rest) = name.strip_prefix("_ZL")
        && let Some((text, _)) = crate::symbols::demangle(&format!("_Z{rest}"))
    {
        return c_identifier(&text);
    }
    c_identifier(name)
}

impl CalleeNames {
    pub fn len(&self) -> usize {
        self.functions.len() + self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The name of the function or stub that starts at `address`, and where
    /// it was read.
    pub fn function(&self, address: u64) -> Option<(&str, NameSource)> {
        self.functions
            .get(&address)
            .map(|entry| (&*entry.name, entry.source))
    }

    /// Every routine `crate::libid` named, with its name and rule, by
    /// address.
    pub fn identified(&self) -> Vec<(u64, &str, &'static str)> {
        let mut found: Vec<(u64, &str, &'static str)> = self
            .identified
            .iter()
            .filter_map(|(&address, &rule)| {
                let entry = self.functions.get(&address)?;
                (entry.source == NameSource::Identified).then_some((address, &*entry.name, rule))
            })
            .collect();
        found.sort_unstable();
        found
    }

    /// 64-bit PowerPC ELFv2: a call to a function's local entry point (its
    /// global entry plus the two-instruction TOC setup) names the function.
    /// The alias is inferred from that code pattern at the named start.
    fn power_local_entries(&mut self, image: &Image) {
        let Some(variant) = crate::power::Variant::for_architecture(&image.info.architecture)
        else {
            return;
        };
        if !variant.wide() || image.is_power_elfv1() {
            return;
        }
        let starts: Vec<u64> = self.functions.keys().copied().collect();
        for start in starts {
            let Some(local) = start.checked_add(8) else {
                continue;
            };
            if self.functions.contains_key(&local) {
                continue;
            }
            let Ok(bytes) = image.read_code(start, 8) else {
                continue;
            };
            if bytes.len() == 8
                && crate::power::global_entry(variant, local, &bytes) == Some(start)
                && let Some(entry) = self.functions.get(&start).cloned()
            {
                self.functions.insert(local, entry);
            }
        }
    }

    /// The name of the import bound to a pointer slot.
    pub fn slot(&self, address: u64) -> Option<&str> {
        self.slots.get(&address).map(|entry| &*entry.name)
    }

    /// Build the names of an image. `tables` is the store root and the
    /// verified snapshot the image was opened from; without it only the
    /// tables the image handle reads are used.
    pub fn build(image: &Image, tables: Option<(&Path, &Path)>) -> Self {
        Self::build_with_tables(
            image,
            tables.map(|(root, snapshot)| CalleeTables::Stored(root, snapshot)),
        )
    }

    fn build_with_tables(image: &Image, tables: Option<CalleeTables<'_>>) -> Self {
        let mut builder = Builder {
            format: image.info.format.clone(),
            candidates: Vec::new(),
            slots: Vec::new(),
            objc_arc_registers: HashMap::new(),
            darwin_stack_checks: BTreeSet::new(),
            ordinal_exports: Vec::new(),
            image_base: None,
            partial: false,
            warnings: Vec::new(),
            data: Vec::new(),
            data_slots: Vec::new(),
            data_sizes: Vec::new(),
            export_data: Vec::new(),
            identified: Vec::new(),
            delay_merges: Vec::new(),
            delay_slots: HashMap::new(),
            delay_thunks: Vec::new(),
            guard_dispatch_starts: BTreeSet::new(),
            guard_dispatch_slots: BTreeSet::new(),
            pe32_thunks: Vec::new(),
            msvc_x64_helpers: Vec::new(),
        };
        builder.go(image);
        match image.info.format.as_str() {
            "pe" => {
                builder.pe(image);
                if let Some(CalleeTables::Stored(root, snapshot)) = tables {
                    builder.pe_guard(root, snapshot);
                }
                builder.pe_guard_without_load_config(
                    image,
                    match tables {
                        Some(CalleeTables::Stored(root, snapshot)) => Some((root, snapshot)),
                        _ => None,
                    },
                );
                builder.pe_thunks(image);
                builder.pe32_thunks(image);
                builder.msvc_x64_helpers(image);
                builder.pe_delay_thunks(image);
                builder.library_routines(image);
                builder.pe_vtables(image);
            }
            "elf" | "macho" => match tables {
                Some(tables) => {
                    builder.symbols(image, tables);
                    builder.library_routines(image);
                }
                None => builder.partial = true,
            },
            _ => {}
        }
        // Objective-C metadata names method IMPs and msgSend stubs that a
        // symbol table does not, and maps selector references.
        let (selectors, classes) = builder.objc(image);
        let strings = match tables {
            Some(tables) if image.go_call_index().is_none() => {
                // The sections stay in the verified capture the handle
                // reads, when it reads one of exactly this snapshot.
                let capture = match tables {
                    CalleeTables::Stored(_, snapshot) => image
                        .owned_snapshot()
                        .and_then(|owned| owned.capture_reader(snapshot)),
                    CalleeTables::Compact(_) => None,
                };
                builder.string_sections(tables, capture, false)
            }
            _ => StringSections::default(),
        };
        // Mach-O log-format strings (`__oslogstring`), read by the
        // readable-structure layer only.
        let log_strings = match tables {
            Some(tables) if image.info.format == "macho" && image.go_call_index().is_none() => {
                builder.string_sections(tables, None, true)
            }
            _ => StringSections::default(),
        };
        let mut names = builder.finish(image);
        names.power_local_entries(image);
        names.objc_selectors = selectors;
        names.objc_classes = classes;
        names.strings = strings;
        names.log_strings = log_strings;
        names.dyld = image.dyld_cache_view().cloned().map(DyldView);
        names.entry_signature = entry_signature(image);
        names.runtime_starts = runtime_starts(image);
        let (cf_strings, data_sections) = match tables {
            Some(tables) if image.info.format == "macho" => macho_sections(tables),
            _ => Default::default(),
        };
        names.address_book = super::names::AddressBook::build(image, &cf_strings, &data_sections);
        if image.info.format == "macho" && tables.is_some() {
            (names.import_pointers, names.constant_data) = macho_layer_facts(image);
        }
        names.forwarded_entry = names
            .entry_signature
            .filter(|(_, row)| *row == super::library_types::DRIVER_ENTRY_ROW)
            .and_then(|(entry, _)| forwarded_driver_entry(image, entry));
        names
    }

    /// Scope the verified imports to the graph that supplied the call targets.
    pub(crate) fn with_macho_preview_stack_failure<T>(
        &mut self,
        image: &Image,
        targets: &[u64],
        render: impl FnOnce(&Self) -> T,
    ) -> T {
        let mut inserted = Vec::new();
        for (address, raw) in image.macho_stack_failure_stubs(targets) {
            if let std::collections::hash_map::Entry::Vacant(entry) = self.functions.entry(address)
            {
                entry.insert(Entry {
                    name: display_name(raw, &self.format).into_boxed_str(),
                    raw: raw.into(),
                    // Match the prototype lookup used by durable Mach-O stubs.
                    library: None,
                    source: NameSource::ImportStub,
                });
                inserted.push(address);
            }
        }
        let result = render(self);
        for address in inserted {
            self.functions.remove(&address);
        }
        result
    }

    fn library_prototype(&self, entry: &Entry) -> Option<Prototype> {
        let library_call = match entry.source {
            NameSource::ImportStub | NameSource::ImportSlot => true,
            NameSource::JumpThunk => entry.library.is_some(),
            // A DLL's exports are the documented entry points of a system
            // library; other images' own symbols may reuse a library name.
            NameSource::Export => self.format == "pe",
            _ => false,
        };
        if !library_call {
            return None;
        }
        let contract = || {
            objc_arc_runtime_prototype(entry.library.as_deref(), &entry.raw)
                .or_else(|| darwin_runtime_prototype(entry.library.as_deref(), &entry.raw))
        };
        if self.format == "macho" && entry.source == NameSource::ImportStub {
            // The stub library is newly attached only for an exact runtime
            // binding. Reserved rows let archived profiles ignore it.
            contract().or_else(|| self.prototype_for(entry.library.as_deref(), &entry.raw))
        } else {
            self.prototype_for(entry.library.as_deref(), &entry.raw)
                .or_else(|| (self.format == "macho").then(contract).flatten())
        }
    }

    fn prototype_for(&self, library: Option<&str>, symbol: &str) -> Option<Prototype> {
        let family = Family::for_format(&self.format)?;
        let symbol = match self.format.as_str() {
            "macho" => symbol.strip_prefix('_').unwrap_or(symbol),
            _ => symbol,
        };
        let found = protos::lookup(family, library, symbol)?;
        // A `name@N` decoration whose byte count contradicts the row says
        // the row is not this function's declaration.
        if found.name.stack_bytes_agree == Some(false) {
            return None;
        }
        convert(found.prototype, &self.format, &self.architecture)
    }
}

/// Fixed signatures of compiler ARC entry points in libobjc. LLVM declares
/// their exact pointer argument counts in `llvm/IR/Intrinsics.td`; Clang's ARC
/// specification documents the runtime contracts. Require an observed Mach-O
/// import binding to the system libobjc image, not a same-named local symbol.
///
/// https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/IR/Intrinsics.td
/// https://clang.llvm.org/docs/AutomaticReferenceCounting.html#runtime-support
fn objc_arc_runtime_prototype(library: Option<&str>, symbol: &str) -> Option<Prototype> {
    if library != Some("/usr/lib/libobjc.A.dylib") {
        return None;
    }
    let parameters = match symbol {
        "_objc_autoreleasePoolPush" => 0,
        "_objc_copyWeak" | "_objc_initWeak" | "_objc_moveWeak" | "_objc_storeStrong"
        | "_objc_storeWeak" => 2,
        "_objc_autorelease"
        | "_objc_autoreleasePoolPop"
        | "_objc_autoreleaseReturnValue"
        | "_objc_claimAutoreleasedReturnValue"
        | "_objc_destroyWeak"
        | "_objc_loadWeak"
        | "_objc_loadWeakRetained"
        | "_objc_release"
        | "_objc_retain"
        | "_objc_retainAutorelease"
        | "_objc_retainAutoreleaseReturnValue"
        | "_objc_retainAutoreleasedReturnValue"
        | "_objc_retainBlock"
        | "_objc_retain_autorelease"
        | "_objc_unsafeClaimAutoreleasedReturnValue" => 1,
        _ => return None,
    };
    Some(Prototype {
        parameters,
        variadic: false,
        // Reserved for the LLVM/Clang ARC runtime contract, not a row in
        // the embedded C prototype database.
        row: u32::MAX - 1,
    })
}

/// Darwin C declarations for exactly bound libSystem imports. Apple's
/// `<sys/errno.h>` declares `int *__error(void)` and `os/log.h` declares
/// `bool os_log_type_enabled(os_log_t, os_log_type_t)`. These fix argument
/// *arity* only; neither declaration proves the implementation's effects.
///
/// https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/errno.h
/// https://developer.apple.com/documentation/os/os_log_type_enabled
fn darwin_runtime_prototype(library: Option<&str>, symbol: &str) -> Option<Prototype> {
    if library != Some("/usr/lib/libSystem.B.dylib") {
        return None;
    }
    let parameters = match symbol {
        "___error" => 0,
        "_os_log_type_enabled" => 2,
        _ => return None,
    };
    Some(Prototype {
        parameters,
        variadic: false,
        // Opted-in source digest only, separate from the ARC contract row.
        row: u32::MAX - 2,
    })
}

/// Clang ARC specifies `void objc_release(id)`. Restrict that fact to the
/// same exact libobjc import binding used for ARC argument prototypes.
fn objc_arc_runtime_returns_void(library: Option<&str>, symbol: &str) -> bool {
    library == Some("/usr/lib/libobjc.A.dylib") && symbol == "_objc_release"
}

/// An indirect symbol gives only a name. Use its undefined-symbol library
/// ordinal only when every row of that exact name agrees; one missing or
/// contradictory ordinal makes the library unknown.
fn record_import_library(
    libraries: &mut HashMap<String, Option<String>>,
    name: &str,
    library: Option<&str>,
) {
    use std::collections::hash_map::Entry;
    match libraries.entry(name.to_owned()) {
        Entry::Vacant(entry) => {
            entry.insert(library.map(str::to_owned));
        }
        Entry::Occupied(mut entry) if entry.get().as_deref() != library => {
            entry.insert(None);
        }
        Entry::Occupied(_) => {}
    }
}

/// The argument count of a declared prototype in the terms call recovery
/// uses: one integer register per parameter in convention order, then
/// stack slots. A prototype whose parameters travel otherwise (a float, an
/// aggregate split over registers) or whose locations are not certain gives
/// no count, and the call keeps the heuristic one.
pub fn convert(
    prototype: protos::Prototype,
    format: &str,
    architecture: &str,
) -> Option<Prototype> {
    if prototype.is_unprototyped() {
        return None;
    }
    let abi = AbiId::default_for(format, architecture)?;
    let convention = calls::convention_for_image(format, architecture)?;
    let registers = calls::argument_registers(convention);
    let assignment = prototype.assign(abi)?;
    if assignment.status != AssignStatus::Complete || assignment.params.len() > 255 {
        return None;
    }
    for (index, loc) in assignment.params.iter().enumerate() {
        let fits = match (&loc.place, registers.get(index)) {
            (Place::Regs(list), Some(register)) => list.as_slice() == [*register],
            (Place::Stack(_), None) => true,
            _ => false,
        };
        if !fits || !loc.certain {
            return None;
        }
    }
    Some(Prototype {
        parameters: assignment.params.len() as u8,
        variadic: prototype.is_variadic(),
        row: prototype.row_id().0,
    })
}

impl CalleeNames {
    /// The name of a target outside a dyld cache image's own code that no
    /// table of the view lists (the view names at most a bounded number of
    /// cross-image branch targets): an Objective-C selector stub of the
    /// cache's `__objc_stubs` region (`objc_msgSend$<selector>`) or a stub
    /// chain ending exactly at a named symbol. Decoded once per address
    /// (see `dyld_code::resolve_target`).
    fn dyld_target(&self, address: u64) -> Option<String> {
        let view = self.dyld.as_ref()?;
        if view.0.layout.contains(address) {
            return None;
        }
        let mut resolved = self.dyld_resolved.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(name) = resolved.get(&address) {
            return name.clone();
        }
        let name = crate::dyld_code::resolve_target(&view.0.files, address)
            .ok()
            .filter(|target| target.offset == 0 && target.evidence == "observed")
            .and_then(|target| {
                // `image!symbol`, with `$selector` for a selector stub: the
                // spelling the view's own bindings use.
                target.symbol.as_ref()?;
                Some(display_name(&target.display, "macho"))
            });
        if resolved.len() < MAX_DYLD_TARGETS {
            resolved.insert(address, name.clone());
        }
        name
    }
}

/// Targets outside a dyld image resolved on demand and remembered.
const MAX_DYLD_TARGETS: usize = 1 << 16;

/// The cache-aware view of a dyld image, for names of targets in other
/// images and the cache's stub regions.
pub(crate) struct DyldView(Arc<crate::dyld_analysis::CacheAware>);

impl std::fmt::Debug for DyldView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DyldView")
    }
}

impl CalleeSource for CalleeNames {
    fn name(&self, address: u64) -> Option<String> {
        self.functions
            .get(&address)
            .filter(|entry| !entry.source.inferred())
            .map(|entry| entry.name.to_string())
            .or_else(|| {
                (!self.functions.contains_key(&address))
                    .then(|| self.dyld_target(address))
                    .flatten()
            })
    }

    fn inferred_name(&self, address: u64) -> Option<String> {
        self.functions
            .get(&address)
            .filter(|entry| entry.source.inferred())
            .map(|entry| entry.name.to_string())
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        self.slots.get(&slot).map(|entry| entry.name.to_string())
    }

    fn darwin_stack_check_slot(&self, slot: u64) -> bool {
        self.darwin_stack_checks.contains(&slot)
    }

    fn guard_dispatch_start(&self, address: u64) -> bool {
        self.guard_dispatch_starts.contains(&address)
    }

    fn guard_dispatch_slot(&self, slot: u64) -> bool {
        self.guard_dispatch_slots.contains(&slot)
    }

    fn pe32_import_thunk(&self, address: u64) -> Option<calls::Pe32ImportThunk> {
        self.pe32_thunks.get(&address).cloned()
    }

    fn msvc_x64_helper(&self, address: u64) -> Option<calls::MsvcX64Helper> {
        self.msvc_x64_helpers.get(&address).copied()
    }

    fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
        let entry = self.functions.get(&address)?;
        if entry.source != NameSource::ImportStub {
            return None;
        }
        let contract = self.objc_arc_registers.get(&address).copied()?;
        (ObjcArcRegister::from_symbol(&entry.raw) == Some(contract)).then_some(contract)
    }

    fn name_evidence(&self, address: u64) -> Option<String> {
        let entry = self.functions.get(&address)?;
        match entry.source {
            NameSource::VtableSlot => Some("vtable_slot".to_owned()),
            NameSource::EntryArgument => Some("entry_argument".to_owned()),
            NameSource::Identified => Some(format!(
                "libid:{}",
                self.identified.get(&address).copied().unwrap_or("unknown")
            )),
            _ => None,
        }
    }

    fn defined_name(&self, address: u64) -> Option<String> {
        self.functions
            .get(&address)
            .filter(|entry| entry.source.defines())
            .map(|entry| entry.name.to_string())
    }

    fn function_start(&self, address: u64) -> Option<(String, bool)> {
        // A function a table of the image names (a symbol, an export), or
        // one its runtime tables declare: observed, never inferred.
        let inferred = false;
        let name = match self.defined_name(address) {
            Some(name) => c_identifier(&name),
            None if self.runtime_starts.binary_search(&address).is_ok() => {
                format!("sub_{address:x}")
            }
            None => return None,
        };
        Some((name, inferred))
    }

    fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
        if !self.delay_merges.contains(&merge) || !self.delay_rows.contains(&row) {
            return None;
        }
        self.slots.get(&row).map(|entry| entry.name.to_string())
    }

    fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
        self.delay_thunks.get(&entry).copied()
    }

    fn data_slot_name(&self, slot: u64) -> Option<String> {
        self.data_slots.get(&slot).map(|name| name.to_string())
    }

    fn start(&self, address: u64) -> Option<calls::Start> {
        let Some(entry) = self.functions.get(&address) else {
            // A stub or function of another image of a dyld cache.
            return self.dyld_target(address).map(|_| calls::Start::Function);
        };
        let entry = Some(entry).filter(|entry| !entry.source.inferred())?;
        // Go's table names Go functions only (a Go method may be called
        // `cold`); the split-fragment spelling is a C compiler's.
        Some(if entry.source == NameSource::GoRuntime {
            calls::Start::Go
        } else if calls::is_split_fragment(&entry.raw) {
            calls::Start::Fragment
        } else {
            calls::Start::Function
        })
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        match *callee {
            Callee::Import {
                library,
                name: Some(name),
                ..
            } => {
                // An import use can transfer through its bound slot without
                // going through a separately indexed stub or slot entry.
                // Its library and raw name are still the observed binding.
                if self.format == "macho" {
                    objc_arc_runtime_prototype(Some(library), name)
                        .or_else(|| darwin_runtime_prototype(Some(library), name))
                        .or_else(|| self.prototype_for(Some(library), name))
                } else {
                    self.prototype_for(Some(library), name)
                }
            }
            Callee::Import { .. } => None,
            // The image's own entry point under its subsystem's documented
            // signature, and the driver entry GsDriverEntry forwards to. The
            // library-types pass asks for them as a slot at the function's
            // address (library_types::entry_query): no archived profile
            // asks that, so their callee logs keep their bytes; call
            // recovery ignores the rows (library_types::is_entry_row).
            Callee::Slot(address)
                if self
                    .entry_signature
                    .is_some_and(|(entry, _)| entry == address) =>
            {
                self.entry_signature.map(|(_, row)| Prototype {
                    parameters: 2,
                    variadic: false,
                    row,
                })
            }
            Callee::Slot(address) if self.forwarded_entry == Some(address) => Some(Prototype {
                parameters: 2,
                variadic: false,
                row: super::library_types::FORWARDED_DRIVER_ENTRY_ROW,
            }),
            // A routine a library rule identified has its library's
            // declaration: the parameter count the rule's routine declares.
            Callee::Address(address)
                if self
                    .functions
                    .get(&address)
                    .is_some_and(|entry| entry.source == NameSource::Identified) =>
            {
                self.identified
                    .get(&address)
                    .and_then(|rule| crate::libid::parameters(rule))
                    .map(|parameters| Prototype {
                        parameters,
                        variadic: false,
                        row: u32::MAX,
                    })
            }
            Callee::Address(address) => self
                .functions
                .get(&address)
                .and_then(|entry| self.library_prototype(entry)),
            Callee::Slot(slot) => self
                .slots
                .get(&slot)
                .and_then(|entry| self.library_prototype(entry)),
        }
    }

    fn returns_void(&self, callee: &Callee<'_>) -> bool {
        let entry = match *callee {
            Callee::Address(address) => self.functions.get(&address),
            Callee::Slot(slot) => self.slots.get(&slot),
            Callee::Import { .. } => None,
        };
        entry.is_some_and(|entry| {
            matches!(
                entry.source,
                NameSource::ImportStub | NameSource::ImportSlot
            ) && objc_arc_runtime_returns_void(entry.library.as_deref(), &entry.raw)
        })
    }

    fn objc_selector(&self, slot: u64) -> Option<String> {
        self.objc_selectors
            .get(&slot)
            .map(|selector| selector.to_string())
    }

    fn objc_class_ref(&self, slot: u64) -> Option<String> {
        self.objc_classes.get(&slot).map(|class| class.to_string())
    }

    fn argument_reads(&self, address: u64, convention: crate::ir::CallConvention) -> Option<u32> {
        self.reads.as_ref()?.argument_reads(address, convention)
    }

    fn body_signature(
        &self,
        address: u64,
        profile: &'static super::profile::SemanticProfile,
    ) -> Option<std::sync::Arc<super::library_types::BodySignature>> {
        self.reads.as_ref()?.body_signature(address, profile, self)
    }

    fn unread_result(
        &self,
        address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.reads.as_ref()?.unread_result(address)
    }

    fn string_at(&self, address: u64) -> Option<(String, bool)> {
        self.strings.string_at(address)
    }

    fn data_name(&self, address: u64) -> Option<String> {
        self.data.get(&address).map(|name| name.to_string())
    }

    fn constant_literals(&self) -> Option<&dyn super::literals::LiteralSource> {
        Some(self)
    }

    fn mips_gp(&self) -> Option<u64> {
        self.mips_gp
    }

    fn power_small_data(&self) -> (Option<u64>, Option<u64>) {
        self.power_small_data
    }

    fn address_name(&self, address: u64) -> Option<super::names::AddressName> {
        self.names_layer_address(address)
    }

    fn resource_note(&self, query: u64) -> Option<String> {
        let (root, binary_id) = self.resources.as_ref()?;
        self.resource_index
            .get_or_init(|| crate::pe_resource_links::index(root, binary_id))
            .as_ref()?
            .note(query)
    }
}

impl CalleeNames {
    /// What the image holds at `address` (`CalleeSource::address_name`):
    /// an import stub's import, else what the address book says.
    fn names_layer_address(&self, address: u64) -> Option<super::names::AddressName> {
        if let Some(entry) = self.functions.get(&address) {
            if entry.source == NameSource::ImportStub {
                return Some(super::names::AddressName::ImportThunk(
                    entry.name.to_string(),
                ));
            }
            // Any other name a table or the code gives the start is the
            // function-start rule's to print.
            if !entry.source.inferred() {
                return None;
            }
        }
        self.address_book.lookup(address)
    }
}

/// `[start, end)` of the `__cfstring` sections of a Mach-O image,
/// and of its loaded sections that hold no instructions (a `__TEXT`
/// section such as `__const` is data in an executable segment).
fn macho_sections(tables: CalleeTables<'_>) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let mut source = match tables {
        CalleeTables::Stored(root, snapshot) => match nav_format::open_analysis(root, snapshot) {
            Ok(nav_format::Opened::Image(source, _)) => source,
            _ => return Default::default(),
        },
        CalleeTables::Compact(bytes) => Source::from_owned(Arc::clone(bytes)),
    };
    let Ok(Some(layout)) = crate::nav_format::parse(&mut source) else {
        return Default::default();
    };
    let range = |section: &nav_format::Region| {
        let start = section.address?;
        Some((start, start.checked_add(section.file_size)?))
    };
    let loaded = || {
        layout
            .sections
            .iter()
            .filter(|section| section.loaded && section.segment.is_some())
    };
    let cf_strings = loaded()
        .filter(|section| section.name == "__cfstring")
        .filter_map(range)
        .collect();
    let data = loaded()
        .filter(|section| !section.executable && section.file_size > 0)
        .filter_map(range)
        .collect();
    (cf_strings, data)
}

impl super::literals::LiteralSource for CalleeNames {
    fn string_window(&self, address: u64, max: usize) -> Option<super::literals::StringWindow> {
        self.strings.window(address, max)
    }

    fn layer_string_window(
        &self,
        address: u64,
        max: usize,
    ) -> Option<super::literals::StringWindow> {
        let mut window = self
            .strings
            .window(address, max)
            .or_else(|| self.log_strings.window(address, max))?;
        // The tail of a longer string (`"Child returned status %d"` inside
        // `"%lu: Child returned status %d"`, which the linker shares) is a
        // string where it starts: the bytes before it back to a NUL are
        // text.
        let text = |byte: u8| matches!(byte, 0x20..=0x7e | b'\t' | b'\n' | b'\r');
        if !window.pure && !window.wide && window.previous.is_some_and(text) {
            for back in [256_u64, 64, 16] {
                let Some(start) = address.checked_sub(back) else {
                    continue;
                };
                let Some(before) = self.strings.window(start, back as usize) else {
                    continue;
                };
                if before.bytes.len() != back as usize {
                    continue;
                }
                if let Some(nul) = before.bytes.iter().rposition(|&byte| byte == 0)
                    && before.bytes[nul + 1..].iter().all(|&byte| text(byte))
                {
                    window.previous = Some(0);
                }
                break;
            }
        }
        Some(window)
    }

    fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
        if let Some(name) = self.data.get(&address).or(self.data_exports.get(&address)) {
            return Some((address, name.to_string()));
        }
        // An address inside an object whose symbol gives its size.
        let index = self
            .data_extents
            .partition_point(|&(start, _)| start <= address)
            .checked_sub(1)?;
        let (start, end) = self.data_extents[index];
        (address < end)
            .then(|| self.data.get(&start))
            .flatten()
            .map(|name| (start, name.to_string()))
    }

    fn import_pointer(&self, slot: u64) -> Option<&super::literals::ImportPointer> {
        self.import_pointers.get(&slot)
    }

    fn read_only_value(&self, address: u64, bits: u16) -> Option<u128> {
        self.constant_data.value(address, bits)
    }
}

/// Visit the executable bytes of `[start, start + length)` in windows the
/// image reads at once. Consecutive windows overlap by [`WINDOW_OVERLAP`]
/// bytes, so a pattern that short is seen whole in some window. Returns
/// false when `scanned` reached [`MAX_THUNK_SCAN_BYTES`] first.
fn scan_windows(
    image: &Image,
    start: u64,
    length: u64,
    scanned: &mut usize,
    mut visit: impl FnMut(u64, &[u8]),
) -> bool {
    let mut offset = 0_u64;
    while offset < length {
        if *scanned >= MAX_THUNK_SCAN_BYTES {
            return false;
        }
        let want = (length - offset).min(SCAN_WINDOW as u64) as usize;
        let address = start + offset;
        let Ok(bytes) = image.read_code(address, want) else {
            break;
        };
        *scanned += bytes.len();
        visit(address, &bytes);
        if bytes.len() < SCAN_WINDOW {
            break;
        }
        offset += (SCAN_WINDOW - WINDOW_OVERLAP) as u64;
    }
    true
}

/// The image base and the `(rva, size)` of data directory `index` of a
/// PE32+ image, from its optional header.
fn pe_directory(
    source: &mut crate::nav_format::Source,
    index: u64,
) -> anyhow::Result<Option<(u64, u32, u32)>> {
    let header = source.read(0, 64)?;
    let pe = u64::from(u32::from_le_bytes([
        header[60], header[61], header[62], header[63],
    ]));
    let fixed = source.read(pe + 24, 112)?;
    if u16::from_le_bytes([fixed[0], fixed[1]]) != 0x20b {
        return Ok(None);
    }
    let image_base = u64::from_le_bytes(fixed[24..32].try_into()?);
    let directories = u32::from_le_bytes(fixed[108..112].try_into()?);
    if u64::from(directories) <= index {
        return Ok(None);
    }
    let entry = source.read(pe + 24 + 112 + index * 8, 8)?;
    let rva = u32::from_le_bytes(entry[0..4].try_into()?);
    let size = u32::from_le_bytes(entry[4..8].try_into()?);
    Ok((rva != 0 && size != 0).then_some((image_base, rva, size)))
}

/// The file offset of `length` bytes at a loaded virtual address.
fn mapped_offset(layout: &crate::nav_format::Layout, address: u64, length: u64) -> Option<u64> {
    layout.sections.iter().find_map(|section| {
        let start = section.address?;
        let end = start.checked_add(section.file_size)?;
        (address >= start && address.checked_add(length)? <= end)
            .then(|| section.file_offset + (address - start))
    })
}

/// The name a PE32+ image's export directory gives the image
/// (`IMAGE_EXPORT_DIRECTORY.Name`, at offset 12), when it is a plain file
/// name of at most 255 bytes.
pub(crate) fn export_image_name(
    source: &mut crate::nav_format::Source,
    layout: &crate::nav_format::Layout,
) -> anyhow::Result<Option<String>> {
    let Some((image_base, rva, _)) = pe_directory(source, 0)? else {
        return Ok(None);
    };
    let Some(at) = mapped_offset(layout, image_base.saturating_add(u64::from(rva)), 16) else {
        return Ok(None);
    };
    let directory = source.read(at, 16)?;
    let name_rva = u32::from_le_bytes(directory[12..16].try_into()?);
    let address = image_base.saturating_add(u64::from(name_rva));
    // The longest readable prefix of up to 256 bytes.
    let Some(at) = (1..=256)
        .rev()
        .find_map(|length| mapped_offset(layout, address, length).map(|at| (at, length)))
    else {
        return Ok(None);
    };
    let bytes = source.read(at.0, at.1 as usize)?;
    let Some(end) = bytes.iter().position(|&byte| byte == 0) else {
        return Ok(None);
    };
    let name = &bytes[..end];
    Ok((!name.is_empty()
        && name
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')))
    .then(|| String::from_utf8_lossy(name).into_owned()))
}

/// The Control Flow Guard slots of a PE32+ image's load configuration
/// directory: `(slot, routine the file's slot holds, name)`. Field offsets
/// are those of `IMAGE_LOAD_CONFIG_DIRECTORY64` in `winnt.h`:
/// `GuardCFCheckFunctionPointer` at 112 and `GuardCFDispatchFunctionPointer`
/// at 120. A directory too short to hold a field does not declare it.
pub(crate) fn guard_slots(
    source: &mut crate::nav_format::Source,
    layout: &crate::nav_format::Layout,
) -> anyhow::Result<Vec<(u64, Option<u64>, &'static str)>> {
    const LOAD_CONFIG: u64 = 10;
    const FIELDS: [(usize, &str); 2] =
        [(112, "_guard_check_icall"), (120, "_guard_dispatch_icall")];
    let Some((image_base, rva, size)) = pe_directory(source, LOAD_CONFIG)? else {
        return Ok(Vec::new());
    };
    let file_offset = |address: u64, length: u64| mapped_offset(layout, address, length);
    let directory_address = image_base.saturating_add(u64::from(rva));
    let Some(at) = file_offset(directory_address, 4) else {
        return Ok(Vec::new());
    };
    // The directory's own first field is its size, which may be smaller
    // than the data directory entry says.
    let declared = source.read(at, 4)?;
    let length = u64::from(u32::from_le_bytes(declared[..4].try_into()?))
        .min(u64::from(size))
        .min(256);
    let Some(at) = file_offset(directory_address, length) else {
        return Ok(Vec::new());
    };
    let directory = source.read(at, length as usize)?;
    let mut slots = Vec::new();
    for (offset, name) in FIELDS {
        let Some(bytes) = directory.get(offset..offset + 8) else {
            continue;
        };
        let slot = u64::from_le_bytes(bytes.try_into()?);
        if slot == 0 {
            continue;
        }
        let target = match file_offset(slot, 8) {
            Some(at) => {
                let value = source.read(at, 8)?;
                Some(u64::from_le_bytes(value[..8].try_into()?)).filter(|&target| target != 0)
            }
            None => None,
        };
        slots.push((slot, target, name));
    }
    Ok(slots)
}

/// Read-only data bytes read in all when looking for vtables.
const MAX_VTABLE_DATA_BYTES: usize = 64 * 1024 * 1024;
/// Code addresses of read-only data kept as possible vtable starts.
const MAX_VTABLE_REFERENCES: usize = 1 << 21;
/// Slots read from one table.
const MAX_VTABLE_SLOTS: usize = 1024;
/// Functions named from vtable slots in all.
const MAX_VTABLE_NAMES: usize = 1 << 20;
/// Longest RTTI type name read.
const MAX_RTTI_NAME: usize = 256;

/// Every address a `lea r64, [rip + disp32]` in `bytes` (read at `base`)
/// computes: REX.W (48, or 4C for r8..r15), 8D, a ModRM byte with mod 00
/// and r/m 101. Every byte offset is tried; the caller keeps only targets
/// that pass its own checks.
pub fn rip_lea_targets(base: u64, bytes: &[u8]) -> Vec<u64> {
    let mut found = Vec::new();
    for at in 0..bytes.len().saturating_sub(6) {
        if bytes[at] & 0xfb != 0x48 || bytes[at + 1] != 0x8d || bytes[at + 2] & 0xc7 != 0x05 {
            continue;
        }
        let displacement =
            i32::from_le_bytes([bytes[at + 3], bytes[at + 4], bytes[at + 5], bytes[at + 6]]);
        found.push(
            base.wrapping_add(at as u64)
                .wrapping_add(7)
                .wrapping_add_signed(i64::from(displacement)),
        );
    }
    found
}

/// The read-only data of an image, by address.
pub struct ReadOnlyData {
    /// `(address, bytes)` ascending and disjoint.
    pub blocks: Vec<(u64, Vec<u8>)>,
}

impl ReadOnlyData {
    fn bytes(&self, address: u64, length: usize) -> Option<&[u8]> {
        let position = self
            .blocks
            .partition_point(|(start, _)| *start <= address)
            .checked_sub(1)?;
        let (start, bytes) = &self.blocks[position];
        let at = usize::try_from(address - start).ok()?;
        bytes.get(at..at.checked_add(length)?)
    }

    fn u64(&self, address: u64) -> Option<u64> {
        Some(u64::from_le_bytes(self.bytes(address, 8)?.try_into().ok()?))
    }

    fn u32(&self, address: u64) -> Option<u32> {
        Some(u32::from_le_bytes(self.bytes(address, 4)?.try_into().ok()?))
    }

    fn contains(&self, address: u64) -> bool {
        self.bytes(address, 1).is_some()
    }
}

/// The class an MSVC x64 RTTI complete object locator names, when the
/// table at `table` is preceded by a pointer to one: the locator's
/// signature is 1 and its self RVA is its own RVA, and its type
/// descriptor's decorated name is a plain class or struct name
/// (`.?AVName@Namespace@@`). `None` for anything else.
pub fn rtti_class(data: &ReadOnlyData, image_base: u64, table: u64) -> Option<String> {
    let locator = data.u64(table.checked_sub(8)?)?;
    let signature = data.u32(locator)?;
    let self_rva = data.u32(locator.checked_add(20)?)?;
    if signature != 1 || image_base.checked_add(u64::from(self_rva))? != locator {
        return None;
    }
    let descriptor = image_base.checked_add(u64::from(data.u32(locator.checked_add(12)?)?))?;
    let name_at = descriptor.checked_add(16)?;
    let mut name = Vec::new();
    for offset in 0..MAX_RTTI_NAME as u64 {
        match *data.bytes(name_at.checked_add(offset)?, 1)?.first()? {
            0 => break,
            byte => name.push(byte),
        }
    }
    let name = std::str::from_utf8(&name).ok()?;
    let body = name
        .strip_prefix(".?AV")
        .or_else(|| name.strip_prefix(".?AU"))?
        .strip_suffix("@@")?;
    let parts: Vec<&str> = body.split('@').collect();
    let identifier = |part: &&str| {
        part.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    };
    if parts.is_empty() || !parts.iter().all(identifier) {
        return None;
    }
    Some(parts.into_iter().rev().collect::<Vec<_>>().join("::"))
}

/// Functions held by PE vtables, and the name each is given.
///
/// A vtable is taken to start at an address of read-only data that code
/// computes with a RIP-relative `lea` (observed: the instruction and the
/// table's bytes) and whose first two pointer-sized entries point into
/// executable code. Its slots run to the first entry that does not point
/// into code or to the next address code computes. That such a table is a
/// vtable is inferred: compilers store these addresses into an object's
/// first field, which this does not check.
///
/// A function in several tables takes the name of the lowest table that
/// holds it: `<Class>::vfunc_<slot>` when an RTTI locator names the class
/// (see [`rtti_class`]) and no other function would print the same name (a
/// class has one table per base it shares an object with, each numbered
/// from slot 0), `vtable_<table address>::vfunc_<slot>` otherwise.
pub fn find_vtables(
    data: &ReadOnlyData,
    executable: &[(u64, u64)],
    references: &std::collections::BTreeSet<u64>,
    image_base: Option<u64>,
) -> Vec<(u64, String)> {
    // Ascending and merged, so a lookup is a binary search whatever the
    // number of executable sections.
    let mut ranges: Vec<(u64, u64)> = executable
        .iter()
        .copied()
        .filter(|(start, end)| start < end)
        .collect();
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    let code = |address: u64| {
        let position = merged.partition_point(|&(start, _)| start <= address);
        position > 0 && address < merged[position - 1].1
    };
    // Function -> (table, slot, RTTI class of the table).
    let mut held: HashMap<u64, (u64, usize, Option<Rc<str>>)> = HashMap::new();
    let mut order = Vec::new();
    for &table in references {
        if table % 8 != 0 || !data.contains(table) {
            continue;
        }
        let mut functions = Vec::new();
        for slot in 0..MAX_VTABLE_SLOTS as u64 {
            let Some(at) = table.checked_add(8 * slot) else {
                break;
            };
            if slot > 0 && references.contains(&at) {
                break;
            }
            match data.u64(at) {
                Some(function) if code(function) => functions.push(function),
                _ => break,
            }
        }
        if functions.len() < 2 {
            continue;
        }
        let class: Option<Rc<str>> = image_base
            .and_then(|base| rtti_class(data, base, table))
            .map(Rc::from);
        for (slot, function) in functions.into_iter().enumerate() {
            if held.len() >= MAX_VTABLE_NAMES {
                break;
            }
            held.entry(function).or_insert_with(|| {
                order.push(function);
                (table, slot, class.clone())
            });
        }
    }
    // A class has a table per base it shares an object with, each numbered
    // from slot 0: a class name is kept only where it names one function,
    // so two callees never print the same name.
    let mut uses: HashMap<String, usize> = HashMap::new();
    let rtti = |class: &str, slot: usize| format!("{class}::vfunc_{slot}");
    for (_, slot, class) in held.values() {
        if let Some(class) = class {
            *uses.entry(rtti(class, *slot)).or_default() += 1;
        }
    }
    order
        .into_iter()
        .filter_map(|function| {
            let (table, slot, class) = held.remove(&function)?;
            let name = class
                .map(|class| rtti(&class, slot))
                .filter(|name| uses.get(name) == Some(&1))
                .unwrap_or_else(|| format!("vtable_{table:x}::vfunc_{slot}"));
            Some((function, name))
        })
        .collect()
}

/// [`find_vtables`] over an image: its RIP-relative `lea` targets and its
/// readable, non-writable, non-executable file-backed segments. The flag
/// is false when a scan bound cut the search.
pub fn vtable_slots(image: &Image, image_base: Option<u64>) -> (Vec<(u64, String)>, bool) {
    let executable: Vec<(u64, u64)> = image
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
    let mut complete = true;
    let mut data = ReadOnlyData { blocks: Vec::new() };
    let mut read = 0_usize;
    for (index, segment) in image.info.segments.iter().enumerate() {
        // Resources, relocations and unwind data hold no code pointers.
        if !segment.readable
            || segment.writable
            || segment.executable
            || matches!(segment.name.as_deref(), Some(".rsrc" | ".reloc" | ".pdata"))
        {
            continue;
        }
        let backed = segment.file_size.min(segment.memory_size);
        let mut bytes = Vec::new();
        let mut delta = 0_u64;
        while delta < backed {
            if read >= MAX_VTABLE_DATA_BYTES {
                complete = false;
                break;
            }
            let Ok(chunk) = image.read_data_chunk(index, delta, SCAN_WINDOW) else {
                break;
            };
            if chunk.is_empty() {
                break;
            }
            read += chunk.len();
            delta += chunk.len() as u64;
            bytes.extend_from_slice(&chunk);
        }
        if !bytes.is_empty() {
            data.blocks.push((segment.address, bytes));
        }
    }
    data.blocks.sort_by_key(|(address, _)| *address);
    let mut references = std::collections::BTreeSet::new();
    let mut scanned = 0_usize;
    for &(start, end) in &executable {
        let length = end - start;
        let finished = scan_windows(image, start, length, &mut scanned, |address, bytes| {
            for target in rip_lea_targets(address, bytes) {
                if references.len() < MAX_VTABLE_REFERENCES && data.contains(target) {
                    references.insert(target);
                }
            }
        });
        if !finished || references.len() >= MAX_VTABLE_REFERENCES {
            complete = false;
            break;
        }
    }
    (
        find_vtables(&data, &executable, &references, image_base),
        complete,
    )
}

/// The file offset of the delay import descriptor that the MSVC tail-merge
/// routine at `address` hands to the delay-load helper, when its code has
/// that routine's shape: on one straight path, rdx is set from rax (the
/// row) and rcx to the descriptor's address before the one direct call,
/// rax is not written after it, and the path ends `jmp rax`.
fn tail_merge_descriptor(image: &Image, address: u64) -> Option<u64> {
    use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, OpKind, Register};
    const MAX_INSTRUCTIONS: usize = 48;
    let bytes = image.read_code(address, 256).ok()?;
    let mut decoder = Decoder::with_ip(64, &bytes, address, DecoderOptions::NONE);
    let (mut row, mut descriptor, mut called) = (false, None, false);
    for _ in 0..MAX_INSTRUCTIONS {
        if !decoder.can_decode() {
            return None;
        }
        let instruction = decoder.decode();
        if instruction.is_invalid() {
            return None;
        }
        match instruction.flow_control() {
            FlowControl::Next => {
                let destination = instruction.op0_register().full_register();
                let writes_register =
                    instruction.op0_kind() == OpKind::Register && instruction.op_count() > 1;
                if called {
                    if writes_register
                        && destination == Register::RAX
                        && !matches!(instruction.code(), Code::Cmp_rm64_r64 | Code::Test_rm64_r64)
                    {
                        return None;
                    }
                    continue;
                }
                if instruction.code() == Code::Mov_r64_rm64
                    && destination == Register::RDX
                    && instruction.op1_kind() == OpKind::Register
                    && instruction.op1_register() == Register::RAX
                {
                    row = true;
                } else if instruction.code() == Code::Lea_r64_m
                    && destination == Register::RCX
                    && instruction.is_ip_rel_memory_operand()
                {
                    descriptor = image.pe_file_offset(instruction.ip_rel_memory_address());
                } else if writes_register
                    && matches!(destination, Register::RAX | Register::RCX | Register::RDX)
                    && instruction.code() != Code::Cmp_rm64_r64
                {
                    return None;
                }
            }
            FlowControl::Call
                if !called && row && instruction.op0_kind() == OpKind::NearBranch64 =>
            {
                called = true;
            }
            FlowControl::IndirectBranch
                if called
                    && instruction.code() == Code::Jmp_rm64
                    && instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register() == Register::RAX =>
            {
                return descriptor;
            }
            // A jump on the path (MSVC's `jmp` to the final `jmp rax`).
            FlowControl::UnconditionalBranch if instruction.op0_kind() == OpKind::NearBranch64 => {
                let target = instruction.near_branch_target();
                let offset = usize::try_from(target.checked_sub(address)?).ok()?;
                if offset >= bytes.len() {
                    return None;
                }
                decoder.set_position(offset).ok()?;
                decoder.set_ip(target);
            }
            _ => return None,
        }
    }
    None
}

/// `(entry, slot)` of every x86-64 stub in `bytes` (read at `base`) whose
/// jump is `jmp [rip+disp32]`. A `bnd` prefix (F2) and an `endbr64`
/// (F3 0F 1E FA) may come first: each address a call can enter the stub
/// at is listed.
pub fn x86_stub_entries(base: u64, bytes: &[u8]) -> Vec<(u64, u64)> {
    let mut found = Vec::new();
    for at in 0..bytes.len().saturating_sub(5) {
        if bytes[at] != 0xff || bytes[at + 1] != 0x25 {
            continue;
        }
        let displacement =
            i32::from_le_bytes([bytes[at + 2], bytes[at + 3], bytes[at + 4], bytes[at + 5]]);
        let here = base + at as u64;
        let slot = here
            .wrapping_add(6)
            .wrapping_add_signed(i64::from(displacement));
        found.push((here, slot));
        let mut entry = at;
        if entry >= 1 && bytes[entry - 1] == 0xf2 {
            entry -= 1;
            found.push((base + entry as u64, slot));
        }
        if entry >= 4 && bytes[entry - 4..entry] == [0xf3, 0x0f, 0x1e, 0xfa] {
            found.push((base + entry as u64 - 4, slot));
        }
    }
    found
}

/// `(entry, slot)` of every AArch64 PLT stub in `bytes` (read at `base`, a
/// multiple of four): an optional `bti c`, `adrp x16, page`,
/// `ldr x17, [x16, #offset]`, and `br x17` within the next two words.
pub fn aarch64_stub_entries(base: u64, bytes: &[u8]) -> Vec<(u64, u64)> {
    let word = |index: usize| {
        bytes
            .get(index * 4..index * 4 + 4)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    };
    let mut found = Vec::new();
    for index in 0..bytes.len() / 4 {
        let (Some(adrp), Some(load)) = (word(index), word(index + 1)) else {
            break;
        };
        if adrp & 0x9f00_001f != 0x9000_0010 || load & 0xffc0_03ff != 0xf940_0211 {
            continue;
        }
        if !(index + 2..index + 4).any(|next| word(next) == Some(0xd61f_0220)) {
            continue;
        }
        let here = base + 4 * index as u64;
        let immediate = (((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3);
        let page = ((i64::from(immediate) << 43) >> 43) << 12;
        let slot = (here & !0xfff)
            .wrapping_add_signed(page)
            .wrapping_add(u64::from((load >> 10) & 0xfff) * 8);
        found.push((here, slot));
        if index > 0 && word(index - 1) == Some(0xd503_245f) {
            found.push((here - 4, slot));
        }
    }
    found
}

/// The exact arm64e __auth_stubs form using the fixup slot as the modifier.
fn objc_arc_auth_stub_slot(address: u64, bytes: &[u8]) -> Option<u64> {
    let bytes: &[u8; 16] = bytes.try_into().ok()?;
    let word =
        |index: usize| u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
    let adrp = word(0);
    let add = word(1);
    if !address.is_multiple_of(4)
        || adrp & 0x9f00_001f != 0x9000_0011
        || add & 0xffc0_03ff != 0x9100_0231
        || word(2) != 0xf940_0230
        || word(3) != 0xd71f_0a11
    {
        return None;
    }
    let immediate = (((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3);
    let pages = i64::from(((immediate << 11) as i32) >> 11);
    (address & !0xfff)
        .checked_add_signed(pages << 12)?
        .checked_add(u64::from((add >> 10) & 0xfff))
        .filter(|slot| slot.is_multiple_of(8))
}

/// Authenticated stubs were historically named by their indirect-symbol
/// row. Keep that name and attach a library only when the decoded pointer
/// slot agrees exactly; a conflicting row is not a trusted import contract.
fn authenticated_stub_contract(
    table_name: &str,
    slot: u64,
    named: &HashMap<u64, (String, Option<String>)>,
) -> Option<(String, Option<String>)> {
    let (slot_name, library) = named.get(&slot)?;
    (slot_name == table_name).then(|| (table_name.to_owned(), library.clone()))
}

fn verified_objc_arc_stub(image: &Image, address: u64, raw: &str) -> Option<ObjcArcRegister> {
    use crate::macho_fixups::{FixupSource, FixupStatus, FixupTarget, PacKey, PointerAuth};

    let contract = ObjcArcRegister::from_symbol(raw)?;
    const LIBOBJC: &str = "/usr/lib/libobjc.A.dylib";
    if image.info.encryption.is_some() || !image.is_executable_address(address) {
        return None;
    }
    let slot = objc_arc_auth_stub_slot(address, &image.read_code(address, 16).ok()?)?;
    let declared = image.import_slots().get(&slot)?;
    if declared.name.as_ref()?.0 != raw || *declared.library.as_ref()?.0 != *LIBOBJC {
        return None;
    }
    let table = image.macho_fixups()?;
    if table.status != FixupStatus::Complete || table.source != Some(FixupSource::ChainedFixups) {
        return None;
    }
    let binding = table.at(slot)?;
    let FixupTarget::Bind { import, addend: 0 } = binding.target else {
        return None;
    };
    let import = table.import(import)?;
    (binding.width == 8
        && binding.auth
            == Some(PointerAuth {
                key: PacKey::Ia,
                diversity: 0,
                address_diversity: true,
            })
        && import.library.as_deref() == Some(LIBOBJC)
        && import.name.as_deref() == Some(raw)
        && import.library_ordinal > 0
        && import.addend == 0
        && !import.weak)
        .then_some(contract)
}

struct Builder {
    format: String,
    /// (address, source, raw name, library) of every function name found.
    candidates: Vec<(u64, NameSource, String, Option<String>)>,
    slots: Vec<(u64, String, Option<String>)>,
    objc_arc_registers: HashMap<u64, ObjcArcRegister>,
    darwin_stack_checks: BTreeSet<u64>,
    /// PE exports with an ordinal and no name, until the image's own name
    /// is read.
    ordinal_exports: Vec<(u64, u32)>,
    /// The PE image base, when the PE headers were read.
    image_base: Option<u64>,
    partial: bool,
    warnings: Vec<String>,
    /// Data objects the symbol tables name: `(address, raw name)`.
    data: Vec<(u64, String)>,
    /// Import slots bound to data objects: `(slot, raw name)`.
    data_slots: Vec<(u64, String)>,
    /// `(start, size)` of the data objects of `data` whose symbol gives a size.
    data_sizes: Vec<(u64, u64)>,
    /// PE exports at non-executable addresses: `(address, raw name)`.
    export_data: Vec<(u64, String)>,
    /// Routines `crate::libid` identified, with the rule.
    identified: Vec<(u64, &'static str)>,
    /// Delay-load tail-merge routines.
    delay_merges: Vec<u64>,
    /// Delay-load import slots and their descriptor's file offset.
    delay_slots: HashMap<u64, u64>,
    /// Decoded delay-load thunks: (entry, (tail merge, row)).
    delay_thunks: Vec<(u64, (u64, u64))>,
    guard_dispatch_starts: BTreeSet<u64>,
    guard_dispatch_slots: BTreeSet<u64>,
    pe32_thunks: Vec<(u64, calls::Pe32ImportThunk)>,
    /// Recognised Microsoft x64 run-time routines, by address.
    msvc_x64_helpers: Vec<(u64, calls::MsvcX64Helper)>,
}

#[derive(Clone, Copy)]
enum CalleeTables<'a> {
    Stored(&'a Path, &'a Path),
    Compact(&'a Arc<[u8]>),
}

impl Builder {
    /// The bytes of the read-only string sections (see [`StringSections`]),
    /// at most [`MAX_STRING_SECTION_BYTES`] in all. Go binaries are left
    /// out by the caller: Go strings carry a length and no terminating NUL.
    /// With `capture`, a reader of the whole file the layout describes, the
    /// same sections are listed and their bytes are left in the capture.
    /// The image's read-only string sections; with `log`, its log-format
    /// string sections instead (Mach-O `__oslogstring`, strings only).
    fn string_sections(
        &mut self,
        tables: CalleeTables<'_>,
        capture: Option<CaptureReader>,
        log: bool,
    ) -> StringSections {
        let mut source = match tables {
            CalleeTables::Stored(root, snapshot) => match nav_format::open_analysis(root, snapshot)
            {
                Ok(nav_format::Opened::Image(source, _)) => source,
                _ => return StringSections::default(),
            },
            CalleeTables::Compact(bytes) => Source::from_owned(Arc::clone(bytes)),
        };
        let Ok(Some(layout)) = crate::nav_format::parse(&mut source) else {
            return StringSections::default();
        };
        let format = self.format.clone();
        let wanted = |name: &str| match format.as_str() {
            "macho" if log => name == "__oslogstring",
            _ if log => false,
            // A relocatable object keeps its merged-string sections apart
            // (`.rodata.str1.1`, `.rodata.str1.8`), and its layout keeps
            // their names.
            "elf" => {
                name == ".rodata"
                    || name
                        .strip_prefix(".rodata.")
                        .is_some_and(|rest| rest.starts_with("str") || rest.contains(".str"))
            }
            "macho" => name == "__cstring",
            "pe" => name == ".rdata",
            _ => false,
        };
        // A layout of a slice of the file has offsets the capture does not.
        let capture = capture.filter(|capture| source.base == 0 && source.size == capture.len());
        // Sections that hold strings only (`literals`).
        let only_strings = |name: &str| match format.as_str() {
            _ if log => true,
            "elf" => name
                .strip_prefix(".rodata.")
                .is_some_and(|rest| rest.starts_with("str") || rest.contains(".str")),
            "macho" => name == "__cstring",
            _ => false,
        };
        let mut blocks = Vec::new();
        let mut captured = Vec::new();
        let mut pure = Vec::new();
        let mut kept = 0_usize;
        for section in &layout.sections {
            let Some(address) = section.address else {
                continue;
            };
            if !wanted(&section.name) || section.executable || section.writable {
                continue;
            }
            if only_strings(&section.name) {
                pure.push((address, address.saturating_add(section.file_size)));
            }
            let length = usize::try_from(section.file_size)
                .unwrap_or(usize::MAX)
                .min(MAX_STRING_SECTION_BYTES - kept);
            if length == 0 {
                self.warn(format!(
                    "only the first {MAX_STRING_SECTION_BYTES} bytes of string sections were read"
                ));
                break;
            }
            if capture.is_some() {
                // What `Source::read` accepts: a range inside the image.
                if section
                    .file_offset
                    .checked_add(length as u64)
                    .is_some_and(|end| end <= source.size)
                {
                    kept += length;
                    captured.push((address, section.file_offset, length));
                }
                continue;
            }
            let Ok(bytes) = source.read(section.file_offset, length) else {
                continue;
            };
            kept += bytes.len();
            blocks.push((address, bytes));
        }
        blocks.sort_by_key(|(address, _)| *address);
        captured.sort_by_key(|(address, ..)| *address);
        StringSections {
            blocks,
            wide: format == "pe",
            captured,
            capture,
            pure,
        }
    }

    /// Name every function a PE vtable slot holds (see [`vtable_slots`]),
    /// below every table-read name.
    fn pe_vtables(&mut self, image: &Image) {
        if image.info.architecture != "x86_64" {
            return;
        }
        let (slots, complete) = vtable_slots(image, self.image_base);
        if !complete {
            self.warn(format!(
                "vtables were looked for within the first {MAX_THUNK_SCAN_BYTES} code bytes and \
                 {MAX_VTABLE_DATA_BYTES} read-only data bytes only"
            ));
        }
        for (function, name) in slots {
            self.candidates
                .push((function, NameSource::VtableSlot, name, None));
        }
    }

    /// Function names and selector references from Objective-C metadata.
    /// Symbol-table names keep precedence over these.
    #[allow(clippy::type_complexity)]
    fn objc(&mut self, image: &Image) -> (HashMap<u64, Box<str>>, HashMap<u64, Box<str>>) {
        if self.format != "macho" {
            return Default::default();
        }
        match crate::macho_meta_query::read_image(image) {
            Ok(Some(md)) => {
                for (address, name, _) in md.named_functions() {
                    self.candidates
                        .push((address, NameSource::ObjcMetadata, name, None));
                }
                let mut classes: HashMap<u64, Box<str>> = md
                    .objc
                    .classrefs
                    .iter()
                    .chain(&md.objc.superrefs)
                    .filter_map(|row| Some((row.slot, row.target.name()?.into())))
                    .collect();
                // The Objective-C message twins (`objc_messages`) also ask
                // these two maps about code addresses, which no selector or
                // class reference slot shares: the method an IMP implements
                // (`-[Class selector]`, by the class map) and the selector a
                // `objc_msgSend$selector` stub carries (by the selector map).
                // Earlier profiles ask only about loaded slots.
                for (address, name) in objc_method_names(&md.objc) {
                    classes.entry(address).or_insert(name.into_boxed_str());
                }
                let mut selectors: HashMap<u64, Box<str>> = md
                    .objc
                    .selrefs
                    .iter()
                    .map(|(slot, selector)| (*slot, selector.clone().into_boxed_str()))
                    .collect();
                for stub in &md.objc.stubs {
                    if let Some(selector) = &stub.selector {
                        selectors
                            .entry(stub.address)
                            .or_insert(selector.clone().into_boxed_str());
                    }
                }
                (selectors, classes)
            }
            Ok(None) => Default::default(),
            Err(error) => {
                self.warn(format!("Objective-C metadata was not read: {error}"));
                Default::default()
            }
        }
    }
}

/// The IMP of every method of the image's classes and categories, with the
/// method's runtime name (`-[Class selector]`, `+[Class(Category) selector]`).
fn objc_method_names(objc: &crate::objc::ObjcMetadata) -> Vec<(u64, String)> {
    let mut out = Vec::new();
    let mut push = |class: &str, category: Option<&str>, group: &crate::objc::MethodGroup| {
        for (class_method, list) in [(false, &group.instance), (true, &group.class)] {
            for method in list {
                if let Some(imp) = method.imp {
                    out.push((
                        imp,
                        crate::objc::method_name(class, category, class_method, &method.selector),
                    ));
                }
            }
        }
    };
    for class in &objc.classes {
        if let Some(name) = class.name.as_deref() {
            push(name, None, &class.methods);
        }
    }
    for category in &objc.categories {
        if let Some(name) = category.class.name() {
            push(name, category.name.as_deref(), &category.methods);
        }
    }
    out
}

impl Builder {
    fn warn(&mut self, message: String) {
        self.partial = true;
        if self.warnings.len() < 16 {
            self.warnings.push(message);
        }
    }

    fn go(&mut self, image: &Image) {
        let Some(go) = image.go_call_index() else {
            return;
        };
        for function in &go.table.entries {
            if let Some(name) = function.name.as_ref().filter(|name| !name.is_empty()) {
                self.candidates
                    .push((function.address, NameSource::GoRuntime, name.clone(), None));
            }
        }
    }

    fn pe(&mut self, image: &Image) {
        match image.pe_discovery_exports(MAX_EXPORTS) {
            Ok((base, page)) => {
                self.image_base = Some(base);
                if page.next_offset.is_some() {
                    self.warn(format!("only the first {MAX_EXPORTS} PE exports were read"));
                }
                for export in page.records {
                    let Some(address) = base.checked_add(u64::from(export.target_rva)) else {
                        continue;
                    };
                    match export.name.filter(|name| !name.text.is_empty()) {
                        Some(name) => {
                            if !image.is_executable_address(address)
                                && self.export_data.len() < MAX_DATA_SYMBOLS
                            {
                                self.export_data.push((address, name.text.clone()));
                            }
                            self.candidates
                                .push((address, NameSource::Export, name.text, None));
                        }
                        None => self.ordinal_exports.push((address, export.ordinal)),
                    }
                }
            }
            Err(error) => self.warn(format!("PE exports were not read: {error:#}")),
        }
        let imports = match image.pe_import_index() {
            Ok(Some(imports)) => imports,
            Ok(None) => return,
            Err(error) => {
                self.warn(format!("PE imports were not read: {error}"));
                return;
            }
        };
        for (&slot, target) in imports {
            let name = match (&target.name, target.ordinal) {
                (Some(name), _) if !name.text.is_empty() => name.text.clone(),
                (_, Some(ordinal)) => {
                    let library = target
                        .library
                        .text
                        .rsplit_once('.')
                        .map_or(target.library.text.as_str(), |(stem, _)| stem);
                    format!("{library}_ordinal_{ordinal}")
                }
                _ => continue,
            };
            if target.table == crate::pe_metadata::PeImportTable::DelayLoad {
                self.delay_slots.insert(slot, target.descriptor_file_offset);
            }
            self.slots
                .push((slot, name.clone(), Some(target.library.text.clone())));
        }
    }

    /// Run-time routines `crate::libid` identifies from their code, below
    /// every table-read name. The rules resolve calls through the slots and
    /// stubs read so far.
    fn library_routines(&mut self, image: &Image) {
        if image.info.architecture != "x86_64" {
            return;
        }
        let slots: HashMap<u64, String> = self
            .slots
            .iter()
            .map(|(slot, name, _)| (*slot, name.clone()))
            .collect();
        let mut functions: HashMap<u64, String> = HashMap::new();
        let mut named_elsewise = std::collections::HashSet::new();
        let mut thunks = std::collections::HashSet::new();
        for (address, source, name, _) in &self.candidates {
            if !source.inferred() {
                functions.entry(*address).or_insert_with(|| name.clone());
                if *source == NameSource::JumpThunk {
                    thunks.insert(*address);
                } else {
                    named_elsewise.insert(*address);
                }
            }
        }
        thunks.retain(|address| !named_elsewise.contains(address));
        let tables = crate::libid::Tables {
            slots: &slots,
            functions: &functions,
            thunks: &thunks,
        };
        for found in crate::libid::identify(image, image.function_extents(), &tables) {
            self.identified.push((found.address, found.rule));
            self.candidates
                .push((found.address, NameSource::Identified, found.name, None));
        }
    }

    /// MSVC delay-load thunks. The linker emits, for each delay-loaded
    /// import, `lea rax, [__imp_X]; jmp __tailMerge_<dll>` (48 8D 05 rel32,
    /// E9 rel32), and per module a tail-merge routine that saves the
    /// argument registers, calls the delay-load helper with the module's
    /// descriptor in rcx and the row in rdx, restores them and jumps to
    /// what the helper returns: the import, which it also stores in the
    /// row (`delayimp.h`, `__delayLoadHelper2`). A call to the thunk is a
    /// call to the import. The thunk is named by the row's import, as an
    /// import stub is, once the routine it jumps to is decoded as that
    /// module's tail merge.
    fn pe_delay_thunks(&mut self, image: &Image) {
        if image.info.architecture != "x86_64" || self.delay_slots.is_empty() {
            return;
        }
        let named: HashMap<u64, (String, Option<String>)> = self
            .slots
            .iter()
            .filter(|(slot, _, _)| self.delay_slots.contains_key(slot))
            .map(|(slot, name, library)| (*slot, (name.clone(), library.clone())))
            .collect();
        let ranges: Vec<(u64, u64)> = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.executable)
            .map(|segment| (segment.address, segment.file_size.min(segment.memory_size)))
            .collect();
        let mut scanned = 0_usize;
        // (thunk, row, tail merge)
        let mut thunks: Vec<(u64, u64, u64)> = Vec::new();
        for &(start, length) in &ranges {
            let complete = scan_windows(image, start, length, &mut scanned, |address, bytes| {
                for at in 0..bytes.len().saturating_sub(11) {
                    if bytes[at..at + 3] != [0x48, 0x8d, 0x05] || bytes[at + 7] != 0xe9 {
                        continue;
                    }
                    let lea = i32::from_le_bytes([
                        bytes[at + 3],
                        bytes[at + 4],
                        bytes[at + 5],
                        bytes[at + 6],
                    ]);
                    let jump = i32::from_le_bytes([
                        bytes[at + 8],
                        bytes[at + 9],
                        bytes[at + 10],
                        bytes[at + 11],
                    ]);
                    let here = address + at as u64;
                    let row = here.wrapping_add(7).wrapping_add_signed(i64::from(lea));
                    let merge = here.wrapping_add(12).wrapping_add_signed(i64::from(jump));
                    if named.contains_key(&row) {
                        thunks.push((here, row, merge));
                    }
                }
            });
            if !complete {
                self.warn(format!(
                    "delay-load thunks were looked for in the first {MAX_THUNK_SCAN_BYTES} \
                     executable bytes only"
                ));
                break;
            }
        }
        let mut merges: HashMap<u64, Option<u64>> = HashMap::new();
        for (thunk, row, merge) in thunks {
            let descriptor = merges
                .entry(merge)
                .or_insert_with(|| tail_merge_descriptor(image, merge));
            if *descriptor != self.delay_slots.get(&row).copied() {
                continue;
            }
            if let Some((name, library)) = named.get(&row) {
                self.delay_thunks.push((thunk, (merge, row)));
                self.candidates.push((
                    thunk,
                    NameSource::ImportStub,
                    name.clone(),
                    library.clone(),
                ));
            }
        }
        self.delay_merges = merges
            .into_iter()
            .filter_map(|(merge, descriptor)| descriptor.map(|_| merge))
            .collect();
        self.delay_merges.sort_unstable();
    }

    /// PE32 i386 import thunks: `jmp dword ptr [slot]` (FF 25 and the
    /// slot's absolute address) through a slot of the image's 4-byte import
    /// address table, ordinary or delay-load. They are kept apart from the
    /// names every profile reads: only semantic row 84 asks for them
    /// (`CalleeSource::pe32_import_thunk`), so the tables of earlier rows,
    /// and their warnings, stay as they were.
    /// Routines of the Microsoft x64 C runtime that a PE x86-64 image holds
    /// without a name, recognised from code alone:
    ///
    /// - the stack probe (`__chkstk`), wherever its whole body stands in an
    ///   executable segment (`crate::libid::is_msvc_x64_stack_probe`);
    /// - the stack-cookie language handlers the exception directory
    ///   declares (`UNWIND_INFO` with a handler), each identified by its
    ///   code as a handler that hands the establisher frame, the
    ///   dispatcher context and its cookie record to one routine
    ///   (`__GSHandlerCheckCommon`) that ends in a jump to the comparison
    ///   of RCX with a writable global whose mismatch ends the process
    ///   (`__security_check_cookie`); see `image::pe_eh::handler_kind`.
    ///
    /// An address two rules name differently is left out, and so is a
    /// stack-cookie routine a table already names as a function: the
    /// table's name stands. The probe is kept under a table's name too
    /// (ntdll.dll exports its own `__chkstk`): what it is follows from its
    /// body, whatever it is called. They are kept apart from the names
    /// every profile reads: only the use-types layer asks for them.
    fn msvc_x64_helpers(&mut self, image: &Image) {
        if image.info.architecture != "x86_64" {
            return;
        }
        let mut found: BTreeMap<u64, Option<calls::MsvcX64Helper>> = BTreeMap::new();
        let mut add = |address: u64, helper: calls::MsvcX64Helper| {
            found
                .entry(address)
                .and_modify(|known| {
                    if *known != Some(helper) {
                        *known = None;
                    }
                })
                .or_insert(Some(helper));
        };
        for address in crate::libid::msvc_x64_stack_probes(image) {
            add(address, calls::MsvcX64Helper::StackProbe);
        }
        for (address, routine) in image.pe_x64_gs_routines() {
            let helper = match routine {
                crate::image::GsRoutine::Handler(name) => {
                    match calls::MsvcX64Helper::handler_named(name) {
                        Some(helper) => helper,
                        None => continue,
                    }
                }
                crate::image::GsRoutine::Common => calls::MsvcX64Helper::GsHandlerCheckCommon,
                crate::image::GsRoutine::Check => calls::MsvcX64Helper::CookieCheck,
            };
            add(address, helper);
        }
        // A function a table of the image names keeps that name; the
        // probe's contract holds under any name.
        let named: std::collections::HashSet<u64> = self
            .candidates
            .iter()
            .filter(|(_, source, _, _)| !source.inferred())
            .map(|(address, _, _, _)| *address)
            .collect();
        self.msvc_x64_helpers = found
            .into_iter()
            .filter_map(|(address, helper)| Some((address, helper?)))
            .filter(|(address, helper)| {
                *helper == calls::MsvcX64Helper::StackProbe || !named.contains(address)
            })
            .collect();
    }

    fn pe32_thunks(&mut self, image: &Image) {
        if image.info.architecture != "i386" {
            return;
        }
        let Ok(Some(imports)) = image.read_pe32_import_index() else {
            return;
        };
        let ranges: Vec<(u64, u64)> = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.executable)
            .map(|segment| (segment.address, segment.file_size.min(segment.memory_size)))
            .collect();
        let mut scanned = 0_usize;
        let mut thunks: HashMap<u64, u64> = HashMap::new();
        for &(start, length) in &ranges {
            let complete = scan_windows(image, start, length, &mut scanned, |address, bytes| {
                for at in 0..bytes.len().saturating_sub(5) {
                    if bytes[at] != 0xff || bytes[at + 1] != 0x25 {
                        continue;
                    }
                    let slot = u64::from(u32::from_le_bytes([
                        bytes[at + 2],
                        bytes[at + 3],
                        bytes[at + 4],
                        bytes[at + 5],
                    ]));
                    if imports.contains_key(&slot) {
                        thunks.insert(address + at as u64, slot);
                    }
                }
            });
            if !complete {
                break;
            }
        }
        let mut thunks: Vec<(u64, u64)> = thunks.into_iter().collect();
        thunks.sort_unstable();
        for (thunk, slot) in thunks {
            let Some(target) = imports.get(&slot) else {
                continue;
            };
            self.pe32_thunks.push((
                thunk,
                calls::Pe32ImportThunk {
                    slot,
                    library: target.library.text.clone(),
                    name: target
                        .name
                        .as_ref()
                        .map(|name| name.text.clone())
                        .filter(|name| !name.is_empty()),
                    ordinal: target.ordinal,
                },
            ));
        }
    }

    /// PE import thunks: `jmp [rip+disp32]` (FF 25), optionally with REX.W
    /// (48), through a named slot; then `jmp rel32` (E9) straight to such a
    /// thunk, as the function override thunks of `.fothk` are.
    fn pe_thunks(&mut self, image: &Image) {
        let named: HashMap<u64, (String, Option<String>)> = self
            .slots
            .iter()
            .map(|(slot, name, library)| (*slot, (name.clone(), library.clone())))
            .collect();
        if image.info.architecture != "x86_64" || named.is_empty() {
            return;
        }
        let ranges: Vec<(u64, u64)> = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.executable)
            .map(|segment| (segment.address, segment.file_size.min(segment.memory_size)))
            .collect();
        let mut scanned = 0_usize;
        let mut stubs: HashMap<u64, u64> = HashMap::new();
        for &(start, length) in &ranges {
            let complete = scan_windows(image, start, length, &mut scanned, |address, bytes| {
                for at in 0..bytes.len().saturating_sub(5) {
                    if bytes[at] != 0xff || bytes[at + 1] != 0x25 {
                        continue;
                    }
                    let displacement = i32::from_le_bytes([
                        bytes[at + 2],
                        bytes[at + 3],
                        bytes[at + 4],
                        bytes[at + 5],
                    ]);
                    let here = address + at as u64;
                    let slot = here
                        .wrapping_add(6)
                        .wrapping_add_signed(i64::from(displacement));
                    if named.contains_key(&slot) {
                        stubs.insert(here, slot);
                        if at > 0 && bytes[at - 1] == 0x48 {
                            stubs.insert(here - 1, slot);
                        }
                    }
                }
            });
            if !complete {
                self.warn(format!(
                    "import thunks were looked for in the first {MAX_THUNK_SCAN_BYTES} \
                     executable bytes only"
                ));
                break;
            }
        }
        // `jmp rel32` (E9) to a named start: an import thunk, an export,
        // or another such jump. Chains are followed to a fixed point, so a
        // jump to a jump to an import thunk (MSVC's sized `operator delete`
        // forwarding to the unsized one, which forwards to `free`) takes
        // the import's name too.
        let exports: HashMap<u64, String> = self
            .candidates
            .iter()
            .filter(|candidate| candidate.1 == NameSource::Export)
            .map(|candidate| (candidate.0, candidate.2.clone()))
            .collect();
        if stubs.is_empty() && exports.is_empty() {
            return;
        }
        // (destination, jump), sorted: every E9 byte of the code is one,
        // so they are kept flat.
        let mut edges: Vec<(u64, u64)> = Vec::new();
        let mut scanned = 0_usize;
        for &(start, length) in &ranges {
            if !scan_windows(image, start, length, &mut scanned, |address, bytes| {
                for at in 0..bytes.len().saturating_sub(4) {
                    if bytes[at] != 0xe9 {
                        continue;
                    }
                    let displacement = i32::from_le_bytes([
                        bytes[at + 1],
                        bytes[at + 2],
                        bytes[at + 3],
                        bytes[at + 4],
                    ]);
                    let here = address + at as u64;
                    let destination = here
                        .wrapping_add(5)
                        .wrapping_add_signed(i64::from(displacement));
                    if destination != here {
                        edges.push((destination, here));
                    }
                }
            }) {
                break;
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let jumps_to = |destination: u64| {
            let first = edges.partition_point(|&(to, _)| to < destination);
            edges[first..]
                .iter()
                .take_while(move |&&(to, _)| to == destination)
                .map(|&(_, jump)| jump)
        };
        // What each jump reaches: an import slot, or an export's name.
        #[derive(Clone)]
        enum Reached {
            Slot(u64),
            Export(String),
        }
        let mut reached: HashMap<u64, Reached> = HashMap::new();
        let mut frontier: Vec<(u64, Reached)> = stubs
            .iter()
            .map(|(&entry, &slot)| (entry, Reached::Slot(slot)))
            .chain(
                exports
                    .iter()
                    .map(|(&entry, name)| (entry, Reached::Export(name.clone()))),
            )
            .collect();
        const MAX_CHAIN: usize = 4;
        for _ in 0..MAX_CHAIN {
            let mut next = Vec::new();
            for (destination, target) in frontier {
                for jump in jumps_to(destination) {
                    if stubs.contains_key(&jump)
                        || exports.contains_key(&jump)
                        || reached.contains_key(&jump)
                    {
                        continue;
                    }
                    reached.insert(jump, target.clone());
                    next.push((jump, target.clone()));
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        for (entry, slot) in stubs {
            if let Some((name, library)) = named.get(&slot) {
                self.candidates.push((
                    entry,
                    NameSource::ImportStub,
                    name.clone(),
                    library.clone(),
                ));
            }
        }
        for (entry, target) in reached {
            match target {
                Reached::Slot(slot) => {
                    if let Some((name, library)) = named.get(&slot) {
                        self.candidates.push((
                            entry,
                            NameSource::JumpThunk,
                            name.clone(),
                            library.clone(),
                        ));
                    }
                }
                Reached::Export(name) => {
                    self.candidates
                        .push((entry, NameSource::JumpThunk, name, None));
                }
            }
        }
    }

    /// Control Flow Guard: the load configuration directory names the slots
    /// `__guard_check_icall_fptr` and `__guard_dispatch_icall_fptr`. A call
    /// through either goes to the guard routine the loader installs; the
    /// file's slot holds the address of the image's own fallback routine,
    /// which a lifter that reads the read-only slot calls directly.
    fn pe_guard(&mut self, root: &Path, snapshot: &Path) {
        let Ok(crate::nav_format::Opened::Image(mut source, _)) =
            crate::nav_format::open_analysis(root, snapshot)
        else {
            return;
        };
        let Ok(Some(layout)) = crate::nav_format::parse(&mut source) else {
            return;
        };
        // Exports without a name are named by ordinal, as an import by
        // ordinal is: `<image>_ordinal_<n>`, with the image named by its
        // export directory.
        if !self.ordinal_exports.is_empty()
            && let Ok(Some(image)) = export_image_name(&mut source, &layout)
        {
            let stem = image
                .rsplit_once('.')
                .map_or(image.as_str(), |(stem, _)| stem);
            for (address, ordinal) in std::mem::take(&mut self.ordinal_exports) {
                self.candidates.push((
                    address,
                    NameSource::Export,
                    format!("{stem}_ordinal_{ordinal}"),
                    None,
                ));
            }
        }
        match guard_slots(&mut source, &layout) {
            Ok(slots) => {
                for (slot, target, name) in slots {
                    self.slots.push((slot, name.to_owned(), None));
                    if let Some(target) = target {
                        self.candidates.push((
                            target,
                            NameSource::LoadConfig,
                            name.to_owned(),
                            None,
                        ));
                    }
                }
            }
            Err(error) => self.warn(format!("PE load configuration was not read: {error:#}")),
        }
    }

    /// Control Flow Guard in a PE32+ x86-64 image without a load
    /// configuration (bootmgfw.efi links `/guard:cf` code with no
    /// `_load_config_used`): code calls the dispatch slot, or a `jmp [slot]`
    /// thunk to it, and the slot, in a read-only section, holds the address
    /// of `_guard_dispatch_icall_nop`, which is `jmp rax`. A call through
    /// such a slot goes to the address in rax with the arguments in place,
    /// whatever the routine is named, so this is read from the bytes alone:
    /// a slot whose file value addresses `FF E0`, the thunks through it and
    /// that routine. Recorded for semantic row 81 and later only.
    fn pe_guard_without_load_config(&mut self, image: &Image, stored: Option<(&Path, &Path)>) {
        const MAX_SLOTS: usize = 1 << 16;
        if image.info.architecture != "x86_64"
            || self
                .slots
                .iter()
                .any(|(_, name, _)| name == "_guard_dispatch_icall")
        {
            return;
        }
        // The stored file's bytes when there is one: a sweep worker's image
        // reads through pages it may not have captured yet, and the answer
        // must not depend on that.
        let mut source =
            stored.and_then(|(root, snapshot)| {
                match crate::nav_format::open_analysis(root, snapshot) {
                    Ok(crate::nav_format::Opened::Image(source, _)) => Some(source),
                    _ => None,
                }
            });
        let segments = &image.info.segments;
        let mut read = |address: u64, length: usize| -> Option<Vec<u8>> {
            match source.as_mut() {
                Some(source) => {
                    let segment = segments.iter().find(|segment| {
                        address >= segment.address
                            && address.checked_add(length as u64).is_some_and(|end| {
                                end <= segment.address + segment.file_size.min(segment.memory_size)
                            })
                    })?;
                    source
                        .read(segment.file_offset + (address - segment.address), length)
                        .ok()
                }
                None => image
                    .read_mapped_bytes(address, length)
                    .ok()
                    .map(|read| read.bytes),
            }
        };
        let ranges: Vec<(u64, u64)> = segments
            .iter()
            .filter(|segment| segment.executable)
            .map(|segment| (segment.address, segment.file_size.min(segment.memory_size)))
            .collect();
        // (instruction, slot, is a jump) of every `FF 15` / `FF 25` with a
        // RIP-relative operand.
        let mut sites: Vec<(u64, u64, bool)> = Vec::new();
        let mut scanned = 0_usize;
        for &(start, length) in &ranges {
            let mut offset = 0_u64;
            while offset < length && scanned < MAX_THUNK_SCAN_BYTES {
                let want = (length - offset).min(SCAN_WINDOW as u64) as usize;
                let address = start + offset;
                let Some(bytes) = read(address, want) else {
                    break;
                };
                scanned += bytes.len();
                for at in 0..bytes.len().saturating_sub(5) {
                    if bytes[at] != 0xff || !matches!(bytes[at + 1], 0x15 | 0x25) {
                        continue;
                    }
                    let displacement = i32::from_le_bytes([
                        bytes[at + 2],
                        bytes[at + 3],
                        bytes[at + 4],
                        bytes[at + 5],
                    ]);
                    let here = address + at as u64;
                    let slot = here
                        .wrapping_add(6)
                        .wrapping_add_signed(i64::from(displacement));
                    if sites.len() < MAX_SLOTS * 4 {
                        sites.push((here, slot, bytes[at + 1] == 0x25));
                    }
                }
                if bytes.len() < want || offset + want as u64 >= length {
                    break;
                }
                offset += (want - WINDOW_OVERLAP) as u64;
            }
        }
        sites.sort_unstable();
        sites.dedup();
        let read_only = |address: u64| {
            segments.iter().any(|segment| {
                !segment.writable
                    && address >= segment.address
                    && address.checked_add(8).is_some_and(|end| {
                        end <= segment.address + segment.file_size.min(segment.memory_size)
                    })
            })
        };
        let executable = |address: u64| {
            segments.iter().any(|segment| {
                segment.executable
                    && address >= segment.address
                    && address - segment.address < segment.file_size.min(segment.memory_size)
            })
        };
        let mut checked: BTreeMap<u64, Option<u64>> = BTreeMap::new();
        for &(_, slot, _) in &sites {
            if checked.len() >= MAX_SLOTS {
                break;
            }
            if checked.contains_key(&slot) {
                continue;
            }
            let target = (|| {
                if !read_only(slot) {
                    return None;
                }
                let bytes = read(slot, 8)?;
                let target = u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?);
                (executable(target) && read(target, 2)?.as_slice() == [0xff, 0xe0])
                    .then_some(target)
            })();
            checked.insert(slot, target);
        }
        for (slot, target) in checked {
            let Some(target) = target else { continue };
            self.guard_dispatch_slots.insert(slot);
            self.guard_dispatch_starts.insert(target);
        }
        for (here, slot, jump) in sites {
            if jump && self.guard_dispatch_slots.contains(&slot) {
                self.guard_dispatch_starts.insert(here);
                if read(here.wrapping_sub(1), 1).as_deref() == Some(&[0x48]) {
                    self.guard_dispatch_starts.insert(here - 1);
                }
            }
        }
    }

    fn symbols(&mut self, image: &Image, tables: CalleeTables<'_>) {
        let macho = self.format == "macho";
        // The indirect table names a stub/slot but does not carry its dylib
        // ordinal. Join it to an undefined symbol's observed ordinal only
        // when that raw name has one unambiguous library in the symtab.
        let mut import_libraries: HashMap<String, Option<String>> = HashMap::new();
        let collected = match tables {
            CalleeTables::Stored(root, snapshot) => {
                crate::symbols::collect(root, snapshot, MAX_SYMBOL_ROWS, MAX_SYMBOL_TEXT)
            }
            CalleeTables::Compact(bytes) => crate::symbols::collect_from_source(
                &mut Source::from_owned(Arc::clone(bytes)),
                ViewOrigin::Binary,
                MAX_SYMBOL_ROWS,
                MAX_SYMBOL_TEXT,
            ),
        };
        match collected {
            Ok(Some(collected)) => {
                if collected.partial || collected.total > collected.rows.len() {
                    self.warn("symbol tables were read partially".to_owned());
                }
                let linked = collected.address_kind == "virtual_address";
                for row in collected.rows {
                    use crate::symbols::SymbolRole;
                    if row.name.is_empty()
                        || row.role == SymbolRole::Debug
                        || matches!(row.kind, "section" | "file")
                    {
                        continue;
                    }
                    if row.role == SymbolRole::Import {
                        if macho {
                            record_import_library(
                                &mut import_libraries,
                                &row.name,
                                row.library.as_deref(),
                            );
                        }
                        for slot in &row.slots {
                            self.slots
                                .push((slot.address, row.name.clone(), row.library.clone()));
                            if !macho && row.kind == "object" {
                                self.data_slots.push((slot.address, row.name.clone()));
                            }
                        }
                        continue;
                    }
                    let (Some(mut address), true) = (row.address, linked) else {
                        continue;
                    };
                    // ELFv1: a function symbol names its descriptor; the
                    // name belongs to the code the descriptor gives.
                    if matches!(row.kind, "function" | "gnu_ifunc")
                        && let Some(code) = image.power_descriptor_code(address)
                    {
                        address = code;
                    }
                    let function = if macho {
                        row.kind == "section_defined" && image.is_executable_address(address)
                    } else {
                        matches!(row.kind, "function" | "gnu_ifunc")
                    };
                    let data = data_symbol(macho, row.kind, image.is_executable_address(address));
                    if data && address != 0 && self.data.len() < MAX_DATA_SYMBOLS {
                        self.data.push((address, row.name.clone()));
                        if let Some(size) = row.size.filter(|&size| size > 0) {
                            self.data_sizes.push((address, size));
                        }
                    }
                    if !function || address == 0 {
                        continue;
                    }
                    let source = if row.binding == "local" {
                        NameSource::LocalSymbol
                    } else {
                        NameSource::Symbol
                    };
                    let address = if image.is_arm32_elf() {
                        address & !1
                    } else {
                        address
                    };
                    self.candidates.push((address, source, row.name, None));
                }
            }
            Ok(None) => {}
            Err(error) => self.warn(format!("symbol tables were not read: {error:#}")),
        }
        if macho {
            let bindings = match tables {
                CalleeTables::Stored(root, snapshot) => {
                    crate::symbols::macho_indirect_bindings(root, snapshot, MAX_BINDINGS)
                }
                CalleeTables::Compact(bytes) => {
                    crate::symbols::macho_indirect_bindings_from_source(
                        &mut Source::from_owned(Arc::clone(bytes)),
                        MAX_BINDINGS,
                    )
                }
            };
            match bindings {
                Ok(Some((bindings, partial))) => {
                    if partial {
                        self.warn("Mach-O indirect symbols were read partially".to_owned());
                    }
                    let mut stubs = Vec::new();
                    for binding in bindings {
                        if binding.stub {
                            stubs.push((binding.address, binding.name));
                        } else {
                            // Keep the archived slot entry unchanged. The
                            // ordinal join is used only by the new ARC stub
                            // contract below, not by generic prototypes.
                            self.slots.push((binding.address, binding.name, None));
                        }
                    }
                    self.macho_stubs(image, stubs, &import_libraries);
                }
                Ok(None) => {}
                Err(error) => {
                    self.warn(format!("Mach-O indirect symbols were not read: {error:#}"))
                }
            }
            // Pointer slots dyld binds to an import outside the indirect
            // symbol table: chained and opcode binds. The first word of a
            // thread-local variable descriptor, bound to `__tlv_bootstrap`,
            // is one; a call through it is the variable's accessor.
            if let Some(fixups) = image.macho_fixups() {
                let bindings = crate::macho_fixups::bound_slots(&fixups, MAX_BINDINGS);
                let check_stack = image.info.encryption.is_none()
                    && image.info.architecture == "aarch64"
                    && bindings.iter().any(|&(_, name, library)| {
                        name == darwin_stack_check::SYMBOL
                            && library == Some(darwin_stack_check::LIBSYSTEM)
                    })
                    && image
                        .read_mapped_bytes(fixups.image_base, 28)
                        .is_ok_and(|header| darwin_stack_check::valid_header(&header.bytes));
                for (slot, name, library) in bindings {
                    if check_stack
                        && name == darwin_stack_check::SYMBOL
                        && library == Some(darwin_stack_check::LIBSYSTEM)
                        && darwin_stack_check::exact_system_binding(&fixups, slot)
                    {
                        self.darwin_stack_checks.insert(slot);
                    }
                    self.slots
                        .push((slot, name.to_owned(), library.map(str::to_owned)));
                }
            }
        } else if let CalleeTables::Stored(root, snapshot) = tables {
            self.elf_stubs(image, root, snapshot);
            self.elf_main(image);
        }
    }

    /// `main` of an ELF executable without a symbol for it: the first
    /// argument the entry point hands to `__libc_start_main` (see
    /// `function_index::libc_start_main_argument`). Inferred, and named as
    /// such: it labels the function only.
    fn elf_main(&mut self, image: &Image) {
        use crate::function_index::{LIBC_START_MAIN, MAX_START_BYTES, libc_start_main_argument};
        if self
            .candidates
            .iter()
            .any(|candidate| candidate.2 == "main")
        {
            return;
        }
        let (Some(isa), Some(entry)) = (
            crate::analysis::InstructionSet::for_image(image),
            image.info.entry,
        ) else {
            return;
        };
        let Ok(bytes) = image.read_code(entry, MAX_START_BYTES) else {
            return;
        };
        let slots: HashMap<u64, &str> = self
            .slots
            .iter()
            .map(|(slot, name, _)| (*slot, name.as_str()))
            .collect();
        let stubs: HashMap<u64, &str> = self
            .candidates
            .iter()
            .filter(|candidate| candidate.1 == NameSource::ImportStub)
            .map(|candidate| (candidate.0, candidate.2.as_str()))
            .collect();
        let is_start = |target: Option<u64>, slot: Option<u64>| {
            let named = |name: Option<&&str>| name.is_some_and(|name| *name == LIBC_START_MAIN);
            named(slot.and_then(|slot| slots.get(&slot)))
                || named(target.and_then(|target| stubs.get(&target)))
        };
        if let Some(main) = libc_start_main_argument(isa, entry, &bytes, is_start)
            && image.is_executable_address(main)
        {
            self.candidates
                .push((main, NameSource::EntryArgument, "main".to_owned(), None));
        }
    }

    /// Mach-O stubs the indirect symbol table binds. The table binds the
    /// n-th entry of a stub section to the address `n` times the section's
    /// declared stub size from its start; a section whose declared size is
    /// not the size of its stubs (Go's linker declares 6 for 12-byte arm64
    /// stubs) binds names to the wrong stubs. An arm64 stub that decodes as
    /// `adrp x16; ldr x17, [x16, #off]; br x17` through a pointer slot the
    /// table binds is named by that slot instead: the decoded jump is the
    /// stronger evidence. An authenticated stub keeps its historical table
    /// name, and takes the slot's library only when the two names agree.
    /// Any other stub keeps the table's name.
    fn macho_stubs(
        &mut self,
        image: &Image,
        stubs: Vec<(u64, String)>,
        import_libraries: &HashMap<String, Option<String>>,
    ) {
        let named: HashMap<u64, (String, Option<String>)> = self
            .slots
            .iter()
            .map(|(slot, name, row_library)| {
                let library = match import_libraries.get(name) {
                    Some(library) => library.as_deref(),
                    None => row_library.as_deref(),
                };
                let contract_library = objc_arc_runtime_prototype(library, name)
                    .map(|_| "/usr/lib/libobjc.A.dylib")
                    .or_else(|| {
                        darwin_runtime_prototype(library, name)
                            .map(|_| "/usr/lib/libSystem.B.dylib")
                    })
                    .map(str::to_owned);
                (*slot, (name.clone(), contract_library))
            })
            .collect();
        let arm = crate::aarch64::is_aarch64(&image.info.architecture);
        for (address, name) in stubs {
            if arm && let Some(contract) = verified_objc_arc_stub(image, address, &name) {
                self.objc_arc_registers.insert(address, contract);
            }
            let decoded = arm
                .then(|| {
                    image
                        .read_code(address, 16)
                        .or_else(|_| image.read_code(address, 12))
                        .ok()
                })
                .flatten()
                .and_then(|bytes| {
                    let ordinary = aarch64_stub_entries(address, &bytes)
                        .into_iter()
                        .find(|&(entry, _)| entry == address)
                        .map(|(_, slot)| slot)
                        .and_then(|slot| named.get(&slot).cloned());
                    ordinary.or_else(|| {
                        let slot = objc_arc_auth_stub_slot(address, &bytes)?;
                        authenticated_stub_contract(&name, slot, &named)
                    })
                });
            let (name, library) = decoded.unwrap_or((name, None));
            self.candidates
                .push((address, NameSource::ImportStub, name, library));
        }
    }

    /// PLT entries: the first jump of an entry in `.plt`, `.plt.sec` or
    /// `.plt.got` goes through the slot its relocation names.
    fn elf_stubs(&mut self, image: &Image, root: &Path, snapshot: &Path) {
        let named: HashMap<u64, String> = self
            .slots
            .iter()
            .map(|(slot, name, _)| (*slot, name.clone()))
            .collect();
        if named.is_empty() {
            return;
        }
        let Ok(crate::nav_format::Opened::Image(mut source, _)) =
            crate::nav_format::open_analysis(root, snapshot)
        else {
            return;
        };
        let Ok(Some(layout)) = crate::nav_format::parse(&mut source) else {
            return;
        };
        let x86 = image.info.architecture == "x86_64";
        let arm = crate::aarch64::is_aarch64(&image.info.architecture);
        let riscv = image.info.architecture == crate::riscv::RV64_ARCHITECTURE;
        let mut scanned = 0_usize;
        let mut found: Vec<(u64, u64)> = Vec::new();
        for section in &layout.sections {
            if !matches!(section.name.as_str(), ".plt" | ".plt.sec" | ".plt.got")
                || !section.executable
            {
                continue;
            }
            let Some(start) = section.address else {
                continue;
            };
            let complete = scan_windows(
                image,
                start,
                section.file_size,
                &mut scanned,
                |base, bytes| {
                    if x86 {
                        found.extend(x86_stub_entries(base, bytes));
                    } else if arm {
                        found.extend(aarch64_stub_entries(base, bytes));
                    } else if riscv {
                        found.extend((0..bytes.len()).step_by(4).filter_map(|offset| {
                            let here = base + offset as u64;
                            crate::riscv::plt_entry_slot(here, &bytes[offset..])
                                .map(|slot| (here, slot))
                        }));
                    }
                },
            );
            if !complete {
                self.warn("PLT sections were scanned partially".to_owned());
                break;
            }
        }
        for (entry, slot) in found {
            if let Some(name) = named.get(&slot) {
                self.candidates
                    .push((entry, NameSource::ImportStub, name.clone(), None));
            }
        }
    }

    fn finish(mut self, image: &Image) -> CalleeNames {
        // One name per address: the most authoritative source, then the
        // smallest name, so the choice does not depend on table order.
        self.candidates
            .sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
        go_abi_suffixes(&mut self.candidates, &self.format);
        self.candidates.dedup_by_key(|candidate| candidate.0);
        self.slots.sort();
        self.darwin_stack_checks.retain(|slot| {
            let index = self.slots.partition_point(|row| row.0 < *slot);
            self.slots[index..]
                .iter()
                .take_while(|row| row.0 == *slot)
                .all(|(_, name, library)| {
                    name == darwin_stack_check::SYMBOL
                        && library
                            .as_deref()
                            .is_none_or(|library| library == darwin_stack_check::LIBSYSTEM)
                })
        });
        self.slots.dedup_by_key(|slot| slot.0);
        let format = self.format.clone();
        // Extents of named data, for `literals`: one per start.
        let mut data_extents: Vec<(u64, u64)> = self
            .data_sizes
            .iter()
            .map(|&(start, size)| (start, start.saturating_add(size)))
            .collect();
        data_extents.sort_unstable();
        data_extents.dedup_by_key(|extent| extent.0);
        let entry = |raw: String, library: Option<String>, source| Entry {
            name: match source {
                NameSource::GoRuntime => go_identifier(&raw),
                _ => display_name(&raw, &format),
            }
            .into_boxed_str(),
            raw: raw.into_boxed_str(),
            library: library.map(String::into_boxed_str),
            source,
        };
        let functions = self
            .candidates
            .into_iter()
            .map(|(address, source, raw, library)| (address, entry(raw, library, source)))
            .collect();
        let slots = self
            .slots
            .into_iter()
            .map(|(address, raw, library)| (address, entry(raw, library, NameSource::ImportSlot)))
            .collect();
        CalleeNames {
            format: image.info.format.clone(),
            architecture: image.info.architecture.clone(),
            functions,
            slots,
            objc_arc_registers: self.objc_arc_registers,
            darwin_stack_checks: self.darwin_stack_checks,
            objc_selectors: HashMap::new(),
            objc_classes: HashMap::new(),
            partial: self.partial,
            warnings: self.warnings,
            reads: None,
            strings: StringSections::default(),
            log_strings: StringSections::default(),
            dyld: None,
            dyld_resolved: Mutex::default(),
            data: self
                .data
                .into_iter()
                .map(|(address, raw)| (address, display_name(&raw, &format).into_boxed_str()))
                .collect(),
            identified: self.identified.into_iter().collect(),
            delay_merges: self.delay_merges.into_iter().collect(),
            delay_rows: self.delay_slots.into_keys().collect(),
            delay_thunks: self.delay_thunks.into_iter().collect(),
            guard_dispatch_starts: self.guard_dispatch_starts,
            guard_dispatch_slots: self.guard_dispatch_slots,
            pe32_thunks: self.pe32_thunks.into_iter().collect(),
            msvc_x64_helpers: self.msvc_x64_helpers.into_iter().collect(),
            data_slots: self
                .data_slots
                .into_iter()
                .map(|(slot, raw)| (slot, display_name(&raw, &format).into_boxed_str()))
                .collect(),
            data_extents,
            data_exports: self
                .export_data
                .into_iter()
                .map(|(address, raw)| (address, display_name(&raw, &format).into_boxed_str()))
                .collect(),
            entry_signature: None,
            forwarded_entry: None,
            resources: None,
            resource_index: OnceLock::new(),
            runtime_starts: Vec::new(),
            address_book: super::names::AddressBook::default(),
            import_pointers: HashMap::new(),
            constant_data: ConstantData::default(),
            mips_gp: image.mips_gp(),
            power_small_data: image.power_small_data_bases(),
        }
    }
}

type Slot = Arc<OnceLock<Arc<CalleeNames>>>;

/// Names and body reads retained by one complete sweep run.
#[derive(Default)]
pub(crate) struct SweepCalleeNames(Mutex<Option<Arc<CalleeNames>>>);

pub(crate) fn for_sweep(
    root: &Path,
    binary_id: &str,
    image: &Image,
    cache: &SweepCalleeNames,
) -> Arc<CalleeNames> {
    if !image.has_owned_snapshot() {
        return for_binary(root, binary_id, Some(image));
    }
    let mut cached = cache.0.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(names) = cached.as_ref() {
        return Arc::clone(names);
    }
    let snapshot = image.owned_snapshot();
    let compact = image.info.format == "macho" && crate::capsule::compact_owned_callee_input(root);
    let tables = snapshot.as_ref().filter(|_| compact);
    let (mut names, opened) = build_stored(root, binary_id, Some(image), tables);
    // The symbol, export and layout tables were read from the store's file
    // by its path, not through the capture's verified pages. Hash that file
    // again now that they are read: if it is no longer the verified input,
    // the names may hold something else, and the capture is marked as
    // failed so that the sweep records nothing computed with them.
    if let Some(capture) = snapshot.as_ref().and_then(OwnedSnapshot::paged_capture)
        && let Err(cause) = stored_snapshot_is_verified(root, binary_id)
    {
        capture.fail(cause);
    }
    if opened
        && let Some(reads) = &mut names.reads
        && let Some(snapshot) = snapshot
    {
        reads.use_owned_snapshot(snapshot);
        let names = Arc::new(names);
        *cached = Some(Arc::clone(&names));
        return names;
    }
    Arc::new(names)
}

/// Whether the store's snapshot of `binary_id` still has that SHA-256, read
/// by its path as the table readers read it.
fn stored_snapshot_is_verified(root: &Path, binary_id: &str) -> Result<(), String> {
    use std::io::Read;
    let changed = |what: String| {
        format!("the snapshot the callee tables were read from could not be verified again: {what}")
    };
    let path = crate::store::open_snapshot(root, binary_id)
        .map_err(|error| changed(format!("{error:#}")))?;
    let mut file = std::fs::File::open(&path).map_err(|error| changed(error.to_string()))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 64 * 1024];
    loop {
        match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => digest.update(&buffer[..read]),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(changed(error.to_string())),
        }
    }
    if format!("{:x}", digest.finalize()) == binary_id {
        Ok(())
    } else {
        Err(changed("its SHA-256 is no longer the binary ID".to_owned()))
    }
}

fn cache() -> &'static Mutex<Vec<(String, Slot)>> {
    static CACHE: OnceLock<Mutex<Vec<(String, Slot)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// The names of a stored binary's call targets, built once per process.
/// `image` is an open handle of the same binary, when the caller has one.
/// An image that cannot be opened has no names.
pub fn for_binary(root: &Path, binary_id: &str, image: Option<&Image>) -> Arc<CalleeNames> {
    // Keyed by store and binary: one process (the MCP server, a test run)
    // may hold several stores.
    let key = format!("{}\0{binary_id}", root.display());
    let slot: Slot = {
        let mut cache = cache().lock().unwrap_or_else(|error| error.into_inner());
        match cache.iter().find(|(id, _)| *id == key) {
            Some((_, slot)) => slot.clone(),
            None => {
                if cache.len() >= MAX_CACHED_IMAGES {
                    cache.remove(0);
                }
                let slot: Slot = Arc::default();
                cache.push((key.clone(), slot.clone()));
                slot
            }
        }
    };
    let mut opened = true;
    let names = slot
        .get_or_init(|| {
            let (names, ok) = build_stored(root, binary_id, image, None);
            opened = ok;
            Arc::new(names)
        })
        .clone();
    if !opened {
        // A snapshot or image that could not be opened (a transient I/O
        // error, a binary stored after this call) is not remembered: the
        // next call reads the tables again.
        let mut cache = cache().lock().unwrap_or_else(|error| error.into_inner());
        cache.retain(|(id, cached)| !(*id == key && Arc::ptr_eq(cached, &slot)));
    }
    names
}

/// The names of a stored binary, and whether its snapshot and image opened.
fn build_stored(
    root: &Path,
    binary_id: &str,
    image: Option<&Image>,
    owned: Option<&OwnedSnapshot>,
) -> (CalleeNames, bool) {
    let failed = || {
        (
            CalleeNames {
                partial: true,
                warnings: vec!["the binary's snapshot or image could not be opened".to_owned()],
                ..CalleeNames::default()
            },
            false,
        )
    };
    let Ok(snapshot) = crate::store::open_snapshot(root, binary_id) else {
        return failed();
    };
    let (mut names, opened) = match image {
        Some(image) => {
            // Keep the store's normal identity and availability check above.
            // The parsed tables can use the worker's authenticated bytes when
            // it opened exactly that snapshot in the private compact draft.
            let tables = owned
                .and_then(|owned| owned.thin_arm64_macho_bytes(&snapshot))
                .map_or(CalleeTables::Stored(root, &snapshot), CalleeTables::Compact);
            (CalleeNames::build_with_tables(image, Some(tables)), true)
        }
        None => match crate::lookup::open_image(&snapshot, |path| {
            crate::native_view::ImageSource::resolve_in_store(root, path)
        }) {
            Ok(crate::lookup::OpenedImage::Image(image)) => {
                (CalleeNames::build(&image, Some((root, &snapshot))), true)
            }
            _ => return failed(),
        },
    };
    names.reads = Some(super::callee_reads::StoredReads::new(
        root.to_path_buf(),
        binary_id.to_owned(),
    ));
    if names.format == "pe" {
        names.resources = Some((root.to_path_buf(), binary_id.to_owned()));
    }
    (names, opened)
}

/// Make `for_binary` answer for `binary_id` in `root` with the names of a
/// Mach-O AArch64 image whose only call target is an import stub of the
/// libobjc ARC entry `symbol` at `address`, as a verified stub records it.
#[cfg(test)]
pub(crate) fn prime_macho_arc_stub_for_tests(
    root: &Path,
    binary_id: &str,
    address: u64,
    symbol: &str,
) {
    let contract = ObjcArcRegister::from_symbol(symbol).expect("an ARC entry symbol");
    let mut names = CalleeNames {
        format: "macho".to_owned(),
        architecture: "aarch64".to_owned(),
        ..CalleeNames::default()
    };
    names.functions.insert(
        address,
        Entry {
            name: display_name(symbol, "macho").into_boxed_str(),
            raw: symbol.into(),
            library: Some("/usr/lib/libobjc.A.dylib".into()),
            source: NameSource::ImportStub,
        },
    );
    names.objc_arc_registers.insert(address, contract);
    let slot: Slot = Arc::default();
    let _ = slot.set(Arc::new(names));
    let key = format!("{} {binary_id}", root.display());
    let mut cache = cache().lock().unwrap_or_else(|error| error.into_inner());
    cache.retain(|(id, _)| *id != key);
    cache.push((key, slot));
}

#[cfg(test)]
#[path = "callees_tests.rs"]
mod tests;

#[cfg(test)]
#[test]
fn objc_arc_auth_stub_requires_exact_linkage_instructions() {
    let bytes = [
        0x31, 0, 0, 0x90, 0x31, 0x82, 0x3e, 0x91, 0x30, 2, 0x40, 0xf9, 0x11, 0x0a, 0x1f, 0xd7,
    ];
    assert_eq!(objc_arc_auth_stub_slot(0x4138, &bytes), Some(0x8fa0));
    let mut altered = bytes;
    altered[12] = 0x10; // Wrong register for the authentication modifier.
    assert_eq!(objc_arc_auth_stub_slot(0x4138, &altered), None);
    assert_eq!(objc_arc_auth_stub_slot(0x4139, &bytes), None);
    assert_eq!(objc_arc_auth_stub_slot(0x4138, &bytes[..12]), None);
}

#[cfg(test)]
#[test]
fn auth_stub_keeps_archived_name_and_rejects_conflicting_slot_binding() {
    let bytes = [
        0x31, 0, 0, 0x90, 0x31, 0x82, 0x3e, 0x91, 0x30, 2, 0x40, 0xf9, 0x11, 0x0a, 0x1f, 0xd7,
    ];
    let slot = objc_arc_auth_stub_slot(0x4138, &bytes).unwrap();
    let mut named = HashMap::from([(
        slot,
        (
            "_objc_release".to_owned(),
            Some("/usr/lib/libobjc.A.dylib".to_owned()),
        ),
    )]);
    assert_eq!(
        authenticated_stub_contract("_objc_release", slot, &named),
        Some((
            "_objc_release".to_owned(),
            Some("/usr/lib/libobjc.A.dylib".to_owned())
        ))
    );
    assert_eq!(
        authenticated_stub_contract("_objc_retain", slot, &named),
        None
    );
    named.get_mut(&slot).unwrap().1 = None;
    assert_eq!(
        authenticated_stub_contract("_objc_release", slot, &named),
        Some(("_objc_release".to_owned(), None))
    );
}
