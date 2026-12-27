//! Types for the values that flow into and out of calls with a known
//! prototype (semantic profiles with library types: see
//! `profile::SemanticProfile::has_library_types`).
//!
//! The pass runs on the simplified function after call recovery and before
//! the text is printed. It changes no value and no status: it only chooses
//! the C type a declaration, a parameter or a memory access is printed
//! with, and it reports every choice with its evidence.
//!
//! Where the types come from:
//! - a call whose arguments call recovery laid out from a row of the
//!   prototype database (`protos`): its parameter and return types
//!   (source `built_in_table`);
//! - a call to a function a symbol table names, when the prototype
//!   database or the built-in OpenSSL rows (`known`) declare that name
//!   (source `symbol`): the name match is the only evidence that the
//!   statically linked function is the documented one;
//! - the entry point of a native-subsystem PE image (`DriverEntry`) or of an
//!   EFI image (`EFI_IMAGE_ENTRY_POINT`), identified by the name source
//!   from the PE optional header's subsystem field and entry address
//!   (observed), with the layouts of the structures those entry points
//!   receive (`known`; their application is inferred);
//! - a call through a function pointer read from a field of such a
//!   structure (the field's documented prototype).
//!
//! Propagation: values joined by a phi share one type; a stack slot or a
//! global whose address is passed as a pointer to a sized type gives that
//! type to the loads of the slot (and to the values stored there); a load
//! of a structure field through a typed pointer gets the field's type. The
//! propagation repeats until nothing changes, at most [`MAX_ROUNDS`] times.
//!
//! Soundness rules, each of which leaves a value untyped rather than
//! printing text that means something else:
//! - two incompatible types for one group of joined values is a conflict:
//!   the group stays untyped and the conflict is reported. `void *` is
//!   compatible with every pointer type (C's rule), and `const` is ignored.
//! - a pointer type is printed only when the value takes part in no
//!   arithmetic (C scales pointer arithmetic by the pointee's size, the
//!   text's arithmetic is in bytes), except an addition of a constant that
//!   is printed as a field access of a laid-out structure.
//! - a signed integer type is not printed (the text's comparisons and
//!   divisions are unsigned unless a cast says otherwise); it is reported.
//! - the type's width must equal the value's.
//!
//! Every typed value is inferred: the reply metadata
//! (`Decompilation::library_types`) lists each printed type with its
//! source, the callee or structure that gave it, and the role it played.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::abi::AbiId;
use super::calls::{self, ArgPlace, CallTable, Callee, CalleeSource, RecoveredCall, Source};
use super::emit::{Tree, VarIx};
use super::hir::{Function, Op, Pred, Target, Terminator, ValueId, VarId};
use super::id_hash::{IdMap, IdSet};
use super::profile::SemanticProfile;
use super::protos::{self, DataModel, Family, Signedness, TypeKind, TypeRef};
use super::summary::{FunctionSummary, ParamPlace};
use crate::ir::{BinaryOp, CallConvention};

pub mod declared;
pub mod known;
pub mod named_objects;
pub mod objects;
mod slots;
pub(super) mod translated;
#[cfg(test)]
mod translated_tests;

use known::{FnSig, K, Layout, To};

/// Propagation rounds at most.
pub const MAX_ROUNDS: usize = 8;
/// Bytes of a format string read at most: longer ones are help texts.
const MAX_FORMAT_BYTES: usize = 2048;
/// Rows of each list the reply metadata holds; the counts cover all.
pub const MAX_REPORTED: usize = 256;
/// Distinct callees of one function whose own signature the callee-types
/// layer reads, in call-table order: the first ones only, so the work of
/// one function is bounded.
pub const MAX_BODY_SIGNATURES: usize = 32;

/// Reserved prototype rows the name source answers for the image's own
/// entry point (`CalleeSource::prototype(Callee::Address(entry))`). Call
/// recovery ignores them ([`is_entry_row`]).
pub const DRIVER_ENTRY_ROW: u32 = u32::MAX - 3;
pub const EFI_ENTRY_ROW: u32 = u32::MAX - 4;

/// The function a driver's `GsDriverEntry` calls with its own parameters
/// (`callees::forwarded_driver_entry`).
pub const FORWARDED_DRIVER_ENTRY_ROW: u32 = u32::MAX - 5;

/// How the pass asks the name source for an entry signature of the
/// function at `address`: as a pointer slot at that address, a question
/// call recovery never asks of a function's own start, so the callee logs
/// of earlier profiles do not change.
pub const fn entry_query(address: u64) -> Callee<'static> {
    Callee::Slot(address)
}

/// The answer to [`C_LIBRARY_QUERY`] for an x86-64 ELF image that does not
/// show the GNU C library.
pub const OTHER_C_LIBRARY_ROW: u32 = u32::MAX - 6;

/// An import no call can have, answered only for an ELF image of another
/// or an unknown C library. It vetoes GNU structure layouts (`objects`)
/// and source-message evidence that requires the GNU LP64 ABI (bit 113).
pub const C_LIBRARY_QUERY: Callee<'static> = Callee::Import {
    library: "",
    name: Some("(C library)"),
    ordinal: None,
};

pub const fn is_entry_row(row: u32) -> bool {
    row == DRIVER_ENTRY_ROW || row == EFI_ENTRY_ROW || row == FORWARDED_DRIVER_ENTRY_ROW
}

/// Where a declaration came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtoSource {
    /// The embedded prototype database or zword's own hand-written rows.
    BuiltInTable,
    /// A symbol table's name of a statically linked function matched a
    /// declared name.
    Symbol,
    /// A signature imported from a header (`types` store, source
    /// `imported`). Not produced by this pass yet.
    Imported,
    /// A signature an analyst declared. Not produced by this pass yet.
    Declared,
    /// A signature read from DWARF or PDB. Not produced by this pass yet.
    DebugInfo,
    /// The text of a function of the image decompiled on its own: the
    /// types its body gives its parameters and its result (the
    /// callee-types layer, [`BodySignature`]). Inferred.
    CalleeBody,
    /// The constant format string of a printf-style call: the argument of
    /// a `%s` conversion is a `char *` (the entry-spill-types layer). Like
    /// [`ProtoSource::CalleeBody`], it types only what nothing documented
    /// types.
    FormatString,
    /// How the function uses the value (the byte-access layer, `slots`):
    /// every access through it is one byte, or it is given a string. Weak,
    /// as the two above.
    Use,
    /// The image's call evidence (semantic bit 108): the structure every
    /// possible caller hands a parameter the address of, or the one a known
    /// prototype the body hands it on to takes. Weaker still: it types only
    /// a parameter no other fact types.
    CallEvidence,
    /// Profile bit 94: the `%s` conversions of a format string handed to
    /// a function of the image that reads every argument register after
    /// it, as a variadic function saving them for `va_start` does
    /// (`Pass::wrapper_format_facts`). Inferred, and weak as
    /// [`ProtoSource::FormatString`].
    FormatWrapper,
}

impl ProtoSource {
    /// How the reply metadata names the source.
    fn name(self) -> &'static str {
        match self {
            ProtoSource::BuiltInTable => "built_in_table",
            ProtoSource::Symbol => "symbol",
            ProtoSource::Imported => "imported",
            ProtoSource::Declared => "declared",
            ProtoSource::DebugInfo => "debug_info",
            ProtoSource::CalleeBody => "callee_body",
            ProtoSource::FormatString => "format_string",
            ProtoSource::Use => "inferred_from_use",
            ProtoSource::CallEvidence => "call_evidence",
            ProtoSource::FormatWrapper => "inferred_format_wrapper",
        }
    }

    /// Evidence that types a group only when no documented fact does.
    fn is_weak(self) -> bool {
        matches!(
            self,
            ProtoSource::CalleeBody
                | ProtoSource::FormatString
                | ProtoSource::Use
                | ProtoSource::CallEvidence
                | ProtoSource::FormatWrapper
        )
    }
}

/// A C type as the pass uses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibType {
    /// As the declaration spells it (`HANDLE`, `const char *`, `DWORD`).
    pub spelling: String,
    /// Identity for compatibility: integer widths and signedness, pointer
    /// structure, typedefs resolved, `const` dropped.
    pub canon: String,
    /// The type with every typedef resolved, in C (`void *`).
    pub c_type: String,
    pub bytes: u8,
    pub class: TyClass,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TyClass {
    Unsigned,
    Signed,
    Pointer(Pointee),
    /// Floating point, `_Bool`, enumerations by value, aggregates.
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pointee {
    Opaque,
    Struct(&'static Layout),
    Fn(&'static FnSig),
    Type(Rc<LibType>),
}

impl LibType {
    fn is_pointer(&self) -> bool {
        matches!(self.class, TyClass::Pointer(_))
    }

    fn pointee(&self) -> Option<&Pointee> {
        match &self.class {
            TyClass::Pointer(pointee) => Some(pointee),
            _ => None,
        }
    }

    fn integer(spelling: &str, bytes: u8, signed: bool) -> Self {
        let bits = u32::from(bytes) * 8;
        LibType {
            spelling: spelling.to_owned(),
            canon: format!("{}{bits}", if signed { "i" } else { "u" }),
            c_type: format!("{}int{bits}_t", if signed { "" } else { "u" }),
            bytes,
            class: if signed {
                TyClass::Signed
            } else {
                TyClass::Unsigned
            },
        }
    }

    fn pointer(
        spelling: &str,
        bytes: u8,
        pointee: Pointee,
        inner_canon: &str,
        inner_c: &str,
    ) -> Self {
        LibType {
            spelling: spelling.to_owned(),
            canon: format!("ptr({inner_canon})"),
            c_type: if inner_c.ends_with('*') {
                format!("{inner_c}*")
            } else {
                format!("{inner_c} *")
            },
            bytes,
            class: TyClass::Pointer(pointee),
        }
    }

    fn other(spelling: &str, canon: &str, bytes: u8) -> Self {
        LibType {
            spelling: spelling.to_owned(),
            canon: canon.to_owned(),
            c_type: spelling.to_owned(),
            bytes,
            class: TyClass::Other,
        }
    }
}

/// A library type kept apart from one function's pass: the same type
/// without reference counting, so the signatures read from an image's
/// functions are shared by the threads that decompile it, and as plain
/// data, so a sweep's callee log records them (the callee-types layer,
/// [`BodySignature`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedType {
    spelling: String,
    canon: String,
    c_type: String,
    bytes: u8,
    class: SharedClass,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SharedClass {
    Unsigned,
    Signed,
    Pointer(SharedPointee),
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SharedPointee {
    Opaque,
    Type(Box<SharedType>),
    /// A structure layout of the built-in tables (the wrapper-pointer
    /// layer, `PassSet::WRAPPER_STRUCT_POINTERS`), by its tag and size.
    Struct(SharedLayout),
}

/// A structure layout of the built-in tables (`known`), recorded in a
/// callee log by its tag and size: reading one back finds the same table
/// entry or fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SharedLayout(&'static Layout);

#[derive(Serialize, Deserialize)]
struct SharedLayoutWire {
    tag: String,
    size: u32,
}

impl Serialize for SharedLayout {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        SharedLayoutWire {
            tag: self.0.tag.to_owned(),
            size: self.0.size,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SharedLayout {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = SharedLayoutWire::deserialize(deserializer)?;
        known::layout_by_tag_and_size(&wire.tag, wire.size)
            .map(SharedLayout)
            .ok_or_else(|| {
                serde::de::Error::custom(format!(
                    "no built-in layout struct {} of {} bytes",
                    wire.tag, wire.size
                ))
            })
    }
}

impl SharedType {
    /// `None` for a pointer to a function of the built-in tables (`known`)
    /// and, unless `structs`, to one of their layouts: before the
    /// wrapper-pointer layer those were the driver and UEFI entry types
    /// only, which a callee's text does not pass on as plain data. The
    /// layer (`PassSet::WRAPPER_STRUCT_POINTERS`) shares the libc layouts
    /// a wrapper passes to its callee (`struct timespec *`, `struct stat *`)
    /// with the wrapper's callers.
    fn of(ty: &LibType, structs: bool) -> Option<Self> {
        Some(SharedType {
            spelling: ty.spelling.clone(),
            canon: ty.canon.clone(),
            c_type: ty.c_type.clone(),
            bytes: ty.bytes,
            class: match &ty.class {
                TyClass::Unsigned => SharedClass::Unsigned,
                TyClass::Signed => SharedClass::Signed,
                TyClass::Other => SharedClass::Other,
                TyClass::Pointer(pointee) => SharedClass::Pointer(match pointee {
                    Pointee::Opaque => SharedPointee::Opaque,
                    Pointee::Struct(layout) if structs => {
                        SharedPointee::Struct(SharedLayout(layout))
                    }
                    Pointee::Struct(_) | Pointee::Fn(_) => return None,
                    Pointee::Type(inner) => {
                        SharedPointee::Type(Box::new(Self::of(inner, structs)?))
                    }
                }),
            },
        })
    }

    /// The tag of the built-in structure layout the type points to (the
    /// wrapper-pointer layer).
    fn struct_tag(&self) -> Option<&'static str> {
        match &self.class {
            SharedClass::Pointer(SharedPointee::Struct(layout)) => Some(layout.0.tag),
            _ => None,
        }
    }

    fn lib(&self) -> LibType {
        LibType {
            spelling: self.spelling.clone(),
            canon: self.canon.clone(),
            c_type: self.c_type.clone(),
            bytes: self.bytes,
            class: match &self.class {
                SharedClass::Unsigned => TyClass::Unsigned,
                SharedClass::Signed => TyClass::Signed,
                SharedClass::Other => TyClass::Other,
                SharedClass::Pointer(pointee) => TyClass::Pointer(match pointee {
                    SharedPointee::Opaque => Pointee::Opaque,
                    SharedPointee::Type(inner) => Pointee::Type(Rc::new(inner.lib())),
                    SharedPointee::Struct(layout) => Pointee::Struct(layout.0),
                }),
            },
        }
    }

    /// As the declaration spells it.
    pub fn spelling(&self) -> &str {
        &self.spelling
    }
}

/// What the text of one function of the image says of its own signature
/// when it is decompiled on its own (the callee-types layer,
/// `PassSet::CALLEE_TYPES`): the library types its body gives the
/// parameters in the argument registers and its result, and whether it is
/// declared `void`. Every part is inferred from that function's code and
/// the prototypes of what it calls.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BodySignature {
    /// The name its calls are printed under.
    pub name: String,
    /// The type of the parameter in each argument register of the
    /// convention, by index; `None` where its text gives none.
    pub params: Vec<Option<SharedType>>,
    pub returns: BodyReturn,
}

/// What a function's own text returns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyReturn {
    /// A value of no library type, or nothing the text says.
    Unknown,
    /// Its text is declared `void`: no exit leaves a value.
    Void,
    /// Every exit leaves a value of this type.
    Typed(SharedType),
}

impl BodySignature {
    /// Whether it says nothing a call could use.
    pub fn is_empty(&self) -> bool {
        self.params.iter().all(Option::is_none) && self.returns == BodyReturn::Unknown
    }
}

/// A type of the built-in tables. Their pointers are 8 bytes: they are
/// used for 64-bit images only.
pub fn from_known(ty: &K) -> LibType {
    match *ty {
        K::U(name, bytes) => LibType::integer(name, bytes, false),
        K::S(name, bytes) => LibType::integer(name, bytes, true),
        K::P(name, to) => match to {
            To::Opaque("") => LibType::pointer(name, 8, Pointee::Opaque, "void", "void"),
            To::Opaque(tag) => LibType::pointer(
                name,
                8,
                Pointee::Opaque,
                &format!("struct {tag}"),
                &format!("struct {tag}"),
            ),
            To::Struct(layout) => LibType::pointer(
                name,
                8,
                Pointee::Struct(layout),
                &format!("struct {}", layout.tag),
                &format!("struct {}", layout.tag),
            ),
            To::Fn(signature) => LibType::pointer(
                name,
                8,
                Pointee::Fn(signature),
                &format!("fn {}", signature.name),
                "void",
            ),
            To::Type(inner) => {
                let inner = from_known(inner);
                let (canon, c_type) = (inner.canon.clone(), inner.c_type.clone());
                LibType::pointer(name, 8, Pointee::Type(Rc::new(inner)), &canon, &c_type)
            }
        },
    }
}

/// The declaration spelling of the pointer type `ty` without `const`, with
/// every typedef name kept (`char **`, `time_t *`, `void *`); `None` for a
/// type that has no such spelling (a function, an array, a handle).
pub(crate) fn plain_spelling(ty: TypeRef) -> Option<String> {
    fn spell(ty: TypeRef, depth: usize) -> Option<String> {
        if depth > 8 {
            return None;
        }
        match ty.kind() {
            TypeKind::Pointer { pointee, .. } => {
                let inner = spell(pointee, depth + 1)?;
                Some(if inner.ends_with('*') {
                    inner + "*"
                } else {
                    inner + " *"
                })
            }
            TypeKind::Typedef { name, .. } => Some(name.to_owned()),
            TypeKind::Void
            | TypeKind::Bool
            | TypeKind::Int(_)
            | TypeKind::Float(_)
            | TypeKind::Struct(_)
            | TypeKind::Union(_)
            | TypeKind::Enum(_) => Some(ty.render()),
            _ => None,
        }
    }
    match ty.kind() {
        TypeKind::Pointer { .. } => spell(ty, 0),
        _ => None,
    }
}

/// A type of the prototype database under `model`.
pub fn from_proto(ty: TypeRef, model: DataModel) -> LibType {
    from_proto_at(ty, model, None, 0)
}

/// [`from_proto`] with the array-types layer's libc or Win32 layouts of
/// the image's target (`known::layout_for_target`) when `layouts`.
pub fn from_proto_in(ty: TypeRef, model: DataModel, layouts: Option<known::AbiLayouts>) -> LibType {
    from_proto_at(ty, model, layouts, 0)
}

fn from_proto_at(
    ty: TypeRef,
    model: DataModel,
    layouts: Option<known::AbiLayouts>,
    depth: usize,
) -> LibType {
    let spelling = ty.render();
    let pointer_bytes = model.pointer_bytes();
    if depth > 8 {
        return LibType::other(&spelling, "deep", 0);
    }
    match ty.resolved().kind() {
        TypeKind::Int(kind) => {
            let signed = kind.signedness() != Signedness::Unsigned;
            LibType::integer(&spelling, kind.bytes(model), signed)
        }
        TypeKind::Enum(_) => LibType::integer(&spelling, 4, true),
        TypeKind::Bool => LibType::other(&spelling, "bool", 1),
        TypeKind::Float(kind) => {
            LibType::other(&spelling, kind.c_name(), kind.bytes().unwrap_or(0))
        }
        TypeKind::Handle => {
            LibType::pointer(&spelling, pointer_bytes, Pointee::Opaque, "void", "void")
        }
        TypeKind::Pointer { pointee, .. }
        | TypeKind::Array {
            element: pointee, ..
        } => match pointee.resolved().kind() {
            TypeKind::Void => {
                LibType::pointer(&spelling, pointer_bytes, Pointee::Opaque, "void", "void")
            }
            TypeKind::Struct(tag) | TypeKind::Union(tag) => {
                let layout = (pointer_bytes == 8)
                    .then(|| match layouts {
                        Some(target) => known::layout_for_target(tag, target),
                        None => known::layout_by_tag(tag),
                    })
                    .flatten();
                let named = format!("struct {tag}");
                LibType::pointer(
                    &spelling,
                    pointer_bytes,
                    layout.map_or(Pointee::Opaque, Pointee::Struct),
                    &named,
                    &named,
                )
            }
            TypeKind::Function(_) => {
                LibType::pointer(&spelling, pointer_bytes, Pointee::Opaque, "fn", "void")
            }
            _ => {
                let inner = from_proto_at(pointee, model, layouts, depth + 1);
                let (canon, c_type) = (inner.canon.clone(), inner.c_type.clone());
                LibType::pointer(
                    &spelling,
                    pointer_bytes,
                    Pointee::Type(Rc::new(inner)),
                    &canon,
                    &c_type,
                )
            }
        },
        _ => LibType::other(&spelling, "other", 0),
    }
}

/// What one piece of evidence says about one value.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Fact {
    ty: Rc<LibType>,
    source: ProtoSource,
    /// The callee or structure the type was read from.
    via: Rc<str>,
    /// What the value is to it (`argument 1`, `result`, `field BootServices`).
    role: Rc<str>,
}

/// The one type of a set of facts, or `None` when two disagree.
fn merge(facts: &[Fact]) -> Option<Rc<LibType>> {
    merge_with(facts, false)
}

/// [`merge`]; with `plain_const` (the readable-declarations layer) facts of
/// one type whose spellings differ only in `const` (`char *` from a result,
/// `const char *` from a parameter) take the spelling without it, which
/// every one of them accepts, instead of the spelling with typedefs
/// resolved (`int8_t *`).
fn merge_with(facts: &[Fact], plain_const: bool) -> Option<Rc<LibType>> {
    let first = facts.first()?;
    let canons: BTreeSet<&str> = facts.iter().map(|fact| fact.ty.canon.as_str()).collect();
    let chosen = if canons.len() == 1 {
        first.ty.canon.clone()
    } else if facts.iter().all(|fact| fact.ty.is_pointer()) {
        let specific: Vec<&str> = canons
            .iter()
            .copied()
            .filter(|canon| *canon != "ptr(void)")
            .collect();
        match specific.as_slice() {
            [one] => (*one).to_owned(),
            _ => return None,
        }
    } else {
        return None;
    };
    let mut matching = facts.iter().filter(|fact| fact.ty.canon == chosen);
    let ty = matching.next()?.ty.clone();
    let plain = |spelling: &str| {
        spelling
            .split_whitespace()
            .filter(|word| *word != "const")
            .collect::<Vec<_>>()
            .join(" ")
    };
    if matching.clone().all(|fact| fact.ty.spelling == ty.spelling) {
        Some(ty)
    } else if plain_const && matching.all(|fact| plain(&fact.ty.spelling) == plain(&ty.spelling)) {
        let mut resolved = (*ty).clone();
        resolved.spelling = plain(&ty.spelling);
        Some(Rc::new(resolved))
    } else {
        let mut resolved = (*ty).clone();
        resolved.spelling = resolved.c_type.clone();
        Some(Rc::new(resolved))
    }
}

/// A memory location whose address the function passes or computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Slot {
    /// Bytes from the stack pointer at function entry.
    Stack(i64),
    Global(u64),
}

/// The prototype that types one call.
#[derive(Clone, Copy)]
enum CallSig {
    Proto(protos::Prototype),
    Known(&'static FnSig),
}

/// The prototype that types a call, how its arguments line up and where
/// it came from (`Pass::signature`).
type Signature = Option<(CallSig, Mapping, ProtoSource)>;

/// How a call's recovered arguments line up with the parameters.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mapping {
    /// Call recovery laid the arguments out from this prototype.
    ByIndex,
    /// Recovery guessed the arguments: parameter `i` is the argument in
    /// the `i`th location of the convention.
    ByPlace,
}

/// Why a typed group is not printed with its type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NotRenderedReason {
    /// The type is a signed integer.
    Signed,
    /// A pointer that takes part in arithmetic the text prints in bytes.
    PointerArithmetic,
    /// A field access whose address the text keeps in a variable.
    FieldAddressVariable,
    /// Not an integer or pointer type (`_Bool`, floating point, by-value
    /// aggregates).
    NotScalar,
    /// The type's width is not the value's.
    Width,
}

#[derive(Debug, Clone)]
struct Group {
    ty: Rc<LibType>,
    facts: Vec<Fact>,
    members: Vec<ValueId>,
    not_rendered: Option<NotRenderedReason>,
    /// A declaration only. The full register is not a member of this
    /// group and cannot propagate the narrow type to a caller.
    plt_parameter: Option<VarId>,
}

#[derive(Debug, Clone)]
struct Conflict {
    members: Vec<ValueId>,
    facts: Vec<Fact>,
}

#[derive(Debug, Clone)]
struct SlotType {
    slot: Slot,
    ty: Option<Rc<LibType>>,
    facts: Vec<Fact>,
}

/// The entry signature applied to the function itself.
#[derive(Debug, Clone)]
struct Entry {
    signature: &'static FnSig,
    /// Parameter registers and names, in order.
    params: Vec<(VarId, &'static str, usize)>,
    evidence: &'static str,
}

/// One recovered argument's prototype evidence, in call and argument order.
#[derive(Debug, Clone)]
struct ArgumentType {
    value: ValueId,
    spelling: String,
    bytes: u8,
    /// A complete, non-variadic signature selected the argument by position.
    fixed_integer: bool,
}

const _: () = {
    assert!(MAX_ROUNDS <= u8::MAX as usize);
    assert!(size_of::<super::emit_text::ScalarInputs>() + size_of::<u8>() <= size_of::<usize>());
};

/// The result of the pass for one function.
#[derive(Debug, Clone, Default)]
pub struct Typing {
    groups: Vec<Group>,
    group_of: IdMap<ValueId, usize>,
    /// Field addresses the text prints as `base->field`: the addition, its
    /// base and the offset.
    field_addresses: IdMap<ValueId, (ValueId, i64)>,
    conflicts: Vec<Conflict>,
    slots: Vec<SlotType>,
    entry: Option<Entry>,
    sp_name: String,
    // The bounded counter and the pending scalar declarations together
    // fit in the former usize counter, including on 32-bit hosts.
    rounds: u8,
    pub(super) scalar_inputs: super::emit_text::ScalarInputs,
    /// The readable-text layer's results (`super::readable_text`).
    readable: Option<super::readable_text::Readable>,
    /// Byte-pointer arithmetic on a typed group's values (readable-text
    /// layer): each result and the group. A result the text keeps in a
    /// variable would make that variable an integer holding a pointer, so
    /// the group is then printed untyped.
    byte_arithmetic: Vec<(ValueId, usize)>,
    /// The readable-declarations layer's `void` evidence.
    void_exits: VoidExits,
    /// The named-types layer is on.
    named: bool,
    /// The use-types layer is on (`PassSet::USE_TYPES`).
    use_types: bool,
    /// The wrapper-pointer layer is on (`PassSet::WRAPPER_STRUCT_POINTERS`):
    /// `body_types` keeps pointers to built-in structure layouts.
    struct_pointees: bool,
    /// The calls whose callee has a prototype, by instruction, and the
    /// arguments (call instruction, value) that pass one of its integer
    /// parameters, outside a variadic tail (exact-casts layer).
    prototyped: IdSet<super::origin::InsnIx>,
    // Pairs the input chooses: the randomly keyed hasher (`id_hash`).
    integer_args: HashSet<(super::origin::InsnIx, ValueId)>,
    /// The use-types layer: each argument that passes a parameter of a
    /// call's prototype whose type is an integer or a pointer, outside a
    /// variadic tail, with the parameter's spelling and size in bytes.
    argument_types: Vec<ArgumentType>,
    /// The entry-spill-types layer (`PassSet::ENTRY_SPILL_TYPES`): each
    /// load of a frame slot that only holds the entry value of an argument
    /// register (`Pass::entry_spills`), with that register. The loads are
    /// joined to the entry value, so they and the parameter share a type.
    spill_loads: IdMap<ValueId, VarId>,
    /// The slot-types layer (`slots`): the groups whose pointers the text
    /// converts with a cast where C reads an integer, so any use prints.
    cast_groups: IdSet<usize>,
    /// The frame slots declared with a group's type, by entry offset.
    slot_groups: Vec<(i64, usize)>,
    /// The image's pointer argument masks for this entry (bit 123).
    /// An input to printing only, never to `body_types`.
    pub(super) call_pointers: u16,
    /// The independent string-slot answer for printing (semantic bit 113).
    pub(super) string_slots: u8,
    /// Weak source-format evidence, also for printing only (bit 113).
    pub(super) translated_strings: u8,
    /// What the calls read of this entry's registers (bit 124,
    /// `CalleeSource::call_widths`). An input to printing only too.
    pub(super) call_widths: u16,
    /// What every direct caller puts in this ARM32 entry's argument
    /// registers (bit 95, `CalleeSource::caller_widths`). For printing.
    pub(super) caller_widths: u16,
}

/// A callee whose prototype declares no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoidCallee {
    pub name: String,
    /// A symbol table's name matched the declared name
    /// (`ProtoSource::Symbol`); otherwise the prototype database bound it.
    pub by_symbol: bool,
    /// No prototype: the callee's own text is declared `void` (the
    /// callee-types layer, `ProtoSource::CalleeBody`).
    pub from_body: bool,
}

/// What says that exits of a function leave no result (readable-declarations
/// layer, `super::readable_declarations`).
#[derive(Debug, Clone, Default)]
pub struct VoidExits {
    /// Tail calls whose callee's prototype declares no result: the block
    /// and the callee.
    pub tails: Vec<(u32, VoidCallee)>,
    /// The function's own prototype, found by its symbol, declares no
    /// result: the symbol.
    pub own: Option<String>,
    /// The `void` callees whose leftover results were forgotten before the
    /// function was summarised.
    pub forgotten: Vec<VoidCallee>,
    /// The call sites of the image, every one of which ignores the
    /// function's result (the return-types layer, `return_uses`).
    pub unread: Option<super::return_uses::UnreadResult>,
}

/// The reply metadata for a result the return-types layer dropped: a `void`
/// return whose source is the image's callers, with the call sites that
/// ignore it. The typed emitter and the flat-listing fallback store the
/// same value.
pub(crate) fn callers_return(unread: &super::return_uses::UnreadResult) -> TypedName {
    if let Some(slot) = unread.vector {
        return TypedName {
            name: "return".to_owned(),
            kind: "return".to_owned(),
            ty: "void".to_owned(),
            c_type: "void".to_owned(),
            source: "exception_vector".to_owned(),
            via: vec![format!("0x{slot:x}")],
            role: "a Cortex-M exception handler: only its vector table slot names it, no call \
                   or jump in the image reaches it, and exception return restores R0 from the \
                   stacked frame"
                .to_owned(),
        };
    }
    let sites = unread.calls.len();
    TypedName {
        name: "return".to_owned(),
        kind: "return".to_owned(),
        ty: "void".to_owned(),
        c_type: "void".to_owned(),
        source: "callers".to_owned(),
        via: unread
            .calls
            .iter()
            .map(|call| format!("0x{call:x}"))
            .collect(),
        role: if let Some(leftover) = unread.leftover {
            leftover.clause().to_owned()
        } else {
            format!(
                "every call in the image ({sites} site{}) overwrites the result registers before reading them{}, and nothing in the image may take the function's address",
                if sites == 1 { "" } else { "s" },
                unread.handed_on_clause()
            )
        },
    }
}

/// Whether the text would print a value of `values` (a bit-123 parameter
/// and its reloads) where only an integer fits, so that a pointer type
/// would need a cast back (`(uint64_t)rdi`): a return, a store of it
/// outside the frame, arithmetic other than a byte step, a comparison
/// other than with 0, a join into a variable, a store into a frame slot
/// other than the one its reloads read (an entry spill, not printed).
/// Accesses through it, call arguments and tests against 0 take the
/// pointer as it is. This only spares printing twice; the check of the
/// printed text still decides.
fn printed_as_integer(
    function: &Function,
    calls: &CallTable,
    convention: CallConvention,
    tree: &Tree,
    values: &[ValueId],
    bytes: bool,
) -> bool {
    let same = |id: &ValueId| values.contains(id);
    let sp = calls::stack_pointer(convention).and_then(|name| {
        (0..function.vars.len())
            .filter_map(|index| VarId::try_from(index).ok())
            .find(|&var| function.var_is(var, name))
    });
    let constant = |id: ValueId| match function.value(id).op {
        Op::Const(constant) => Some(constant.get()),
        _ => None,
    };
    let offset = |address: ValueId| {
        sp.and_then(|sp| super::calls::entry_stack_offset(function, address, sp))
    };
    // The slots the reloads joined to the parameter read.
    let mut spills: smallvec::SmallVec<[i64; 4]> = smallvec::SmallVec::new();
    for &id in values {
        if let Op::Load { addr, .. } = function.value(id).op
            && let Some(at) = offset(addr)
        {
            spills.push(at);
        }
    }
    let mut operands = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in block.phis.iter().chain(&block.body) {
            let value = function.value(id);
            // Most values read none of them. A call takes a pointer as any
            // argument, and a float comparison prints another value's
            // operands.
            let mut reads = false;
            match &value.op {
                Op::Call(site) => {
                    reads = matches!(site.target, Target::Indirect { value } if same(&value));
                }
                Op::FloatCmp { .. } => reads = true,
                op => op.for_each_operand(|operand| reads |= same(&operand)),
            }
            if !reads || same(&id) {
                continue;
            }
            if let Op::Phi { inputs, .. } = &value.op {
                if tree.var(id).is_some() && inputs.iter().any(|(_, input)| same(input)) {
                    return true;
                }
                continue;
            }
            super::emit::printed_operands(function, calls, id, &mut operands);
            if !operands.iter().any(&same) {
                continue;
            }
            let fits = match &value.op {
                Op::Load { addr, .. } => same(addr),
                Op::Store { addr, v, .. } => {
                    !same(v) || offset(*addr).is_some_and(|at| spills.contains(&at))
                }
                Op::Call(site) => {
                    !matches!(site.target, Target::Indirect { value } if same(&value))
                }
                Op::Cmp {
                    pred: super::hir::Pred::Eq | super::hir::Pred::Ne,
                    a,
                    b,
                } => (same(a) && constant(*b) == Some(0)) || (same(b) && constant(*a) == Some(0)),
                Op::Bin(BinaryOp::Add, a, b) => {
                    bytes
                        && tree.var(id).is_none()
                        && ((same(a) && constant(*b).is_some())
                            || (same(b) && constant(*a).is_some()))
                }
                Op::Bin(BinaryOp::Subtract, a, b) => {
                    bytes && tree.var(id).is_none() && same(a) && constant(*b).is_some()
                }
                _ => false,
            };
            if !fits {
                return true;
            }
        }
        super::emit::terminator_operands(function, calls, index as u32, &mut operands);
        if operands.iter().any(&same) {
            let fits = match &block.term {
                Terminator::TailCall { site, .. } => {
                    !matches!(site.target, Target::Indirect { value } if same(&value))
                }
                Terminator::Branch { .. } => true,
                _ => false,
            };
            if !fits {
                return true;
            }
        }
    }
    false
}

impl Typing {
    /// Keep a documented type, even one the text cannot print. A reload
    /// printed in place of the incoming register has the same constraint.
    /// If the tree materializes such a reload, its destination was already
    /// chosen before this pass and may expect integer storage.
    pub(super) fn permits_call_pointer(
        &self,
        function: &Function,
        tree: &Tree,
        inferred: &super::inferred_types::Inferred,
        calls: &CallTable,
        (register, convention): (VarId, CallConvention),
        bytes: bool,
    ) -> bool {
        let bits = calls::call_evidence_bits(convention);
        let mut entries = function
            .values
            .iter()
            .enumerate()
            .filter(|(_, value)| matches!(value.op, Op::LiveIn(var) if var == register));
        let Some((index, value)) = entries.next() else {
            return false;
        };
        let entry = index as ValueId;
        if Some(value.bits) != bits
            || value.class != super::hir::Class::Int
            || entries.next().is_some()
            || tree.var(entry).is_some()
            || self.group_of.contains_key(&entry)
        {
            return false;
        }
        // The entry value and the loads the text prints as it.
        let mut values: smallvec::SmallVec<[ValueId; 8]> = smallvec::smallvec![entry];
        let forwarded = inferred.forwarded.iter();
        values.extend(
            forwarded
                .filter(|(_, source)| **source == entry)
                .map(|(&load, _)| load),
        );
        let spilled = self.spill_loads.iter();
        values.extend(
            spilled
                .filter(|(_, var)| **var == register)
                .map(|(&load, _)| load),
        );
        let same = |id: &ValueId| values.contains(id);
        !self.integer_args.iter().any(|(_, id)| same(id))
            && !self
                .conflicts
                .iter()
                .any(|group| group.members.iter().any(same))
            && !inferred.forwarded.iter().any(|(&load, &source)| {
                source == entry && (tree.var(load).is_some() || self.group_of.contains_key(&load))
            })
            && !printed_as_integer(function, calls, convention, tree, &values, bytes)
    }

    /// The readable-declarations layer's `void` evidence.
    pub fn void_exits(&self) -> &VoidExits {
        &self.void_exits
    }

    /// Record the `void` callees whose leftover results the
    /// readable-declarations layer forgot before the function was
    /// summarised (`readable_declarations::forget_void_results`).
    pub fn forgot_void_results(&mut self, callees: Vec<VoidCallee>) {
        self.void_exits.forgotten = callees;
    }

    /// Record the call sites the return-types layer found ignoring the
    /// function's result (`return_uses::forget_unread_result`).
    pub fn unread_by_callers(&mut self, unread: Option<super::return_uses::UnreadResult>) {
        self.void_exits.unread = unread;
    }

    /// Let `body_types` answer pointers to built-in structure layouts (the
    /// wrapper-pointer layer, `PassSet::WRAPPER_STRUCT_POINTERS`).
    pub fn share_struct_pointees(&mut self, on: bool) {
        self.struct_pointees = on;
    }

    /// The result the return-types layer dropped, as reply metadata: a
    /// `void` return whose source is the image's callers, with the call
    /// sites that ignore it. The typed emitter builds the same value, so a
    /// reply says the same whether the text or the flat listing was stored.
    pub(crate) fn unread_return(&self) -> Option<TypedName> {
        self.void_exits.unread.as_ref().map(callers_return)
    }

    /// Bit 103. The graph and the two fixed declarations agree on which
    /// registers are forwarded, including the signedness of integers.
    /// Require the recovered call to show just those unchanged live-ins.
    /// Neither widening nor truncation is printed at the call.
    pub(super) fn plt_parameters(
        &mut self,
        function: &Function,
        table: &CallTable,
        summary: &FunctionSummary,
        callees: &dyn CalleeSource,
    ) {
        let ([block], [call]) = (function.blocks.as_slice(), table.calls.as_slice()) else {
            return;
        };
        let Terminator::TailCall { site, .. } = &block.term else {
            return;
        };
        let Target::Direct { address } = site.target else {
            return;
        };
        if !self.use_types
            || self.entry.is_some()
            || !call.tail
            || call.target != Some(address)
            || call.convention != Some(CallConvention::SysvAmd64)
            || call.convention != site.convention
            || call.kind != calls::CalleeKind::Symbol
            || call.arity != Source::Heuristic
            || call.inferred.is_some()
            || call.via.is_some()
            || call.carried.is_some()
            || call.hide_arguments
            || call.incomplete_arguments
            || call.float_withheld != 0
            || call.unplaced_sysv_slots != 0
        {
            return;
        }
        let Some((own, target)) = callees.plt_forwarded_rows(function.entry, address) else {
            return;
        };
        let (Some(own), Some(target)) = (protos::by_row_id(own), protos::by_row_id(target)) else {
            return;
        };
        if table.definition_name.as_deref() != Some(own.symbol())
            || call.name.as_deref() != Some(target.symbol())
            || summary.params.len() != call.args.len()
            || call.args.len() != own.param_count()
            || call.args.len() != target.param_count()
            || self.argument_types.len() != call.args.len()
        {
            return;
        }

        let registers = calls::argument_registers(CallConvention::SysvAmd64);
        for (index, arg) in call.args.iter().enumerate() {
            let ArgPlace::Register(var) = arg.place else {
                return;
            };
            let value = function.value(arg.value);
            if arg.float.is_some()
                || arg.confidence != super::confidence::Confidence::Low
                || summary.params[index].place != ParamPlace::Register(var)
                || !registers
                    .get(index)
                    .is_some_and(|name| function.var_is(var, name))
                || value.op != Op::LiveIn(var)
                || value.bits != 64
                || value.class != super::hir::Class::Int
                || value.uses != 1
                || value.tainted
                || !site.args.iter().any(|held| {
                    held.loc == super::hir::ArgLoc::Register(var)
                        && held.value == arg.value
                        && !held.written
                })
                || function.values.iter().filter(|v| v.op == value.op).count() != 1
            {
                return;
            }
        }
        // A symbol lookup may also find a separate declaration for the
        // callee. Check the actual argument type retained for printing.
        let pair = own.params().zip(target.params());
        for (index, ((param, taken), arg)) in pair.zip(&call.args).enumerate() {
            let ArgPlace::Register(var) = arg.place else {
                continue;
            };
            let actual = &self.argument_types[index];
            if !matches!(param.ty.resolved().kind(), TypeKind::Int(kind) if kind.bytes(DataModel::Lp64) == 4)
                || actual.value != arg.value
                || actual.bytes != 4
                || actual.spelling != taken.ty.render()
                || !self.integer_args.contains(&(call.instruction, arg.value))
                || self.group_of.contains_key(&arg.value)
                || self
                    .conflicts
                    .iter()
                    .any(|group| group.members.contains(&arg.value))
            {
                continue;
            }
            let ty = Rc::new(from_proto(param.ty, DataModel::Lp64));
            let role: Rc<str> =
                format!("parameter {index} matches a 32-bit integer forwarded through the PLT")
                    .into();
            let facts = [own, target].map(|row| Fact {
                ty: ty.clone(),
                source: ProtoSource::Symbol,
                via: row.symbol().into(),
                role: role.clone(),
            });
            self.groups.push(Group {
                ty,
                facts: facts.into(),
                members: Vec::new(),
                not_rendered: None,
                plt_parameter: Some(var),
            });
        }
    }

    /// The library types the function's text gives the parameters in the
    /// argument registers of `convention` (by index) and its result, for
    /// the calls of other functions (the callee-types layer). A parameter
    /// counts when every entry value of its register is a member of one
    /// printed group of its width; the result when the readable-text layer
    /// types the returns and every returned group prints.
    pub(crate) fn body_types(
        &self,
        function: &Function,
        convention: CallConvention,
    ) -> (Vec<Option<SharedType>>, Option<SharedType>) {
        let printed = |group: usize| self.groups[group].not_rendered.is_none();
        let params = calls::argument_registers(convention)
            .iter()
            .map(|register| {
                let var = (0..function.vars.len())
                    .filter_map(|var| VarId::try_from(var).ok())
                    .find(|&var| function.var_is(var, register))?;
                let mut found: Option<usize> = None;
                for (id, value) in function.values.iter().enumerate() {
                    if value.op != Op::LiveIn(var) {
                        continue;
                    }
                    let &group = self.group_of.get(&(id as ValueId))?;
                    let ty = &self.groups[group].ty;
                    if !printed(group) || u16::from(ty.bytes) * 8 != value.bits {
                        return None;
                    }
                    match found {
                        None => found = Some(group),
                        Some(other) if self.groups[other].ty.canon == ty.canon => {}
                        Some(_) => return None,
                    }
                }
                found.and_then(|group| SharedType::of(&self.groups[group].ty, self.struct_pointees))
            })
            .collect();
        let returns = self
            .readable
            .as_ref()
            .and_then(|readable| readable.returns.as_ref())
            .filter(|returns| returns.groups.iter().all(|&group| printed(group)))
            .and_then(|returns| SharedType::of(&returns.ty, self.struct_pointees));
        (params, returns)
    }
}

struct Pass<'a> {
    function: &'a Function,
    callees: &'a dyn CalleeSource,
    model: DataModel,
    family: Option<Family>,
    convention: Option<CallConvention>,
    sp: Option<VarId>,
    /// The readers of each value, built on first use (`Pass::users`): a
    /// function nothing types never reads them.
    users: OnceCell<super::by_value::ByValue<ValueId>>,
    /// The prototype of each call of `table`, by its index there, looked
    /// up on first use (`Pass::signature`).
    signatures: RefCell<Vec<Option<Signature>>>,
    /// The registers of `slot_registers`, resolved on first use.
    slot_arguments: OnceCell<Vec<VarId>>,
    /// The entry values of those registers (`Pass::parameters`).
    slot_parameters: OnceCell<Vec<ValueId>>,
    /// What the byte-access layer may type (`Pass::byte_candidates`).
    byte_candidates: OnceCell<Option<Vec<ValueId>>>,
    live: Vec<ValueId>,
    /// Those of the live values that may access memory, calls apart: what
    /// the slot-types layer looks at first.
    memory: Vec<ValueId>,
    /// Call values (or the tail call's block) with their recovered form and
    /// the computed target of an indirect call.
    calls: Vec<(&'a RecoveredCall, Option<ValueId>)>,
    /// The readable-text layer (`readable_text`): parameters joined to the
    /// typed values they flow into, the return type, stack buffers and
    /// byte-pointer arithmetic.
    readable: bool,
    /// The readable-declarations layer (`readable_declarations`): the
    /// function's own prototype found by its symbol, `const`-only spelling
    /// differences merged, and the tail calls of `void` callees.
    declarations: bool,
    /// The named-types layer (`PassSet::NAMED_TYPES`): signed library types
    /// where every reader reads the bits alike, and the reads of a narrow
    /// parameter's low bits typed by the function's own prototype.
    named: bool,
    /// The propagated-types layer (`PassSet::PROPAGATED_TYPES`): a join
    /// with the entry value of a register no argument is passed in links
    /// nothing (`Pass::undefined_entry`).
    propagated: bool,
    table: &'a CallTable,
    /// The callee-types layer (`PassSet::CALLEE_TYPES`): the signatures
    /// the texts of the image's own functions give themselves, by entry,
    /// for the direct calls no prototype types (`Pass::collect_bodies`).
    bodies: HashMap<u64, Arc<BodySignature>>,
    /// The array-types layer (`PassSet::ARRAY_TYPES`): a group of an
    /// unsigned integer type a signed comparison reads is no group
    /// (`Pass::read_as_signed`).
    arrays: bool,
    /// The array-types layer: the target whose libc or Win32 structure
    /// layouts type pointers to those structures (`known::AbiLayouts`).
    layouts: Option<known::AbiLayouts>,
    /// A pointer the text steps by a constant may be typed, the emitter
    /// scaling the step (`SemanticProfile::scales_typed_pointer_steps`).
    scales_steps: bool,
    /// The wrapper-pointer layer (`PassSet::WRAPPER_STRUCT_POINTERS`) of
    /// the profile callees are read under: a frame object whose address a
    /// call passes where the callee's own signature reads a built-in
    /// structure pointer takes that structure (`named_objects`).
    wrapper_structs: bool,
    /// The use-types layer (`PassSet::USE_TYPES`), over the array-types
    /// layer and the ones below it.
    use_types: bool,
    /// The entry-spill-types layer (`PassSet::ENTRY_SPILL_TYPES`), over
    /// the use-types layer: a frame slot that only holds the entry value of
    /// an argument register joins its loads to that value
    /// (`Pass::entry_spills`).
    spills: bool,
    /// The slot-types layer (`PassSet::SLOT_TYPES`), over the
    /// entry-spill-types layer (`slots`).
    slots: bool,
    /// The byte-access layer (`PassSet::BYTE_ACCESS`), over the slot-types
    /// layer.
    byte_access: bool,
    /// The stack pointer the slot-types layer reads frame slots from: an
    /// ARM32 function's too.
    slot_sp: Option<VarId>,
    /// The argument registers of the convention, ARM32's too.
    slot_registers: &'static [&'static str],
    /// The named-objects layer (`PassSet::NAMED_OBJECTS`), over the
    /// use-types layer: the target whose structures type frame objects.
    objects: Option<objects::Target>,
    /// Semantic bit 108: parameters typed from the image's call evidence.
    caller_structs: bool,
    /// Profile bit 94: pointer types across comparisons (`slots`) and
    /// from the format strings calls no prototype types are handed
    /// (`Pass::wrapper_format_facts`).
    pointer_evidence: bool,
    /// Profile bit 96: parameters typed from the pointer types the image's
    /// call evidence forwards (`CalleeSource::forwarded_pointers`).
    forwarded_pointers: bool,
}

/// The width of the integer type `ty` points at, if it is a pointer to one.
fn pointee_bits(ty: &LibType) -> Option<u16> {
    match ty.pointee()? {
        Pointee::Type(inner) if matches!(inner.class, TyClass::Signed | TyClass::Unsigned) => {
            Some(u16::from(inner.bytes) * 8)
        }
        _ => None,
    }
}

/// The bytes of the element a pointer type points at, for scaling a printed
/// byte step by C's pointer arithmetic: an integer or pointer element, or a
/// structure's layout size. Function pointers and opaque pointees have none.
fn pointee_bytes(ty: &LibType) -> Option<u64> {
    match ty.pointee()? {
        Pointee::Type(inner)
            if matches!(
                inner.class,
                TyClass::Signed | TyClass::Unsigned | TyClass::Pointer(_)
            ) =>
        {
            Some(u64::from(inner.bytes))
        }
        Pointee::Struct(layout) => Some(u64::from(layout.size)),
        _ => None,
    }
}

/// Run the pass. `format` and `architecture` are the image's (as in the
/// graph's side information).
pub fn infer(
    function: &Function,
    table: &CallTable,
    callees: &dyn CalleeSource,
    format: &str,
    architecture: &str,
) -> Typing {
    infer_with(function, table, callees, format, architecture, false)
}

/// [`infer`], with the readable-text layer's extensions when `readable`
/// (`super::readable_text`).
pub fn infer_with(
    function: &Function,
    table: &CallTable,
    callees: &dyn CalleeSource,
    format: &str,
    architecture: &str,
    readable: bool,
) -> Typing {
    infer_layers(
        function,
        table,
        callees,
        format,
        architecture,
        readable,
        false,
        false,
        false,
        None,
    )
}

/// [`infer_with`], with the readable-declarations layer's additions when
/// `declarations` (`super::readable_declarations`), the named-types
/// layer's when `named` (`PassSet::NAMED_TYPES`), the propagated-types
/// layer's when `propagated` (`PassSet::PROPAGATED_TYPES`), and the
/// callee-types layer's when `callee_types` names the profile the image's
/// own callees are decompiled under (`PassSet::CALLEE_TYPES`).
#[allow(clippy::too_many_arguments)]
pub fn infer_layers(
    function: &Function,
    table: &CallTable,
    callees: &dyn CalleeSource,
    format: &str,
    architecture: &str,
    readable: bool,
    declarations: bool,
    named: bool,
    propagated: bool,
    callee_types: Option<&'static SemanticProfile>,
) -> Typing {
    infer_all(
        function,
        table,
        callees,
        format,
        architecture,
        readable,
        declarations,
        named,
        propagated,
        callee_types,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
    )
}

/// [`infer_layers`], with the array-types layer's rule when `arrays`
/// (`PassSet::ARRAY_TYPES`): an unsigned integer type is given to no group
/// a signed comparison reads.
#[allow(clippy::too_many_arguments)]
pub fn infer_all(
    function: &Function,
    table: &CallTable,
    callees: &dyn CalleeSource,
    format: &str,
    architecture: &str,
    readable: bool,
    declarations: bool,
    named: bool,
    propagated: bool,
    callee_types: Option<&'static SemanticProfile>,
    arrays: bool,
    use_types: bool,
    spills: bool,
    slots: bool,
    byte_access: bool,
    named_objects: bool,
    caller_structs: bool,
    pointer_evidence: bool,
    forwarded_pointers: bool,
) -> Typing {
    let Some(abi) = AbiId::default_for(format, architecture) else {
        return Typing::default();
    };
    let sp = (0..function.vars.len())
        .filter_map(|index| VarId::try_from(index).ok())
        .find(|&var| {
            ["rsp", "sp", "esp"]
                .iter()
                .any(|name| function.var_is(var, name))
        });
    let mut pass = Pass {
        function,
        callees,
        model: abi.model().data_model,
        family: Family::for_format(format),
        convention: calls::convention_for_image(format, architecture),
        sp,
        users: OnceCell::new(),
        signatures: RefCell::new(vec![None; table.calls.len()]),
        slot_arguments: OnceCell::new(),
        slot_parameters: OnceCell::new(),
        byte_candidates: OnceCell::new(),
        live: Vec::new(),
        memory: Vec::new(),
        calls: Vec::new(),
        readable,
        declarations,
        named: named && declarations && readable,
        propagated: propagated && named && declarations && readable,
        table,
        bodies: HashMap::new(),
        arrays: arrays && propagated && named && declarations && readable,
        layouts: (arrays && propagated && named && declarations && readable)
            .then(|| known::AbiLayouts::for_image(format, architecture))
            .flatten(),
        scales_steps: callee_types.is_some_and(SemanticProfile::scales_typed_pointer_steps),
        wrapper_structs: callee_types.is_some_and(SemanticProfile::has_wrapper_struct_pointers),
        use_types: use_types && arrays && propagated && named && declarations && readable,
        spills: spills && use_types && arrays && propagated && named && declarations && readable,
        slots: false,
        byte_access: false,
        slot_sp: None,
        slot_registers: &[],
        objects: (named_objects && use_types && arrays && readable)
            .then(|| objects::Target::for_image(format, architecture))
            .flatten(),
        caller_structs: caller_structs
            && use_types
            && arrays
            && propagated
            && named
            && declarations
            && readable
            && format == "elf"
            && architecture == "x86_64",
        pointer_evidence: pointer_evidence
            && use_types
            && arrays
            && propagated
            && named
            && declarations
            && readable
            && slots
            && spills
            && format == "elf"
            && architecture == "x86_64",
        forwarded_pointers: forwarded_pointers
            && caller_structs
            && use_types
            && arrays
            && propagated
            && named
            && declarations
            && readable
            && format == "elf"
            && architecture == "x86_64",
    };
    if slots && pass.spills {
        pass.slots = true;
        pass.byte_access = byte_access;
        pass.slot_sp = sp;
        if let Some(convention) = pass.convention {
            pass.slot_registers = calls::argument_registers(convention);
        } else if architecture == "arm" {
            pass.slot_sp = (0..function.vars.len())
                .filter_map(|index| VarId::try_from(index).ok())
                .find(|&var| function.var_is(var, "arm_r13"));
            pass.slot_registers = &["arm_r0", "arm_r1", "arm_r2", "arm_r3"];
        }
    }
    if propagated && named && declarations && readable {
        pass.bodies = pass.collect_bodies(callee_types);
    }
    pass.index(table);
    let (prototyped, integer_args, argument_types) = pass.prototype_arguments(table);
    let mut typing = pass.run();
    typing.prototyped = prototyped;
    typing.integer_args = integer_args;
    typing.argument_types = argument_types;
    typing
}

/// The integer results of the calls whose callee's prototype declares no
/// result (`void`), with the callees' names and whether a symbol's name
/// gave the prototype (readable-declarations layer). The register such a
/// call leaves is no value of the callee's. None when a tail call of the
/// function may return a result: its returns then decide nothing alone.
///
/// With `callee_types` (the callee-types layer), a callee no prototype
/// types whose own text is declared `void` counts too.
pub fn void_call_results(
    function: &Function,
    table: &CallTable,
    callees: &dyn CalleeSource,
    format: &str,
    architecture: &str,
    callee_types: Option<&'static SemanticProfile>,
) -> Vec<(ValueId, VoidCallee)> {
    let Some(abi) = AbiId::default_for(format, architecture) else {
        return Vec::new();
    };
    let mut pass = Pass {
        function,
        callees,
        model: abi.model().data_model,
        family: Family::for_format(format),
        convention: calls::convention_for_image(format, architecture),
        sp: None,
        users: OnceCell::new(),
        signatures: RefCell::new(vec![None; table.calls.len()]),
        slot_arguments: OnceCell::new(),
        slot_parameters: OnceCell::new(),
        byte_candidates: OnceCell::new(),
        live: Vec::new(),
        memory: Vec::new(),
        calls: Vec::new(),
        readable: true,
        declarations: true,
        named: false,
        propagated: false,
        table,
        bodies: HashMap::new(),
        arrays: false,
        layouts: None,
        scales_steps: callee_types.is_some_and(SemanticProfile::scales_typed_pointer_steps),
        wrapper_structs: callee_types.is_some_and(SemanticProfile::has_wrapper_struct_pointers),
        use_types: false,
        spills: false,
        slots: false,
        byte_access: false,
        slot_sp: None,
        slot_registers: &[],
        objects: None,
        caller_structs: false,
        pointer_evidence: false,
        forwarded_pointers: false,
    };
    pass.bodies = pass.collect_bodies(callee_types);
    let tails_void = function.blocks.iter().enumerate().all(|(index, block)| {
        !matches!(block.term, Terminator::TailCall { .. })
            || table
                .of_block(index as u32)
                .is_some_and(|call| pass.void_callee(call).is_some())
    });
    if !tails_void {
        return Vec::new();
    }
    table
        .calls
        .iter()
        .filter(|call| !call.tail)
        .filter_map(|call| {
            let result = call.result?;
            Some((result, pass.void_callee(call)?))
        })
        .collect()
}

/// The union-find root of `x`.
fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

impl<'a> Pass<'a> {
    fn value(&self, id: ValueId) -> &'a super::hir::Value {
        self.function.value(id)
    }

    /// The readers of each value the blocks hold, in block order.
    fn users(&self) -> &super::by_value::ByValue<ValueId> {
        self.users.get_or_init(|| {
            let function = self.function;
            let mut users = super::by_value::ByValue::default();
            for block in &function.blocks {
                for &id in block.phis.iter().chain(&block.body) {
                    function
                        .value(id)
                        .op
                        .for_each_operand(|operand| users.push(operand, id));
                }
            }
            users.settle();
            users
        })
    }

    fn index(&mut self, table: &'a CallTable) {
        let function = self.function;
        for (index, block) in function.blocks.iter().enumerate() {
            for &id in block.phis.iter().chain(&block.body) {
                self.live.push(id);
                match &function.value(id).op {
                    Op::Call(site) => {
                        if let Some(call) = table.of_value(id) {
                            let target = match site.target {
                                Target::Indirect { value } => Some(value),
                                Target::Direct { .. } => None,
                            };
                            self.calls.push((call, target));
                        }
                    }
                    Op::Load { .. } | Op::Store { .. } | Op::OpaqueEffect { memory: true, .. }
                        if self.slots =>
                    {
                        self.memory.push(id);
                    }
                    _ => {}
                }
            }
            if let Terminator::TailCall { site, .. } = &block.term
                && let Some(call) = table.of_block(index as u32)
            {
                let target = match site.target {
                    Target::Indirect { value } => Some(value),
                    Target::Direct { .. } => None,
                };
                self.calls.push((call, target));
            }
        }
    }

    /// The propagated-types layer: whether `id` is the entry value of a
    /// register the convention passes no argument in (`rax` under the
    /// System V convention). No caller gives the function a value there,
    /// so two joins that both take it on some path hold nothing in common:
    /// joining through it would give one register's later values the type
    /// of another's (a `getpwuid` result's type to a `strdup` copy reached
    /// only by a join with the entry `rax`).
    fn undefined_entry(&self, id: ValueId) -> bool {
        let Op::LiveIn(var) = self.value(id).op else {
            return false;
        };
        let Some(convention) = self.convention else {
            return false;
        };
        Some(var) != self.sp
            && !calls::argument_registers(convention)
                .iter()
                .any(|name| self.function.var_is(var, name))
    }

    /// The variables of the registers `names`.
    fn named_vars(&self, names: &[&str]) -> Vec<VarId> {
        let vars = self.function.vars.iter().enumerate();
        vars.filter_map(|(index, info)| {
            let crate::ssa::Variable::Register { root } = &info.variable else {
                return None;
            };
            // The last bytes tell most names apart.
            let named = names.iter().any(|name| {
                name.len() == root.len()
                    && name.as_bytes().last() == root.as_bytes().last()
                    && *name == *root
            });
            named.then(|| VarId::try_from(index).ok()).flatten()
        })
        .collect()
    }

    fn stack_offset(&self, value: ValueId) -> Option<i64> {
        calls::entry_stack_offset(self.function, value, self.sp?)
    }

    fn slot_of(&self, address: ValueId) -> Option<Slot> {
        if let Some(offset) = self.stack_offset(address) {
            return Some(Slot::Stack(offset));
        }
        match self.value(address).op {
            // A null or small constant is no object's address (`NULL` for
            // an optional out-parameter).
            Op::Const(constant) => u64::try_from(constant.get())
                .ok()
                .filter(|&address| address >= 0x10000)
                .map(Slot::Global),
            _ => None,
        }
    }

    /// The prototype of a call and how its arguments line up: looked up
    /// once for a call of the table.
    fn signature(&self, call: &RecoveredCall) -> Signature {
        let index = (call as *const RecoveredCall as usize)
            .wrapping_sub(self.table.calls.as_ptr() as usize)
            / std::mem::size_of::<RecoveredCall>().max(1);
        if !self
            .table
            .calls
            .get(index)
            .is_some_and(|row| std::ptr::eq(row, call))
        {
            return self.look_up_signature(call);
        }
        if let Some(&Some(known)) = self.signatures.borrow().get(index) {
            return known;
        }
        let found = self.look_up_signature(call);
        self.signatures.borrow_mut()[index] = Some(found);
        found
    }

    fn look_up_signature(&self, call: &RecoveredCall) -> Signature {
        // The use-types layer's documented declarations (`declared`): call
        // recovery took the arguments from the row and says so.
        if call.arity == Source::Prototype
            && call.signature_evidence == Some(calls::SignatureEvidence::DocumentedDeclaration)
        {
            let row = declared::by_name(call.name.as_deref()?)?;
            return Some((
                CallSig::Known(row),
                Mapping::ByIndex,
                ProtoSource::BuiltInTable,
            ));
        }
        if call.arity == Source::Prototype {
            let callee = if let Some(import) = call.import {
                let transfer = self.function.imports.get(import as usize)?;
                Callee::Import {
                    library: &transfer.target.library.text,
                    name: transfer.target.name.as_ref().map(|name| name.text.as_str()),
                    ordinal: transfer.target.ordinal,
                }
            } else if let Some(slot) = call.slot {
                Callee::Slot(slot)
            } else {
                Callee::Address(call.target?)
            };
            let prototype = self.callees.prototype(&callee)?;
            let row = protos::by_row_id(protos::RowId(prototype.row))?;
            if row.is_unprototyped() || call.args.len() > row.param_count() && !row.is_variadic() {
                return None;
            }
            return Some((
                CallSig::Proto(row),
                Mapping::ByIndex,
                ProtoSource::BuiltInTable,
            ));
        }
        if call.kind == calls::CalleeKind::Symbol
            && call.inferred.is_none()
            && let Some(name) = call.name.as_deref()
        {
            if self.model.pointer_bytes() == 8
                && let Some(row) = known::openssl(name)
            {
                return Some((CallSig::Known(row), Mapping::ByPlace, ProtoSource::Symbol));
            }
            let row = protos::lookup_exact(self.family?, name)?;
            if row.is_unprototyped() {
                return None;
            }
            return Some((CallSig::Proto(row), Mapping::ByPlace, ProtoSource::Symbol));
        }
        None
    }

    /// The calls whose callee has a prototype, and the arguments that pass
    /// an integer parameter of it (not a variadic one); and every argument
    /// that passes an integer or pointer parameter, with its type.
    #[allow(clippy::type_complexity)]
    fn prototype_arguments(
        &self,
        table: &CallTable,
    ) -> (
        IdSet<super::origin::InsnIx>,
        HashSet<(super::origin::InsnIx, ValueId)>,
        Vec<ArgumentType>,
    ) {
        let mut prototyped = IdSet::default();
        let mut integer = HashSet::new();
        let mut typed = Vec::new();
        for call in &table.calls {
            let Some((signature, mapping, _)) = self.signature(call) else {
                continue;
            };
            prototyped.insert(call.instruction);
            let (params, _, variadic) = self.types(signature);
            let fixed = mapping == Mapping::ByIndex && !variadic && params.len() == call.args.len();
            for (index, (_, ty)) in params.into_iter().enumerate() {
                if mapping == Mapping::ByPlace && matches!(ty.class, TyClass::Other) {
                    break;
                }
                if matches!(ty.class, TyClass::Other) {
                    continue;
                }
                if let Some(value) = self.argument(call, mapping, index) {
                    let is_integer = matches!(ty.class, TyClass::Signed | TyClass::Unsigned);
                    if is_integer {
                        integer.insert((call.instruction, value));
                    }
                    typed.push(ArgumentType {
                        value,
                        spelling: ty.spelling,
                        bytes: ty.bytes,
                        fixed_integer: fixed && is_integer,
                    });
                }
            }
        }
        (prototyped, integer, typed)
    }

    /// The callee when its prototype declares no result (`void`), or, with
    /// no prototype, when its own text is declared `void` (the callee-types
    /// layer). The latter only where the return register is no argument
    /// register (x86-64), so what the callee leaves there is never a value
    /// it was given.
    fn void_callee(&self, call: &RecoveredCall) -> Option<VoidCallee> {
        let Some((signature, _, source)) = self.signature(call) else {
            let body = self.body_of(call)?;
            let x86_64 = matches!(
                self.convention,
                Some(CallConvention::SysvAmd64 | CallConvention::MicrosoftX64)
            );
            return (x86_64 && body.returns == BodyReturn::Void).then(|| VoidCallee {
                name: body.name.clone(),
                by_symbol: false,
                from_body: true,
            });
        };
        let (_, ret, _) = self.types(signature);
        if ret.is_some() {
            return None;
        }
        Some(VoidCallee {
            name: match signature {
                CallSig::Proto(row) => row.symbol().to_owned(),
                CallSig::Known(row) => row.name.to_owned(),
            },
            by_symbol: source == ProtoSource::Symbol,
            from_body: false,
        })
    }

    /// The readable-declarations layer's `void` evidence: each tail call
    /// whose callee's prototype declares no result, by block, and the
    /// function's own `void` prototype by its symbol.
    fn void_exits(&self) -> VoidExits {
        let mut exits = VoidExits::default();
        if !self.declarations {
            return exits;
        }
        for (index, block) in self.function.blocks.iter().enumerate() {
            if !matches!(block.term, Terminator::TailCall { .. }) {
                continue;
            }
            if let Some(call) = self.table.of_block(index as u32)
                && let Some(callee) = self.void_callee(call)
            {
                exits.tails.push((index as u32, callee));
            }
        }
        exits.own = self.own_void();
        exits
    }

    /// The callee-types layer: the signatures the texts of the image's own
    /// functions give themselves, for the first [`MAX_BODY_SIGNATURES`]
    /// distinct targets of direct calls that no prototype types, in
    /// call-table order. Each is read under `profile`, the profile without
    /// this layer, so no answer depends on another's.
    fn collect_bodies(
        &self,
        profile: Option<&'static SemanticProfile>,
    ) -> HashMap<u64, Arc<BodySignature>> {
        let mut bodies = HashMap::new();
        let Some(profile) = profile else {
            return bodies;
        };
        let mut asked: Vec<u64> = Vec::new();
        for call in &self.table.calls {
            let Some(target) = self.body_target(call) else {
                continue;
            };
            if asked.contains(&target) {
                continue;
            }
            if asked.len() >= MAX_BODY_SIGNATURES {
                break;
            }
            asked.push(target);
            if let Some(body) = self.callees.body_signature(target, profile)
                && !body.is_empty()
            {
                bodies.insert(target, body);
            }
        }
        bodies
    }

    /// The image function a call reaches directly when no prototype types
    /// the call.
    fn body_target(&self, call: &RecoveredCall) -> Option<u64> {
        if !matches!(
            call.kind,
            calls::CalleeKind::Symbol | calls::CalleeKind::Address
        ) || call.import.is_some()
            || call.slot.is_some()
            || self.signature(call).is_some()
        {
            return None;
        }
        call.target
    }

    /// The signature the callee's own text gives itself (callee-types
    /// layer).
    fn body_of(&self, call: &RecoveredCall) -> Option<&Arc<BodySignature>> {
        if self.bodies.is_empty() {
            return None;
        }
        self.bodies.get(&self.body_target(call)?)
    }

    /// Facts from the signatures of the callees' own texts (callee-types
    /// layer): each argument a typed parameter of the callee receives and
    /// each typed result, as the prototype of the callee would give them,
    /// without the memory a pointer argument points at.
    fn body_facts(
        &self,
        calls: &[(&RecoveredCall, Option<ValueId>)],
    ) -> BTreeMap<ValueId, Vec<Fact>> {
        let mut facts: BTreeMap<ValueId, Vec<Fact>> = BTreeMap::new();
        let mut no_slots: BTreeMap<Slot, Vec<Fact>> = BTreeMap::new();
        for &(call, _) in calls {
            let Some(body) = self.body_of(call) else {
                continue;
            };
            let via: Rc<str> = body.name.as_str().into();
            for (index, ty) in body.params.iter().enumerate() {
                let Some(ty) = ty else {
                    continue;
                };
                let Some(value) = self.argument(call, Mapping::ByPlace, index) else {
                    continue;
                };
                let role: Rc<str> = format!("argument {index}").into();
                let ty = Rc::new(ty.lib());
                self.argument_fact(
                    value,
                    &ty,
                    ProtoSource::CalleeBody,
                    &via,
                    &role,
                    &mut facts,
                    &mut no_slots,
                );
            }
            if let BodyReturn::Typed(ty) = &body.returns
                && let Some(result) = call.result
            {
                let fact = Fact {
                    ty: Rc::new(ty.lib()),
                    source: ProtoSource::CalleeBody,
                    via,
                    role: "result".into(),
                };
                self.result_fact(result, fact, &mut facts);
            }
        }
        facts
    }

    /// Semantic bit 108: facts for the entry values of the register
    /// parameters the image's call evidence gives a structure
    /// (`CalleeSource::caller_structs`).
    /// Profile bit 96 adds the pointer types the call evidence forwards
    /// (`CalleeSource::forwarded_pointers`) to the positions without a
    /// structure.
    fn call_evidence_facts(&self) -> BTreeMap<ValueId, Vec<Fact>> {
        let mut facts: BTreeMap<ValueId, Vec<Fact>> = BTreeMap::new();
        if !self.caller_structs || self.convention != Some(CallConvention::SysvAmd64) {
            return facts;
        }
        // Bit 96 asks first: the image's call evidence is then read once,
        // with the forwarded types, and answers the structures too.
        let forwarded = if self.forwarded_pointers {
            self.callees.forwarded_pointers(self.function.entry)
        } else {
            calls::CallerStructs::default()
        };
        let answer = self.callees.caller_structs(self.function.entry);
        if answer.is_empty() && forwarded.is_empty() {
            return facts;
        }
        let registers = calls::argument_registers(CallConvention::SysvAmd64);
        for (index, known) in answer.0.iter().enumerate() {
            let typed = match *known {
                Some((row, param)) => self.structure(row, param),
                None => forwarded.0[index].and_then(|(row, param)| self.forwarded(row, param)),
            };
            let (Some(register), Some((ty, via))) = (registers.get(index), typed) else {
                continue;
            };
            let Some(var) = (0..self.function.vars.len())
                .filter_map(|var| VarId::try_from(var).ok())
                .find(|&var| self.function.var_is(var, register))
            else {
                continue;
            };
            let ty = Rc::new(ty);
            let via: Rc<str> = via.into();
            let role: Rc<str> = format!("parameter {index}").into();
            for (id, value) in self.function.values.iter().enumerate() {
                if value.op == Op::LiveIn(var) && value.bits == 64 {
                    facts.entry(id as ValueId).or_default().push(Fact {
                        ty: ty.clone(),
                        source: ProtoSource::CallEvidence,
                        via: via.clone(),
                        role: role.clone(),
                    });
                }
            }
        }
        facts
    }

    /// The type of parameter `param` of the prototype row `row`, a pointer
    /// to neither code nor a structure (profile bit 96), spelled without
    /// `const`, and what it was read from.
    fn forwarded(&self, row: u32, param: u8) -> Option<(LibType, &'static str)> {
        let sig = protos::by_row_id(protos::RowId(row))?;
        let ty = sig.params().nth(usize::from(param))?.ty;
        let TypeKind::Pointer { pointee, .. } = ty.resolved().kind() else {
            return None;
        };
        if matches!(
            pointee.resolved().kind(),
            TypeKind::Function(_) | TypeKind::Struct(_) | TypeKind::Union(_)
        ) {
            return None;
        }
        // Every prototype parameter of this plain spelling gives the same
        // answer (`call_pointers::pointees`), so neither the spelling nor
        // the evidence names the one this row happens to be.
        let mut lib = from_proto(ty, self.model);
        lib.spelling = plain_spelling(ty)?;
        Some((lib, "forwarding calls"))
    }

    /// A pointer to the structure that parameter `param` of the prototype
    /// row `row` points at, without its `const`, and the prototype's name.
    /// The pointee is opaque: the evidence names the structure, not that
    /// each access of the body is one of its fields, and a field path
    /// through a nested member need not compile where the structure is
    /// declared otherwise.
    fn structure(&self, row: u32, param: u8) -> Option<(LibType, &'static str)> {
        let sig = protos::by_row_id(protos::RowId(row))?;
        let ty = sig.params().nth(usize::from(param))?.ty;
        let TypeKind::Pointer { pointee, .. } = ty.resolved().kind() else {
            return None;
        };
        // The canonical name keeps the tag's own kind.
        let named = match pointee.resolved().kind() {
            TypeKind::Struct(tag) => format!("struct {tag}"),
            TypeKind::Union(tag) => format!("union {tag}"),
            _ => return None,
        };
        let ty = LibType::pointer(
            &format!("{} *", pointee.render()),
            8,
            Pointee::Opaque,
            &named,
            &named,
        );
        Some((ty, sig.symbol()))
    }

    /// The entry-spill-types layer: a `char *` for each argument a `%s`
    /// conversion of a printf-style call's constant format string consumes
    /// (`calls::printf_string_arguments`), as facts that type only what no
    /// documented fact types. Only the System V AMD64 and AAPCS64
    /// conventions, whose integer-class arguments take the next integer
    /// location whatever the floating-point ones do, and a call whose
    /// arguments recovery laid out from the function's prototype.
    fn format_facts(
        &self,
        calls: &[(&RecoveredCall, Option<ValueId>)],
        facts: &mut BTreeMap<ValueId, Vec<Fact>>,
    ) {
        let mut no_slots: BTreeMap<Slot, Vec<Fact>> = BTreeMap::new();
        let mut string: Option<Rc<LibType>> = None;
        for &(call, _) in calls {
            let Some((CallSig::Proto(row), mapping, _)) = self.signature(call) else {
                continue;
            };
            // Without the slot-types layer, only a call whose argument
            // count the format gave.
            if mapping != Mapping::ByIndex && !self.slots
                || !row.is_variadic()
                || !matches!(
                    call.convention.or(self.convention),
                    Some(CallConvention::SysvAmd64 | CallConvention::Aapcs64)
                )
            {
                continue;
            }
            let fixed = row.params().count();
            let Some(format) = fixed
                .checked_sub(1)
                .and_then(|index| self.argument(call, mapping, index))
            else {
                continue;
            };
            let Op::Const(constant) = self.value(format).op else {
                continue;
            };
            let Some(text) = u64::try_from(constant.get())
                .ok()
                .and_then(|address| self.format_text(address))
            else {
                continue;
            };
            let Some(strings) = calls::printf_string_arguments(row.symbol(), &text) else {
                continue;
            };
            let via: Rc<str> = row.symbol().into();
            let ty = string
                .get_or_insert_with(|| {
                    Rc::new(LibType::pointer(
                        "char *",
                        self.model.pointer_bytes(),
                        Pointee::Type(Rc::new(LibType::integer("char", 1, true))),
                        "i8",
                        "int8_t",
                    ))
                })
                .clone();
            for (offset, is_string) in strings.into_iter().enumerate() {
                let index = fixed + offset;
                let Some(arg) = self.argument(call, mapping, index) else {
                    break;
                };
                if !is_string {
                    continue;
                }
                let role: Rc<str> = format!("argument {index} (a %s of the format)").into();
                self.argument_fact(
                    arg,
                    &ty,
                    ProtoSource::FormatString,
                    &via,
                    &role,
                    facts,
                    &mut no_slots,
                );
            }
        }
    }

    /// Profile bit 94: a direct call no prototype types that is handed a
    /// printf-style format string, a constant one or a message translated
    /// by `gettext`, `dgettext` or `dcgettext`, passes the values its
    /// conversions read in the argument locations after it, as a wrapper
    /// of `vprintf` takes them: the argument of a `%s` conversion is a
    /// `char *`. The callee must read every argument register after the
    /// format, as a variadic function's `va_start` saves them: one taking a
    /// `va_list`, or a string that is data (`register_conv("%s", f)`),
    /// reads only its fixed parameters. Only the first format a call is
    /// handed counts, a format with a conversion the parser does not take
    /// counts for nothing, and the facts are weak: they type only what
    /// nothing documented types.
    fn wrapper_format_facts(
        &self,
        calls: &[(&RecoveredCall, Option<ValueId>)],
        facts: &mut BTreeMap<ValueId, Vec<Fact>>,
    ) {
        if !matches!(self.convention, Some(CallConvention::SysvAmd64)) {
            return;
        }
        let mut no_slots: BTreeMap<Slot, Vec<Fact>> = BTreeMap::new();
        let mut string: Option<Rc<LibType>> = None;
        let registers = calls::argument_registers(CallConvention::SysvAmd64).len();
        for &(call, _) in calls {
            if self.signature(call).is_some()
                || call
                    .convention
                    .is_some_and(|c| c != CallConvention::SysvAmd64)
            {
                continue;
            }
            let mut found = None;
            for index in 0..registers {
                let Some(arg) = self.argument(call, Mapping::ByPlace, index) else {
                    continue;
                };
                let text = match self.value(arg).op {
                    Op::Const(constant) => u64::try_from(constant.get())
                        .ok()
                        .and_then(|address| self.callees.string_at(address))
                        .and_then(|(text, wide)| (!wide).then_some(text)),
                    Op::CallResult { .. } => {
                        translated::message(self.function, self.table, self.callees, arg)
                            .map(str::to_owned)
                    }
                    _ => None,
                };
                if let Some(text) = text.filter(|text| text.contains('%')) {
                    found = Some((index, text));
                    break;
                }
            }
            let Some((index, text)) = found else {
                continue;
            };
            let after = ((1u32 << registers) - 1) & !((1u32 << (index + 1)) - 1);
            let variadic = call.target.is_some_and(|target| {
                self.callees
                    .argument_reads(target, CallConvention::SysvAmd64)
                    .is_some_and(|reads| reads & after == after)
            });
            if !variadic {
                continue;
            }
            let Some(strings) = calls::printf_string_arguments("printf", &text) else {
                continue;
            };
            if !strings.contains(&true) {
                continue;
            }
            let via: Rc<str> = call.name.as_deref().unwrap_or("a format wrapper").into();
            let ty = string
                .get_or_insert_with(|| {
                    Rc::new(LibType::pointer(
                        "char *",
                        self.model.pointer_bytes(),
                        Pointee::Type(Rc::new(LibType::integer("char", 1, true))),
                        "i8",
                        "int8_t",
                    ))
                })
                .clone();
            for (offset, is_string) in strings.into_iter().enumerate() {
                let at = index + 1 + offset;
                if at >= registers {
                    break;
                }
                let Some(arg) = self.argument(call, Mapping::ByPlace, at) else {
                    break;
                };
                if !is_string {
                    continue;
                }
                let role: Rc<str> =
                    format!("argument {at} (a %s of the format it is handed)").into();
                self.argument_fact(
                    arg,
                    &ty,
                    ProtoSource::FormatWrapper,
                    &via,
                    &role,
                    facts,
                    &mut no_slots,
                );
            }
        }
    }

    /// The format string at `address`. The slot-types layer also reads one
    /// the linker keeps as the end of a longer string (`"%s"`), and the
    /// conversions of one too long to read whole that come before the cut.
    fn format_text(&self, address: u64) -> Option<String> {
        match self.callees.string_at(address) {
            Some((text, wide)) => return (!wide).then_some(text),
            None if !self.slots => return None,
            None => {}
        }
        let window = self
            .callees
            .constant_literals()?
            .string_window(address, MAX_FORMAT_BYTES)?;
        let end = window.bytes.iter().position(|&byte| byte == 0);
        let mut bytes = &window.bytes[..end.unwrap_or(window.bytes.len())];
        // A conversion the cut may go through.
        if end.is_none()
            && let Some(last) = bytes.iter().rposition(|&byte| byte == b'%')
            && bytes.len() - last < 16
        {
            bytes = &bytes[..last];
        }
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    /// The recovered argument that holds parameter `index`.
    fn argument(&self, call: &RecoveredCall, mapping: Mapping, index: usize) -> Option<ValueId> {
        match mapping {
            Mapping::ByIndex => call.args.get(index).map(|arg| arg.value),
            Mapping::ByPlace => {
                let convention = call.convention.or(self.convention)?;
                let registers = calls::argument_registers(convention);
                let wanted = match registers.get(index) {
                    Some(register) => Err(*register),
                    None => {
                        let extra = (index - registers.len()) as u32;
                        let home = match convention {
                            CallConvention::MicrosoftX64 => 0x20,
                            CallConvention::SysvAmd64 | CallConvention::Aapcs64 => 0,
                            _ => return None,
                        };
                        Ok(home + 8 * extra)
                    }
                };
                call.args
                    .iter()
                    .find(|arg| match (arg.place, wanted) {
                        (ArgPlace::Register(var), Err(register)) => {
                            self.function.var_is(var, register)
                        }
                        (ArgPlace::Stack { offset }, Ok(wanted)) => offset == wanted,
                        _ => false,
                    })
                    .map(|arg| arg.value)
            }
        }
    }

    /// The parameter and result types of a signature.
    fn types(&self, signature: CallSig) -> (Vec<(Option<String>, LibType)>, Option<LibType>, bool) {
        match signature {
            CallSig::Proto(row) => {
                let params = row
                    .params()
                    .map(|param| {
                        (
                            param.name.map(str::to_owned),
                            from_proto_in(param.ty, self.model, self.layouts),
                        )
                    })
                    .collect();
                let ret = row.return_type();
                let ret = (!ret.is_void()).then(|| from_proto_in(ret, self.model, self.layouts));
                (params, ret, row.is_variadic())
            }
            CallSig::Known(row) => (
                row.params
                    .iter()
                    .map(|(name, ty)| (Some((*name).to_owned()), from_known(ty)))
                    .collect(),
                row.ret.as_ref().map(from_known),
                row.variadic,
            ),
        }
    }

    /// Facts for the arguments and the result of one call.
    fn call_facts(
        &self,
        call: &RecoveredCall,
        signature: CallSig,
        mapping: Mapping,
        source: ProtoSource,
        via: Rc<str>,
        facts: &mut BTreeMap<ValueId, Vec<Fact>>,
        slots: &mut BTreeMap<Slot, Vec<Fact>>,
    ) {
        let (params, ret, _variadic) = self.types(signature);
        for (index, (name, ty)) in params.into_iter().enumerate() {
            // A floating-point parameter takes no integer location: the
            // later parameters' locations are not the next ones.
            if mapping == Mapping::ByPlace && matches!(ty.class, TyClass::Other) {
                break;
            }
            let Some(value) = self.argument(call, mapping, index) else {
                continue;
            };
            let role: Rc<str> = match name {
                Some(name) => format!("argument {index} ({name})").into(),
                None => format!("argument {index}").into(),
            };
            let ty = Rc::new(ty);
            self.argument_fact(value, &ty, source, &via, &role, facts, slots);
        }
        if let (Some(ret), Some(result)) = (ret, call.result) {
            let fact = Fact {
                ty: Rc::new(ret),
                source,
                via,
                role: "result".into(),
            };
            self.result_fact(result, fact, facts);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn argument_fact(
        &self,
        value: ValueId,
        ty: &Rc<LibType>,
        source: ProtoSource,
        via: &Rc<str>,
        role: &Rc<str>,
        facts: &mut BTreeMap<ValueId, Vec<Fact>>,
        slots: &mut BTreeMap<Slot, Vec<Fact>>,
    ) {
        // The memory a pointer argument points to, when the pointee has a
        // size and the address is a stack slot or a constant.
        if let Some(slot) = self.slot_of(value)
            && let Some(Pointee::Type(pointee)) = ty.pointee()
            && pointee.bytes > 0
        {
            slots.entry(slot).or_default().push(Fact {
                ty: pointee.clone(),
                source,
                via: via.clone(),
                role: format!("pointee of {role}").into(),
            });
        }
        let op = &self.value(value).op;
        if matches!(op, Op::Const(_) | Op::Unknown { .. } | Op::SlotAddr(_))
            || self.stack_offset(value).is_some()
        {
            return;
        }
        let fact = Fact {
            ty: ty.clone(),
            source,
            via: via.clone(),
            role: role.clone(),
        };
        let bits = u16::from(ty.bytes) * 8;
        if bits == 0 {
            return;
        }
        if self.value(value).bits == bits {
            facts.entry(value).or_default().push(fact);
        } else if let Op::Ext { v, .. } = *op
            && self.value(v).bits == bits
            && !matches!(self.value(v).op, Op::Const(_) | Op::Unknown { .. })
        {
            facts.entry(v).or_default().push(fact);
        }
    }

    fn result_fact(&self, result: ValueId, fact: Fact, facts: &mut BTreeMap<ValueId, Vec<Fact>>) {
        let bits = u16::from(fact.ty.bytes) * 8;
        if bits == 0 {
            return;
        }
        if self.value(result).bits == bits {
            facts.entry(result).or_default().push(fact);
            return;
        }
        // A result narrower than its register: the reads of its low bits.
        for &user in self.users().of(result) {
            if let Op::Extract { lo: 0, .. } = self.value(user).op
                && self.value(user).bits == bits
            {
                facts.entry(user).or_default().push(fact.clone());
            }
        }
    }

    /// The image's own entry signature, when the name source identified one.
    fn entry(&self, facts: &mut BTreeMap<ValueId, Vec<Fact>>) -> Option<Entry> {
        if self.model.pointer_bytes() != 8 {
            return None;
        }
        let Some(prototype) = self.callees.prototype(&entry_query(self.function.entry)) else {
            if let Some(own) = self
                .callees
                .prototype(&Callee::Address(self.function.entry))
            {
                self.own_prototype(own.row, facts);
            } else if self.declarations {
                self.own_symbol_prototype(facts);
            }
            return None;
        };
        let (signature, evidence) = match prototype.row {
            DRIVER_ENTRY_ROW => (
                &known::DRIVER_ENTRY,
                "observed: the PE optional header's subsystem is native (1) and this is the image's entry point",
            ),
            FORWARDED_DRIVER_ENTRY_ROW => (
                &known::DRIVER_ENTRY,
                "observed: the image entry of a native-subsystem image (the WDK's GsDriverEntry, matched byte for byte) calls this function with its own rcx and rdx",
            ),
            EFI_ENTRY_ROW => (
                &known::efi::IMAGE_ENTRY_POINT,
                "observed: the PE optional header's subsystem is an EFI one (10 to 13) and this is the image's entry point",
            ),
            _ => return None,
        };
        let convention = self.convention?;
        let registers = calls::argument_registers(convention);
        let via: Rc<str> = signature.name.into();
        let mut params = Vec::new();
        for (index, (name, ty)) in signature.params.iter().enumerate() {
            let register = registers.get(index)?;
            // A parameter register the function never names has no
            // variable: nothing to type.
            let Some(var) = (0..self.function.vars.len())
                .filter_map(|var| VarId::try_from(var).ok())
                .find(|&var| self.function.var_is(var, register))
            else {
                continue;
            };
            params.push((var, *name, index));
            let ty = Rc::new(from_known(ty));
            for (id, value) in self.function.values.iter().enumerate() {
                if value.op == Op::LiveIn(var) && value.bits == 64 {
                    facts.entry(id as ValueId).or_default().push(Fact {
                        ty: ty.clone(),
                        source: ProtoSource::BuiltInTable,
                        via: via.clone(),
                        role: format!("parameter {index} ({name})").into(),
                    });
                }
            }
        }
        Some(Entry {
            signature,
            params,
            evidence,
        })
    }

    /// The function's own declaration, when the name source gives it one: a
    /// PE export the prototype database declares (the same evidence that
    /// types the calls to it). Its parameters type the entry values of
    /// their registers.
    fn own_prototype(&self, row: u32, facts: &mut BTreeMap<ValueId, Vec<Fact>>) {
        let Some(row) = protos::by_row_id(protos::RowId(row)) else {
            return;
        };
        if row.is_unprototyped() {
            return;
        }
        let params: Vec<(Option<String>, LibType)> = row
            .params()
            .map(|param| {
                (
                    param.name.map(str::to_owned),
                    from_proto_in(param.ty, self.model, self.layouts),
                )
            })
            .collect();
        self.own_parameters(row.symbol(), params, ProtoSource::BuiltInTable, facts);
    }

    /// The readable-declarations layer: the function's own declaration when
    /// a symbol table names it and that name is a declared one, the same
    /// evidence that types the calls to a statically linked function
    /// (`ProtoSource::Symbol`).
    fn own_symbol_prototype(&self, facts: &mut BTreeMap<ValueId, Vec<Fact>>) {
        let Some((signature, _)) = self.own_symbol_signature() else {
            return;
        };
        let (params, _, _) = self.types(signature);
        let via = match signature {
            CallSig::Proto(row) => row.symbol(),
            CallSig::Known(row) => row.name,
        };
        self.own_parameters(via, params, ProtoSource::Symbol, facts);
    }

    /// The prototype the function's own symbol names (readable-declarations
    /// layer), and the name.
    fn own_symbol_signature(&self) -> Option<(CallSig, String)> {
        let name = self.callees.defined_name(self.function.entry)?;
        if self.model.pointer_bytes() == 8
            && let Some(row) = known::openssl(&name)
        {
            return Some((CallSig::Known(row), name));
        }
        let row = protos::lookup_exact(self.family?, &name)?;
        (!row.is_unprototyped()).then_some((CallSig::Proto(row), name))
    }

    /// The function's own `void` prototype by its symbol, when it has one
    /// (readable-declarations layer).
    fn own_void(&self) -> Option<String> {
        let (signature, name) = self.own_symbol_signature()?;
        let (_, ret, _) = self.types(signature);
        ret.is_none().then_some(name)
    }

    /// Facts for the entry values of the parameter registers of a declaration
    /// of the function itself.
    fn own_parameters(
        &self,
        symbol: &str,
        params: Vec<(Option<String>, LibType)>,
        source: ProtoSource,
        facts: &mut BTreeMap<ValueId, Vec<Fact>>,
    ) {
        let Some(convention) = self.convention else {
            return;
        };
        let registers = calls::argument_registers(convention);
        let via: Rc<str> = symbol.into();
        for (index, (name, ty)) in params.into_iter().enumerate() {
            // A floating-point parameter takes no integer register.
            if matches!(ty.class, TyClass::Other) {
                break;
            }
            let Some(register) = registers.get(index) else {
                break;
            };
            let Some(var) = (0..self.function.vars.len())
                .filter_map(|var| VarId::try_from(var).ok())
                .find(|&var| self.function.var_is(var, register))
            else {
                continue;
            };
            let ty = Rc::new(ty);
            let bits = u16::from(ty.bytes) * 8;
            let role: Rc<str> = match &name {
                Some(name) => format!("own parameter {index} ({name})").into(),
                None => format!("own parameter {index}").into(),
            };
            for (id, value) in self.function.values.iter().enumerate() {
                if value.op != Op::LiveIn(var) || bits == 0 {
                    continue;
                }
                let fact = Fact {
                    ty: ty.clone(),
                    source,
                    via: via.clone(),
                    role: role.clone(),
                };
                if value.bits == bits {
                    facts.entry(id as ValueId).or_default().push(fact);
                } else if self.named && value.bits > bits {
                    // The named-types layer: a parameter narrower than its
                    // register is what the reads of its low bits take.
                    for &user in self.users().of(id as ValueId) {
                        if let Op::Extract { lo: 0, .. } = self.value(user).op
                            && self.value(user).bits == bits
                        {
                            facts.entry(user).or_default().push(fact.clone());
                        }
                    }
                }
            }
        }
    }

    /// The entry-spill-types layer: the frame slots that only hold the
    /// entry value of an argument register, each with the loads that read
    /// it back (code built without optimization spills every argument
    /// register to its own slot at entry and reloads it at each use).
    ///
    /// A slot qualifies when its one store, in the entry block (which runs
    /// before every other block) and before any other access of its bytes
    /// there, stores the whole entry value of an argument register; every
    /// other access of its bytes is a load of exactly the slot; and every
    /// frame address the code lets go of (to a call, into memory, into a
    /// join) lies above the slot, so a callee given one reaches only an
    /// object above it (the alias assumption the text's header states). A
    /// frame address stepped by a computed amount could reach any slot: the
    /// function then has none. Each load then reads the stored entry value.
    fn entry_spills(&self) -> Vec<(ValueId, Vec<ValueId>)> {
        let (Some(sp), Some(convention)) = (self.sp, self.convention) else {
            return Vec::new();
        };
        let function = self.function;
        let registers = calls::argument_registers(convention);
        let pointer_bits = u16::from(self.model.pointer_bytes()) * 8;
        let argument_entry = |value: ValueId| {
            let value = self.value(value);
            matches!(value.op, Op::LiveIn(var) if registers.iter().any(|name| function.var_is(var, name)))
                && value.bits == pointer_bits
                && value.class == super::hir::Class::Int
        };
        // Most functions store no argument register to the frame: they
        // need no readers index for the rest.
        if !self.live.iter().any(|&id| {
            matches!(self.value(id).op, Op::Store { addr, v, .. }
                if argument_entry(v) && calls::entry_stack_offset(function, addr, sp).is_some())
        }) {
            return Vec::new();
        }
        // (offset, bytes, value, stored value) of each frame access.
        let mut accesses: Vec<(i64, i64, ValueId, Option<ValueId>)> = Vec::new();
        let mut lowest_escape: Option<i64> = None;
        for index in 0..function.values.len() {
            let id = index as ValueId;
            // An effect the IR does not model may write any memory.
            if matches!(self.value(id).op, Op::OpaqueEffect { memory: true, .. }) {
                return Vec::new();
            }
            let Some(offset) = calls::entry_stack_offset(function, id, sp) else {
                continue;
            };
            for &user in self.users().of(id) {
                let value = self.value(user);
                match value.op {
                    Op::Load { addr, .. } if addr == id => {
                        accesses.push((offset, i64::from(value.bits / 8), user, None));
                    }
                    Op::Store { addr, v, .. } if addr == id && v != id => {
                        let bits = self.value(v).bits;
                        accesses.push((offset, i64::from(bits / 8), user, Some(v)));
                    }
                    Op::Bin(..) if calls::entry_stack_offset(function, user, sp).is_some() => {}
                    // A step by a computed amount: any slot may be reached.
                    Op::Bin(..) | Op::Not(_) | Op::Neg(_) => return Vec::new(),
                    Op::Cmp { .. } | Op::Flags { .. } => {}
                    // The stack pointer a call is given: below it the call
                    // pushes its return address, above it the callee reads
                    // only the stack arguments, which the caller stores
                    // there itself (each store an access of its own here).
                    Op::Call(ref site)
                        if !matches!(site.target, Target::Indirect { value } if value == id)
                            && site.args.iter().all(|arg| {
                                arg.value != id
                                    || matches!(arg.loc, super::hir::ArgLoc::Register(var) if var == sp)
                            }) => {}
                    _ => {
                        lowest_escape = Some(lowest_escape.map_or(offset, |low| low.min(offset)));
                    }
                }
            }
        }
        let Some(entry_block) = function.blocks.first() else {
            return Vec::new();
        };
        let position = |id: ValueId| entry_block.body.iter().position(|&body| body == id);
        let mut spills = Vec::new();
        for &(offset, bytes, store, stored) in &accesses {
            let Some(entry) = stored else {
                continue;
            };
            if !argument_entry(entry) || lowest_escape.is_some_and(|low| offset + bytes > low) {
                continue;
            }
            let Some(at) = position(store) else {
                continue;
            };
            let mut loads = Vec::new();
            let mut sound = true;
            for &(other, other_bytes, id, other_stored) in &accesses {
                if id == store || other + other_bytes <= offset || offset + bytes <= other {
                    continue;
                }
                let exact = other == offset && other_bytes == bytes;
                let before = position(id).is_some_and(|other_at| other_at < at);
                if other_stored.is_some() || !exact || before {
                    sound = false;
                    break;
                }
                loads.push(id);
            }
            if sound && !loads.is_empty() {
                loads.sort_unstable();
                loads.dedup();
                spills.push((entry, loads));
            }
        }
        spills
    }

    /// The base and constant offset of an address, when it is a value plus
    /// a constant (or a value alone).
    fn split(&self, address: ValueId) -> (ValueId, i64) {
        if let Op::Bin(BinaryOp::Add, a, b) = self.value(address).op {
            for (base, offset) in [(a, b), (b, a)] {
                if let Op::Const(constant) = self.value(offset).op
                    && !matches!(self.value(base).op, Op::Const(_))
                {
                    let constant = constant.get() as u64 as i64;
                    return (base, constant);
                }
            }
        }
        (address, 0)
    }

    fn run(mut self) -> Typing {
        let values = self.function.values.len();
        if self.live.iter().any(|&id| id as usize >= values) {
            return Typing::default();
        }
        let mut seeds: BTreeMap<ValueId, Vec<Fact>> = BTreeMap::new();
        let mut slot_seeds: BTreeMap<Slot, Vec<Fact>> = BTreeMap::new();
        let entry = self.entry(&mut seeds);
        let calls = std::mem::take(&mut self.calls);
        for &(call, _) in &calls {
            if let Some((signature, mapping, source)) = self.signature(call) {
                let via: Rc<str> = match signature {
                    CallSig::Proto(row) => row.symbol().into(),
                    CallSig::Known(row) => row.name.into(),
                };
                self.call_facts(
                    call,
                    signature,
                    mapping,
                    source,
                    via,
                    &mut seeds,
                    &mut slot_seeds,
                );
            }
        }
        // The callee-types layer: what the callees' own texts say types
        // only the groups no prototype or declaration types, so a type
        // documented for a value is never contradicted by an inferred one.
        let mut weak = self.body_facts(&calls);
        if self.spills {
            self.format_facts(&calls, &mut weak);
        }
        if self.pointer_evidence {
            self.wrapper_format_facts(&calls, &mut weak);
        }
        let evidence = self.call_evidence_facts();
        // Nothing to type: the groups are not needed, unless the byte-access
        // layer types one from its uses.
        if seeds.is_empty()
            && slot_seeds.is_empty()
            && entry.is_none()
            && weak.is_empty()
            && evidence.is_empty()
        {
            let typing = if self.byte_access && self.byte_candidates().is_some() {
                let spills = self.entry_spills();
                self.extend(&[], &spills, &seeds, &slot_seeds)
                    .and_then(|(groups, extension)| {
                        self.solve(
                            groups,
                            &seeds,
                            &slot_seeds,
                            None,
                            &calls,
                            &spills,
                            Some(&extension),
                        )
                    })
            } else {
                None
            };
            return typing.unwrap_or_else(|| self.untyped(&calls));
        }
        // Groups of values a phi joins.
        let mut parent: Vec<u32> = (0..values as u32).collect();
        for &id in &self.live {
            if let Op::Phi { inputs, .. } = &self.value(id).op {
                for &(_, input) in inputs.iter() {
                    if matches!(
                        self.value(input).op,
                        Op::Const(_) | Op::Unknown { .. } | Op::SlotAddr(_)
                    ) {
                        continue;
                    }
                    if self.propagated && self.undefined_entry(input) {
                        continue;
                    }
                    let (a, b) = (find(&mut parent, id), find(&mut parent, input));
                    if a != b {
                        parent[a.max(b) as usize] = a.min(b);
                    }
                }
            }
        }
        // The entry-spill-types layer: a frame slot that only holds the
        // entry value of an argument register is that value at each load.
        let spills = if self.spills {
            self.entry_spills()
        } else {
            Vec::new()
        };
        for (entry, loads) in &spills {
            for &load in loads {
                let (a, b) = (find(&mut parent, *entry), find(&mut parent, load));
                if a != b {
                    parent[a.max(b) as usize] = a.min(b);
                }
            }
        }
        if !weak.is_empty() {
            let mut documented: IdSet<u32> = IdSet::default();
            for &id in seeds.keys() {
                if (id as usize) < parent.len() {
                    documented.insert(find(&mut parent, id));
                }
            }
            for (id, list) in weak {
                if (id as usize) < parent.len() && !documented.contains(&find(&mut parent, id)) {
                    seeds.entry(id).or_default().extend(list);
                }
            }
        }
        // Bit 108: call evidence types only a group nothing else types.
        if !evidence.is_empty() {
            let mut typed: IdSet<u32> = IdSet::default();
            for &id in seeds.keys() {
                if (id as usize) < parent.len() {
                    typed.insert(find(&mut parent, id));
                }
            }
            for (id, list) in evidence {
                if (id as usize) < parent.len() && !typed.contains(&find(&mut parent, id)) {
                    seeds.entry(id).or_default().extend(list);
                }
            }
        }
        if self.slots
            && let Some((wider, extension)) = self.extend(&parent, &spills, &seeds, &slot_seeds)
            && let Some(typing) = self.solve(
                wider,
                &seeds,
                &slot_seeds,
                entry.clone(),
                &calls,
                &spills,
                Some(&extension),
            )
        {
            return typing;
        }
        if seeds.is_empty() && slot_seeds.is_empty() && entry.is_none() {
            return self.untyped(&calls);
        }
        self.solve(parent, &seeds, &slot_seeds, entry, &calls, &spills, None)
            .unwrap_or_default()
    }

    /// The groups `parent` joins, typed from `seeds` and what follows from
    /// them. With an `extension` (the slot-types layer), `None` when one of
    /// its groups does not settle on one pointer type.
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &self,
        mut parent: Vec<u32>,
        seeds: &BTreeMap<ValueId, Vec<Fact>>,
        slot_seeds: &BTreeMap<Slot, Vec<Fact>>,
        entry: Option<Entry>,
        calls: &[(&RecoveredCall, Option<ValueId>)],
        spills: &[(ValueId, Vec<ValueId>)],
        extension: Option<&slots::Extension>,
    ) -> Option<Typing> {
        // The live members of each group, once: the groups do not change.
        // Sorted by group and then by value, so a group's members are one
        // ascending run.
        let mut members_of: Vec<(u32, ValueId)> = self
            .live
            .iter()
            .map(|&id| (find(&mut parent, id), id))
            .collect();
        members_of.sort_unstable();
        members_of.dedup();
        let mut derived: BTreeMap<ValueId, Vec<Fact>> = BTreeMap::new();
        let mut derived_slots: BTreeMap<Slot, Vec<Fact>> = BTreeMap::new();
        let mut rounds = 0;
        let (mut groups, mut conflicts, mut slots);
        // The union-find root of each group and conflict, in their order.
        let (mut group_roots, mut conflict_roots): (Vec<u32>, Vec<u32>);
        loop {
            rounds += 1;
            let mut facts = seeds.clone();
            for (id, fact) in extension.iter().flat_map(|extension| &extension.facts) {
                facts.entry(*id).or_default().push(fact.clone());
            }
            for (id, more) in &derived {
                facts.entry(*id).or_default().extend(more.iter().cloned());
            }
            let mut by_root: BTreeMap<u32, (BTreeSet<ValueId>, Vec<Fact>)> = BTreeMap::new();
            for (id, list) in &facts {
                if *id as usize >= parent.len() {
                    continue;
                }
                let root = find(&mut parent, *id);
                let entry = by_root.entry(root).or_default();
                entry.0.insert(*id);
                entry.1.extend(list.iter().cloned());
            }
            // A group with a documented fact (or one derived from such)
            // takes no fact from a callee's own text (callee-types layer)
            // or a format string (entry-spill-types layer).
            for (_, list) in by_root.values_mut() {
                if list.iter().any(|fact| !fact.source.is_weak()) {
                    // The byte-access layer: a documented `void *` says
                    // nothing of the pointee, the accesses do.
                    let opaque = self.slots
                        && list
                            .iter()
                            .all(|fact| fact.source.is_weak() || fact.ty.canon == "ptr(void)");
                    list.retain(|fact| {
                        !fact.source.is_weak() || (opaque && fact.source == ProtoSource::Use)
                    });
                } else if self.slots && list.iter().any(|fact| fact.ty.canon == "ptr(i8)") {
                    // A string one callee reads as bytes is a string.
                    list.retain(|fact| fact.ty.canon != "ptr(u8)");
                }
            }
            groups = Vec::new();
            conflicts = Vec::new();
            group_roots = Vec::new();
            conflict_roots = Vec::new();
            for (root, (keyed, list)) in by_root {
                let first = members_of.partition_point(|&(group, _)| group < root);
                let last = members_of.partition_point(|&(group, _)| group <= root);
                let mut members: Vec<ValueId> = members_of[first..last]
                    .iter()
                    .map(|&(_, id)| id)
                    .chain(keyed)
                    .collect();
                members.sort_unstable();
                members.dedup();
                match merge_with(&list, self.declarations) {
                    Some(ty) => {
                        group_roots.push(root);
                        groups.push(Group {
                            ty,
                            facts: list,
                            members,
                            not_rendered: None,
                            plt_parameter: None,
                        });
                    }
                    None => {
                        conflict_roots.push(root);
                        conflicts.push(Conflict {
                            members,
                            facts: list,
                        });
                    }
                }
            }
            let mut slot_facts = slot_seeds.clone();
            for (slot, more) in &derived_slots {
                slot_facts
                    .entry(*slot)
                    .or_default()
                    .extend(more.iter().cloned());
            }
            slots = slot_facts
                .iter()
                .map(|(slot, list)| SlotType {
                    slot: *slot,
                    ty: merge_with(list, self.declarations),
                    facts: list.clone(),
                })
                .collect::<Vec<_>>();
            let typed: IdMap<ValueId, (Rc<LibType>, ProtoSource)> = groups
                .iter()
                .flat_map(|group| {
                    let source = group.facts[0].source;
                    group
                        .members
                        .iter()
                        .map(move |&id| (id, (group.ty.clone(), source)))
                })
                .collect();
            let (next, next_slots) = self.derive(&typed, &slots, calls);
            if (next == derived && next_slots == derived_slots) || rounds >= MAX_ROUNDS {
                break;
            }
            derived = next;
            derived_slots = next_slots;
        }
        // The array-types layer: a value the code compares as a signed
        // number is no unsigned size or count (`size_t` on a value tested
        // `< 0`); its group is dropped rather than typed.
        if self.arrays {
            let mut index = 0;
            while index < groups.len() {
                if groups[index].ty.class == TyClass::Unsigned
                    && self.read_as_signed(&groups[index].members)
                {
                    groups.remove(index);
                    group_roots.remove(index);
                } else {
                    index += 1;
                }
            }
        }
        // The slot-types layer: what a callee's text says of an argument is
        // no evidence where the function reads the value as an integer. A
        // call with an inferred argument list may only show what a register
        // still holds.
        if self.slots {
            let guessed = |group: &Group| {
                group.ty.is_pointer() && group.facts.iter().all(|fact| fact.source.is_weak())
            };
            let mut reads: Vec<u32> = if groups.iter().any(guessed) {
                self.read_as_integers(seeds)
            } else {
                Vec::new()
            };
            // The group of each: a parameter a join holds is no member.
            for id in &mut reads {
                *id = find(&mut parent, *id);
            }
            let mut index = 0;
            while index < groups.len() {
                if reads.contains(&group_roots[index]) && guessed(&groups[index]) {
                    groups.remove(index);
                    group_roots.remove(index);
                } else {
                    index += 1;
                }
            }
        }
        // The readable-text layer: entry values a phi joins to a group
        // (they are in its union-find set but, read by no block and given
        // no fact of their own, not among its members).
        let mut joined: Vec<(ValueId, usize)> = Vec::new();
        if self.readable {
            for &id in &self.live {
                let Op::Phi { inputs, .. } = &self.value(id).op else {
                    continue;
                };
                for &(_, input) in inputs.iter() {
                    if !matches!(self.value(input).op, Op::LiveIn(_)) {
                        continue;
                    }
                    let root = find(&mut parent, input);
                    if let Some(index) = group_roots.iter().position(|&group| group == root) {
                        if !groups[index].members.contains(&input)
                            && !joined.contains(&(input, index))
                        {
                            joined.push((input, index));
                        }
                    } else if let Some(index) = conflict_roots.iter().position(|&c| c == root)
                        && !conflicts[index].members.contains(&input)
                    {
                        // Reported under the parameter's name.
                        conflicts[index].members.push(input);
                    }
                }
            }
            // The entry-spill-types layer: an entry value joined to the
            // loads of its spill slot, as a phi would join it.
            for entry in spills
                .iter()
                .map(|(entry, _)| entry)
                .chain(extension.iter().flat_map(|extension| &extension.entries))
            {
                let root = find(&mut parent, *entry);
                if let Some(index) = group_roots.iter().position(|&group| group == root) {
                    if !groups[index].members.contains(entry) && !joined.contains(&(*entry, index))
                    {
                        joined.push((*entry, index));
                    }
                } else if let Some(index) = conflict_roots.iter().position(|&c| c == root)
                    && !conflicts[index].members.contains(entry)
                {
                    conflicts[index].members.push(*entry);
                }
            }
        }
        let mut spill_loads = IdMap::default();
        let one_spill = extension.iter().flat_map(|extension| &extension.spills);
        for (entry, loads) in spills.iter().chain(one_spill) {
            if let Op::LiveIn(register) = self.value(*entry).op {
                for &load in loads {
                    spill_loads.insert(load, register);
                }
            }
        }
        let mut typing = Typing {
            groups,
            group_of: Default::default(),
            field_addresses: Default::default(),
            conflicts,
            slots,
            entry,
            sp_name: self
                .sp
                .map_or_else(|| "sp".to_owned(), |sp| self.function.var_name(sp)),
            rounds: u8::try_from(rounds).expect("propagation stops at MAX_ROUNDS"),
            scalar_inputs: Default::default(),
            readable: None,
            byte_arithmetic: Vec::new(),
            void_exits: self.void_exits(),
            named: self.named,
            use_types: self.use_types,
            prototyped: Default::default(),
            integer_args: Default::default(),
            argument_types: Vec::new(),
            spill_loads,
            cast_groups: Default::default(),
            slot_groups: Vec::new(),
            call_pointers: 0,
            string_slots: 0,
            translated_strings: 0,
            call_widths: 0,
            caller_widths: 0,
            struct_pointees: false,
        };
        if let Some(extension) = extension {
            let mut group_of = |id: ValueId| {
                let root = find(&mut parent, id);
                let index = group_roots.iter().position(|&group| group == root)?;
                let ty = &typing.groups[index].ty;
                (ty.is_pointer() && ty.canon != "ptr(void)").then_some(index)
            };
            for &id in &extension.marked {
                typing.cast_groups.insert(group_of(id)?);
            }
            for &(offset, id) in &extension.slots {
                let index = group_of(id)?;
                typing.slot_groups.push((offset, index));
            }
            // The fact that names the type comes first: the report cites it.
            for &index in &typing.cast_groups {
                let group = &mut typing.groups[index];
                let canon = group.ty.canon.clone();
                group.facts.sort_by_key(|fact| fact.ty.canon != canon);
                // What the function writes through is no `const` object.
                if let Some(plain) = group.ty.spelling.strip_prefix("const ")
                    && self.writes_through(&group.members)
                {
                    let mut ty = (*group.ty).clone();
                    ty.spelling = plain.to_owned();
                    group.ty = Rc::new(ty);
                }
            }
        }
        self.check(&mut typing);
        if self.readable {
            typing.readable = Some(self.readable_layer(&mut typing, calls, &joined));
        }
        Some(typing)
    }

    /// The result for a function no fact types.
    fn untyped(&self, calls: &[(&RecoveredCall, Option<ValueId>)]) -> Typing {
        let mut typing = Typing {
            sp_name: self
                .sp
                .map_or_else(|| "sp".to_owned(), |sp| self.function.var_name(sp)),
            void_exits: self.void_exits(),
            named: self.named,
            use_types: self.use_types,
            ..Typing::default()
        };
        if self.readable {
            typing.readable = Some(self.readable_layer(&mut typing, calls, &[]));
        }
        typing
    }

    /// The readable-text layer's additions (`super::readable_text`), after
    /// `check`: joined parameters, the return type and stack buffers.
    fn readable_layer(
        &self,
        typing: &mut Typing,
        calls: &[(&RecoveredCall, Option<ValueId>)],
        joined: &[(ValueId, usize)],
    ) -> super::readable_text::Readable {
        let mut readable = super::readable_text::Readable::default();
        let pointers = pointer_members(typing);
        for &(id, index) in joined {
            if typing.group_of.contains_key(&id) {
                continue;
            }
            let group = &typing.groups[index];
            if group.not_rendered.is_some() || self.value(id).bits != u16::from(group.ty.bytes) * 8
            {
                continue;
            }
            let layout = match group.ty.pointee() {
                Some(Pointee::Struct(layout)) => Some(*layout),
                _ => None,
            };
            let mut fields = Vec::new();
            let mut bytes = Vec::new();
            let mut admitted = true;
            let casts = typing.cast_groups.contains(&index);
            // Any use of a pointer printed through casts prints: only a
            // structure's readers say more, the fields they take.
            if group.ty.is_pointer() && !(casts && layout.is_none()) {
                for &user in self.users().of(id) {
                    match self.pointer_use(id, user, layout, &group.ty, &pointers) {
                        Ok(Some(offset)) => fields.push((user, (id, offset))),
                        _ if casts => {}
                        Ok(None) => self.byte_results(user, &mut bytes),
                        Err(_) => {
                            admitted = false;
                            break;
                        }
                    }
                }
            }
            if !admitted {
                continue;
            }
            typing.groups[index].members.push(id);
            typing.group_of.insert(id, index);
            typing.field_addresses.extend(fields);
            typing
                .byte_arithmetic
                .extend(bytes.into_iter().map(|value| (value, index)));
            readable.joined.push(id);
        }
        match self.return_type(typing) {
            Some(Ok(returns)) => readable.returns = Some(returns),
            Some(Err(facts)) => {
                readable.return_conflict = Some(conflict_row("return".to_owned(), &facts));
            }
            None => {}
        }
        readable.buffers = self.stack_buffers(calls);
        if self.use_types {
            readable.aggregates = self.stack_aggregates(calls);
        }
        if let Some(target) = self.objects {
            readable.objects = self.named_objects(target, calls, &mut readable.buffers);
        }
        readable
    }

    /// The function's return type: `None` when the returns do not all show
    /// a value of a known type, `Err` with the facts when they disagree.
    fn return_type(
        &self,
        typing: &Typing,
    ) -> Option<Result<super::readable_text::ReturnTyping, Vec<Fact>>> {
        let function = self.function;
        let mut facts: Vec<Fact> = Vec::new();
        let mut groups: Vec<usize> = Vec::new();
        let mut constants: Vec<ValueId> = Vec::new();
        let mut bits: Option<u16> = None;
        // The use-types layer: the width of the documented result types of
        // the call results returned, when narrower than the register.
        let mut narrow: Option<u16> = None;
        for (index, block) in function.blocks.iter().enumerate() {
            match &block.term {
                Terminator::Return { values, .. } => {
                    if super::emit::float_returned_lane(function, values).is_some() {
                        return None;
                    }
                    // `return;` leaves no value a caller could use. So
                    // does a return only the explicit-returns layer
                    // states: the declared type is the one the callers
                    // read, without the layer.
                    let value = super::emit::declared_returned(function, values)?;
                    let width = self.value(value).bits;
                    if bits.is_some_and(|bits| bits != width) {
                        return None;
                    }
                    bits = Some(width);
                    if matches!(self.value(value).op, Op::Const(_)) {
                        constants.push(value);
                        continue;
                    }
                    if self.use_types
                        && !typing.group_of.contains_key(&value)
                        && let Some(fact) = self.narrow_result(value)
                    {
                        let width = u16::from(fact.ty.bytes) * 8;
                        if narrow.is_some_and(|narrow| narrow != width) {
                            return None;
                        }
                        narrow = Some(width);
                        facts.push(fact);
                        continue;
                    }
                    let &group = typing.group_of.get(&value)?;
                    if !groups.contains(&group) {
                        groups.push(group);
                        let ty = typing.groups[group].ty.clone();
                        facts.extend(typing.groups[group].facts.iter().map(|fact| Fact {
                            ty: ty.clone(),
                            ..fact.clone()
                        }));
                    }
                }
                Terminator::TailCall { .. } => {
                    let call = self.table.of_block(index as u32)?;
                    let Some((signature, _, source)) = self.signature(call) else {
                        // The callee-types layer: the type the callee's
                        // own text returns.
                        let body = self.body_of(call)?;
                        let BodyReturn::Typed(ty) = &body.returns else {
                            return None;
                        };
                        facts.push(Fact {
                            ty: Rc::new(ty.lib()),
                            source: ProtoSource::CalleeBody,
                            via: body.name.as_str().into(),
                            role: "result of the tail call".into(),
                        });
                        continue;
                    };
                    let (_, ret, _) = self.types(signature);
                    let via: Rc<str> = match signature {
                        CallSig::Proto(row) => row.symbol().into(),
                        CallSig::Known(row) => row.name.into(),
                    };
                    facts.push(Fact {
                        ty: Rc::new(ret?),
                        source,
                        via,
                        role: "result of the tail call".into(),
                    });
                }
                // Control that leaves another way may return anything.
                Terminator::Unrecovered { .. } => return None,
                Terminator::IndirectJump { targets, .. } if targets.is_empty() => return None,
                _ => {}
            }
        }
        if facts.is_empty() {
            return None;
        }
        let Some(ty) = merge(&facts) else {
            return Some(Err(facts));
        };
        let mut width = bits.unwrap_or(u16::from(self.model.pointer_bytes()) * 8);
        if let Some(narrow) = narrow {
            // Every value returned is a result of that width or a constant
            // that type holds: the function's result is of that type.
            let signed = matches!(ty.class, TyClass::Signed);
            let room = narrow - u16::from(signed);
            if !groups.is_empty()
                || !constants.iter().all(|&constant| {
                    matches!(self.value(constant).op, Op::Const(c) if c.get() >> room == 0)
                })
            {
                return None;
            }
            width = narrow;
        }
        // The named-types layer: a signed type too, when every returned
        // group prints with it (`Typing::for_tree`) and the constants
        // returned convert to it by the same bits.
        let signed = self.named && matches!(ty.class, TyClass::Signed) && matches!(width, 32 | 64);
        if u16::from(ty.bytes) * 8 != width
            || !(signed || matches!(ty.class, TyClass::Unsigned | TyClass::Pointer(_)))
        {
            return None;
        }
        // A pointer is returned as 0 or as a string or data name only.
        if ty.is_pointer()
            && !constants.iter().all(|&constant| {
                self.table.constants.contains(constant)
                    || matches!(self.value(constant).op, Op::Const(c) if c.get() == 0)
            })
        {
            return None;
        }
        // The array-types layer: nor is a pointer returned through a join
        // that also takes another integer constant (`return 1` on one path
        // and the pointer on another is a flag, not a pointer).
        if self.arrays
            && ty.is_pointer()
            && groups.iter().any(|&group| {
                typing.groups[group].members.iter().any(|&member| {
                    matches!(&self.value(member).op, Op::Phi { inputs, .. }
                    if inputs.iter().any(|&(_, input)| {
                        !self.table.constants.contains(input)
                            && matches!(self.value(input).op, Op::Const(c) if c.get() != 0)
                    }))
                })
            })
        {
            return None;
        }
        let fact = facts.first()?;
        let mut via: Vec<String> = facts.iter().map(|fact| fact.via.to_string()).collect();
        via.sort();
        via.dedup();
        Some(Ok(super::readable_text::ReturnTyping {
            ty,
            groups,
            source: fact.source,
            via,
            role: fact.role.to_string(),
        }))
    }

    /// The documented result type of the call whose whole result register
    /// `value` is, as a fact, when it is an integer type narrower than the
    /// register (`DWORD` for `GetLastError`).
    fn narrow_result(&self, value: ValueId) -> Option<Fact> {
        let Op::CallResult { call, .. } = self.value(value).op else {
            return None;
        };
        let recovered = self.table.of_value(call)?;
        if recovered.result != Some(value) {
            return None;
        }
        let (signature, _, source) = self.signature(recovered)?;
        let (_, ret, _) = self.types(signature);
        let ret = ret?;
        if !matches!(ret.class, TyClass::Unsigned | TyClass::Signed)
            || u16::from(ret.bytes) * 8 >= self.value(value).bits
        {
            return None;
        }
        let via: Rc<str> = match signature {
            CallSig::Proto(row) => row.symbol().into(),
            CallSig::Known(row) => row.name.into(),
        };
        Some(Fact {
            ty: Rc::new(ret),
            source,
            via,
            role: "returned result".into(),
        })
    }

    /// The use-types layer: the frame addresses given to a prototype's
    /// structure pointer parameter, by entry offset, with the bytes of the
    /// structure: its layout's size, or the size its documentation states
    /// (`known::documented_size`). A callee given the address may touch
    /// that many bytes, so the frame object there is at least as large;
    /// given to several such parameters, it is as large as the largest.
    fn stack_aggregates(&self, calls: &[(&RecoveredCall, Option<ValueId>)]) -> Vec<(i64, u64)> {
        let mut found: Vec<(i64, u64)> = Vec::new();
        for &(call, _) in calls {
            // Only a call given a frame address can size a frame object.
            if !call
                .args
                .iter()
                .any(|arg| self.stack_offset(arg.value).is_some())
            {
                continue;
            }
            let Some((signature, mapping, _)) = self.signature(call) else {
                continue;
            };
            let (params, _, _) = self.types(signature);
            for (index, (_, ty)) in params.into_iter().enumerate() {
                if mapping == Mapping::ByPlace && matches!(ty.class, TyClass::Other) {
                    break;
                }
                let bytes = match ty.pointee() {
                    Some(Pointee::Struct(layout)) => Some(u64::from(layout.size)),
                    Some(Pointee::Opaque) => self.layouts.and_then(|target| {
                        let tag = ty.canon.strip_prefix("ptr(struct ")?.strip_suffix(')')?;
                        known::documented_size(tag, target).map(u64::from)
                    }),
                    _ => None,
                };
                let (Some(bytes), Some(offset)) = (
                    bytes.filter(|&bytes| bytes > 0),
                    self.argument(call, mapping, index)
                        .and_then(|value| self.stack_offset(value)),
                ) else {
                    continue;
                };
                match found.iter_mut().find(|known| known.0 == offset) {
                    Some(known) => known.1 = known.1.max(bytes),
                    None => found.push((offset, bytes)),
                }
            }
        }
        found.sort_unstable();
        found
    }

    /// Frame arrays that a buffer argument with a constant size names
    /// (`readable_text::BUFFER_CALLS`), when every frame address inside one
    /// is read only as an access that fits inside it or as an argument.
    fn stack_buffers(
        &self,
        calls: &[(&RecoveredCall, Option<ValueId>)],
    ) -> Vec<super::readable_text::StackBuffer> {
        use super::readable_text::{MAX_BUFFER_BYTES, MAX_BUFFERS, StackBuffer, buffer_call};
        let mut found: Vec<StackBuffer> = Vec::new();
        for &(call, _) in calls {
            let Some((signature, mapping, _)) = self.signature(call) else {
                continue;
            };
            let name = match signature {
                CallSig::Proto(row) => row.symbol(),
                CallSig::Known(row) => row.name,
            };
            let Some((buffer, size, unit)) = buffer_call(name) else {
                continue;
            };
            let (Some(address), Some(count)) = (
                self.argument(call, mapping, buffer),
                self.argument(call, mapping, size),
            ) else {
                continue;
            };
            let (Some(offset), &Op::Const(count)) =
                (self.stack_offset(address), &self.value(count).op)
            else {
                continue;
            };
            let Some(bytes) = u64::try_from(count.get())
                .ok()
                .and_then(|count| count.checked_mul(unit))
            else {
                continue;
            };
            if offset >= 0
                || bytes == 0
                || bytes > MAX_BUFFER_BYTES
                || offset.checked_add(bytes as i64).is_none_or(|end| end > 0)
            {
                continue;
            }
            let role = format!("argument {buffer} with a size of {bytes:#x} bytes");
            match found.iter_mut().find(|known| known.offset == offset) {
                Some(known) if known.size >= bytes => {}
                Some(known) => {
                    known.size = bytes;
                    known.via = name.to_owned();
                    known.role = role;
                }
                None => found.push(StackBuffer {
                    offset,
                    size: bytes,
                    via: name.to_owned(),
                    role,
                    values: Vec::new(),
                }),
            }
        }
        // Buffers that overlap are not declared.
        found.sort_by_key(|buffer| buffer.offset);
        let overlaps: Vec<bool> = (0..found.len())
            .map(|index| {
                let end = |buffer: &StackBuffer| buffer.offset + buffer.size as i64;
                (index > 0 && end(&found[index - 1]) > found[index].offset)
                    || found
                        .get(index + 1)
                        .is_some_and(|next| end(&found[index]) > next.offset)
            })
            .collect();
        let mut kept: Vec<StackBuffer> = found
            .into_iter()
            .zip(overlaps)
            .filter_map(|(buffer, overlap)| (!overlap).then_some(buffer))
            .take(MAX_BUFFERS)
            .collect();
        if kept.is_empty() {
            return kept;
        }
        // The frame addresses inside each, and the accesses at the edges.
        let mut valid = vec![true; kept.len()];
        for &id in &self.live {
            let value = self.value(id);
            // An access through any frame address that reaches into a
            // buffer from below it or past its end does not fit.
            let access = match value.op {
                Op::Load { addr, .. } => Some((addr, value.bits)),
                Op::Store { addr, v, .. } => Some((addr, self.value(v).bits)),
                _ => None,
            };
            if let Some((address, width)) = access
                && let Some(offset) = self.stack_offset(address)
            {
                let end = offset + i64::from(width.div_ceil(8));
                for (index, buffer) in kept.iter().enumerate() {
                    let last = buffer.offset + buffer.size as i64;
                    let inside = offset >= buffer.offset && offset < last;
                    if (inside && end > last) || (offset < buffer.offset && end > buffer.offset) {
                        valid[index] = false;
                    }
                }
            }
            let Some(offset) = self.stack_offset(id) else {
                continue;
            };
            let Some(index) = kept.iter().position(|buffer| {
                offset >= buffer.offset && offset < buffer.offset + buffer.size as i64
            }) else {
                continue;
            };
            if !matches!(value.op, Op::Bin(..)) {
                valid[index] = false;
                continue;
            }
            let start = kept[index].offset;
            kept[index].values.push((id, offset - start));
            for &user in self.users().of(id) {
                let read_as_address = match &self.value(user).op {
                    Op::Load { addr, .. } => *addr == id,
                    Op::Store { addr, v, .. } => *addr == id && *v != id,
                    Op::Call(site) => {
                        !matches!(site.target, Target::Indirect { value } if value == id)
                    }
                    Op::Intrinsic { name, .. } => matches!(
                        self.function.intrinsics.get(*name as usize),
                        Some(super::hir::IntrinsicDef::Effect { .. })
                    ),
                    _ => false,
                };
                if !read_as_address {
                    valid[index] = false;
                }
            }
        }
        // A terminator reading one (a returned or tail-call address) is
        // not an access.
        for block in &self.function.blocks {
            block.term.for_each_operand(|operand| {
                for (index, buffer) in kept.iter().enumerate() {
                    if buffer.values.iter().any(|&(value, _)| value == operand) {
                        valid[index] = false;
                    }
                }
            });
        }
        kept.into_iter()
            .zip(valid)
            .filter_map(|(buffer, valid)| valid.then_some(buffer))
            .collect()
    }

    /// Facts that follow from the types assigned so far: loads of typed
    /// slots and fields, and calls through typed function pointers.
    fn derive(
        &self,
        typed: &IdMap<ValueId, (Rc<LibType>, ProtoSource)>,
        slots: &[SlotType],
        calls: &[(&RecoveredCall, Option<ValueId>)],
    ) -> (BTreeMap<ValueId, Vec<Fact>>, BTreeMap<Slot, Vec<Fact>>) {
        let source_of = |id: ValueId| {
            typed
                .get(&id)
                .map_or(ProtoSource::BuiltInTable, |(_, source)| *source)
        };
        let by_slot: HashMap<Slot, &SlotType> = slots.iter().map(|row| (row.slot, row)).collect();
        let slot_type = |address: ValueId| {
            let row = by_slot.get(&self.slot_of(address)?)?;
            Some((row.ty.clone()?, row.facts.first()?.clone()))
        };
        let mut out: BTreeMap<ValueId, Vec<Fact>> = BTreeMap::new();
        let add = |out: &mut BTreeMap<ValueId, Vec<Fact>>, id: ValueId, fact: Fact| {
            if matches!(self.value(id).op, Op::Const(_) | Op::Unknown { .. }) {
                return;
            }
            if self.value(id).bits == u16::from(fact.ty.bytes) * 8 {
                out.entry(id).or_default().push(fact);
            }
        };
        for &id in &self.live {
            let value = self.value(id);
            let (address, target) = match value.op {
                Op::Load { addr, .. } => (addr, id),
                Op::Store { addr, v, .. } => (addr, v),
                _ => continue,
            };
            let bits = match value.op {
                Op::Store { v, .. } => self.value(v).bits,
                _ => value.bits,
            };
            if let Some((ty, seed)) = slot_type(address)
                && u16::from(ty.bytes) * 8 == bits
            {
                add(
                    &mut out,
                    target,
                    Fact {
                        ty,
                        source: seed.source,
                        via: seed.via.clone(),
                        role: seed.role.clone(),
                    },
                );
                continue;
            }
            let (base, offset) = self.split(address);
            if let Some((base_ty, _)) = typed.get(&base)
                && let Some(Pointee::Struct(layout)) = base_ty.pointee()
                && let Some((field, _)) = field_at(layout, offset, bits)
            {
                add(
                    &mut out,
                    target,
                    Fact {
                        ty: Rc::new(from_known(&field.ty)),
                        source: source_of(base),
                        via: layout.tag.into(),
                        role: format!("field {}", field.name).into(),
                    },
                );
            }
        }
        // Calls through a typed function pointer.
        let mut slot_facts = BTreeMap::new();
        for &(call, target) in calls {
            let Some(target) = target else {
                continue;
            };
            if call.arity == Source::Prototype {
                continue;
            }
            if let Some((ty, _)) = typed.get(&target)
                && let Some(Pointee::Fn(signature)) = ty.pointee()
            {
                let mut facts = BTreeMap::new();
                self.call_facts(
                    call,
                    CallSig::Known(signature),
                    Mapping::ByPlace,
                    source_of(target),
                    signature.name.into(),
                    &mut facts,
                    &mut slot_facts,
                );
                for (id, list) in facts {
                    for fact in list {
                        add(&mut out, id, fact);
                    }
                }
            }
        }
        (out, slot_facts)
    }

    /// Mark the groups whose type the text cannot show without changing
    /// what it means, and record the field accesses it prints.
    fn check(&self, typing: &mut Typing) {
        let mut field_addresses = IdMap::default();
        let mut byte_arithmetic = Vec::new();
        let pointers = if self.readable {
            pointer_members(typing)
        } else {
            Default::default()
        };
        for (index, group) in typing.groups.iter_mut().enumerate() {
            let bits = u16::from(group.ty.bytes) * 8;
            let casts = typing.cast_groups.contains(&index);
            let reason = match &group.ty.class {
                TyClass::Signed if self.named && self.signed_exact(group) => None,
                TyClass::Signed => Some(NotRenderedReason::Signed),
                TyClass::Other => Some(NotRenderedReason::NotScalar),
                TyClass::Unsigned => None,
                TyClass::Pointer(pointee) => {
                    let layout = match pointee {
                        Pointee::Struct(layout) => Some(*layout),
                        _ => None,
                    };
                    let mut reason = None;
                    let mut fields = Vec::new();
                    let mut bytes = Vec::new();
                    let read = if casts && layout.is_none() {
                        &[][..]
                    } else {
                        &group.members[..]
                    };
                    'members: for &member in read {
                        for &user in self.users().of(member) {
                            match self.pointer_use(member, user, layout, &group.ty, &pointers) {
                                Ok(Some(offset)) => fields.push((user, (member, offset))),
                                // The slot-types layer prints any use.
                                _ if casts => {}
                                Ok(None) => {
                                    if self.readable {
                                        self.byte_results(user, &mut bytes);
                                    }
                                }
                                Err(why) => {
                                    reason = Some(why);
                                    break 'members;
                                }
                            }
                        }
                    }
                    if reason.is_none() {
                        field_addresses.extend(fields);
                        byte_arithmetic.extend(bytes.into_iter().map(|value| (value, index)));
                    }
                    reason
                }
            };
            let width = group
                .members
                .iter()
                .any(|&member| self.value(member).bits != bits);
            group.not_rendered = reason.or(width.then_some(NotRenderedReason::Width));
            for &member in &group.members {
                typing.group_of.insert(member, index);
            }
        }
        typing.field_addresses = field_addresses;
        typing.byte_arithmetic = byte_arithmetic;
    }

    /// Whether a signed comparison reads one of `members`, or a cut of one
    /// to its low 32 bits (`(int32_t)v < 0`).
    fn read_as_signed(&self, members: &[ValueId]) -> bool {
        let signed = |id: ValueId| {
            self.users().of(id).iter().any(|&user| {
                matches!(
                    self.value(user).op,
                    Op::Cmp {
                        pred: Pred::Slt | Pred::Sle | Pred::Sgt | Pred::Sge,
                        ..
                    }
                )
            })
        };
        members.iter().any(|&member| {
            signed(member)
                || self.users().of(member).iter().any(|&user| {
                    matches!(self.value(user).op, Op::Extract { lo: 0, .. }) && signed(user)
                })
        })
    }

    /// The named-types layer: whether text that declares the values of a
    /// group of a signed type means what the text without it meant. Every
    /// reader must read the bits alike as a signed or an unsigned number:
    /// a join into the group, a signed comparison (printed with its signed
    /// casts), an equality with a constant or another member (C converts
    /// both sides to one type of the width by the same bits), a store of
    /// the value, a cut to fewer bits, a sign extension, a call argument (a
    /// callee reads its parameter's bits), or a return of the value. Only
    /// 32- and 64-bit types, where no promotion widens the value.
    fn signed_exact(&self, group: &Group) -> bool {
        let bits = u16::from(group.ty.bytes) * 8;
        if !matches!(bits, 32 | 64) {
            return false;
        }
        let members: IdSet<ValueId> = group.members.iter().copied().collect();
        for &member in &group.members {
            if self.value(member).bits != bits {
                return false;
            }
            for &user in self.users().of(member) {
                let value = self.value(user);
                let exact = match &value.op {
                    Op::Phi { .. } => members.contains(&user),
                    Op::Cmp {
                        pred: Pred::Slt | Pred::Sle | Pred::Sgt | Pred::Sge,
                        ..
                    } => true,
                    Op::Cmp {
                        pred: Pred::Eq | Pred::Ne,
                        a,
                        b,
                    } => {
                        let other = if *a == member { *b } else { *a };
                        *a != *b
                            && (members.contains(&other)
                                || matches!(self.value(other).op, Op::Const(_)))
                    }
                    Op::Store { addr, v, .. } => *v == member && *addr != member,
                    Op::Extract { lo: 0, .. } => value.bits < bits,
                    Op::Ext { signed: true, .. } => true,
                    Op::Call(site) => {
                        !matches!(site.target, Target::Indirect { value } if value == member)
                    }
                    _ => false,
                };
                if !exact {
                    return false;
                }
            }
        }
        // Terminators: a returned value or a tail call's argument.
        self.function.blocks.iter().all(|block| {
            let mut exact = true;
            match &block.term {
                Terminator::Return { target, .. } => {
                    if target.is_some_and(|target| members.contains(&target)) {
                        exact = false;
                    }
                }
                Terminator::TailCall { site, .. } => {
                    if matches!(site.target, Target::Indirect { value } if members.contains(&value))
                    {
                        exact = false;
                    }
                }
                term => term.for_each_operand(|operand| {
                    if members.contains(&operand) {
                        exact = false;
                    }
                }),
            }
            exact
        })
    }

    /// Whether `user` may read the pointer `member` in text that types it:
    /// `Ok(Some(offset))` for a field address the text prints as a field
    /// access, `Ok(None)` for a use that does not depend on the type.
    fn pointer_use(
        &self,
        member: ValueId,
        user: ValueId,
        layout: Option<&'static Layout>,
        ty: &LibType,
        pointers: &IdSet<ValueId>,
    ) -> Result<Option<i64>, NotRenderedReason> {
        // The readable-text layer: C scales the arithmetic of a pointer to
        // a one-byte integer by one, the text's byte arithmetic. The other
        // operand must be no pointer (C has no pointer + pointer, and a
        // pointer difference is a signed `ptrdiff_t`).
        if self.readable
            && let Some(Pointee::Type(pointee)) = ty.pointee()
            && pointee.bytes == 1
            && matches!(pointee.class, TyClass::Unsigned | TyClass::Signed)
        {
            if self.byte_pointer_step(member, user, pointers)
                && self.byte_pointer_flow(user, pointers, 0)
            {
                return Ok(None);
            }
        }
        match &self.value(user).op {
            Op::Bin(BinaryOp::Add, ..) => {
                let (base, offset) = self.split(user);
                if base != member {
                    return Err(NotRenderedReason::PointerArithmetic);
                }
                // A load or store of a field exactly at the offset prints as
                // the field access it is.
                let readers = self.users().of(user);
                if let Some(layout) = layout
                    && !readers.is_empty()
                    && readers.iter().all(|&reader| match self.value(reader).op {
                        Op::Load { addr, .. } => {
                            addr == user
                                && field_at(layout, offset, self.value(reader).bits).is_some()
                        }
                        Op::Store { addr, v, .. } => {
                            addr == user
                                && v != user
                                && field_at(layout, offset, self.value(v).bits).is_some()
                        }
                        _ => false,
                    })
                {
                    return Ok(Some(offset));
                }
                // A constant byte step on a typed pointer: the emitter
                // prints it in elements (or through a `char*`), so C scales
                // it to the byte offset the code added. Rows before 83 keep
                // such a pointer an integer, as their stored texts show it.
                if self.scales_steps && pointee_bytes(ty).is_some_and(|bytes| bytes > 1) {
                    return Ok(None);
                }
                Err(NotRenderedReason::PointerArithmetic)
            }
            Op::Bin(..) | Op::Not(_) | Op::Neg(_) | Op::Insert { .. } => {
                Err(NotRenderedReason::PointerArithmetic)
            }
            Op::Load { addr, .. } | Op::Store { addr, .. } if *addr == member => {
                // An access at offset 0 of a laid-out structure is a field
                // access too; any other is a plain dereference.
                Ok(None)
            }
            _ => Ok(None),
        }
    }
}

impl Pass<'_> {
    /// Whether `user` adds an integer to the byte pointer `pointer`, or
    /// subtracts one from it.
    fn byte_pointer_step(
        &self,
        pointer: ValueId,
        user: ValueId,
        pointers: &IdSet<ValueId>,
    ) -> bool {
        match self.value(user).op {
            Op::Bin(BinaryOp::Add, a, b) => {
                (a == pointer) != (b == pointer)
                    && !pointers.contains(if a == pointer { &b } else { &a })
            }
            Op::Bin(BinaryOp::Subtract, a, b) => {
                a == pointer && b != pointer && !pointers.contains(&b)
            }
            _ => false,
        }
    }

    /// Whether the byte pointer `pointer` computed from a typed one is read
    /// only where C reads a pointer as the text does: as the address of a
    /// load or store, as a call or effect argument, in an equality, or in
    /// a further step of byte arithmetic (at most four deep).
    fn byte_pointer_flow(&self, pointer: ValueId, pointers: &IdSet<ValueId>, depth: usize) -> bool {
        if depth > 4 {
            return false;
        }
        self.users()
            .of(pointer)
            .iter()
            .all(|&user| match &self.value(user).op {
                Op::Load { addr, .. } => *addr == pointer,
                Op::Store { addr, v, .. } => *addr == pointer && *v != pointer,
                Op::Call(site) => {
                    !matches!(site.target, Target::Indirect { value } if value == pointer)
                }
                Op::Cmp {
                    pred: super::hir::Pred::Eq | super::hir::Pred::Ne,
                    ..
                } => true,
                Op::Intrinsic { name, .. } => matches!(
                    self.function.intrinsics.get(*name as usize),
                    Some(super::hir::IntrinsicDef::Effect { .. })
                ),
                Op::Bin(..) => {
                    self.byte_pointer_step(pointer, user, pointers)
                        && self.byte_pointer_flow(user, pointers, depth + 1)
                }
                _ => false,
            })
    }
}

impl Pass<'_> {
    /// The byte-pointer arithmetic results computed from `member` (by
    /// `user` and the steps after it): values the text must print in place,
    /// since a variable of them would be an integer.
    fn byte_results(&self, user: ValueId, out: &mut Vec<ValueId>) {
        let mut stack = vec![(user, 0usize)];
        while let Some((at, depth)) = stack.pop() {
            if depth > 4 || !matches!(self.value(at).op, Op::Bin(..)) || out.contains(&at) {
                continue;
            }
            out.push(at);
            for &next in self.users().of(at) {
                stack.push((next, depth + 1));
            }
        }
    }
}

/// Every value of a pointer-typed group.
fn pointer_members(typing: &Typing) -> IdSet<ValueId> {
    typing
        .groups
        .iter()
        .filter(|group| group.ty.is_pointer())
        .flat_map(|group| group.members.iter().copied())
        .collect()
}

/// The field of `layout` that an access of `bits` at `offset` reads, and
/// the array index within it.
fn field_at(
    layout: &'static Layout,
    offset: i64,
    bits: u16,
) -> Option<(&'static known::Field, u32)> {
    let offset = u32::try_from(offset).ok()?;
    layout.fields.iter().find_map(|field| {
        let size = u32::from(from_known(&field.ty).bytes);
        if size == 0 || u32::from(bits) != size * 8 || offset < field.offset {
            return None;
        }
        let delta = offset - field.offset;
        (delta % size == 0 && delta / size < field.count).then_some((field, delta / size))
    })
}

/// The pass's result as the printer of one tree uses it.
#[derive(Debug, Default)]
pub struct Rendered<'t> {
    typing: Option<&'t Typing>,
    /// The group whose type each variable is printed with.
    vars: Vec<Option<usize>>,
    /// Groups the printed text cannot type after all.
    blocked: IdSet<usize>,
    params: IdMap<VarId, usize>,
    /// The parameters of an entry signature that the text can type and
    /// name: their type, documented name and pointee size in bytes.
    entry_params: IdMap<VarId, (String, &'static str, Option<u64>)>,
    /// The byte size of the element each pointer-typed parameter points at,
    /// by the tree's variable: C scales printed pointer arithmetic by it.
    element_bytes: IdMap<VarIx, u64>,
    /// The variable each conflict is printed as, when it is one.
    conflict_vars: Vec<Option<VarIx>>,
    /// The readable-text layer's return type, when the text can show it.
    returns: Option<String>,
    /// The readable-text layer's buffers the text declares (indices), and
    /// the frame addresses inside them with their buffer and offset.
    buffers: Vec<usize>,
    buffer_of: IdMap<ValueId, (usize, i64)>,
    /// The named-objects layer's objects the text declares (indices), and
    /// the frame addresses inside them with their object and offset.
    objects: Vec<usize>,
    object_of: IdMap<ValueId, (usize, i64)>,
    /// The named-types layer: for a parameter register and a width below
    /// it, the group of the unsigned library type of exactly that width
    /// that every typed read of those low bits has.
    narrow: IdMap<(VarId, u16), usize>,
    /// The use-types layer: the call-result variables declared with the
    /// callee's documented narrow unsigned result type, by variable, with
    /// its group (`Typing::narrow_results`).
    narrow_vars: IdMap<VarIx, usize>,
    /// The slot-types layer: field addresses the text keeps in a variable,
    /// whose accesses print no field.
    kept_addresses: IdSet<ValueId>,
    /// The slot-types layer: what the variables and the parameters declared
    /// with a pointer printed through casts point at. Empty without one.
    cast_vars: Vec<Option<CastPointer>>,
    cast_params: Vec<(VarId, CastPointer)>,
    /// Semantic bit 125: how the stack buffers are named, decided with the
    /// frame locals' names once the frame is known.
    buffer_names: std::cell::Cell<super::readable_text::BufferNames>,
}

/// A library pointer the slot-types layer prints through casts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CastPointer {
    /// The bytes of the element it points at, which C scales a step by:
    /// `None` for `void *`, an incomplete structure or a function.
    pub element: Option<u64>,
    /// It points at an unsigned integer of one byte (`uint8_t *`).
    pub octets: bool,
}

/// A frame slot of the slot-types layer: its declared type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibrarySlot {
    pub spelling: String,
    pub pointer: CastPointer,
    /// The group, for the report.
    group: usize,
}

impl Typing {
    /// The call results printed as variables (not `folded`) and read only
    /// through cuts to their low bits that one printable group of an
    /// unsigned integer type of exactly that width holds, by result, with
    /// that group. A folded call prints as the whole register it returns,
    /// whose cut keeps its cast.
    fn narrow_results(
        &self,
        function: &Function,
        table: &CallTable,
        printable: &dyn Fn(usize) -> bool,
        folded: &dyn Fn(ValueId) -> bool,
    ) -> IdMap<ValueId, usize> {
        // A result is narrowed only through a cut to its low bits that a
        // group types: a function without typed values has none.
        if self.group_of.is_empty() {
            return Default::default();
        }
        let mut found: IdMap<ValueId, Option<usize>> = IdMap::default();
        // The candidates by value, so that the test made of every operand
        // of the function is an indexed read and not a hash.
        let mut candidate = vec![false; function.values.len()];
        for (id, value) in function.values.iter().enumerate() {
            if matches!(value.op, Op::CallResult { .. })
                && !self.group_of.contains_key(&(id as ValueId))
                && !folded(id as ValueId)
            {
                found.insert(id as ValueId, None);
                candidate[id] = true;
            }
        }
        let is_candidate =
            |operand: ValueId| candidate.get(operand as usize).copied().unwrap_or(false);
        if found.is_empty() {
            return Default::default();
        }
        // Without a typed cut of a candidate to its low bits nothing below
        // finds a group, and the walk of every operand is not needed.
        let typed_cut = function.values.iter().enumerate().any(|(id, value)| {
            matches!(value.op, Op::Extract { v, lo: 0 } if is_candidate(v))
                && self.group_of.contains_key(&(id as ValueId))
        });
        if !typed_cut {
            return Default::default();
        }
        let mut refused: IdSet<ValueId> = IdSet::default();
        for (id, value) in function.values.iter().enumerate() {
            let user = id as ValueId;
            let mut reads = Vec::new();
            value.op.for_each_operand(|operand| {
                if is_candidate(operand) {
                    reads.push(operand);
                }
            });
            for result in reads {
                // A later call's site lists what every register holds; only
                // the arguments call recovery shows (and a carried return
                // register) are read there.
                if let Op::Call(_) = value.op
                    && let Some(call) = table.of_value(user)
                    && !call.args.iter().any(|arg| arg.value == result)
                    && call.carried.is_none_or(|carried| carried.value != result)
                {
                    continue;
                }
                let group = match value.op {
                    Op::Extract { v, lo: 0 } if v == result => {
                        self.group_of.get(&user).copied().filter(|&group| {
                            let ty = &self.groups[group].ty;
                            printable(group)
                                && matches!(ty.class, TyClass::Unsigned)
                                && u16::from(ty.bytes) * 8 == value.bits
                                && value.bits < function.value(result).bits
                        })
                    }
                    _ => None,
                };
                match (group, found.get(&result).copied().flatten()) {
                    (None, _) => {
                        refused.insert(result);
                    }
                    (Some(group), None) => {
                        found.insert(result, Some(group));
                    }
                    (Some(group), Some(other)) if group == other => {}
                    (Some(_), Some(_)) => {
                        refused.insert(result);
                    }
                }
            }
        }
        // What a terminator reads (a returned register, a condition, a
        // tail call's register) is the whole register.
        for block in &function.blocks {
            block.term.for_each_operand(|operand| {
                if is_candidate(operand) {
                    refused.insert(operand);
                }
            });
        }
        found
            .into_iter()
            .filter(|(result, _)| !refused.contains(result))
            .filter_map(|(result, group)| Some((result, group?)))
            .collect()
    }

    /// What the printer of `tree` shows.
    /// `folded`: the values the text prints in place of a variable;
    /// `table`: the function's recovered calls.
    pub fn for_tree<'t>(
        &'t self,
        function: &Function,
        table: &CallTable,
        tree: &Tree,
        folded: &dyn Fn(ValueId) -> bool,
    ) -> Rendered<'t> {
        self.for_tree_with_plt(function, table, tree, folded, true)
    }

    /// A reprint can reuse types recovered under a newer profile. Expose
    /// PLT declarations only to printers with the corresponding pass.
    pub(super) fn for_tree_with_plt<'t>(
        &'t self,
        function: &Function,
        table: &CallTable,
        tree: &Tree,
        folded: &dyn Fn(ValueId) -> bool,
        plt_arguments: bool,
    ) -> Rendered<'t> {
        let mut blocked = IdSet::default();
        let mut kept_addresses = IdSet::default();
        for (&address, &(base, _)) in &self.field_addresses {
            if tree.var(address).is_some()
                && let Some(&group) = self.group_of.get(&base)
            {
                // The slot-types layer prints the address as bytes added
                // to the pointer, and no field.
                if self.cast_groups.contains(&group) {
                    kept_addresses.insert(address);
                } else {
                    blocked.insert(group);
                }
            }
        }
        // Byte arithmetic on a typed pointer kept in a variable would be an
        // integer variable holding a pointer: the group prints untyped.
        for &(result, group) in &self.byte_arithmetic {
            if tree.var(result).is_some() {
                blocked.insert(group);
            }
        }
        let printable =
            |group: usize| self.groups[group].not_rendered.is_none() && !blocked.contains(&group);
        let mut members: Vec<Vec<ValueId>> = vec![Vec::new(); tree.vars.len()];
        for (id, &var) in tree.var_of.iter().enumerate() {
            if let Some(slot) = members.get_mut(var as usize) {
                slot.push(id as ValueId);
            }
        }
        // The use-types layer: a call's result that is read only as its
        // low bits, every read of which the callee's documented result type
        // types, is a variable of that type (`DWORD v = GetLastError();`):
        // the variable holds exactly the bits the text reads.
        let narrow_results = if self.use_types {
            self.narrow_results(function, table, &printable, folded)
        } else {
            Default::default()
        };
        let mut narrow_vars = IdMap::default();
        for (var, values) in members.iter().enumerate() {
            if let [id] = values[..]
                && let Some(&group) = narrow_results.get(&id)
            {
                narrow_vars.insert(var as VarIx, group);
            }
        }
        let vars = members
            .iter()
            .map(|values| {
                let mut chosen: Option<usize> = None;
                for &id in values {
                    match self.group_of.get(&id) {
                        Some(&group) => match chosen {
                            None => chosen = Some(group),
                            Some(other)
                                if self.groups[other].ty.canon == self.groups[group].ty.canon => {}
                            Some(_) => return None,
                        },
                        None if matches!(function.value(id).op, Op::Const(_)) => {}
                        None => return None,
                    }
                }
                chosen.filter(|&group| printable(group))
            })
            .collect();
        let mut params = IdMap::default();
        let mut untypable: IdSet<VarId> = IdSet::default();
        for (id, value) in function.values.iter().enumerate() {
            if let Op::LiveIn(var) = value.op
                && let Some(&group) = self.group_of.get(&(id as ValueId))
            {
                if printable(group) {
                    params.insert(var, group);
                } else {
                    untypable.insert(var);
                }
            }
        }
        // Declaration-only groups are appended after value typing.
        if plt_arguments {
            for (index, group) in self.groups.iter().enumerate().rev() {
                let Some(var) = group.plt_parameter else {
                    break;
                };
                if !untypable.contains(&var) && printable(index) {
                    params.entry(var).or_insert(index);
                }
            }
        }
        // An entry parameter the body never reads still has its documented
        // type and name; one the text cannot type keeps its register.
        let mut entry_params = IdMap::default();
        if let Some(entry) = &self.entry {
            for &(var, name, index) in &entry.params {
                let Some((_, ty)) = entry.signature.params.get(index) else {
                    continue;
                };
                if !untypable.contains(&var) {
                    let ty = from_known(ty);
                    let pointee = pointee_bytes(&ty);
                    entry_params.insert(var, (ty.spelling, name, pointee));
                }
            }
        }
        let conflict_vars = self
            .conflicts
            .iter()
            .map(|conflict| conflict.members.iter().find_map(|&id| tree.var(id)))
            .collect();
        let readable = self.readable.as_ref();
        let returns = readable
            .and_then(|readable| readable.returns.as_ref())
            .filter(|returns| returns.groups.iter().all(|&group| printable(group)))
            .map(|returns| returns.ty.spelling.clone());
        // A buffer whose frame address the text keeps in a variable would
        // assign an array to an integer: it is not declared.
        let mut buffers = Vec::new();
        let mut buffer_of = IdMap::default();
        for (index, buffer) in readable
            .map_or(&[][..], |readable| readable.buffers.as_slice())
            .iter()
            .enumerate()
        {
            if buffer
                .values
                .iter()
                .any(|&(value, _)| tree.var(value).is_some())
            {
                continue;
            }
            buffers.push(index);
            for &(value, offset) in &buffer.values {
                buffer_of.insert(value, (index, offset));
            }
        }
        // Likewise a named object whose address a variable keeps.
        let mut objects = Vec::new();
        let mut object_of = IdMap::default();
        for (index, object) in readable
            .map_or(&[][..], |readable| readable.objects.as_slice())
            .iter()
            .enumerate()
        {
            if object
                .values
                .iter()
                .any(|&(value, _)| tree.var(value).is_some())
            {
                continue;
            }
            objects.push(index);
            for &(value, offset) in &object.values {
                object_of.insert(value, (index, offset));
            }
        }
        let narrow = if self.named {
            self.narrow_params(function, &printable)
        } else {
            Default::default()
        };
        // The byte size of each pointer-typed parameter's element, by the
        // tree's variable: a printed byte step on it is scaled by C.
        let mut element_bytes = IdMap::default();
        for (id, value) in function.values.iter().enumerate() {
            let Op::LiveIn(var) = value.op else {
                continue;
            };
            let Some(var_ix) = tree.var(id as ValueId) else {
                continue;
            };
            let bytes = params
                .get(&var)
                .and_then(|&group| pointee_bytes(&self.groups[group].ty))
                .or_else(|| entry_params.get(&var).and_then(|(_, _, bytes)| *bytes));
            if let Some(bytes) = bytes.filter(|bytes| *bytes > 1) {
                element_bytes.insert(var_ix, bytes);
            }
        }
        let mut rendered = Rendered {
            typing: Some(self),
            vars,
            blocked,
            params,
            entry_params,
            element_bytes,
            conflict_vars,
            returns,
            buffers,
            buffer_of,
            objects,
            object_of,
            narrow,
            narrow_vars,
            kept_addresses,
            cast_vars: Vec::new(),
            cast_params: Vec::new(),
            buffer_names: std::cell::Cell::default(),
        };
        if !self.cast_groups.is_empty() {
            rendered.cast_vars = (rendered.vars.iter())
                .map(|group| rendered.cast_pointer((*group)?))
                .collect();
            rendered.cast_params = (rendered.params.iter())
                .filter_map(|(&var, &group)| Some((var, rendered.cast_pointer(group)?)))
                .collect();
        }
        rendered
    }
}

impl Typing {
    /// The named-types layer: the parameters whose low bits are read with
    /// one unsigned library type of exactly their width. A parameter the
    /// inferred-types layer declares `uintN_t` (every read a cut to N bits
    /// or fewer) may be spelled with that type: it is the same C type of N
    /// bits, unsigned.
    fn narrow_params(
        &self,
        function: &Function,
        printable: &dyn Fn(usize) -> bool,
    ) -> IdMap<(VarId, u16), usize> {
        let mut found: IdMap<(VarId, u16), Option<usize>> = IdMap::default();
        for (id, value) in function.values.iter().enumerate() {
            let Op::Extract { lo: 0, v } = value.op else {
                continue;
            };
            let Op::LiveIn(var) = function.value(v).op else {
                continue;
            };
            if function.value(v).bits <= value.bits {
                continue;
            }
            let Some(&group) = self.group_of.get(&(id as ValueId)) else {
                continue;
            };
            let ty = &self.groups[group].ty;
            let fits = matches!(ty.class, TyClass::Unsigned)
                && u16::from(ty.bytes) * 8 == value.bits
                && printable(group);
            let entry = found.entry((var, value.bits)).or_insert(Some(group));
            match *entry {
                Some(known)
                    if fits
                        && self.groups[known].ty.canon == ty.canon
                        && self.groups[known].ty.spelling == ty.spelling => {}
                _ => *entry = None,
            }
        }
        found
            .into_iter()
            .filter_map(|(key, group)| Some((key, group?)))
            .collect()
    }
}

impl Rendered<'_> {
    fn typing(&self) -> Option<&Typing> {
        self.typing
    }

    /// The exact-casts layer: whether C converts an argument of the call
    /// at `instruction` to its register as to `uint64_t`: the callee has no
    /// prototype (the text passes registers), or the value passes one of
    /// its integer parameters (C converts to the parameter's type, whose
    /// bits the callee reads), not a variadic one.
    pub fn argument_converts(&self, instruction: super::origin::InsnIx, value: ValueId) -> bool {
        match self.typing() {
            Some(typing) => {
                !typing.prototyped.contains(&instruction)
                    || typing.integer_args.contains(&(instruction, value))
            }
            None => true,
        }
    }

    /// The propagated-types layer: the type a variable is declared with,
    /// when it is a pointer or an integer of 64 bits (a type a 64-bit slot
    /// holds whole).
    pub fn var_word_type(&self, var: VarIx) -> Option<&str> {
        let group = (*self.vars.get(var as usize)?)?;
        let ty = &self.typing()?.groups[group].ty;
        let word = match ty.class {
            TyClass::Pointer(_) => ty.bytes == 8,
            TyClass::Unsigned | TyClass::Signed => ty.bytes == 8,
            TyClass::Other => false,
        };
        word.then_some(ty.spelling.as_str())
    }

    /// The propagated-types layer: whether a value is passed to an integer
    /// parameter of a call's prototype.
    pub fn integer_argument(&self, value: ValueId) -> bool {
        self.typing().is_some_and(|typing| {
            typing
                .integer_args
                .iter()
                .any(|&(_, argument)| argument == value)
        })
    }

    /// The use-types layer: the type of the prototype parameter every call
    /// that passes `value` passes it to, when they agree and it is `bytes`
    /// wide (an integer or a pointer).
    pub fn argument_type(&self, value: ValueId, bytes: u8) -> Option<&str> {
        let typing = self.typing()?;
        let mut found: Option<&str> = None;
        for argument in &typing.argument_types {
            if argument.value != value {
                continue;
            }
            if argument.bytes != bytes || found.is_some_and(|known| known != argument.spelling) {
                return None;
            }
            found = Some(&argument.spelling);
        }
        found
    }

    /// Match every occurrence of the whole value against a fixed 32-bit
    /// integer parameter. A group already typing the full register, even a
    /// group the printer cannot spell, takes precedence.
    pub(super) fn fixed_int32_argument(&self, value: ValueId, occurrences: usize) -> bool {
        let Some(typing) = self.typing() else {
            return false;
        };
        let mut count = 0;
        let mut found: Option<&str> = None;
        for argument in &typing.argument_types {
            if argument.value != value {
                continue;
            }
            if !argument.fixed_integer
                || argument.bytes != 4
                || found.is_some_and(|known| known != argument.spelling)
            {
                return false;
            }
            count += 1;
            found = Some(&argument.spelling);
        }
        count != 0
            && count == occurrences
            && !typing.group_of.contains_key(&value)
            && !typing
                .conflicts
                .iter()
                .any(|group| group.members.contains(&value))
    }

    /// The width of the integer a variable's pointer type points at
    /// (exact-casts layer): `int *` is 32.
    pub fn var_pointee_bits(&self, var: VarIx) -> Option<u16> {
        let group = (*self.vars.get(var as usize)?)?;
        pointee_bits(&self.typing()?.groups[group].ty)
    }

    /// [`Rendered::var_pointee_bits`] of a parameter.
    pub fn param_pointee_bits(&self, var: VarId) -> Option<u16> {
        let &group = self.params.get(&var)?;
        pointee_bits(&self.typing()?.groups[group].ty)
    }

    /// The use-types layer: the documented narrow unsigned type a call's
    /// result variable is declared with, and its width. The text reads the
    /// variable as the `uintN_t` of that width.
    pub fn narrow_result_type(&self, var: VarIx) -> Option<(&str, u16)> {
        let &group = self.narrow_vars.get(&var)?;
        let ty = &self.typing()?.groups[group].ty;
        Some((ty.spelling.as_str(), u16::from(ty.bytes) * 8))
    }

    /// The type a variable is declared with.
    pub fn var_type(&self, var: VarIx) -> Option<&str> {
        let group = (*self.vars.get(var as usize)?)?;
        Some(&self.typing()?.groups[group].ty.spelling)
    }

    /// The slot-types layer: whether a variable is declared a pointer.
    pub fn var_pointer(&self, var: VarIx) -> bool {
        let group = self.vars.get(var as usize).copied().flatten();
        group
            .zip(self.typing())
            .is_some_and(|(group, typing)| typing.groups[group].ty.is_pointer())
    }

    /// The entry-spill-types layer: whether `load` reads the spill slot of
    /// the parameter in `register` and has the parameter's printed type
    /// (`Pass::entry_spills`): the load then prints as the parameter.
    pub fn spill_joined(&self, register: VarId, load: ValueId) -> bool {
        let Some(typing) = self.typing() else {
            return false;
        };
        let Some(&group) = self.params.get(&register) else {
            return false;
        };
        typing.spill_loads.get(&load) == Some(&register)
            && typing.group_of.get(&load) == Some(&group)
    }

    /// The slot-types layer: the pointer a group printed through casts is.
    fn cast_pointer(&self, group: usize) -> Option<CastPointer> {
        let typing = self.typing()?;
        if !typing.cast_groups.contains(&group)
            || typing.groups[group].not_rendered.is_some()
            || self.blocked.contains(&group)
        {
            return None;
        }
        let ty = &typing.groups[group].ty;
        Some(CastPointer {
            element: match ty.pointee()? {
                // A structure the text does not define has no size in C.
                Pointee::Struct(_) => None,
                _ => pointee_bytes(ty),
            },
            octets: ty.canon == "ptr(u8)",
        })
    }

    /// The slot-types layer: the width of the pointers printed through
    /// casts, where there are any.
    pub fn cast_pointer_bits(&self) -> Option<u16> {
        let typing = self.typing()?;
        let group = *typing.cast_groups.iter().next()?;
        Some(u16::from(typing.groups[group].ty.bytes) * 8)
    }

    /// The slot-types layer: whether `value` is one of a group printed
    /// through casts.
    pub fn prints_through_casts(&self, value: ValueId) -> bool {
        self.typing().is_some_and(|typing| {
            typing
                .group_of
                .get(&value)
                .is_some_and(|group| typing.cast_groups.contains(group))
        })
    }

    /// The slot-types layer: the pointer `var` is declared as, when its
    /// group prints through casts.
    pub fn var_cast_pointer(&self, var: VarIx) -> Option<CastPointer> {
        *self.cast_vars.get(var as usize)?
    }

    /// [`Rendered::var_cast_pointer`] of the parameter in `var`.
    pub fn param_cast_pointer(&self, var: VarId) -> Option<CastPointer> {
        let &(_, pointer) = self.cast_params.iter().find(|(known, _)| *known == var)?;
        Some(pointer)
    }

    /// The slot-types layer: the type of the frame slot at `offset` from
    /// the entry stack pointer.
    pub fn library_slot(&self, offset: i64) -> Option<LibrarySlot> {
        let typing = self.typing()?;
        let &(_, group) = typing.slot_groups.iter().find(|&&(at, _)| at == offset)?;
        Some(LibrarySlot {
            spelling: typing.groups[group].ty.spelling.clone(),
            pointer: self.cast_pointer(group)?,
            group,
        })
    }

    /// Whether the call at `instruction` has a prototype, whose declared
    /// result the text assigns without a conversion.
    pub fn prototyped_call(&self, instruction: super::origin::InsnIx) -> bool {
        self.typing()
            .is_some_and(|typing| typing.prototyped.contains(&instruction))
    }

    /// The entry-spill-types layer: whether `value` is printed as a
    /// pointer of a library type.
    pub fn pointer_value(&self, value: ValueId) -> bool {
        let Some(typing) = self.typing() else {
            return false;
        };
        typing.group_of.get(&value).is_some_and(|&group| {
            typing.groups[group].not_rendered.is_none()
                && !self.blocked.contains(&group)
                && typing.groups[group].ty.is_pointer()
        })
    }

    /// The type of the parameter in `var`.
    pub fn param_type(&self, var: VarId) -> Option<&str> {
        match self.params.get(&var) {
            Some(&group) => Some(&self.typing()?.groups[group].ty.spelling),
            None => self.entry_params.get(&var).map(|(ty, ..)| ty.as_str()),
        }
    }

    /// The named-types layer: the unsigned library type of `bits` bits a
    /// parameter the inferred-types layer declares `uintN_t` of that width
    /// is spelled with, when every typed read of its low bits has it.
    pub fn narrow_param_type(&self, var: VarId, bits: u16) -> Option<&str> {
        let &group = self.narrow.get(&(var, bits))?;
        Some(&self.typing()?.groups[group].ty.spelling)
    }

    /// The evidence of [`Rendered::narrow_param_type`]: the source, the
    /// callees or structures that gave the type, and the role of the first.
    pub fn narrow_param_evidence(
        &self,
        var: VarId,
        bits: u16,
    ) -> Option<(String, Vec<String>, String)> {
        let &group = self.narrow.get(&(var, bits))?;
        let group = &self.typing()?.groups[group];
        let fact = group.facts.first()?;
        let source = fact.source.name();
        let mut via: Vec<String> = group
            .facts
            .iter()
            .map(|fact| fact.via.to_string())
            .collect();
        via.sort();
        via.dedup();
        Some((source.to_owned(), via, fact.role.to_string()))
    }

    /// The width of the signed library type a variable is declared with
    /// (named-types layer): its value may be negative.
    pub fn var_signed(&self, var: VarIx) -> Option<u16> {
        let group = (*self.vars.get(var as usize)?)?;
        let ty = &self.typing()?.groups[group].ty;
        matches!(ty.class, TyClass::Signed).then_some(u16::from(ty.bytes) * 8)
    }

    /// The width of the unsigned integer library type a variable is
    /// declared with (`DWORD`, `size_t`; exact-casts layer).
    pub fn var_unsigned(&self, var: VarIx) -> Option<u16> {
        let group = (*self.vars.get(var as usize)?)?;
        let ty = &self.typing()?.groups[group].ty;
        matches!(ty.class, TyClass::Unsigned).then_some(u16::from(ty.bytes) * 8)
    }

    /// [`Rendered::var_unsigned`] of the parameter in `var`.
    pub fn param_unsigned(&self, var: VarId) -> Option<u16> {
        let &group = self.params.get(&var)?;
        let ty = &self.typing()?.groups[group].ty;
        matches!(ty.class, TyClass::Unsigned).then_some(u16::from(ty.bytes) * 8)
    }

    /// The width of the signed library type the parameter in `var` is
    /// declared with (named-types layer).
    pub fn param_signed(&self, var: VarId) -> Option<u16> {
        let &group = self.params.get(&var)?;
        let ty = &self.typing()?.groups[group].ty;
        matches!(ty.class, TyClass::Signed).then_some(u16::from(ty.bytes) * 8)
    }

    /// The documented name of the parameter in `var`, for an entry
    /// signature.
    pub fn param_name(&self, var: VarId) -> Option<&'static str> {
        self.entry_params.get(&var).map(|(_, name, _)| *name)
    }

    /// The byte size of the element the pointer-typed variable `var` points
    /// at: a `uint32_t *` is 4, for scaling a printed byte step (C scales
    /// pointer arithmetic by the pointee's size; the IR adds bytes).
    pub fn var_element_bytes(&self, var: VarIx) -> Option<u64> {
        if let Some(&Some(group)) = self.vars.get(var as usize)
            && let Some(bytes) = pointee_bytes(&self.typing()?.groups[group].ty)
        {
            return (bytes > 1).then_some(bytes);
        }
        self.element_bytes
            .get(&var)
            .copied()
            .filter(|size| *size > 1)
    }

    /// The byte size of the element the pointer-typed parameter `var`
    /// points at, where the text reads the parameter directly (its entry
    /// value printed by its register name, no variable of the tree).
    pub fn param_element_bytes(&self, var: VarId) -> Option<u64> {
        let bytes = match self.params.get(&var) {
            Some(&group) => pointee_bytes(&self.typing()?.groups[group].ty),
            None => self.entry_params.get(&var).and_then(|(_, _, bytes)| *bytes),
        };
        bytes.filter(|size| *size > 1)
    }

    /// The return type of an entry signature, or the readable-text layer's
    /// return type.
    pub fn return_type(&self) -> Option<String> {
        let typing = self.typing()?;
        match typing.entry.as_ref() {
            Some(entry) => entry
                .signature
                .ret
                .as_ref()
                .map(|ty| from_known(ty).spelling),
            None => self.returns.clone(),
        }
    }

    /// Whether the readable-text layer printed the return type, and it is
    /// a pointer.
    pub fn returns_pointer(&self) -> bool {
        self.typing().is_some_and(|typing| typing.entry.is_none())
            && self.returns.as_deref().is_some_and(|ty| ty.ends_with('*'))
    }

    /// The stack buffer a frame address is inside, by name, and its offset
    /// in it (readable-text layer).
    pub fn buffer(&self, value: ValueId) -> Option<(String, i64)> {
        let &(index, offset) = self.buffer_of.get(&value)?;
        let buffer = self.typing()?.readable.as_ref()?.buffers.get(index)?;
        Some((buffer.name_as(self.buffer_names.get()), offset))
    }

    /// The width (bits) of the type a typed pointer argument gives the
    /// stack slot at `offset` from the entry stack pointer, if one does.
    pub fn stack_slot_bits(&self, offset: i64) -> Option<u16> {
        let typing = self.typing()?;
        typing
            .slots
            .iter()
            .find(|row| row.slot == Slot::Stack(offset))
            .and_then(|row| row.ty.as_ref())
            .map(|ty| u16::from(ty.bytes) * 8)
            .filter(|&bits| bits > 0)
    }

    /// The unsigned integer type a typed pointer argument gives the stack
    /// slot at `offset` (`DWORD` for an `LPDWORD` parameter), as the
    /// declaration spells it, with its width in bits.
    pub fn stack_slot_unsigned_type(&self, offset: i64) -> Option<(String, u16)> {
        let typing = self.typing()?;
        let ty = typing
            .slots
            .iter()
            .find(|row| row.slot == Slot::Stack(offset))?
            .ty
            .as_ref()?;
        (ty.class == TyClass::Unsigned && matches!(ty.bytes, 1 | 2 | 4 | 8))
            .then(|| (ty.spelling.clone(), u16::from(ty.bytes) * 8))
    }

    /// The use-types layer: the bytes of the structure that a prototype's
    /// structure pointer parameter says the frame address at `offset`
    /// points to (`stack_aggregates`).
    pub fn stack_aggregate_bytes(&self, offset: i64) -> Option<u64> {
        let readable = self.typing()?.readable.as_ref()?;
        readable
            .aggregates
            .iter()
            .find(|&&(at, _)| at == offset)
            .map(|&(_, bytes)| bytes)
    }

    /// The stack buffers the text declares: their offset from the entry
    /// stack pointer and size in bytes.
    pub fn buffer_extents(&self) -> Vec<(i64, u64)> {
        let Some(readable) = self.typing().and_then(|typing| typing.readable.as_ref()) else {
            return Vec::new();
        };
        self.buffers
            .iter()
            .filter_map(|&index| readable.buffers.get(index))
            .map(|buffer| (buffer.offset, buffer.size))
            .chain(
                self.objects()
                    .map(|object| (object.offset, u64::from(object.object.size))),
            )
            .collect()
    }

    /// Semantic bit 125: name the stack buffers as the frame locals are.
    pub fn set_buffer_names(&self, names: super::readable_text::BufferNames) {
        self.buffer_names.set(names);
    }

    /// Whether `value` is a frame address inside a declared stack buffer
    /// or a named object.
    pub fn in_buffer(&self, value: ValueId) -> bool {
        self.buffer_of.contains_key(&value) || self.object_of.contains_key(&value)
    }

    /// The frame objects the text declares with a library type, in frame
    /// order.
    pub fn objects(&self) -> impl Iterator<Item = &named_objects::NamedObject> {
        let objects = self
            .typing()
            .and_then(|typing| typing.readable.as_ref())
            .map_or(&[][..], |readable| readable.objects.as_slice());
        self.objects.iter().filter_map(|&index| objects.get(index))
    }

    /// The definitions of the types of those objects, each once and after
    /// the ones it needs (`objects::Object::definition`): those the
    /// function's header needs before it, then the others.
    pub fn object_definitions(&self, header: &str) -> (Vec<String>, Vec<String>) {
        let mut needed: Vec<(&objects::Object, objects::Target, bool)> = Vec::new();
        for named in self.objects() {
            let above = named.object.is_needed_by(header);
            for object in named.object.parts(named.target).chain([named.object]) {
                let above = above || object.is_needed_by(header);
                match needed
                    .iter_mut()
                    .find(|(known, ..)| known.tag == object.tag)
                {
                    Some((.., place)) => *place |= above,
                    None => needed.push((object, named.target, above)),
                }
            }
        }
        let lines = |above: bool| {
            needed
                .iter()
                .filter(|(.., place)| *place == above)
                .flat_map(|(object, target, _)| object.definition(*target))
                .collect()
        };
        (lines(true), lines(false))
    }

    /// The named object `value` is an address in, by its place among
    /// [`Rendered::objects`], and the offset in it.
    pub fn object(&self, value: ValueId) -> Option<(usize, &'static objects::Object, u32)> {
        let &(index, offset) = self.object_of.get(&value)?;
        let place = self.objects.iter().position(|&known| known == index)?;
        let object = self.typing()?.readable.as_ref()?.objects.get(index)?;
        Some((place, object.object, u32::try_from(offset).ok()?))
    }

    /// The declarations of the stack buffers: `uint8_t buf_418[0x400];`
    /// with the frame address and the call that sized it, in frame order.
    pub fn buffer_declarations(&self) -> Vec<String> {
        let Some(typing) = self.typing() else {
            return Vec::new();
        };
        let Some(readable) = typing.readable.as_ref() else {
            return Vec::new();
        };
        let sp = &typing.sp_name;
        self.buffers
            .iter()
            .filter_map(|&index| readable.buffers.get(index))
            .map(|buffer| {
                format!(
                    "uint8_t {}[{:#x}]; /* {sp} - {:#x}, inferred: {} {} */",
                    buffer.name_as(self.buffer_names.get()),
                    buffer.size,
                    buffer.offset.unsigned_abs(),
                    buffer.via,
                    buffer.role
                )
            })
            .collect()
    }

    /// A load or store of `bits` at `address` printed as a field access:
    /// the base pointer and the text after it (`->MajorFunction[IRP_MJ_CREATE]`).
    pub fn field(&self, address: ValueId, bits: u16) -> Option<(ValueId, String)> {
        let typing = self.typing()?;
        let (base, offset) = match typing.field_addresses.get(&address) {
            Some(_) if self.kept_addresses.contains(&address) => return None,
            Some(&(base, offset)) => (base, offset),
            None => (address, 0),
        };
        let group = *typing.group_of.get(&base)?;
        if typing.groups[group].not_rendered.is_some() || self.blocked.contains(&group) {
            return None;
        }
        let Some(Pointee::Struct(layout)) = typing.groups[group].ty.pointee() else {
            return None;
        };
        let (field, index) = field_at(layout, offset, bits)?;
        let mut text = format!("->{}", field.name);
        if field.count > 1 {
            match field.index.get(index as usize) {
                Some(name) => text.push_str(&format!("[{name}]")),
                None => text.push_str(&format!("[{index}]")),
            }
        }
        Some((base, text))
    }

    /// The reply metadata. `names` is the printed number of each variable.
    pub fn report(
        &self,
        function: &Function,
        summary: &FunctionSummary,
        names: &[u32],
        slots: &[(String, &LibrarySlot)],
    ) -> Option<LibraryTypes> {
        let typing = self.typing()?;
        let mut report = LibraryTypes {
            basis: "inferred".to_owned(),
            ..LibraryTypes::default()
        };
        let source_name = ProtoSource::name;
        let push = |list: &mut Vec<TypedName>,
                    total: &mut usize,
                    name: String,
                    kind: &str,
                    group: &Group| {
            *total += 1;
            if list.len() >= MAX_REPORTED {
                return;
            }
            let fact = &group.facts[0];
            let mut via: Vec<String> = group
                .facts
                .iter()
                .map(|fact| fact.via.to_string())
                .filter(|via| !via.is_empty())
                .collect();
            via.sort();
            via.dedup();
            list.push(TypedName {
                name,
                kind: kind.to_owned(),
                ty: group.ty.spelling.clone(),
                c_type: group.ty.c_type.clone(),
                source: source_name(fact.source).to_owned(),
                via,
                role: fact.role.to_string(),
            });
        };
        // Variables, in printed order.
        let mut printed: Vec<(u32, usize)> = self
            .vars
            .iter()
            .enumerate()
            .filter_map(|(var, group)| Some((*names.get(var)?, (*group)?)))
            .filter(|(name, _)| *name != 0)
            .collect();
        printed.sort_unstable();
        report.counts.variables = names.iter().filter(|&&name| name != 0).count();
        // The slot-types layer: its frame slots are declared variables too.
        report.counts.variables += slots.len();
        // A type the byte-access layer read from the uses is listed with
        // the other inferred ones.
        let mut inferred = Vec::new();
        let locals = printed
            .into_iter()
            .map(|(name, group)| (format!("v{name}"), group))
            .chain(slots.iter().map(|(name, slot)| (name.clone(), slot.group)));
        for (name, group) in locals {
            let group = &typing.groups[group];
            if group.facts[0].source == ProtoSource::Use {
                push(&mut inferred, &mut 0, name, "local", group);
            } else {
                push(
                    &mut report.variables,
                    &mut report.counts.typed_variables,
                    name,
                    "local",
                    group,
                );
            }
        }
        report.counts.parameters = summary.params.len();
        for param in &summary.params {
            let ParamPlace::Register(var) = param.place else {
                continue;
            };
            let name = self
                .param_name(var)
                .map_or_else(|| param.name.clone(), str::to_owned);
            if let Some(&group) = self.params.get(&var) {
                let group = &typing.groups[group];
                // Bit 108's call evidence is listed with the other inferred
                // types.
                if matches!(
                    group.facts[0].source,
                    ProtoSource::Use | ProtoSource::CallEvidence | ProtoSource::FormatWrapper
                ) {
                    push(&mut inferred, &mut 0, name, "parameter", group);
                } else {
                    push(
                        &mut report.variables,
                        &mut report.counts.typed_parameters,
                        name,
                        "parameter",
                        group,
                    );
                }
            } else if let (Some((ty, ..)), Some(entry)) =
                (self.entry_params.get(&var), &typing.entry)
            {
                report.counts.typed_parameters += 1;
                let index = entry
                    .params
                    .iter()
                    .find(|(param, ..)| *param == var)
                    .map_or(0, |(.., index)| *index);
                let c_type = entry
                    .signature
                    .params
                    .get(index)
                    .map_or_else(String::new, |(_, ty)| from_known(ty).c_type);
                report.variables.push(TypedName {
                    name,
                    kind: "parameter".to_owned(),
                    ty: ty.clone(),
                    c_type,
                    source: "built_in_table".to_owned(),
                    via: vec![entry.signature.name.to_owned()],
                    role: format!("parameter {index}"),
                });
            }
        }
        report.inferred = inferred;
        for slot in &typing.slots {
            let Some(ty) = &slot.ty else {
                report.counts.conflicts += 1;
                if report.conflicts.len() < MAX_REPORTED {
                    report.conflicts.push(conflict_row(
                        slot_name(slot.slot, &typing.sp_name),
                        &slot.facts,
                    ));
                }
                continue;
            };
            let group = Group {
                ty: ty.clone(),
                facts: slot.facts.clone(),
                members: Vec::new(),
                not_rendered: None,
                plt_parameter: None,
            };
            let kind = match slot.slot {
                Slot::Stack(_) => "stack_slot",
                Slot::Global(_) => "global",
            };
            push(
                &mut report.memory,
                &mut report.counts.typed_memory,
                slot_name(slot.slot, &typing.sp_name),
                kind,
                &group,
            );
        }
        let value_name = |id: ValueId| -> String {
            match function.value(id).op {
                Op::LiveIn(var) => function.var_name(var),
                _ => format!("value {id}"),
            }
        };
        for (index, conflict) in typing.conflicts.iter().enumerate() {
            report.counts.conflicts += 1;
            if report.conflicts.len() >= MAX_REPORTED {
                continue;
            }
            let printed = self
                .conflict_vars
                .get(index)
                .copied()
                .flatten()
                .and_then(|var| names.get(var as usize).copied())
                .filter(|&name| name != 0);
            let name = match printed {
                Some(name) => format!("v{name}"),
                None => conflict
                    .members
                    .iter()
                    .find(|&&id| matches!(function.value(id).op, Op::LiveIn(_)))
                    .or(conflict.members.first())
                    .map_or_else(String::new, |&id| value_name(id)),
            };
            report.conflicts.push(conflict_row(name, &conflict.facts));
        }
        let mut not_rendered: BTreeMap<NotRenderedReason, usize> = BTreeMap::new();
        for (index, group) in typing.groups.iter().enumerate() {
            let reason = group.not_rendered.or_else(|| {
                self.blocked
                    .contains(&index)
                    .then_some(NotRenderedReason::FieldAddressVariable)
            });
            if let Some(reason) = reason {
                *not_rendered.entry(reason).or_default() += 1;
            }
        }
        report.not_rendered = not_rendered
            .into_iter()
            .map(|(reason, groups)| NotRendered { reason, groups })
            .collect();
        if let Some(readable) = &typing.readable {
            if let (Some(returns), Some(_)) = (&readable.returns, &self.returns) {
                report.returns = Some(TypedName {
                    name: "return".to_owned(),
                    kind: "return".to_owned(),
                    ty: returns.ty.spelling.clone(),
                    c_type: returns.ty.c_type.clone(),
                    source: source_name(returns.source).to_owned(),
                    via: returns.via.clone(),
                    role: returns.role.clone(),
                });
            }
            if let Some(conflict) = &readable.return_conflict {
                report.counts.conflicts += 1;
                if report.conflicts.len() < MAX_REPORTED {
                    report.conflicts.push(conflict.clone());
                }
            }
            for &index in &self.buffers {
                let Some(buffer) = readable.buffers.get(index) else {
                    continue;
                };
                report.counts.typed_memory += 1;
                if report.memory.len() >= MAX_REPORTED {
                    continue;
                }
                report.memory.push(TypedName {
                    name: buffer.name_as(self.buffer_names.get()),
                    kind: "stack_buffer".to_owned(),
                    ty: format!("uint8_t[{:#x}]", buffer.size),
                    c_type: format!("uint8_t[{:#x}]", buffer.size),
                    source: "built_in_table".to_owned(),
                    via: vec![buffer.via.clone()],
                    role: format!(
                        "{} at {}",
                        buffer.role,
                        slot_name(Slot::Stack(buffer.offset), &typing.sp_name)
                    ),
                });
            }
        }
        // The return-types layer dropped a result every caller in the image
        // ignores: the report says so, even when the readable typing has no
        // return type of its own.
        if let Some(unread) = typing.unread_return() {
            report.returns = Some(unread);
        }
        report.entry = typing.entry.as_ref().map(|entry| EntrySignature {
            signature: render_signature(entry.signature),
            entry: entry.evidence.to_owned(),
            application: "inferred: the documented parameter types and structure layouts are applied to the registers of the entry convention".to_owned(),
        });
        report.rounds = usize::from(typing.rounds);
        Some(report)
    }
}

fn slot_name(slot: Slot, sp: &str) -> String {
    match slot {
        Slot::Stack(offset) if offset < 0 => format!("{sp} - {:#x}", offset.unsigned_abs()),
        Slot::Stack(offset) => format!("{sp} + {offset:#x}"),
        Slot::Global(address) => format!("{address:#x}"),
    }
}

fn conflict_row(name: String, facts: &[Fact]) -> TypeConflict {
    let mut types: Vec<String> = facts.iter().map(|fact| fact.ty.spelling.clone()).collect();
    types.sort();
    types.dedup();
    let mut via: Vec<String> = facts
        .iter()
        .map(|fact| format!("{} {}", fact.via, fact.role))
        .collect();
    via.sort();
    via.dedup();
    via.truncate(16);
    TypeConflict { name, types, via }
}

fn render_signature(signature: &FnSig) -> String {
    let ret = signature
        .ret
        .as_ref()
        .map_or_else(|| "VOID".to_owned(), |ty| from_known(ty).spelling);
    let params: Vec<String> = signature
        .params
        .iter()
        .map(|(name, ty)| declaration(&from_known(ty).spelling, name))
        .collect();
    format!("{ret} {}({})", signature.name, params.join(", "))
}

/// `type name`, without a space after a `*`.
pub fn declaration(ty: &str, name: &str) -> String {
    if ty.ends_with('*') {
        format!("{ty}{name}")
    } else {
        format!("{ty} {name}")
    }
}

/// The reply metadata of the pass (`Decompilation::library_types`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryTypes {
    /// Always `inferred`: no type here is read from the function's bytes.
    pub basis: String,
    /// Typed locals and parameters, in printed order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variables: Vec<TypedName>,
    /// Stack slots and globals whose address a typed pointer argument
    /// holds; their loads are typed by it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub memory: Vec<TypedName>,
    /// Values that two declarations type differently: left untyped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conflicts: Vec<TypeConflict>,
    /// Typed groups the text shows untyped, by reason.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_rendered: Vec<NotRendered>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<EntrySignature>,
    /// The return type the readable-text layer printed, with its evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub returns: Option<TypedName>,
    /// Types the inferred-types layer gave from how the values are used
    /// (`inferred_types`), source `inferred_from_use`: narrower integers,
    /// `bool`, and pointers from local accesses or argument flow.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inferred: Vec<TypedName>,
    pub counts: TypeCounts,
    /// Propagation rounds run.
    pub rounds: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypedName {
    /// As printed: `v3`, `rcx`, `DriverObject`, `rsp - 0x428`.
    pub name: String,
    /// `local`, `parameter`, `stack_slot` or `global`.
    pub kind: String,
    #[serde(rename = "type")]
    pub ty: String,
    /// The type with typedefs resolved.
    pub c_type: String,
    /// `built_in_table`, `symbol`, `imported`, `declared`, `debug_info`, or
    /// `callers` for a result every call in the image ignores.
    pub source: String,
    /// The callees and structures whose declarations agree on the type.
    pub via: Vec<String>,
    /// What the value is to the first of them.
    pub role: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeConflict {
    pub name: String,
    pub types: Vec<String>,
    pub via: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotRendered {
    pub reason: NotRenderedReason,
    pub groups: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntrySignature {
    pub signature: String,
    /// Why this function is the image's entry point of that kind.
    pub entry: String,
    pub application: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeCounts {
    /// Variables the text declares.
    pub variables: usize,
    pub typed_variables: usize,
    pub parameters: usize,
    pub typed_parameters: usize,
    pub typed_memory: usize,
    pub conflicts: usize,
}

/// Pairs of identifiers are paired by the analysed binary, so a map keyed
/// by them keeps the randomly keyed default hasher (`id_hash`).
#[cfg(test)]
#[test]
fn integer_arguments_keep_the_default_hasher() {
    fn check(typing: &Typing) {
        super::id_hash::randomly_keyed_set(&typing.integer_args);
    }
    let _: fn(&Typing) = check;
}

#[cfg(test)]
#[path = "library_types_tests.rs"]
mod tests;

/// The native replay harness's definitions of every type name the pass can
/// print (`benchmarks/replay/native-replay/shims/zword_types.h`), generated
/// from the prototype tables and `known`.
#[cfg(test)]
mod type_shim;
