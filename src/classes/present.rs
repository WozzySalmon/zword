//! Read-time presentation of classes in the one-call answers of
//! `decompile`, `callees` and `callers`.
//!
//! Stored pseudocode and indexes are never rewritten. After an answer is
//! built (and annotated), this module adds what the class model says,
//! marked inferred:
//!
//! - `decompile`: when the page holds indirect calls and the binary has
//!   classes, `classes.virtual_calls` lists each resolved virtual call; the
//!   callee expression of a resolved call is printed as the slot function's
//!   name when the line spells it `(**(T*)(*(T*)X + 0xK))`, otherwise
//!   `// virtual: Name` is appended to the line; a call to a slot function
//!   that the tables do not name (`sub_...`) shows `Class::slot_N`. Lines
//!   are never added or removed.
//! - `decompile`, with or without classes: the declaration shows the
//!   parameter types the function's own Itanium symbol spells when their
//!   count is the decompiler's and each takes one integer location, and a
//!   32-bit result when every return zero-extends one. `classes.signature`
//!   says so: the types are metadata, their placement is inferred, and the
//!   return type is `unresolved` unless the returns show its width. A
//!   declaration a saved signature (declared, debug_info or imported) or an
//!   annotation already rewrote is left as it is; when the function has a
//!   saved signature, `classes.signature` still reports the symbol's types
//!   and `saved_signature` compares the two and marks a conflict.
//! - `callees`: `virtual_callees`, the resolved virtual calls of the
//!   function.
//! - `callers`: for a function a vtable holds, `virtual_callers`, the
//!   virtual call sites in candidate functions that resolve to it.
//!
//! An answer for a function without such a symbol in a binary without
//! classes, or on a page without indirect calls, is returned unchanged,
//! byte for byte.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::{Value, json};

use super::{
    ClassModel, SlotTarget, demangle,
    persist::{self, CallsKey, CallsRecord, RecordedCall},
    virtual_calls::{self, VirtualCall},
};
use crate::{
    decompile::tokens::{EntityRef, TokenKind},
    function_index::FunctionIndex,
    onecall::{Session, Tool, hex},
};

/// Candidate functions searched for the virtual callers of one function.
pub const MAX_CALLER_CANDIDATES: usize = 64;
const MAX_ROWS: usize = 256;

const NOTE: &str = "Virtual calls resolved from the class model (RTTI, vtables) and the \
    function's data flow: the class of the object and the call's target are inferred. \
    dynamic: true means the object's class is known exactly (a vtable stored into it, or a \
    constructor called on it); otherwise it is a static type and an override in a derived \
    class may run instead (listed as overriders). Pass classes false for the answer without them.";

/// Add class facts to a one-call answer. `shape` turns the full answer
/// into the requested detail.
pub fn finish(
    session: &Session<'_>,
    tool: Tool,
    enabled: bool,
    answer: Value,
    shape: impl FnOnce(Value) -> Value,
) -> Value {
    if !enabled || !answer.is_object() {
        return shape(answer);
    }
    let addition = match tool {
        Tool::Decompile => decompile(session, &answer),
        Tool::Callees => callees(session, &answer),
        Tool::Callers => callers(session, &answer),
        _ => None,
    };
    let mut shaped = shape(answer);
    if let Some(addition) = addition
        && shaped.is_object()
    {
        addition.apply(&mut shaped);
    }
    shaped
}

/// What one answer gets.
struct Addition {
    /// Rewritten pseudocode text, or per-line texts in evidence mode.
    pseudocode: Option<String>,
    line_texts: Vec<(usize, String)>,
    key: &'static str,
    value: Value,
}

impl Addition {
    fn apply(self, shaped: &mut Value) {
        if let Some(text) = self.pseudocode
            && shaped["pseudocode"].is_string()
        {
            shaped["pseudocode"] = json!(text);
        }
        if let Some(lines) = shaped["lines"].as_array_mut() {
            for (position, text) in self.line_texts {
                if let Some(row) = lines.get_mut(position) {
                    row["class_text"] = json!(text);
                }
            }
        }
        shaped[self.key] = self.value;
    }
}

fn parse_hex(value: &Value) -> Option<u64> {
    let digits = value.as_str()?.strip_prefix("0x")?;
    if digits.is_empty() || digits.len() > 16 {
        return None;
    }
    u64::from_str_radix(digits, 16).ok()
}

/// The short name of a function for pseudocode: the qualified name of its
/// symbol without parameters, or `None`.
fn short_name(index: &FunctionIndex, address: u64, macho: bool) -> Option<String> {
    let function = index.at_entry(address)?;
    let name = index.function_name(&function)?;
    if name.inferred_from.is_some() {
        return None;
    }
    let raw = if macho {
        name.name.strip_prefix('_').unwrap_or(name.name)
    } else {
        name.name
    };
    if raw.starts_with("_Z") {
        return demangle::itanium_symbol(raw).map(|symbol| symbol.qualified);
    }
    if raw.starts_with('?') {
        return crate::demangle_msvc::qualified_name(raw);
    }
    if raw.starts_with("sub_") {
        return None;
    }
    Some(name.name.to_owned())
}

/// The name a resolved call shows, and whether the slot is pure.
fn call_name(model: &ClassModel, index: &FunctionIndex, call: &VirtualCall) -> (String, bool) {
    let macho = model.format == "macho";
    match &call.target {
        Some(SlotTarget::Code(function)) => match short_name(index, *function, macho) {
            Some(name) if name != "_purecall" && name != "__cxa_pure_virtual" => (name, false),
            Some(_) => (call.slot_name(model), true),
            None => (call.slot_name(model), false),
        },
        Some(SlotTarget::Import(name)) => {
            (call.slot_name(model), super::itanium::pure_routine(name))
        }
        _ => (call.slot_name(model), false),
    }
}

fn call_row(model: &ClassModel, index: &FunctionIndex, call: &VirtualCall) -> Value {
    let (name, pure) = call_name(model, index, call);
    let macho = model.format == "macho";
    let class = match (call.class, call.table) {
        (Some(class), _) => model.classes[class].name.clone(),
        (None, Some(table)) => model.vtables[table].class_name(model).into_owned(),
        (None, None) => "unknown".to_owned(),
    };
    let mut row = json!({
        "site": hex(call.site),
        "class": class,
        "slot": call.slot,
        "vtable_offset": hex(model.pointer_bytes() * call.slot as u64),
        "name": name,
        "basis": call.basis.name(),
        "dynamic": call.basis.dynamic(),
        "inferred": true,
    });
    if call.offset != 0 {
        row["subobject_offset"] = json!(call.offset);
    }
    match &call.target {
        Some(SlotTarget::Code(function)) => row["target"] = json!(hex(*function)),
        Some(SlotTarget::Import(import)) => row["import"] = json!(import),
        Some(SlotTarget::Null) => row["null_slot"] = json!(true),
        None if call.table.is_none() => {
            row["target"] =
                json!("no table of this class at this offset in the image: see overriders")
        }
        None => row["target"] = json!("past the end of the table read"),
    }
    if pure {
        row["pure"] = json!(true);
    }
    match &call.basis {
        virtual_calls::Basis::VtableStore { at } => row["evidence"] = json!(hex(*at)),
        virtual_calls::Basis::Constructor { call, function } => {
            row["evidence"] = json!(hex(*call));
            row["constructor"] = json!(hex(*function));
        }
        virtual_calls::Basis::ParameterType { index, spelled }
        | virtual_calls::Basis::AppliedType { index, spelled } => {
            row["parameter"] = json!(index);
            row["type"] = json!(spelled);
        }
        virtual_calls::Basis::ThisOfMethod => row["parameter"] = json!(1),
    }
    if !call.overriders.is_empty() {
        row["overriders"] = json!(
            call.overriders
                .iter()
                .map(|&(class, function)| {
                    let mut over = json!({
                        "class": model.classes[class].name,
                        "target": hex(function),
                    });
                    if let Some(name) = short_name(index, function, macho) {
                        over["name"] = json!(name);
                    }
                    over
                })
                .collect::<Vec<_>>()
        );
    }
    row
}

/// The callee expression of a virtual call at slot offset `k`, spelled
/// `(**(T*)(... + 0xK))` (or without `+ 0xK` for slot 0), when exactly one
/// such group in the line is followed by an argument list.
fn replace_callee(line: &str, k: u64, name: &str) -> Option<String> {
    let suffix = format!(" + 0x{k:x}))");
    let mut found = None;
    let bytes = line.as_bytes();
    let mut search = 0;
    while let Some(relative) = line[search..].find("(**(") {
        let start = search + relative;
        search = start + 1;
        // The matching close parenthesis.
        let mut depth = 0i32;
        let mut end = None;
        for (position, &byte) in bytes.iter().enumerate().skip(start) {
            match byte {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(position);
                        break;
                    }
                }
                _ => {}
            }
        }
        let end = end?;
        if bytes.get(end + 1) != Some(&b'(') {
            continue;
        }
        let group = &line[start..=end];
        let matches = if k == 0 {
            !group.contains(" + 0x") && !group.contains(" - 0x")
        } else {
            group.ends_with(&suffix) && group.matches(" + 0x").count() == 1
        };
        if matches {
            if found.is_some() {
                return None;
            }
            found = Some((start, end));
        }
    }
    let (start, end) = found?;
    Some(format!("{}{}{}", &line[..start], name, &line[end + 1..]))
}

/// The declaration of a function typed from its own mangled symbol.
///
/// An Itanium symbol spells the parameter types of the function it names
/// and nothing about where they are passed or what is returned. The types
/// are metadata of the file; their placement on the decompiler's parameter
/// locations is inferred, and is shown only when the symbol's parameter
/// count is the decompiler's and every parameter takes exactly one integer
/// location. Anything else leaves the stored declaration as it is.
mod signature {
    use std::collections::BTreeSet;

    use serde_json::{Value, json};

    use super::demangle::{self, ItaniumSymbol};
    use crate::{
        decompile::{
            SourceLine,
            tokens::{EntityRef, Token, TokenKind},
        },
        onecall::Session,
        types::{c, store},
    };

    /// Lines of one function read to check a declaration against its body.
    const MAX_BODY_LINES: usize = 1 << 16;
    /// Bytes of one spelled parameter type and of the whole declaration.
    const MAX_TYPE_BYTES: usize = 256;
    const MAX_HEADER_BYTES: usize = 2048;
    /// The decompiler's parameter type on a 64-bit target.
    const GENERIC: &str = "uint64_t";
    const NARROW: &str = "uint32_t";

    /// How one parameter of the symbol is passed.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Passed {
        /// One integer location holding a pointer or a reference.
        Address,
        /// One integer location holding an integer of at most 64 bits.
        Integer,
    }

    /// One parameter location with the type the symbol gives it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) struct Typed {
        pub spelled: String,
        pub passed: Passed,
        pub implicit_this: bool,
    }

    /// Classify one parameter type as c++filt spells it, or say why it has
    /// no single integer location.
    pub(super) fn classify(spelled: &str) -> Result<Passed, &'static str> {
        let text = spelled.trim();
        if text.is_empty() || text.len() > MAX_TYPE_BYTES || text.contains(['\n', '\r']) {
            return Err("unprintable_parameter_type");
        }
        if text == "..." {
            return Err("variadic");
        }
        let mut core = text;
        loop {
            let trimmed = core.trim_end();
            let stripped = ["const", "volatile", "restrict", "__restrict"]
                .iter()
                .find_map(|word| {
                    let rest = trimmed.strip_suffix(word)?;
                    // A qualifier is a whole word after a space or a declarator.
                    rest.ends_with([' ', '*', '&']).then_some(rest)
                });
            match stripped {
                Some(rest) => core = rest,
                None => {
                    core = trimmed;
                    break;
                }
            }
        }
        if core.ends_with(['*', '&']) {
            return Ok(Passed::Address);
        }
        if core.ends_with([')', ']']) {
            // A function, member-function or array declarator by value or
            // by a reference this reader does not take apart.
            return Err("unsupported_declarator");
        }
        match core {
            "decltype(nullptr)" => Ok(Passed::Address),
            "bool" | "char" | "signed char" | "unsigned char" | "wchar_t" | "char8_t"
            | "char16_t" | "char32_t" | "short" | "unsigned short" | "int" | "unsigned int"
            | "unsigned" | "long" | "unsigned long" | "long long" | "unsigned long long" => {
                Ok(Passed::Integer)
            }
            "float"
            | "double"
            | "long double"
            | "__float128"
            | "_Float16"
            | "_Float32"
            | "_Float64"
            | "_Float128"
            | "decimal32"
            | "decimal64"
            | "decimal128"
            | "float _Complex"
            | "double _Complex"
            | "long double _Complex" => Err("floating_point_parameter"),
            "__int128" | "unsigned __int128" => Err("wide_integer_parameter"),
            // A class, union, enum or vendor type by value: its size and
            // its locations are not in the symbol.
            _ => Err("by_value_named_type"),
        }
    }

    /// The types of the `shown` parameter locations of the decompiler's
    /// declaration, in order, or why the symbol does not give them.
    pub(super) fn parameter_types(
        symbol: &ItaniumSymbol,
        shown: usize,
    ) -> Result<Vec<Typed>, &'static str> {
        if symbol.special.is_some() {
            return Err("special_symbol");
        }
        let mut typed = Vec::with_capacity(symbol.params.len() + 1);
        match (&symbol.scope, symbol.is_const, &symbol.structor) {
            (None, _, _) => {}
            // Only a non-static member function is const-qualified or a
            // constructor or destructor: its object comes first.
            (Some(scope), true, _) => typed.push(Typed {
                spelled: format!("{scope} const*"),
                passed: Passed::Address,
                implicit_this: true,
            }),
            (Some(scope), false, Some(_)) => typed.push(Typed {
                spelled: format!("{scope}*"),
                passed: Passed::Address,
                implicit_this: true,
            }),
            // A namespace-scope function, a static member function and a
            // non-const member function mangle alike.
            (Some(_), false, None) => return Err("object_parameter_unknown"),
        }
        for spelled in &symbol.params {
            typed.push(Typed {
                spelled: spelled.trim().to_owned(),
                passed: classify(spelled)?,
                implicit_this: false,
            });
        }
        if typed
            .iter()
            .any(|parameter| parameter.spelled.len() > MAX_TYPE_BYTES)
        {
            return Err("unprintable_parameter_type");
        }
        if typed.len() != shown {
            // Unused trailing parameters, a hidden result or VTT pointer,
            // or locations the decompiler added: the order is not known.
            return Err("parameter_count_differs");
        }
        Ok(typed)
    }

    /// The decoded symbol a table of the file gives the function itself.
    fn own_symbol(function: &Value) -> Option<ItaniumSymbol> {
        if !function["named_by"]
            .as_array()
            .is_some_and(|tables| !tables.is_empty())
            || !function["name_inferred_from"].is_null()
            || function["import_thunk"] == true
        {
            return None;
        }
        let raw = function["name"].as_str()?;
        // Mach-O symbol tables add one underscore.
        let raw = if raw.starts_with("__Z") {
            &raw[1..]
        } else {
            raw
        };
        raw.starts_with("_Z")
            .then(|| demangle::itanium_symbol(raw))
            .flatten()
    }

    fn token_text<'a>(line: &'a SourceLine, token: &Token) -> Option<&'a str> {
        let start = usize::try_from(token.start).ok()?;
        line.text
            .get(start..start.checked_add(usize::from(token.len))?)
    }

    /// The declaration line of the function: `uint64_t name(uint64_t a, ...) {`
    /// as the decompiler prints it for a 64-bit target: its return type,
    /// the byte offset after the opening parenthesis, the name of each
    /// parameter location, and what the decompiler's own type of each
    /// location says.
    struct Header<'a> {
        return_type: &'a str,
        open: usize,
        names: Vec<&'a str>,
        stored: Vec<Stored>,
    }

    /// A parameter type the decompiler prints from the code alone, which
    /// the symbol's type may replace: the width-only integer of the
    /// location (`uint64_t`), a narrower width-only integer the
    /// inferred-types layer gives a location whose reads are narrower
    /// (`uint32_t`, `int32_t`), or a pointer it gives a location the body
    /// dereferences (`uint32_t *`, `struct s_<entry>_<n> *`). A library or
    /// any other type is evidence of its own and leaves the declaration as
    /// it is.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Stored {
        Generic,
        Narrow,
        Pointer,
    }

    fn stored_type(spelled: &str) -> Option<Stored> {
        if spelled == GENERIC {
            return Some(Stored::Generic);
        }
        if matches!(spelled, "uint8_t" | "uint16_t" | "uint32_t" | "int32_t") {
            return Some(Stored::Narrow);
        }
        let pointee = spelled.strip_suffix('*')?.trim_end_matches('*').trim_end();
        let width_only = matches!(pointee, "uint8_t" | "uint16_t" | "uint32_t" | "uint64_t");
        let inferred_struct = pointee.strip_prefix("struct s_").is_some_and(|tag| {
            !tag.is_empty()
                && tag
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() || byte == b'_')
        });
        (width_only || inferred_struct).then_some(Stored::Pointer)
    }

    fn header<'a>(line: &'a SourceLine, entry: u64) -> Option<Header<'a>> {
        let [first, function, params @ ..] = line.tokens.as_slice() else {
            return None;
        };
        if first.kind != TokenKind::Type
            || first.start != 0
            || function.kind != TokenKind::Function
            || function.entity != Some(EntityRef::Address { address: entry })
            || !line.call_sites.is_empty()
        {
            return None;
        }
        let return_type = token_text(line, first)?;
        let name = token_text(line, function)?;
        let mut names = Vec::with_capacity(params.len());
        let mut stored = Vec::with_capacity(params.len());
        let prefix = format!("{return_type} {name}(");
        let open = prefix.len();
        if line.text.get(..open)? != prefix {
            return None;
        }
        let mut at = open;
        for (index, token) in params.iter().enumerate() {
            if token.kind != TokenKind::Param {
                return None;
            }
            let start = usize::try_from(token.start).ok()?;
            let mut before = line.text.get(at..start)?;
            if index > 0 {
                before = before.strip_prefix(", ")?;
            }
            // `uint64_t a` and `uint32_t *a`.
            let spelled = match before.strip_suffix(' ') {
                Some(spelled) if !spelled.ends_with('*') => spelled,
                Some(_) => return None,
                None if before.ends_with('*') => before,
                None => return None,
            };
            stored.push(stored_type(spelled)?);
            let name = token_text(line, token)?;
            names.push(name);
            at = start.checked_add(name.len())?;
        }
        (line.text.get(at..)? == ") {").then_some(Header {
            return_type,
            open,
            names,
            stored,
        })
    }

    /// Whether the body uses the parameter `name` as an address: the
    /// operand of a dereference, or the base of a dereferenced sum.
    pub(super) fn dereferenced(lines: &[SourceLine], name: &str) -> bool {
        lines.iter().any(|line| {
            line.tokens.iter().any(|token| {
                token.kind == TokenKind::Param
                    && token_text(line, token) == Some(name)
                    && usize::try_from(token.start)
                        .ok()
                        .and_then(|start| line.text.get(..start))
                        .is_some_and(|before| before.ends_with("*)") || before.ends_with("*)("))
            })
        })
    }

    /// The words of `text` outside brackets, string literals and comments.
    /// `None` when the brackets do not balance.
    fn top_level_words(text: &str) -> Option<Vec<&str>> {
        let bytes = text.as_bytes();
        let mut words = Vec::new();
        let mut depth = 0usize;
        let mut start = None;
        let mut at = 0;
        while at < bytes.len() {
            let byte = bytes[at];
            if byte == b'"' || byte == b'\'' {
                start.get_or_insert(at);
                at += 1;
                loop {
                    match bytes.get(at)? {
                        b'\\' => at += 2,
                        other if *other == byte => break,
                        _ => at += 1,
                    }
                }
                at += 1;
                continue;
            }
            if bytes[at..].starts_with(b"/*") {
                // A comment is no part of the expression.
                let end = text[at + 2..].find("*/")? + at + 4;
                if depth == 0
                    && let Some(from) = start.take()
                {
                    words.push(&text[from..at]);
                }
                at = end;
                continue;
            }
            match byte {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth = depth.checked_sub(1)?,
                _ => {}
            }
            if depth == 0 && byte == b' ' {
                if let Some(from) = start.take() {
                    words.push(&text[from..at]);
                }
            } else {
                start.get_or_insert(at);
            }
            at += 1;
        }
        if depth != 0 {
            return None;
        }
        if let Some(from) = start {
            words.push(&text[from..]);
        }
        Some(words)
    }

    /// What one returned expression says about the width of the result.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Returned {
        /// A 32-bit value extended with zeroes.
        ZeroExtended32,
        /// A constant that fits 32 bits: consistent with either width.
        SmallConstant,
        /// Anything else.
        Unknown,
    }

    fn is_32_bit_operand(word: &str) -> bool {
        word.starts_with("(uint32_t)") || word.starts_with("*(uint32_t*)")
    }

    /// Read the expression of one `return`. The decompiler prints a zero
    /// extension as a `(uint64_t)` cast of one operand, and the operands of
    /// an arithmetic or bitwise operator have the operator's width.
    pub(super) fn returned(expression: &str) -> Returned {
        returned_with(expression, &[])
    }

    /// [`returned`], where `narrow` are the names the text declares
    /// `uint32_t` (a parameter or a local of the inferred-types layer):
    /// arithmetic whose every operand is such a name, a 32-bit cast or
    /// load, or a constant that fits is a 32-bit value. C computes it at
    /// that width and the return extends it with zeroes; one operand of
    /// any other width would make the whole wider (the exact-casts layer
    /// leaves out the casts C makes implicit).
    pub(super) fn returned_with(expression: &str, narrow: &[&str]) -> Returned {
        let expression = expression.trim();
        if !narrow.is_empty()
            && let Some(words) = top_level_words(expression)
            && words.first().is_some_and(|first| narrow.contains(first))
        {
            return narrow_arithmetic(&words, narrow);
        }
        // A byte or a word written over what the register held (`sete al`):
        // the result is that narrow part, and the rest is not a value.
        if expression.contains("& 0xffffffffffffff00")
            || expression.contains("& 0xffffffffffff0000")
        {
            return Returned::Unknown;
        }
        let constant = match expression.strip_prefix("0x") {
            Some(digits) => u64::from_str_radix(digits, 16).ok(),
            None => expression.parse::<u64>().ok(),
        };
        if let Some(constant) = constant {
            return if constant <= u64::from(u32::MAX) {
                Returned::SmallConstant
            } else {
                Returned::Unknown
            };
        }
        let Some(operand) = expression.strip_prefix("(uint64_t)") else {
            // The readable-text layer prints a returned 32-bit value without
            // the cast of its zero extension (C makes it). A 64-bit value is
            // never printed starting with a 32-bit operand, so one that does
            // is a 32-bit value: alone, or the first operand of arithmetic
            // at that width.
            let Some(words) = top_level_words(expression) else {
                return Returned::Unknown;
            };
            return match words.as_slice() {
                [only] if only.len() == expression.len() => {
                    let cut = only
                        .strip_prefix("(uint32_t)")
                        .is_some_and(|inner| !inner.is_empty());
                    if cut || only.starts_with("*(uint32_t*)") {
                        Returned::ZeroExtended32
                    } else {
                        Returned::Unknown
                    }
                }
                _ => thirty_two_bit_arithmetic(&words),
            };
        };
        // The cast applies to exactly one operand, which is the whole rest.
        let Some(words) = top_level_words(operand) else {
            return Returned::Unknown;
        };
        if words.len() != 1 || words[0].len() != operand.len() {
            return Returned::Unknown;
        }
        if let Some(inner) = operand.strip_prefix("(uint32_t)") {
            // `(uint64_t)(uint32_t)x`: a truncation, extended.
            return if inner.is_empty() {
                Returned::Unknown
            } else {
                Returned::ZeroExtended32
            };
        }
        if operand.starts_with("*(uint32_t*)") {
            return Returned::ZeroExtended32;
        }
        let Some(inner) = operand
            .strip_prefix('(')
            .and_then(|rest| rest.strip_suffix(')'))
        else {
            return Returned::Unknown;
        };
        let Some(words) = top_level_words(inner) else {
            return Returned::Unknown;
        };
        thirty_two_bit_arithmetic(&words)
    }

    /// operand (operator operand)*, the first operand 32 bits wide and no
    /// comparison, logical operator or conditional at this level.
    /// `words` (a declared 32-bit name first) as a 32-bit value: every
    /// operand 32 bits wide or a constant that fits, every operator
    /// arithmetic or bitwise.
    fn narrow_arithmetic(words: &[&str], narrow: &[&str]) -> Returned {
        if words.len() % 2 == 0 {
            return Returned::Unknown;
        }
        let operators = words.iter().skip(1).step_by(2).all(|operator| {
            matches!(
                *operator,
                "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>"
            )
        });
        let operands = words.iter().step_by(2).all(|operand| {
            narrow.contains(operand)
                || is_32_bit_operand(operand)
                || returned(operand) == Returned::SmallConstant
        });
        if operators && operands {
            Returned::ZeroExtended32
        } else {
            Returned::Unknown
        }
    }

    /// The names the text declares `uint32_t`: parameters of the
    /// declaration and locals (`uint32_t v1 = ...;`, `uint32_t a, b;`).
    fn narrow_names(lines: &[SourceLine]) -> Vec<&str> {
        let identifier = |text: &str| {
            text.bytes()
                .next()
                .is_some_and(|byte| !byte.is_ascii_digit())
                && text
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        };
        let mut names = Vec::new();
        for line in lines {
            let text = line.text.trim();
            if !line.text.starts_with(' ') && text.ends_with(") {") {
                // The declaration: `T name(uint32_t a, uint64_t b) {`.
                let Some(open) = text.find('(') else {
                    continue;
                };
                let inner = &text[open + 1..text.len() - 3];
                names.extend(
                    inner
                        .split(", ")
                        .filter_map(|parameter| parameter.strip_prefix("uint32_t "))
                        .filter(|name| identifier(name)),
                );
                continue;
            }
            let Some(rest) = text.strip_prefix("uint32_t ") else {
                continue;
            };
            match rest.split_once(" = ") {
                Some((name, _)) if identifier(name) => names.push(name),
                Some(_) => {}
                None => {
                    if let Some(list) = rest.strip_suffix(';') {
                        names.extend(list.split(", ").filter(|name| identifier(name)));
                    }
                }
            }
        }
        names
    }

    fn thirty_two_bit_arithmetic(words: &[&str]) -> Returned {
        if words.len() % 2 == 0 || !is_32_bit_operand(words[0]) {
            return Returned::Unknown;
        }
        let arithmetic = words.iter().skip(1).step_by(2).all(|operator| {
            matches!(
                *operator,
                "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>"
            )
        });
        let operands = words.iter().step_by(2).all(|operand| {
            !operand.is_empty()
                && !matches!(
                    *operand,
                    "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>" | "?" | ":"
                )
        });
        if arithmetic && operands {
            Returned::ZeroExtended32
        } else {
            Returned::Unknown
        }
    }

    /// Whether some return gives back one of the parameter locations
    /// `names` as it came in.
    pub(super) fn returns_location(lines: &[SourceLine], names: &[&str]) -> bool {
        lines.iter().any(|line| {
            line.tokens.iter().any(|token| {
                token.kind == TokenKind::Keyword
                    && token_text(line, token) == Some("return")
                    && line
                        .text
                        .get(token.start as usize + usize::from(token.len)..)
                        .map(|rest| rest.split(';').next().unwrap_or(rest).trim())
                        .is_some_and(|expression| names.contains(&expression))
            })
        })
    }

    /// Whether every return of the function leaves a 32-bit value extended
    /// with zeroes (or a constant that fits), and at least one return shows
    /// the extension. A tail call, a bare `return`, a symbolic transfer or
    /// a `return` this reader cannot find the expression of answers no.
    pub(super) fn returns_zero_extended_32(lines: &[SourceLine]) -> bool {
        let narrow = narrow_names(lines);
        let mut proven = false;
        for line in lines {
            let mut keywords = 0usize;
            for token in &line.tokens {
                let Some(text) = token_text(line, token) else {
                    return false;
                };
                match text {
                    "return" if token.kind == TokenKind::Keyword => {
                        keywords += 1;
                        let end = token.start as usize + usize::from(token.len);
                        let Some(expression) = line
                            .text
                            .get(end..)
                            .and_then(|rest| rest.strip_suffix(';'))
                            .filter(|rest| rest.starts_with(' ') && !rest.contains(';'))
                        else {
                            return false;
                        };
                        match returned_with(expression, &narrow) {
                            Returned::ZeroExtended32 => proven = true,
                            Returned::SmallConstant => {}
                            Returned::Unknown => return false,
                        }
                    }
                    "__return_to" | "__jump_indirect" => return false,
                    _ => {}
                }
            }
            // A `return` the tokens do not account for.
            let spelled = line
                .text
                .match_indices("return")
                .filter(|(at, _)| {
                    let before = line.text[..*at].bytes().next_back();
                    let after = line.text[at + 6..].bytes().next();
                    let word = |byte: Option<u8>| {
                        byte.is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
                    };
                    !word(before) && !word(after)
                })
                .count();
            if spelled != keywords {
                return false;
            }
        }
        proven
    }

    /// Every stored line of the function: the returned lines when they are
    /// the whole text, otherwise read from the store.
    fn whole_function<'a>(
        session: &Session<'_>,
        answer: &Value,
        entry: u64,
        artifact: &str,
        lines: &'a [SourceLine],
    ) -> Option<std::borrow::Cow<'a, [SourceLine]>> {
        if answer["decompilation"]["coverage"]["output_limited"] == true {
            return None;
        }
        let count = usize::try_from(answer["decompilation"]["line_count"].as_u64()?).ok()?;
        if count == lines.len() {
            return Some(std::borrow::Cow::Borrowed(lines));
        }
        if count > MAX_BODY_LINES {
            return None;
        }
        let all = crate::onecall::answer_lines(
            session.root,
            session.binary_id,
            None,
            entry,
            artifact,
            0,
            count,
        )
        .ok()?;
        (all.len() == count).then(|| std::borrow::Cow::Owned(all.to_vec()))
    }

    /// Type the declaration among `lines` (the first lines of the function)
    /// in `texts`, and describe what was done.
    pub(super) fn apply(
        session: &Session<'_>,
        answer: &Value,
        entry: u64,
        artifact: &str,
        lines: &[SourceLine],
        texts: &mut [String],
        changed: &mut BTreeSet<usize>,
    ) -> Option<Value> {
        let symbol = own_symbol(&answer["function"])?;
        let (position, line, header) = lines
            .iter()
            .enumerate()
            .take(8)
            .find_map(|(position, line)| Some((position, line, header(line, entry)?)))?;
        if !matches!(header.return_type, GENERIC | "void") {
            return None;
        }
        // Precedence, one rule for every source of a saved signature
        // (declared, debug_info, imported): a declaration the annotation
        // layer already rewrote (a saved signature's prototype, its
        // parameter names, a function name) is left as it is, and the
        // symbol's types are written only onto the stored declaration.
        // The symbol is still reported when the function has a saved
        // signature, compared with it, so neither source is dropped and a
        // disagreement is stated instead of hidden.
        let annotated = texts.get(position)? != &line.text;
        let saved = saved_signature(session, entry);
        if annotated && saved.is_none() {
            // A renamed function without a saved signature: as before.
            return None;
        }
        let placed = place(session, answer, entry, artifact, lines, &symbol, &header);
        let (typed, narrow) = match placed {
            Ok(placed) => placed,
            Err(reason) => {
                // Without a saved signature nothing is said, as before.
                let saved = saved?;
                return Some(json!({
                    "basis": "mangled_symbol",
                    "symbol": symbol.text,
                    "placed": false,
                    "reason": reason,
                    "declaration": if annotated { LEFT } else { "stored" },
                    "saved_signature": {
                        "source": saved.source,
                        "comparison": "not_compared",
                    },
                    "precedence_note": PRECEDENCE,
                }));
            }
        };
        if !annotated {
            let mut text = String::with_capacity(line.text.len() + 32);
            text.push_str(if narrow { NARROW } else { header.return_type });
            text.push_str(line.text.get(header.return_type.len()..header.open)?);
            for (index, (parameter, name)) in typed.iter().zip(&header.names).enumerate() {
                if index > 0 {
                    text.push_str(", ");
                }
                text.push_str(&parameter.spelled);
                text.push(' ');
                text.push_str(name);
            }
            text.push_str(") {");
            if text.len() > MAX_HEADER_BYTES {
                return None;
            }
            texts[position] = text;
            changed.insert(position);
        }
        let parameters: Vec<Value> = typed
            .iter()
            .zip(&header.names)
            .enumerate()
            .map(|(index, (parameter, name))| {
                let mut row = json!({
                    "parameter": index + 1,
                    "location": name,
                    "type": parameter.spelled,
                });
                if parameter.implicit_this {
                    row["implicit_object"] = json!(true);
                }
                row
            })
            .collect();
        let mut value = json!({
            "basis": "mangled_symbol",
            "symbol": symbol.text,
            "parameters": parameters,
            "inferred_placement": true,
            // `void` is the decompiler's own reading of the returns, as it
            // is without this layer; a value's type is not in the symbol.
            "return_type": if narrow {
                json!({
                    "type": NARROW,
                    "basis": "every_return_zero_extends_32_bits",
                    "signedness": "unresolved",
                })
            } else if header.return_type == GENERIC {
                json!("unresolved")
            } else {
                json!("not_typed_by_symbol")
            },
        });
        // Only a function with a saved signature gets these fields, so
        // every other answer keeps its bytes.
        if let Some(saved) = saved {
            value["declaration"] = json!(if annotated { LEFT } else { "symbol_types" });
            value["saved_signature"] = saved.compared(&typed);
            value["precedence_note"] = json!(PRECEDENCE);
        }
        Some(value)
    }

    /// `declaration` when the annotation layer rewrote the line first.
    const LEFT: &str = "left_to_saved_types_and_annotations";

    const PRECEDENCE: &str = "This function has a saved signature (types.signature gives its \
        source: declared, debug_info or imported) and a mangled symbol of its own. The \
        declaration line shows the saved signature, its parameter names or an annotated name \
        whenever one of them rewrote the line (declaration: \
        left_to_saved_types_and_annotations); the symbol's types are written only onto a line \
        nothing else rewrote (declaration: symbol_types). saved_signature compares the two \
        parameter lists by spelling, without resolving typedefs: same, qualifiers_differ, \
        different or parameter_count_differs; conflict: true means they disagree. The symbol's \
        types are metadata of the file and their placement is inferred; the saved signature \
        was stated by its source and not checked against the symbol or the code.";

    /// The symbol's types on the stored declaration's locations and whether
    /// every return shows a zero-extended 32-bit value, or why the types
    /// are not placed.
    fn place(
        session: &Session<'_>,
        answer: &Value,
        entry: u64,
        artifact: &str,
        lines: &[SourceLine],
        symbol: &ItaniumSymbol,
        header: &Header<'_>,
    ) -> Result<(Vec<Typed>, bool), &'static str> {
        let typed = parameter_types(symbol, header.names.len())?;
        let body = whole_function(session, answer, entry, artifact, lines)
            .ok_or("function_text_not_read")?;
        // The symbol says integer where the code reads memory through the
        // location: the placement is wrong (a hidden result pointer, say).
        // A location the decompiler types as a pointer is one it saw
        // dereferenced.
        if typed
            .iter()
            .zip(&header.names)
            .zip(&header.stored)
            .any(|((parameter, name), stored)| {
                parameter.passed == Passed::Integer
                    && (*stored == Stored::Pointer || dereferenced(&body, name))
            })
        {
            return Err("integer_parameter_dereferenced");
        }
        // A location whose reads are all narrower than a pointer does not
        // show the address the symbol says it holds.
        if typed.iter().zip(&header.stored).any(|(parameter, stored)| {
            parameter.passed == Passed::Address && *stored == Stored::Narrow
        }) {
            return Err("address_parameter_read_narrower");
        }
        // A function that returns a class in memory returns the hidden
        // pointer it was given, and the symbol does not say which functions
        // do. One that returns a location unchanged may be such a function
        // with as many locations as the symbol has parameters by accident
        // (`std::string::get_allocator() const` reads no object).
        if returns_location(&body, &header.names) {
            return Err("returns_a_parameter_location");
        }
        let narrow = header.return_type == GENERIC && returns_zero_extended_32(&body);
        if typed.is_empty() && !narrow {
            return Err("symbol_states_no_parameter");
        }
        Ok((typed, narrow))
    }

    /// The signature saved for a function (`type.function_signature`).
    struct Saved {
        source: String,
        /// Parameter types as zword's C printer spells them.
        params: Vec<String>,
    }

    fn saved_signature(session: &Session<'_>, entry: u64) -> Option<Saved> {
        let set = crate::annotations::load(session.root, session.binary_id).ok()?;
        let saved = set.get(store::SIGNATURE, &crate::annotations::address_key(entry))?;
        let signature = store::signature_from_json(&store::unpack(&saved.value)).ok()?;
        Some(Saved {
            source: saved.value["source"]
                .as_str()
                .unwrap_or(store::DECLARED)
                .to_owned(),
            params: signature
                .params
                .iter()
                .take(64)
                .map(|(_, ty)| store::cut(&c::render(ty, ""), MAX_TYPE_BYTES))
                .collect(),
        })
    }

    const QUALIFIERS: [&str; 4] = ["const", "volatile", "restrict", "__restrict"];

    /// A type spelling without its spacing, elaborated-type keywords and
    /// qualifier order (`const Animal *` and `Animal const*` are one key);
    /// without its qualifiers too when `qualified` is false.
    pub(super) fn spelling_key(spelled: &str, qualified: bool) -> String {
        let mut tokens: Vec<&str> = Vec::new();
        for word in spelled.split_whitespace() {
            let mut rest = word;
            while let Some(at) = rest.find(['*', '&']) {
                if at > 0 {
                    tokens.push(&rest[..at]);
                }
                tokens.push(&rest[at..at + 1]);
                rest = &rest[at + 1..];
            }
            if !rest.is_empty() {
                tokens.push(rest);
            }
        }
        tokens.retain(|token| !matches!(*token, "struct" | "class" | "union" | "enum"));
        if !qualified {
            tokens.retain(|token| !QUALIFIERS.contains(token));
            return tokens.join(" ");
        }
        // Leading qualifiers belong to the base type: put them after it.
        let leading = tokens
            .iter()
            .take_while(|token| QUALIFIERS.contains(token))
            .count();
        if leading > 0 && leading < tokens.len() {
            let base_end = tokens
                .iter()
                .position(|token| matches!(*token, "*" | "&"))
                .unwrap_or(tokens.len());
            tokens[..base_end].rotate_left(leading);
        }
        // Qualifiers of one level in one order.
        let mut start = 0;
        while start < tokens.len() {
            let run = tokens[start..]
                .iter()
                .take_while(|token| QUALIFIERS.contains(token))
                .count();
            tokens[start..start + run].sort_unstable();
            start += run.max(1);
        }
        tokens.join(" ")
    }

    impl Saved {
        /// The reply's comparison of the saved parameter types with the
        /// symbol's, by spelling.
        fn compared(&self, typed: &[Typed]) -> Value {
            if self.params.len() != typed.len() {
                return json!({
                    "source": self.source,
                    "comparison": "parameter_count_differs",
                    "conflict": true,
                    "compared_by": "spelling",
                    "symbol_parameters": typed.len(),
                    "saved_parameters": self.params.len(),
                });
            }
            let mut worst = "same";
            let rows: Vec<Value> = typed
                .iter()
                .zip(&self.params)
                .enumerate()
                .map(|(index, (symbol, saved))| {
                    let comparison = if spelling_key(&symbol.spelled, true)
                        == spelling_key(saved, true)
                    {
                        "same"
                    } else if spelling_key(&symbol.spelled, false) == spelling_key(saved, false) {
                        "qualifiers_differ"
                    } else {
                        "different"
                    };
                    if comparison == "different" || worst == "same" {
                        worst = comparison;
                    }
                    json!({
                        "parameter": index + 1,
                        "symbol": symbol.spelled,
                        "saved": saved,
                        "comparison": comparison,
                    })
                })
                .collect();
            json!({
                "source": self.source,
                "comparison": worst,
                "conflict": worst == "different",
                "compared_by": "spelling",
                "parameters": rows,
            })
        }
    }
}

/// Records this process read or computed, by key.
const MAX_CACHED_RECORDS: usize = 256;
/// Lines of a function read for its slot-function names.
const MAX_RECORD_LINES: usize = 1 << 20;

fn records() -> &'static Mutex<Vec<(String, Arc<CallsRecord>)>> {
    static RECORDS: OnceLock<Mutex<Vec<(String, Arc<CallsRecord>)>>> = OnceLock::new();
    RECORDS.get_or_init(Default::default)
}

/// The virtual calls of the function at `entry` as the answers show them:
/// read from this process's records or the store's, or resolved from the
/// class model and the function's data flow (and stored). `artifacts` are
/// the function's decompilation and graph artifact IDs when the caller
/// has them. `None` when the function cannot be analysed.
fn calls_record(
    session: &Session<'_>,
    entry: u64,
    artifacts: Option<(&str, &str)>,
) -> Option<Arc<CallsRecord>> {
    // The key names the function index by its file, so a stored record is
    // found without loading the index.
    let index_state = persist::index_state(session.root, session.binary_id);
    let (decompilation, graph) = match artifacts {
        Some((decompilation, graph)) => (decompilation.to_owned(), graph.to_owned()),
        None => {
            let quick = stored_decompilation(session, entry)?;
            (
                quick.decompilation.artifact.artifact_id.clone(),
                quick.graph.artifact_id.clone(),
            )
        }
    };
    let applied = virtual_calls::applied_parameter_types(session, entry);
    let applied_text = serde_json::to_string(&applied).ok()?;
    let refs_state = persist::refs_state(session.root, session.binary_id);
    let key = CallsKey {
        binary_id: session.binary_id,
        index_id: &index_state,
        refs_state: &refs_state,
        entry,
        decompilation: &decompilation,
        graph: &graph,
        applied: &applied_text,
    }
    .digest();
    if let Some((_, record)) = records()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .iter()
        .find(|(known, _)| *known == key)
    {
        return Some(record.clone());
    }
    let record = match persist::load_calls(session.root, session.binary_id, &key) {
        Ok(Some(record)) => Arc::new(record),
        _ => {
            let record = Arc::new(compute_record(session, entry, &decompilation)?);
            // A store that cannot be written still gets its answer.
            let _ = persist::save_calls(session.root, session.binary_id, &key, &record);
            record
        }
    };
    let mut cache = records().lock().unwrap_or_else(|error| error.into_inner());
    if cache.len() >= MAX_CACHED_RECORDS {
        cache.remove(0);
    }
    cache.push((key, record.clone()));
    Some(record)
}

/// The stored decompilation of the function at `entry` (made when absent).
fn stored_decompilation(
    session: &Session<'_>,
    entry: u64,
) -> Option<crate::lookup::QuickDecompilation> {
    let outcome =
        crate::lookup::decompile_at(session.root, session.binary_id, entry, 1, || match session
            .image()?
        {
            Ok((snapshot, _)) => {
                let snapshot = snapshot.clone();
                crate::lookup::open_image(&snapshot, |path| {
                    crate::native_view::ImageSource::resolve_in_store(session.root, path)
                })
            }
            Err(message) => Ok(crate::lookup::OpenedImage::Unsupported(message.clone())),
        })
        .ok()?;
    match outcome {
        crate::lookup::QuickOutcome::Decompiled(quick) => Some(*quick),
        crate::lookup::QuickOutcome::Unsupported { .. } => None,
    }
}

fn compute_record(session: &Session<'_>, entry: u64, decompilation: &str) -> Option<CallsRecord> {
    let (index, model) = super::tools::prepared(session, false).ok()?.ok()?;
    if model.is_empty() {
        return Some(CallsRecord {
            empty_model: true,
            ..CallsRecord::default()
        });
    }
    let resolution = virtual_calls::resolve(session, &index, &model, entry)
        .ok()?
        .ok()?;
    let calls = resolution
        .calls
        .iter()
        .map(|call| {
            let (name, _) = call_name(&model, &index, call);
            RecordedCall {
                site: call.site,
                slot: call.slot,
                name,
                target: match call.target {
                    Some(SlotTarget::Code(function)) => Some(function),
                    _ => None,
                },
                row: call_row(&model, &index, call),
            }
        })
        .collect();
    // Names of the slot functions the tables do not name that the
    // function's pseudocode calls.
    let mut slot_names = BTreeMap::new();
    let mut offset = 0;
    while offset < MAX_RECORD_LINES {
        let page = crate::decomp_store::read_decompilation_page(
            session.root,
            session.binary_id,
            entry,
            decompilation,
            offset,
            crate::decomp_store::MAX_DECOMPILATION_PAGE_LINES,
        )
        .ok()?;
        for line in &page.lines {
            for token in line
                .tokens
                .iter()
                .filter(|token| token.kind == TokenKind::Function)
            {
                let Some(EntityRef::Address { address }) = token.entity else {
                    continue;
                };
                let start = token.start as usize;
                let end = start + usize::from(token.len);
                if !line
                    .text
                    .get(start..end)
                    .is_some_and(|printed| printed.starts_with("sub_"))
                {
                    continue;
                }
                if let Some(&(table, slot)) = model
                    .slot_functions
                    .get(&address)
                    .and_then(|held| held.first())
                {
                    slot_names
                        .entry(address)
                        .or_insert_with(|| model.slot_name(table, slot));
                }
            }
        }
        match page.next_offset {
            Some(next) if next > offset => offset = next,
            _ => break,
        }
    }
    Some(CallsRecord {
        empty_model: false,
        calls,
        unresolved: resolution.unresolved.clone(),
        truncated: resolution.truncated,
        slot_names: slot_names.into_iter().collect(),
    })
}

fn decompile(session: &Session<'_>, answer: &Value) -> Option<Addition> {
    let artifact = answer["decompilation"]["artifact_id"].as_str()?;
    let entry = parse_hex(&answer["address"])?;
    let offset = answer["offset"].as_u64()? as usize;
    let returned = answer["lines_returned"].as_u64()? as usize;
    if returned == 0 {
        return None;
    }
    let lines = crate::onecall::answer_lines(
        session.root,
        session.binary_id,
        Some(session),
        entry,
        artifact,
        offset,
        returned,
    )
    .ok()?;
    // Texts as returned (possibly annotated).
    let evidence = answer["lines"].is_array();
    let mut texts: Vec<String> = if evidence {
        answer["lines"]
            .as_array()?
            .iter()
            .map(|row| {
                row["annotated_text"]
                    .as_str()
                    .or(row["text"].as_str())
                    .unwrap_or("")
                    .to_owned()
            })
            .collect()
    } else {
        answer["pseudocode"]
            .as_str()?
            .split_terminator('\n')
            .map(str::to_owned)
            .collect()
    };
    if texts.len() != lines.len() {
        texts.clear();
    }
    let mut changed = BTreeSet::new();
    let mut value = virtual_layer(
        session,
        answer,
        entry,
        artifact,
        &lines,
        &mut texts,
        &mut changed,
    );
    // The declaration, typed from the function's own mangled symbol.
    let rewritten = changed.len();
    if offset == 0
        && let Some(signature) = signature::apply(
            session,
            answer,
            entry,
            artifact,
            &lines,
            &mut texts,
            &mut changed,
        )
    {
        let value = value.get_or_insert_with(|| json!({"applied": true, "substitutions": 0}));
        // Reported without a rewrite when a saved signature has the line.
        if changed.len() > rewritten {
            value["substitutions"] = json!(value["substitutions"].as_u64().unwrap_or(0) + 1);
        }
        value["signature"] = signature;
    }
    let mut addition = Addition {
        pseudocode: None,
        line_texts: Vec::new(),
        key: "classes",
        value: value?,
    };
    if !texts.is_empty() && !changed.is_empty() {
        if evidence {
            addition.line_texts = changed
                .iter()
                .map(|&position| (position, texts[position].clone()))
                .collect();
        } else {
            let mut text = String::new();
            for line in &texts {
                text.push_str(line);
                text.push('\n');
            }
            addition.pseudocode = Some(text);
        }
    }
    Some(addition)
}

/// The virtual calls and slot-function names of the returned lines, written
/// into `texts`; `None` when the class model adds nothing to this page.
fn virtual_layer(
    session: &Session<'_>,
    answer: &Value,
    entry: u64,
    artifact: &str,
    lines: &[crate::decompile::SourceLine],
    texts: &mut [String],
    changed: &mut BTreeSet<usize>,
) -> Option<Value> {
    // Cheap exit: no indirect call and no unnamed call on the page.
    let indirect = lines
        .iter()
        .any(|line| line.call_sites.iter().any(|site| site.indirect));
    let unnamed = lines.iter().any(|line| {
        line.tokens.iter().any(|token| {
            token.kind == TokenKind::Function
                && line
                    .text
                    .get(token.start as usize..)
                    .is_some_and(|rest| rest.starts_with("sub_"))
        })
    });
    if !indirect && !unnamed {
        return None;
    }
    // Unnamed slot functions alone are named from a model this process
    // already built; only indirect calls make it read or compute the
    // function's record (the model and the function's data flow).
    let record;
    let model;
    let slot_name: Box<dyn Fn(u64) -> Option<String>> = if indirect {
        let graph = answer["graph"]["artifact_id"].as_str()?;
        record = calls_record(session, entry, Some((artifact, graph)))?;
        if record.empty_model {
            return None;
        }
        let names = &record.slot_names;
        Box::new(move |address| {
            names
                .binary_search_by_key(&address, |(known, _)| *known)
                .ok()
                .map(|position| names[position].1.clone())
        })
    } else {
        model = super::latest_model(session.binary_id)?;
        if model.is_empty() {
            return None;
        }
        record = Arc::new(CallsRecord::default());
        let model = &model;
        Box::new(move |address| {
            let &(table, slot) = model.slot_functions.get(&address)?.first()?;
            Some(model.slot_name(table, slot))
        })
    };
    let by_site: BTreeMap<u64, &RecordedCall> =
        record.calls.iter().map(|call| (call.site, call)).collect();
    let mut rows = Vec::new();
    let mut shown = BTreeSet::new();
    let mut substitutions = 0usize;
    for (position, line) in lines.iter().enumerate() {
        for site in line.call_sites.iter().filter(|site| site.indirect) {
            let Some(call) = by_site.get(&site.source.address) else {
                continue;
            };
            if shown.insert(call.site) && rows.len() < MAX_ROWS {
                rows.push(call.row.clone());
            }
            let Some(text) = texts.get_mut(position) else {
                continue;
            };
            let name = &call.name;
            let vtable_offset = call
                .row
                .get("vtable_offset")
                .and_then(|value| value.as_str())
                .and_then(|value| value.strip_prefix("0x"))
                .and_then(|digits| u64::from_str_radix(digits, 16).ok())
                .unwrap_or(8 * call.slot as u64);
            match replace_callee(text, vtable_offset, name) {
                Some(replaced) => *text = replaced,
                None => {
                    if !text.contains("// virtual: ") {
                        text.push_str("  // virtual: ");
                    } else {
                        text.push_str(", ");
                    }
                    text.push_str(name);
                }
            }
            changed.insert(position);
            substitutions += 1;
        }
        // Calls to slot functions the tables do not name.
        if let Some(text) = texts.get_mut(position)
            && *text == line.text
        {
            let mut tokens: Vec<_> = line
                .tokens
                .iter()
                .filter(|token| token.kind == TokenKind::Function)
                .collect();
            tokens.sort_by_key(|token| std::cmp::Reverse(token.start));
            let mut out = line.text.clone();
            for token in tokens {
                let Some(EntityRef::Address { address }) = token.entity else {
                    continue;
                };
                let start = token.start as usize;
                let end = start + usize::from(token.len);
                let Some(printed) = out.get(start..end) else {
                    continue;
                };
                if !printed.starts_with("sub_") {
                    continue;
                }
                let Some(name) = slot_name(address) else {
                    continue;
                };
                out.replace_range(start..end, &name);
                substitutions += 1;
            }
            if out != line.text {
                *text = out;
                changed.insert(position);
            }
        }
    }
    if rows.is_empty() && changed.is_empty() && record.unresolved.is_empty() {
        return None;
    }
    let mut value = json!({
        "applied": true,
        "virtual_calls": rows,
        "substitutions": substitutions,
        "note": NOTE,
    });
    let unresolved: Vec<Value> = record
        .unresolved
        .iter()
        .take(32)
        .map(|(site, slot)| json!({"site": hex(*site), "slot": slot}))
        .collect();
    if !unresolved.is_empty() {
        value["unresolved"] = json!(unresolved);
        value["unresolved_note"] =
            json!("Indirect calls through a vtable slot whose object's class is not known here.");
    }
    if record.truncated {
        value["status"] = json!("partial");
    }
    Some(value)
}

fn subject_address(answer: &Value) -> Option<u64> {
    parse_hex(&answer["subject"]["function"]["address"])
}

fn callees(session: &Session<'_>, answer: &Value) -> Option<Addition> {
    let entry = subject_address(answer)?;
    let record = calls_record(session, entry, None)?;
    if record.empty_model || record.calls.is_empty() {
        return None;
    }
    let rows: Vec<Value> = record
        .calls
        .iter()
        .take(MAX_ROWS)
        .map(|call| call.row.clone())
        .collect();
    Some(Addition {
        pseudocode: None,
        line_texts: Vec::new(),
        key: "virtual_callees",
        value: json!({"calls": rows, "total": record.calls.len(), "note": NOTE}),
    })
}

fn callers(session: &Session<'_>, answer: &Value) -> Option<Addition> {
    let function = subject_address(answer)?;
    let (index, model) = super::tools::prepared(session, false).ok()?.ok()?;
    let held = model.slot_functions.get(&function)?;
    let holders: BTreeSet<usize> = held
        .iter()
        .filter_map(|&(table, _)| model.vtables[table].class)
        .collect();
    // Candidates: methods, constructors, destructors and table writers of
    // the classes whose tables hold the function, and functions whose
    // mangled parameters name one of them.
    let mut candidates = BTreeSet::new();
    for &class in &holders {
        let entry = &model.classes[class];
        for &table in &entry.vtables {
            for target in &model.vtables[table].slots {
                if let SlotTarget::Code(f) = target {
                    candidates.insert(*f);
                }
            }
            candidates.extend(model.vtables[table].stores.iter().copied());
        }
        candidates.extend(entry.methods.iter().map(|(f, _)| *f));
        candidates.extend(entry.constructors.iter().map(|(f, _)| *f));
        candidates.extend(entry.destructors.iter().map(|(f, _)| *f));
    }
    let macho = model.format == "macho";
    let names: BTreeSet<&str> = holders
        .iter()
        .map(|&class| model.classes[class].name.as_str())
        .collect();
    for ordinal in 0..index.name_count().min(1_000_000) {
        let name = index.name(ordinal);
        if name.kind != crate::function_index::NameKind::Function || name.function.is_none() {
            continue;
        }
        let raw = if macho {
            name.name.strip_prefix('_').unwrap_or(name.name)
        } else {
            name.name
        };
        if !raw.starts_with("_Z") || !names.iter().any(|class| raw.contains(*class)) {
            continue;
        }
        if let Some(symbol) = demangle::itanium_symbol(raw)
            && symbol.params.iter().any(|param| {
                virtual_calls::pointee_class(param, &model).is_some_and(|c| holders.contains(&c))
            })
        {
            candidates.insert(name.address);
        }
    }
    candidates.remove(&function);
    let total = candidates.len();
    let mut rows = Vec::new();
    let mut failed = 0usize;
    for &candidate in candidates.iter().take(MAX_CALLER_CANDIDATES) {
        let Some(record) = calls_record(session, candidate, None) else {
            failed += 1;
            continue;
        };
        for call in &record.calls {
            if call.target == Some(function) && rows.len() < MAX_ROWS {
                let mut row = call.row.clone();
                row["function"] = json!({
                    "address": hex(candidate),
                    "name": short_name(&index, candidate, macho),
                });
                rows.push(row);
            }
        }
    }
    let mut value = json!({
        "callers": rows,
        "candidates_searched": total.min(MAX_CALLER_CANDIDATES),
        "status": if total > MAX_CALLER_CANDIDATES || failed > 0 { "partial" } else { "complete" },
        "note": format!("{NOTE} Only candidate functions are searched: the methods, constructors, destructors and table writers of the classes whose vtables hold this function, and functions whose mangled parameters name those classes."),
    });
    if total > MAX_CALLER_CANDIDATES {
        value["partial_reason"] = json!(format!(
            "{total} candidate functions; the first {MAX_CALLER_CANDIDATES} were searched"
        ));
    }
    if failed > 0 {
        value["not_analysed"] = json!(failed);
    }
    Some(Addition {
        pseudocode: None,
        line_texts: Vec::new(),
        key: "virtual_callers",
        value,
    })
}

#[cfg(test)]
mod tests {
    use super::replace_callee;
    use super::signature::{Passed, Returned, classify, parameter_types, returned, returned_with};
    use crate::classes::demangle::itanium_symbol;

    fn placed(mangled: &str, shown: usize) -> Result<Vec<String>, &'static str> {
        let symbol = itanium_symbol(mangled).unwrap();
        parameter_types(&symbol, shown).map(|typed| {
            typed
                .into_iter()
                .map(|parameter| parameter.spelled)
                .collect()
        })
    }

    #[test]
    fn symbol_parameters_take_one_integer_location_each_or_are_refused() {
        assert_eq!(classify("Animal const*"), Ok(Passed::Address));
        assert_eq!(classify("int* const"), Ok(Passed::Address));
        assert_eq!(
            classify("std::vector<int, std::allocator<int> > const&"),
            Ok(Passed::Address)
        );
        assert_eq!(classify("unsigned long"), Ok(Passed::Integer));
        assert_eq!(classify("bool"), Ok(Passed::Integer));
        assert_eq!(classify("double"), Err("floating_point_parameter"));
        assert_eq!(classify("..."), Err("variadic"));
        assert_eq!(classify("__int128"), Err("wide_integer_parameter"));
        assert_eq!(classify("Color"), Err("by_value_named_type"));
        assert_eq!(
            classify("std::basic_string_view<char, std::char_traits<char> >"),
            Err("by_value_named_type")
        );
        assert_eq!(classify("void (*)(int)"), Err("unsupported_declarator"));

        // int use_animal(const Animal*), int f(int, char const*)
        assert_eq!(
            placed("_Z10use_animalPK6Animal", 1).unwrap(),
            ["Animal const*"]
        );
        assert_eq!(placed("_Z1fiPKc", 2).unwrap(), ["int", "char const*"]);
        // An unused trailing parameter or a hidden result pointer changes
        // the count: the order of the locations is then not known.
        assert_eq!(placed("_Z1fiPKc", 1), Err("parameter_count_differs"));
        assert_eq!(placed("_Z1fiPKc", 3), Err("parameter_count_differs"));
        assert_eq!(placed("_Z1fd", 1), Err("floating_point_parameter"));
        assert_eq!(placed("_Z1fiz", 2), Err("variadic"));
        // A const member function and a constructor have an object first.
        assert_eq!(
            placed("_ZNK6Animal8describeEi", 2).unwrap(),
            ["Animal const*", "int"]
        );
        assert_eq!(placed("_ZN6CircleC1Ei", 2).unwrap(), ["Circle*", "int"]);
        assert_eq!(
            placed("_ZNK6Animal8describeEi", 1),
            Err("parameter_count_differs")
        );
        // `ns::f(int)`, a static member and a non-const member mangle alike.
        assert_eq!(placed("_ZN2ns1fEi", 1), Err("object_parameter_unknown"));
        assert_eq!(placed("_ZN2ns1fEi", 2), Err("object_parameter_unknown"));
        assert_eq!(placed("_ZTV6Animal", 0), Err("special_symbol"));
    }

    #[test]
    fn spellings_are_compared_without_spacing_keywords_and_qualifier_order() {
        use super::signature::spelling_key;
        for (symbol, saved) in [
            ("Animal const*", "const Animal *"),
            ("Animal const*", "const struct Animal*"),
            ("char const* const*", "const char *const *"),
            ("int const volatile&", "volatile const int &"),
            ("unsigned long", "unsigned  long"),
            ("const", "const"),
        ] {
            assert_eq!(
                spelling_key(symbol, true),
                spelling_key(saved, true),
                "{symbol} / {saved}"
            );
        }
        for (symbol, saved) in [
            ("Animal const*", "Animal *"),
            ("char const* const*", "char *const *"),
            ("Animal*", "Animal **"),
            ("Animal*", "Animal &"),
            ("Animal*", "char *"),
            ("unsigned int", "uint"),
        ] {
            assert_ne!(
                spelling_key(symbol, true),
                spelling_key(saved, true),
                "{symbol} / {saved}"
            );
        }
        // Only the qualifiers differ.
        assert_eq!(
            spelling_key("char const* const*", false),
            spelling_key("char **", false)
        );
        assert_ne!(
            spelling_key("Animal*", false),
            spelling_key("char *", false)
        );
    }

    #[test]
    fn a_return_is_32_bits_wide_only_where_the_text_shows_the_extension() {
        for proven in [
            "(uint64_t)((uint32_t)Animal::speak(rdi) /* arguments inferred */ + (uint32_t)v1)",
            "(uint64_t)((uint32_t)(**(uint64_t*)(*(uint64_t*)rdi))(rdi) + (uint32_t)v1)",
            "(uint64_t)(uint32_t)v5",
            "(uint64_t)*(uint32_t*)(rdi + 0x8)",
            "(uint64_t)((uint32_t)rsi << 1)",
            "(uint64_t)((uint32_t)f(\"a) (b\", 1) * 3)",
            // The readable-text layer's forms: the extension is C's own.
            "(uint32_t)Animal::speak(rdi) /* arguments inferred */ + (uint32_t)v1",
            "(uint32_t)v5",
            "*(uint32_t*)(rdi + 0x8)",
            "(uint32_t)rsi << 1",
        ] {
            assert_eq!(returned(proven), Returned::ZeroExtended32, "{proven}");
        }
        for unknown in [
            "(uint32_t)",
            "(uint32_t)v5 < (uint32_t)v6",
            "(uint32_t)v5 ? (uint32_t)v6 : v7",
            "0 - (uint32_t)v2",
            "*(uint64_t*)rdi",
        ] {
            assert_eq!(returned(unknown), Returned::Unknown, "{unknown}");
        }
        assert_eq!(returned("0"), Returned::SmallConstant);
        assert_eq!(returned("0xffffffff"), Returned::SmallConstant);
        for unknown in [
            // A variable, a call, a 64-bit sum, a sign extension.
            "v1",
            "rdi",
            "f(rdi)",
            "0x100000000",
            "(uint64_t)(uint32_t)v5 + v2",
            "(uint64_t)((uint32_t)v5) + v2",
            "(uint64_t)(int32_t)v5",
            "(uint64_t)(int64_t)(int32_t)v5",
            // `sete al` over what the register held: a byte, not 32 bits.
            "(uint64_t)(uint32_t)((v3 & 0xffffffffffffff00) | (uint64_t)(uint8_t)(v4 == 0))",
            // A narrower operand, a comparison, a conditional.
            "(uint64_t)(uint8_t)v5",
            "(uint64_t)(v5 + 1)",
            "(uint64_t)((uint32_t)v5 < (uint32_t)v6)",
            "(uint64_t)((uint32_t)v5 ? (uint32_t)v6 : v7)",
            "(uint64_t)((uint32_t)v5 + )",
            "(uint64_t)((uint32_t)v5",
            "(uint64_t)",
            "",
        ] {
            assert_eq!(returned(unknown), Returned::Unknown, "{unknown}");
        }
        // Names declared `uint32_t`: 32 bits only when every operand is.
        let narrow = ["x0", "v1"];
        for extended in ["x0", "x0 + 0x47", "x0 * v1", "x0 + (uint32_t)v2"] {
            assert_eq!(
                returned_with(extended, &narrow),
                Returned::ZeroExtended32,
                "{extended}"
            );
        }
        for unknown in ["x0 + v2", "x0 < v1", "x0 + 0x100000000", "v2 + x0"] {
            assert_eq!(
                returned_with(unknown, &narrow),
                Returned::Unknown,
                "{unknown}"
            );
        }
    }

    /// Counts why symbols are refused. `ZWORD_SIGNATURE_ROWS` names a file
    /// of `mangled<TAB>shown parameter count<TAB>APPLIED or nothing` lines:
    /// the third column says whether a `decompile` answer typed the
    /// declaration, so a symbol that places its parameters and is still
    /// not shown was refused by the body checks.
    #[test]
    #[ignore = "measurement over the symbols named in ZWORD_SIGNATURE_ROWS"]
    fn measure_symbol_signature_refusals() {
        let path = std::env::var("ZWORD_SIGNATURE_ROWS").expect("ZWORD_SIGNATURE_ROWS");
        let mut counts = std::collections::BTreeMap::<String, usize>::new();
        for row in std::fs::read_to_string(path).unwrap().lines() {
            let mut fields = row.split('\t');
            let (Some(mangled), Some(shown)) = (fields.next(), fields.next()) else {
                continue;
            };
            let applied = fields.next() == Some("APPLIED");
            let raw = if mangled.starts_with("__Z") {
                &mangled[1..]
            } else {
                mangled
            };
            let outcome = match itanium_symbol(raw) {
                None => "not_decoded",
                Some(symbol) => match parameter_types(&symbol, shown.trim().parse().unwrap()) {
                    Ok(typed) if typed.is_empty() => "placed_no_parameters",
                    Ok(_) => "placed",
                    Err(reason) => reason,
                },
            };
            let outcome = format!("{outcome}{}", if applied { " (shown)" } else { "" });
            println!("{outcome}\t{mangled}");
            *counts.entry(outcome).or_default() += 1;
        }
        println!("{counts:#?}");
    }

    #[test]
    fn callee_expressions_are_replaced_only_when_unambiguous() {
        let line = "    uint64_t v1 = (**(uint64_t*)(*(uint64_t*)rdi + 0x28))(rdi, 4);";
        assert_eq!(
            replace_callee(line, 0x28, "Animal::describe").unwrap(),
            "    uint64_t v1 = Animal::describe(rdi, 4);"
        );
        let slot0 = "    return (**(uint64_t*)(*(uint64_t*)rdi))(rdi) + v1;";
        assert_eq!(
            replace_callee(slot0, 0, "Animal::speak").unwrap(),
            "    return Animal::speak(rdi) + v1;"
        );
        // Another slot, no argument list, two candidates, unbalanced text.
        assert!(replace_callee(line, 0x30, "x").is_none());
        assert!(replace_callee("(**(uint64_t*)(*(uint64_t*)rdi + 0x28))", 0x28, "x").is_none());
        let two = "f((**(T*)(*(T*)a))(a), (**(T*)(*(T*)b))(b));";
        assert!(replace_callee(two, 0, "x").is_none());
        assert!(replace_callee("(**((((", 0, "x").is_none());
    }
}
