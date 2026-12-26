//! Itanium C++ names decoded in full (semantic profile bit 98).
//!
//! The callee table prints a table name through the name-only decoder
//! (`symbols::demangle_name_only`): a nested name of plain source names is
//! shown qualified (`foo::bar`), and every other Itanium name (template
//! arguments, substitutions, operators, ABI tags, lambdas, local names,
//! vtables and the other special names) is printed as the table spells it,
//! `_ZNSt6vectorIiSaIiEE9push_backERKi`. Every released profile prints those
//! names, so the table keeps them.
//!
//! [`ItaniumNames`] wraps a callee source and respells the names that are
//! still mangled: the table's name is decoded by the full decoder
//! (`crate::classes::demangle`, which follows `c++filt`) and its qualified
//! name is written as an identifier, `std::vector_int_std::allocator_int::push_back`.
//!
//! # One name, one table spelling
//!
//! The spelling leaves things out (the parameters of a function, the
//! punctuation of template arguments), so two symbols can be spelled
//! alike, and a spelling can be the name another symbol prints:
//! `foo<int>::bar()` and `foo_int::bar()` are both `foo_int::bar`. The
//! rule, which the source that owns the table applies
//! (`callees::CalleeNames`, once an image; `CalleeSource::itanium_name` is
//! its answer):
//!
//! > A table name prints its decoded spelling if no name of the image's
//! > tables with another table spelling prints that text, either as its
//! > released printed name or as its own decoded spelling. A name whose
//! > spelling is shared prints the spelling with a tag, `_` and eight
//! > hexadecimal digits of the SHA-256 of its table name
//! > (`foo_int::bar_1b9c04e7`), if no other name prints that text either,
//! > and otherwise keeps the mangled name every released profile prints.
//!
//! So under bit 98 a decoded name stands for one table spelling in the
//! whole image: in one function's text and across functions, two callees
//! whose table names differ never share a decoded name, and a decoded name
//! is never the printed name of a name spelled otherwise (a C function
//! `f_int`, a `foo_int::bar` the name-only decoder printed). The overloads
//! of a function, and the complete and base constructors of a class, are
//! told apart by their tags; which is which is the full decoding's to say.
//!
//! A table spelling is not always one symbol. The versions of a symbol
//! (`sym@@V2`, `sym@V1`; the version is no part of the spelling) and
//! local symbols of one name at different addresses (`STB_LOCAL`, a
//! static function of two translation units) share a spelling and print
//! one decoded name, exactly as they share the mangled name in every
//! released profile: the rule tells apart what the tables spell apart and
//! no more. `find_function` by the printed name returns every symbol of
//! that spelling, each with its `demangled` text.
//!
//! Nor is a decoded name ever a name of the printer's own: a spelling
//! with the shape of a generated name (`sub_401000`, `g_601040`,
//! `local_28`), of a register or of a C word or type name the text uses
//! (`printer_names::printer_name`), bare or with its tag, keeps the
//! mangled name in any image.
//!
//! A name every released profile prints decoded already (the name-only
//! decoder's: `shop::total` for `_ZN4shop5totalEPKNS_4ItemE`) keeps that
//! name where it is one table spelling's alone. Where another table
//! spelling prints it or is it (two overloads of `shop::scale`, a member
//! function with and without `const`, a destructor and its deleting
//! form, a C function of the name), it is a name of the rule like one
//! the tables print mangled: it prints its decoded spelling
//! (`shop::Counter::get_const`) or the tagged one
//! (`shop::scale_686ef555`), in the header of its definition and in
//! every call, and keeps the released name only where both are another
//! name's too. The released name stays a text names are compared with,
//! so nothing decoded is ever the name 0.2.3 printed for another symbol.
//!
//! # A symbol named from elsewhere
//!
//! Two names of a function's text are not names the tables print. A call
//! to a PLT stub of one of the image's own exports is shown under the
//! symbol the stub's relocation names (`elf_plt_exports`), and a jump or
//! call through an import slot under the symbol of the slot's relocation
//! (`calls::import_display_name`; the body of every PLT stub is one).
//! Every released profile prints both as the relocation spells them:
//! `_Z9use_shapePK5Shape(v13)` in a function of an image whose tables
//! print the definition `use_shape`.
//!
//! Under bit 98 such a symbol prints what the header of its definition
//! prints, whatever way the call takes. The tables say what that is
//! (`callees::CalleeNames`, by `CalleeSource::itanium_name` for the
//! definition the stub's evidence gives, or for the slot):
//!
//! > The symbol prints the name of the table entry it is bound to (the
//! > function the image defines for it, the import slot) if it is the
//! > entry's own symbol: the decoded or tagged spelling the rule above
//! > gives the entry, or the released name where that is the entry's
//! > alone. A released name is taken only if it is no name of the
//! > printer's own nor of a C library function, which the text's layers
//! > type a call by.
//! >
//! > A symbol the image defines at an address whose entry has another
//! > table spelling (the base constructor `C2` beside the complete one,
//! > `C1`, that the tables kept; `std::runtime_error::what` where the
//! > tables list the address under `std::logic_error::what`) prints its
//! > own name, the released decoding or else the decoded spelling, if
//! > nothing else of the image prints that text or is spelled so, and
//! > the name of the entry at its address otherwise. It never prints a
//! > text a symbol at another address prints.
//! >
//! > Otherwise the symbol keeps the mangled name every released profile
//! > prints: where the name of its entry is not the entry's alone, or is
//! > a C library function's, or a bound of the image's census was
//! > reached.
//!
//! So `use_shape(v13)` is printed for the call to the stub and in the
//! stub's own body, as for a direct call, and a stub of `shop::scale(int)`
//! beside `shop::scale(long)` prints `shop::scale_686ef555`, as the header
//! of that overload does. A name bit 98 newly prints stands for one table
//! spelling here too. Which symbols the image defines at an address is
//! read from its own relocations (`callees::CalleeNames::itanium_aliases`):
//! a symbol they do not bind there is never decoded on the word of who
//! asks, since its spelling could be another symbol's.
//!
//! # A stub's own name
//!
//! A PLT stub is a function of its own, which the function list calls
//! `run_all@plt` and every released profile prints as `sub_3130`. Under
//! bit 98 its header prints the name its own jump prints and `_plt`:
//! `run_all_plt`, `shop::scale_686ef555_plt`, `malloc_plt`. A stub and
//! what it jumps to are two functions and never share a name: the stub's
//! is printed only if nothing else of the image prints that text, is it
//! or is spelled so, and no other stub would print it (the stubs of a
//! complete and a base constructor both jump to one printed name).
//! Otherwise, and where what the stub jumps to has no name or prints
//! mangled, or the name would have the shape of one the pseudocode
//! generates (`__cxa_finalize_plt`: `__` starts the printer's helpers)
//! or be longer than a printed name, the stub keeps its generated name. `find_function` by the
//! stub's name returns the stub; a call of the stub prints what it calls,
//! and a text that names the stub itself prints this name
//! (`CalleeSource::stub_name`).
//!
//! # Once an image
//!
//! The source decides once an image, within bounds on its work
//! (`callees::ItaniumCensus`), and a stored image keeps what was decided
//! beside its function index (`callees::census_store`): the first
//! process that prints a decoded name reads the image's names, and the
//! ones after it read that file. A file that is missing, damaged or was
//! read from other tables or by other rules is ignored and the names are
//! read again; the text is the same either way.
//!
//! A name those bounds left unread keeps its
//! mangled spelling, which is the table's own and what every released
//! profile prints: the text, its status and its unknowns are the ones a
//! table without the name's decoding gives, and nothing is recorded for
//! the name. That names were left is a fact of the image, said once where
//! the image is described (`callees::CalleeNames::itanium_names_note`).
//!
//! The spelling itself keeps apart what it cheaply can, so that fewer
//! names share one: `*`, `&` and `&&` are written `ptr`, `ref` and `rref`,
//! a negative literal `neg`, a `const` member function ends in `_const`,
//! and a spelling longer than the printed bound is cut and ends in the
//! same tag, so the members of `std::map<std::string, int>` are not one
//! cut text.
//!
//! What is decoded is the table's own name, not the printed one. The
//! printed name is cut at the callee table's name bound and has every byte
//! that is no identifier's written `_` (a clone suffix's `.`, a `$`), so it
//! can read as another name than the table holds. The source that printed
//! the name answers with the decoding of the name it kept
//! (`CalleeSource::itanium_name`): a name longer than the bound decodes,
//! and one the source cannot vouch for, or the decoder refuses, keeps its
//! spelling. The answers are recorded with a run and replayed
//! (`decomp_store`'s callee log), like every other answer of the source.
//!
//! Only a profile with bit 98 wraps its source, so every earlier profile
//! asks nothing new and keeps its text and its log byte for byte. ELF
//! x86-64 graphs select the bit (`profile::select_rendering`); the graphs
//! of other images and CPUs keep the table's spelling until their sweep
//! keys take the layer.
//!
//! The mangled name is observed; the decoded spelling is that name read by
//! the Itanium ABI's grammar, not an inference about the code.

use super::calls::{
    Callee, CalleeSource, CallerStructs, MsvcX64Helper, ObjcArcRegister, Pe32ImportThunk,
    Prototype, Start, TableName,
};
use super::literals::{FunctionValue, ImportPointer, LiteralSource, StringWindow, WindowAnswer};
use super::names::AddressName;
use super::printer_names::printer_name;
use super::profile::SemanticProfile;
use crate::ir::CallConvention;
use std::sync::Arc;

/// A callee source whose still-mangled Itanium names are decoded.
pub(crate) struct ItaniumNames<'a> {
    inner: &'a dyn CalleeSource,
    /// The names the source has an answer for, as far as it says.
    questions: std::cell::OnceCell<super::calls::ItaniumQuestions<'a>>,
    /// The last stub asked about and its name: a text asks about its
    /// own entry several times, and the source's answer does not change.
    last_stub: std::cell::RefCell<Option<(u64, Option<String>)>>,
}

impl<'a> ItaniumNames<'a> {
    /// The wrapper, for a profile that decodes Itanium names in full.
    pub(crate) fn for_profile(
        profile: &SemanticProfile,
        inner: &'a dyn CalleeSource,
    ) -> Option<Self> {
        profile.has_itanium_names().then(|| Self {
            inner,
            questions: std::cell::OnceCell::new(),
            last_stub: std::cell::RefCell::new(None),
        })
    }
}

/// Operator spellings after `operator`, longest first, and the word each is
/// written as. `operator new`, `operator delete` and conversion operators
/// (`operator int`) are words already.
const OPERATORS: [(&str, &str); 42] = [
    (" delete[]", "delete_array"),
    (" new[]", "new_array"),
    ("\"\" ", "literal"),
    ("->*", "arrow_star"),
    ("<=>", "compare"),
    ("<<=", "shl_assign"),
    (">>=", "shr_assign"),
    ("()", "call"),
    ("[]", "index"),
    ("->", "arrow"),
    ("<<", "shl"),
    (">>", "shr"),
    ("==", "eq"),
    ("!=", "ne"),
    ("<=", "le"),
    (">=", "ge"),
    ("&&", "and_also"),
    ("||", "or_else"),
    ("++", "inc"),
    ("--", "dec"),
    ("+=", "add_assign"),
    ("-=", "sub_assign"),
    ("*=", "mul_assign"),
    ("/=", "div_assign"),
    ("%=", "rem_assign"),
    ("^=", "xor_assign"),
    ("&=", "and_assign"),
    ("|=", "or_assign"),
    ("<", "lt"),
    (">", "gt"),
    ("=", "assign"),
    ("+", "add"),
    ("-", "sub"),
    ("*", "mul"),
    ("/", "div"),
    ("%", "rem"),
    ("^", "xor"),
    ("&", "and"),
    ("|", "or"),
    ("~", "not"),
    ("!", "lnot"),
    (",", "comma"),
];

/// `text` with what closes a scope's own spelling dropped before `::`
/// (the `>` of template arguments, the `)` of a local name's function, the
/// `}` of a lambda and the `]` of an ABI tag) and the `{` that opens an
/// unnamed entity dropped after it: each would be written `_`, which is
/// part of no name there.
fn scopes_as_words(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut parts = text.split("::").peekable();
    while let Some(part) = parts.next() {
        let part = part.strip_prefix('{').unwrap_or(part);
        if parts.peek().is_some() {
            out.push_str(part.trim_end_matches(['>', ')', ']', '}', '(', ' ']));
            out.push_str("::");
        } else {
            out.push_str(part);
        }
    }
    out
}

/// `text` with each operator function's symbol written as a word
/// (`operator==` as `operator_eq`), and the unnamed namespace as one word.
fn operators_as_words(text: &str) -> String {
    let text = text.replace("(anonymous namespace)", "anonymous_namespace");
    let mut out = String::with_capacity(text.len() + 16);
    let mut rest = text.as_str();
    while let Some(at) = rest.find("operator") {
        let (before, after) = rest.split_at(at);
        out.push_str(before);
        out.push_str("operator");
        let after = &after["operator".len()..];
        let starts_word = !out[..out.len() - "operator".len()]
            .ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_');
        match OPERATORS
            .iter()
            .find(|(symbol, _)| starts_word && after.starts_with(symbol))
        {
            Some((symbol, word)) => {
                out.push('_');
                out.push_str(word);
                rest = &after[symbol.len()..];
                // The word ends here: what follows is another token (a
                // literal operator's suffix starts with its own `_`).
                if !rest.starts_with('_') {
                    out.push(' ');
                }
            }
            None => rest = after,
        }
    }
    out.push_str(rest);
    out
}

/// The longest table name that is decoded. The symbol readers cut a name
/// at this many characters (`symbols::MAX_NAME_CHARS`), so a name of this
/// length may be the start of a longer one.
const MAX_TABLE_NAME_BYTES: usize = 1024;

/// Decoder work one name may cost (`classes::demangle::Work`): two orders
/// of magnitude above the names compilers emit. A costlier name keeps its
/// spelling.
pub(crate) const NAME_WORK: u64 = 50_000;

/// Whether pseudocode of an image prints decoded names: the graphs that
/// select bit 98 (`profile::select_rendering`). A search by a printed name
/// looks for decoded spellings only there.
pub(crate) fn printed_for(format: &str, architecture: &str) -> bool {
    format == "elf" && architecture == "x86_64"
}

/// Whether `text` can be the decoded spelling of a name ([`identifier`]):
/// what `callees::c_identifier` leaves as it is, within the printed bound,
/// and no name of the printer's own ([`printer_name`]). A search by a
/// printed name asks no table about any other text.
pub(crate) fn may_be_spelling(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= MAX_SPELLED_BYTES
        && !printer_name(text)
        && own_identifier(text)
}

/// Whether `callees::c_identifier` leaves `text` (within the printed
/// bound) as it is. A text of identifier characters that does not start
/// with a digit is copied as it is, without writing it out again.
fn own_identifier(text: &str) -> bool {
    let plain = text
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
    match plain {
        true => !text.starts_with(|c: char| c.is_ascii_digit()),
        false => super::callees::c_identifier(text) == text,
    }
}

/// The identifier of a mangled Itanium name as a table holds it: its
/// decoded qualified name (the whole text of a special name such as
/// `vtable for Foo`) with template arguments, operators and the other
/// spellings that are not identifier characters written with `_`, as
/// `callees::c_identifier` writes every table name, and then the
/// compiler's clone suffixes (`.cold` as `_cold`).
///
/// `name` is the table's own spelling: `_Z`, the mangled name in the bytes
/// of identifiers, then clone suffixes, then a symbol version or `@plt`,
/// which is left out. None for any other name (one with a `$`, say, is
/// not read as if the byte were not there), for a name that may have been
/// cut, and for one the decoder refuses.
///
/// This is the spelling of one name by itself. Whether a table prints it
/// is the table's to say (the module's rule): `callees::CalleeNames`
/// answers `CalleeSource::itanium_name` with it only for a name whose
/// spelling no other name of the image shares.
pub(crate) fn identifier(name: &str) -> Option<String> {
    if !name.starts_with("_Z") {
        return None;
    }
    // The same few names are asked for again and again (a function's own,
    // the callees a whole image shares), so each thread keeps the answers
    // of its last names. The answer is a function of the name alone.
    SPELLED.with_borrow_mut(|spelled| match spelled.names.get(name) {
        Some(known) => known.as_deref().map(str::to_owned),
        None => {
            let answer = spell(name, &mut crate::classes::demangle::Work::new(NAME_WORK));
            spelled.keep(name, answer.as_deref());
            answer
        }
    })
}

/// The spellings a thread keeps ([`identifier`]): at most
/// [`Spelled::MAX_BYTES`] of names and answers, and few refused names, so
/// a table of names that do not decode fills nothing.
#[derive(Default)]
struct Spelled {
    names: std::collections::HashMap<Box<str>, Option<Box<str>>>,
    /// Bytes of the keys and answers, and [`Spelled::ENTRY_BYTES`] an entry.
    bytes: usize,
    refused: usize,
}

impl Spelled {
    /// What a thread's spellings may hold: 256 KiB, counted as below.
    const MAX_BYTES: usize = 256 * 1024;
    /// The map's own cost of an entry, rounded up.
    const ENTRY_BYTES: usize = 64;
    /// Refused names kept: enough for the ones a function asks about again.
    const MAX_REFUSED: usize = 64;

    fn keep(&mut self, name: &str, answer: Option<&str>) {
        let cost = Self::ENTRY_BYTES + name.len() + answer.map_or(0, str::len);
        if answer.is_none() {
            if self.refused >= Self::MAX_REFUSED {
                return;
            }
            self.refused += 1;
        }
        if self.bytes + cost > Self::MAX_BYTES {
            *self = Self::default();
            self.refused = usize::from(answer.is_none());
        }
        self.bytes += cost;
        self.names.insert(name.into(), answer.map(Into::into));
    }
}

thread_local! {
    /// Freed with its thread: a sweep's workers end with the run.
    static SPELLED: std::cell::RefCell<Spelled> = std::cell::RefCell::new(Spelled::default());
}

/// `text` with what tells one type from another written as words: `*` as
/// `ptr`, `&` as `ref`, `&&` as `rref`, and the `-` of a negative literal
/// (one before a digit) as `neg`. Operator names are words already
/// ([`operators_as_words`]); the `-` of `non-virtual thunk` is no mark.
fn type_marks_as_words(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut rest = text;
    while let Some(at) = rest.find(['*', '&', '-']) {
        out.push_str(&rest[..at]);
        let (word, length) = match rest.as_bytes()[at] {
            b'*' => (" ptr ", 1),
            b'&' if rest[at + 1..].starts_with('&') => (" rref ", 2),
            b'&' => (" ref ", 1),
            _ if rest[at + 1..].starts_with(|next: char| next.is_ascii_digit()) => (" neg ", 1),
            _ => ("-", 1),
        };
        out.push_str(word);
        rest = &rest[at + length..];
    }
    out.push_str(rest);
    out
}

/// The longest spelling printed: `callees::c_identifier` cuts every name
/// there.
const MAX_SPELLED_BYTES: usize = super::callees::MAX_NAME_BYTES;

/// `spelled`, or when it is longer than a printed name may be, its start
/// and eight hexadecimal digits of the SHA-256 of `symbol` (the table's
/// name without its version): the names that differ only after the cut
/// keep different spellings.
fn within_printed_bound(spelled: String, symbol: &str) -> String {
    if spelled.len() <= MAX_SPELLED_BYTES {
        return spelled;
    }
    tagged(&spelled, symbol)
}

/// The start of `spelled` (all of it, when the tag fits the printed bound
/// after it), `_` and eight hexadecimal digits of the SHA-256 of `symbol`,
/// the table's name: the spelling of a name whose own is too long or is
/// shared with another symbol. A spelling that ends in its tag already is
/// returned as it is.
pub(crate) fn tagged(spelled: &str, symbol: &str) -> String {
    use sha2::{Digest, Sha256};
    let symbol = symbol.split_once('@').map_or(symbol, |(symbol, _)| symbol);
    let digest = Sha256::digest(symbol.as_bytes());
    let tag = format!(
        "_{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );
    if spelled.ends_with(&tag) {
        return spelled.to_owned();
    }
    let mut start = &spelled[..spelled.len().min(MAX_SPELLED_BYTES - 9)];
    // The suffix follows a whole word or scope.
    start = start.trim_end_matches([':', '_', '~']);
    format!("{start}{tag}")
}

/// [`identifier`] of a name that starts with `_Z`, worked out anew within
/// `work`.
pub(crate) fn spell(name: &str, work: &mut crate::classes::demangle::Work) -> Option<String> {
    use crate::classes::demangle::itanium_shown_name;
    if name.len() >= MAX_TABLE_NAME_BYTES {
        return None;
    }
    let symbol = name.split_once('@').map_or(name, |(symbol, _)| symbol);
    let shown = itanium_shown_name(symbol, work).ok()?;
    // Only the bytes of identifiers before the clone suffixes the decoder
    // parsed: a source name may hold any byte (`_Z3fo.v` is `fo.()`), and
    // the printed spelling of such a name is another symbol's.
    let mangled = symbol.strip_suffix(shown.clones.concat().as_str())?;
    if !mangled
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return None;
    }
    let words = scopes_as_words(&type_marks_as_words(&operators_as_words(&shown.text)));
    let spelled = identifier_of(&words);
    if spelled.is_empty() || spelled == "_" {
        return None;
    }
    let qualifier = if shown.is_const { " const" } else { "" };
    // Once more over the whole: the result is then what every consumer's
    // own `c_identifier` leaves as it is.
    let spelled = within_printed_bound(
        identifier_of(&format!("{spelled}{qualifier}{}", shown.clones.concat())),
        symbol,
    );
    debug_assert_eq!(super::callees::c_identifier(&spelled), spelled);
    // A name of the printer's own (`sub_401000`, `g_601040`, `v12`,
    // `rdi`, `uint32_t`) is no symbol's spelling, and neither is one that
    // would be the printer's with its tag (`sub` as `sub_1b9c04e7`): such
    // a name keeps its mangled spelling whatever the table holds.
    let own = printer_name(&spelled)
        || (spelled.len() + SAMPLE_TAG.len() <= MAX_SPELLED_BYTES
            && printer_name(&format!("{spelled}{SAMPLE_TAG}")));
    (!own).then_some(spelled)
}

/// A tag of digits that are decimal and hexadecimal both: a spelling that
/// is no generated name with this tag is none with any ([`tagged`]).
const SAMPLE_TAG: &str = "_00000000";

/// `callees::c_identifier` of a text of any length: what it writes for an
/// identifier character, `::` and a destructor's `~`, and one `_` for
/// every other run, without its cut at the printed bound
/// ([`within_printed_bound`] makes that one).
fn identifier_of(text: &str) -> String {
    super::callees::c_identifier_of(text, usize::MAX)
}

impl<'a> ItaniumNames<'a> {
    /// A function's printed name under bit 98: the decoding the source
    /// gives for the name it printed, or that name.
    ///
    /// A name the source printed decoded is asked about too: the released
    /// decoding of a name is respelled where another table spelling
    /// prints it or is it (the overloads of `shop::scale`).
    #[inline]
    fn respelled(&self, which: TableName, shown: String) -> String {
        // A name printed decoded already has another only where the
        // source says some do; a generated one may be a stub's. Every
        // name a text prints comes this way: the common answer is kept
        // where it is asked.
        if !shown.starts_with("_Z") && !shown.starts_with("sub_") && !self.questions().released {
            return shown;
        }
        self.respelled_asked(which, shown)
    }

    /// [`Self::respelled`] of a name the source may have an answer for.
    #[inline(never)]
    fn respelled_asked(&self, which: TableName, shown: String) -> String {
        let questions = self.questions();
        if !questions.released && !shown.starts_with("_Z") {
            // Only a stub's generated name has an answer then.
            let stub = match which {
                TableName::Function(address) => self.may_be_stub(address),
                _ => questions.stubs.is_none(),
            };
            if !stub {
                return shown;
            }
        }
        self.inner.itanium_name(which, &shown).unwrap_or(shown)
    }

    /// What the source says of the names it has an answer for, asked
    /// once and only of a wrapper that is asked about a name.
    fn questions(&self) -> super::calls::ItaniumQuestions<'a> {
        *self
            .questions
            .get_or_init(|| self.inner.itanium_questions())
    }

    /// Whether `address` may be a PLT stub of the source: one it lists,
    /// or any address where it does not say which.
    #[inline]
    fn may_be_stub(&self, address: u64) -> bool {
        let Some(stubs) = self.questions().stubs else {
            return true;
        };
        // The stubs are ascending, and most addresses asked about lie
        // outside the PLT.
        let outside = match (stubs.first(), stubs.last()) {
            (Some(first), Some(last)) => address < first.0 || address > last.0,
            _ => true,
        };
        !outside && stubs.binary_search_by_key(&address, |stub| stub.0).is_ok()
    }

    /// The name of its own a PLT stub prints under bit 98, where the
    /// source gives one for the generated name of `address`.
    #[inline]
    fn named_stub(&self, address: u64) -> Option<String> {
        // Most addresses asked about are no stub's.
        if !self.may_be_stub(address) {
            return None;
        }
        self.named_stub_asked(address)
    }

    /// [`Self::named_stub`] of a stub of the source.
    #[inline(never)]
    fn named_stub_asked(&self, address: u64) -> Option<String> {
        if let Some((stub, name)) = &*self.last_stub.borrow()
            && *stub == address
        {
            return name.clone();
        }
        let name = self
            .inner
            .itanium_name(TableName::Function(address), &format!("sub_{address:x}"));
        *self.last_stub.borrow_mut() = Some((address, name.clone()));
        name
    }

    /// A data object's printed name under bit 98. A data name is printed
    /// only as one C identifier (`literals`), so a decoded name with a
    /// scope (`std::cout`) keeps the mangled spelling, which is one.
    fn respelled_data(&self, which: TableName, shown: String) -> String {
        if !shown.starts_with("_Z") {
            return shown;
        }
        match self.inner.itanium_name(which, &shown) {
            Some(spelled) if super::literals::identifier(&spelled) => spelled,
            _ => shown,
        }
    }
}

impl LiteralSource for ItaniumNames<'_> {
    fn function_value(&self, address: u64) -> FunctionValue {
        match self.inner.constant_literals() {
            Some(literals) => literals.function_value(address),
            None => FunctionValue::Exact,
        }
    }

    fn string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
        self.inner.constant_literals()?.string_window(address, max)
    }

    fn layer_string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
        self.inner
            .constant_literals()?
            .layer_string_window(address, max)
    }

    fn layer_literal_retry(&self, address: u64, max: usize) -> Option<WindowAnswer> {
        self.inner
            .constant_literals()?
            .layer_literal_retry(address, max)
    }

    fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
        let (start, name) = self.inner.constant_literals()?.data_symbol(address)?;
        Some((start, self.respelled_data(TableName::Data(start), name)))
    }

    fn import_pointer(&self, slot: u64) -> Option<&ImportPointer> {
        self.inner.constant_literals()?.import_pointer(slot)
    }

    fn read_only_value(&self, address: u64, bits: u16) -> Option<u128> {
        self.inner
            .constant_literals()?
            .read_only_value(address, bits)
    }
}

impl CalleeSource for ItaniumNames<'_> {
    fn mips_gp(&self) -> Option<u64> {
        self.inner.mips_gp()
    }

    fn power_small_data(&self) -> (Option<u64>, Option<u64>) {
        self.inner.power_small_data()
    }

    fn arm32_vfp_arguments(&self) -> bool {
        self.inner.arm32_vfp_arguments()
    }

    fn arm32_output_layout(&self) -> bool {
        self.inner.arm32_output_layout()
    }

    fn name(&self, address: u64) -> Option<String> {
        let shown = self.inner.name(address)?;
        Some(self.respelled(TableName::Function(address), shown))
    }

    fn inferred_name(&self, address: u64) -> Option<String> {
        self.inner.inferred_name(address)
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        let shown = self.inner.slot_name(slot)?;
        Some(self.respelled(TableName::Slot(slot), shown))
    }

    fn guard_dispatch_start(&self, address: u64) -> bool {
        self.inner.guard_dispatch_start(address)
    }

    fn guard_dispatch_slot(&self, slot: u64) -> bool {
        self.inner.guard_dispatch_slot(slot)
    }

    fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
        self.inner.pe32_import_thunk(address)
    }

    fn msvc_x64_helper(&self, address: u64) -> Option<MsvcX64Helper> {
        self.inner.msvc_x64_helper(address)
    }

    fn darwin_stack_check_slot(&self, slot: u64) -> bool {
        self.inner.darwin_stack_check_slot(slot)
    }

    fn name_evidence(&self, address: u64) -> Option<String> {
        self.inner.name_evidence(address)
    }

    fn defined_name(&self, address: u64) -> Option<String> {
        match self.inner.defined_name(address) {
            Some(shown) => Some(self.respelled(TableName::Function(address), shown)),
            // A PLT stub is a function of its own with a name of its own.
            None => self.named_stub(address),
        }
    }

    fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
        let shown = self.inner.delay_target(merge, row)?;
        Some(self.respelled(TableName::Slot(row), shown))
    }

    fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
        self.inner.delay_thunk(entry)
    }

    fn data_slot_name(&self, slot: u64) -> Option<String> {
        let shown = self.inner.data_slot_name(slot)?;
        Some(self.respelled_data(TableName::DataSlot(slot), shown))
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        self.inner.prototype(callee)
    }

    fn forwarding_prototype(&self, entry: u64, target: Option<u64>) -> Option<Prototype> {
        self.inner.forwarding_prototype(entry, target)
    }

    fn plt_forwarded_rows(
        &self,
        entry: u64,
        stub: u64,
    ) -> Option<(super::protos::RowId, super::protos::RowId)> {
        self.inner.plt_forwarded_rows(entry, stub)
    }

    fn returns_void(&self, callee: &Callee<'_>) -> bool {
        self.inner.returns_void(callee)
    }

    fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
        self.inner.objc_arc_register(address)
    }

    fn start(&self, address: u64) -> Option<Start> {
        self.inner.start(address)
    }

    fn elf_i386_stack_entry(&self, entry: u64) -> bool {
        self.inner.elf_i386_stack_entry(entry)
    }

    fn called_start(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.inner.called_start(address, mode)
    }

    fn discovered_arm32_tail_entry(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.inner.discovered_arm32_tail_entry(address, mode)
    }

    fn unwind_entry(&self, entry: u64) -> Option<Arc<super::unwind_parts::UnwindEntry>> {
        self.inner.unwind_entry(entry)
    }

    fn unwind_entry_for(
        &self,
        entry: u64,
        x64_evidence: bool,
    ) -> Option<Arc<super::unwind_parts::UnwindEntry>> {
        self.inner.unwind_entry_for(entry, x64_evidence)
    }

    fn unwind_entry_with(
        &self,
        entry: u64,
        x64_evidence: bool,
        branch_owner: bool,
    ) -> Option<Arc<super::unwind_parts::UnwindEntry>> {
        self.inner
            .unwind_entry_with(entry, x64_evidence, branch_owner)
    }

    fn unwind_owner(&self, address: u64) -> Option<super::unwind_parts::OwnerRow> {
        self.inner.unwind_owner(address)
    }

    fn landing_pad_graph(&self, pad: u64) -> Option<Arc<crate::analysis::FunctionGraph>> {
        self.inner.landing_pad_graph(pad)
    }

    fn exported_entry(&self, entry: u64) -> bool {
        self.inner.exported_entry(entry)
    }

    fn stack_argument_reads(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::stack_arguments::StackReads> {
        self.inner.stack_argument_reads(address, convention)
    }

    fn stack_argument_reads_for(
        &self,
        address: u64,
        convention: CallConvention,
        cover_stores: bool,
    ) -> Option<super::stack_arguments::StackReads> {
        self.inner
            .stack_argument_reads_for(address, convention, cover_stores)
    }

    fn stack_argument_widths(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::stack_arguments::StackWidths> {
        self.inner.stack_argument_widths(address, convention)
    }

    fn float_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u8> {
        self.inner.float_argument_reads(address, convention)
    }

    fn saved_vector_registers(&self, entry: u64) -> Option<u16> {
        self.inner.saved_vector_registers(entry)
    }

    fn objc_selector(&self, slot: u64) -> Option<String> {
        self.inner.objc_selector(slot)
    }

    fn objc_class_ref(&self, slot: u64) -> Option<String> {
        self.inner.objc_class_ref(slot)
    }

    fn argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
        self.inner.argument_reads(address, convention)
    }

    fn closed_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
        self.inner.closed_argument_reads(address, convention)
    }

    fn call_pointers(&self, address: u64) -> u16 {
        self.inner.call_pointers(address)
    }

    fn string_slots(&self, address: u64) -> u8 {
        self.inner.string_slots(address)
    }

    fn call_widths(&self, address: u64) -> u16 {
        self.inner.call_widths(address)
    }

    fn caller_widths(&self, address: u64) -> u16 {
        self.inner.caller_widths(address)
    }

    fn caller_structs(&self, address: u64) -> CallerStructs {
        self.inner.caller_structs(address)
    }

    fn forwarded_pointers(&self, address: u64) -> CallerStructs {
        self.inner.forwarded_pointers(address)
    }

    fn body_signature(
        &self,
        address: u64,
        profile: &'static super::profile::SemanticProfile,
    ) -> Option<Arc<super::library_types::BodySignature>> {
        self.inner.body_signature(address, profile)
    }

    fn unread_result(&self, address: u64) -> Option<Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result(address)
    }

    fn second_result(
        &self,
        address: u64,
        view: super::pair_results::SecondResultView,
    ) -> Option<Arc<super::pair_results::SecondResult>> {
        self.inner.second_result(address, view)
    }

    fn unread_result_handed_on(
        &self,
        address: u64,
    ) -> Option<Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result_handed_on(address)
    }

    fn unread_result_viewed(
        &self,
        address: u64,
        view: super::return_uses::UnreadView,
    ) -> Option<Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result_viewed(address, view)
    }

    fn unread_result_handed_on_viewed(
        &self,
        address: u64,
        view: super::return_uses::UnreadView,
    ) -> Option<Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result_handed_on_viewed(address, view)
    }

    fn string_at(&self, address: u64) -> Option<(String, bool)> {
        self.inner.string_at(address)
    }

    fn byte_string_at(&self, address: u64) -> bool {
        self.inner.byte_string_at(address)
    }

    fn data_name(&self, address: u64) -> Option<String> {
        let shown = self.inner.data_name(address)?;
        Some(self.respelled_data(TableName::Data(address), shown))
    }

    fn function_start(&self, address: u64) -> Option<(String, bool)> {
        let (name, inferred) = self.inner.function_start(address)?;
        Some((self.respelled(TableName::Function(address), name), inferred))
    }

    fn constant_literals(&self) -> Option<&dyn LiteralSource> {
        self.inner.constant_literals()?;
        Some(self)
    }

    fn address_name(&self, address: u64) -> Option<AddressName> {
        Some(match self.inner.address_name(address)? {
            AddressName::ImportThunk(name) => {
                AddressName::ImportThunk(self.respelled(TableName::Function(address), name))
            }
            // A start the code suggests that is a PLT stub with a name
            // of its own: that name, as the stub's own text prints it.
            AddressName::Landing => match self.named_stub(address) {
                Some(name) => AddressName::ImportThunk(name),
                None => AddressName::Landing,
            },
            other => other,
        })
    }

    fn resource_note(&self, query: u64) -> Option<String> {
        self.inner.resource_note(query)
    }

    fn itanium_name(&self, which: TableName, shown: &str) -> Option<String> {
        self.inner.itanium_name(which, shown)
    }

    fn imported_name(&self, slot: u64, symbol: &str) -> Option<String> {
        if !symbol.starts_with("_Z") {
            return None;
        }
        self.inner.itanium_name(TableName::Slot(slot), symbol)
    }

    fn stub_name(&self, address: u64) -> Option<String> {
        self.named_stub(address)
    }

    fn itanium_questions(&self) -> super::calls::ItaniumQuestions<'_> {
        self.questions()
    }
}

#[cfg(test)]
#[path = "itanium_names_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "itanium_fixture_tests.rs"]
mod fixture_tests;
