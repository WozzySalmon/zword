//! Text of the C-like emitter: the statement tree printed as bounded
//! pseudocode lines whose tokens carry provenance.
//!
//! The dialect is C with fixed-width semantics stated in the text itself.
//! Every value has a width of N bits and the type `uintN_t` (`bool` for one
//! bit). An infix operator is printed only where C's own rules give the
//! exact result at that width: at 32 and 64 bits directly, at 8 and 16
//! bits under a cast of the result, and for shifts only by a constant
//! smaller than the width. Signed comparison and sign extension go through
//! explicit `intN_t` casts. Everything else is a named intrinsic beginning
//! with two underscores, whose name carries the operation and the width.
//! A register name is that register's value at function entry and never
//! changes; `vN` is a variable of this function.
//!
//! Each token cites the instructions it was derived from. An instruction
//! that no token cites is reported with the reason, so the caller can
//! record what became of every instruction.

use std::fmt::Write as _;

#[path = "emit_text_inferred.rs"]
mod inferred;

#[path = "emit_text_casts.rs"]
mod casts;

use serde::Serialize;

use crate::ir::{
    BinaryOp, Effect, FunctionIr, LiftStatus, Location, RegisterSlice, Value as IrValue,
    X86BitCountOp,
};
use crate::jump_table::JumpTableEvidence;
use crate::ssa::Variable;

use super::calls::{ArgPlace, CallTable, CalleeKind, FloatLane, RecoveredCall, Source};
use super::condense;
use super::confidence::Confidence;
use super::emit::{self, Cond, EmitError, Kind, Node, Stmt, SwitchCase, Tree, TreeStats, VarIx};
use super::hir::{
    BlockId, BlockKind, Class, CondCode, Elimination, Fate, Function, IntrinsicDef, IssueKind, Op,
    Pred, RetLoc, Target, Terminator, ValueId,
};
use super::limits::Budget;
use super::listing::issue_reason;
use super::origin::{AssumptionId, Basis, EMPTY_ORIGIN, InsnIx, OriginId};
use super::profile::SemanticProfile;
use super::ssa_build::integer_return_register;
use super::summary::{FunctionSummary, ParamPlace, Returns};
use super::switch;
use super::tokens::{EntityRef, Token, TokenKind};
use super::{
    CallSiteEvidence, Coverage, Decompilation, DecompilationStatus, MAX_LINES, MAX_TEXT_BYTES,
    SourceLine, SourceSpan,
};

const TOP: u8 = 0;
const TERNARY: u8 = 2;
/// Least precedence of an operand of `&&` or `||`: anything that binds
/// tighter than the conditional operator.
const LOGICAL: u8 = 3;
const OR: u8 = 4;
const XOR: u8 = 5;
const AND: u8 = 6;
const EQUAL: u8 = 7;
const RELATION: u8 = 8;
const SHIFT: u8 = 9;
const ADD: u8 = 10;
const MULTIPLY: u8 = 11;
const UNARY: u8 = 12;
const PRIMARY: u8 = 13;
/// Longest intrinsic name printed.
const MAX_LABEL_BYTES: usize = 72;
/// Stores one chained assignment holds (`store_chain`): a longer run is
/// printed over several lines, and the search for a run stays linear.
const MAX_CHAINED_STORES: usize = 8;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmitStats {
    pub tree: TreeStats,
    /// Unknown values some printed expression reads.
    pub live_unknowns: u32,
    pub calls: u32,
    /// Calls printed under an import or symbol name.
    pub named_calls: u32,
    pub calls_with_arguments: u32,
    pub low_confidence_arguments: u32,
    pub tokens: u32,
}

#[derive(Debug, Clone)]
pub struct Emitted {
    pub decompilation: Decompilation,
    pub tree: Tree,
    /// Instructions no token cites, with what became of each.
    pub elided: Vec<(InsnIx, Elimination)>,
    pub stats: EmitStats,
}

struct Line {
    text: String,
    tokens: Vec<Token>,
    call_sites: Vec<CallSiteEvidence>,
    /// What the line runs, kept only when the printer records.
    pieces: Vec<Piece>,
}

/// One thing a printed line runs, recorded for the mechanised check of the
/// printed text (`structure_check`). The check parses the text's control
/// structure itself; the pieces only say what each statement, condition
/// and exit on a line stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// A statement of the tree. One that prints nothing (a memory join or
    /// a hidden register save) is a `prefix`: it runs where control
    /// reaches the line, before what the line itself does.
    Stmt { stmt: Stmt, prefix: bool },
    /// A statement that prints nothing and runs before each test of the
    /// `while` on this line: the memory joins of the loop's header.
    Head { stmt: Stmt },
    /// One condition of the line, printed as bytes `start .. end`. For a
    /// negated condition, `plain` is the text of the condition itself, so
    /// that the negation can be checked on the text. `integer` says the
    /// condition is an integer comparison, whose negation C's inverse
    /// relational operator states exactly (it does not for floating point,
    /// where both are false on a NaN).
    Atom {
        cond: Cond,
        start: u32,
        end: u32,
        plain: Option<String>,
        integer: bool,
    },
    /// The selector of a `switch`, printed as bytes `start .. end`.
    Sel {
        value: ValueId,
        start: u32,
        end: u32,
    },
    /// The block's own terminator: a return, tail call or other exit.
    Exit { block: BlockId },
}

/// The printed lines of a function with what each runs.
#[derive(Debug, Clone)]
pub struct Recorded {
    pub lines: Vec<SourceLine>,
    pub runs: Vec<Vec<Piece>>,
    /// Hidden register saves the printer could attach to no line: the
    /// check cannot place the stores they make.
    pub orphans: usize,
    /// Memory joins attached to no line. They are the evaluator's
    /// bookkeeping, not C: a run that needs one cannot be checked.
    pub orphan_joins: usize,
}

/// What a return prints in place of the returned variable, when the
/// statement just before it only puts the returned value there.
#[derive(Debug, Clone, Copy)]
enum Returned {
    /// The source of a copy into the variable, as an operand.
    Operand(VarIx, ValueId),
    /// The value an assignment to the variable computes, as its operation.
    Operation(VarIx, ValueId),
}

impl Returned {
    fn var(self) -> VarIx {
        match self {
            Self::Operand(var, _) | Self::Operation(var, _) => var,
        }
    }
}

impl Line {
    fn new(indent: usize) -> Self {
        Self {
            text: " ".repeat(indent * 4),
            tokens: Vec::new(),
            call_sites: Vec::new(),
            pieces: Vec::new(),
        }
    }

    fn add_call_site(&mut self, site: CallSiteEvidence) {
        if !self
            .call_sites
            .iter()
            .any(|known| known.source.address == site.source.address)
        {
            self.call_sites.push(site);
        }
    }
}

fn call_site_bytes(sites: &[CallSiteEvidence]) -> usize {
    sites.iter().map(CallSiteEvidence::encoded_size_hint).sum()
}

fn type_name(bits: u16) -> String {
    match bits {
        1 => "bool".to_owned(),
        bits => format!("uint{bits}_t"),
    }
}

fn is_standard(bits: u16) -> bool {
    matches!(bits, 8 | 16 | 32 | 64)
}

fn mask(bits: u16) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn literal(constant: u128) -> String {
    if constant < 10 {
        format!("{constant}")
    } else if constant <= u128::from(u64::MAX) {
        format!("0x{constant:x}")
    } else {
        format!(
            "__u128(0x{:x}, 0x{:x})",
            (constant >> 64) as u64,
            constant as u64
        )
    }
}

/// A C string literal holding the bytes of `text` (objc-swift track:
/// selector arguments). Printable ASCII other than `"`, `\` and `?` is kept;
/// every other byte (UTF-8 included) is a three-digit octal escape, which
/// cannot run into the next character the way a `\x` escape can.
pub(crate) fn c_string_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for &byte in text.as_bytes() {
        match byte {
            b'"' | b'\\' | b'?' => {
                out.push('\\');
                out.push(byte as char);
            }
            0x20..=0x7e => out.push(byte as char),
            _ => out.push_str(&format!("\\{byte:03o}")),
        }
    }
    out.push('"');
    out
}

/// A constant of a signed comparison at `bits`, as the signed number it
/// stands for, in a spelling whose C type is signed and holds the value.
///
/// A hexadecimal literal that does not fit `int` is unsigned in C, and so
/// is its negation: `-0x80000000` is the unsigned 2147483648, which would
/// turn the comparison it stands in into a different one. The least value
/// of a width is therefore named, and a magnitude that only fits 32 bits
/// unsigned is negated as a 64-bit signed number.
pub(crate) fn signed_literal(constant: u128, bits: u16) -> String {
    let constant = constant & mask(bits);
    if constant >> (bits - 1) & 1 == 0 {
        return literal(constant);
    }
    let magnitude = (mask(bits) - constant + 1) & mask(bits);
    if magnitude == constant && bits >= 32 {
        format!("INT{bits}_MIN")
    } else if bits == 64 && (0x8000_0000..=0xffff_ffff).contains(&magnitude) {
        format!("-(int64_t){}", literal(magnitude))
    } else {
        format!("-{}", literal(magnitude))
    }
}

/// A short name for an operation from the scalar fields of its serialized
/// form: the variant, then each flag that is set, number and unit choice.
fn label<T: Serialize>(value: &T) -> String {
    let mut text = String::new();
    if let Ok(serde_json::Value::Object(map)) = serde_json::to_value(value) {
        if let Some(serde_json::Value::String(kind)) = map.get("kind") {
            text.push_str(kind);
        }
        let mut fields: Vec<(&String, &serde_json::Value)> =
            map.iter().filter(|(key, _)| *key != "kind").collect();
        fields.sort_by_key(|(key, _)| *key);
        for (key, field) in fields {
            match field {
                serde_json::Value::Bool(true) => {
                    let _ = write!(text, "_{key}");
                }
                serde_json::Value::Number(number) => {
                    let _ = write!(text, "_{key}{number}");
                }
                serde_json::Value::String(choice) => {
                    let _ = write!(text, "_{choice}");
                }
                _ => {}
            }
        }
    }
    let mut text: String = text
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .take(MAX_LABEL_BYTES)
        .collect();
    if text.is_empty() {
        text.push_str("operation");
    }
    text
}

fn snake(text: &str) -> String {
    let mut out = String::new();
    for (index, c) in text.chars().enumerate() {
        if !c.is_ascii_alphanumeric() {
            break;
        }
        if c.is_ascii_uppercase() && index > 0 {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

const ARM_CONDITIONS: [&str; 14] = [
    "eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le",
];

fn inverted(pred: Pred) -> Pred {
    match pred {
        Pred::Eq => Pred::Ne,
        Pred::Ne => Pred::Eq,
        Pred::Ult => Pred::Uge,
        Pred::Uge => Pred::Ult,
        Pred::Ule => Pred::Ugt,
        Pred::Ugt => Pred::Ule,
        Pred::Slt => Pred::Sge,
        Pred::Sge => Pred::Slt,
        Pred::Sle => Pred::Sgt,
        Pred::Sgt => Pred::Sle,
    }
}

struct Printer<'a> {
    ir: &'a FunctionIr,
    function: &'a Function,
    calls: &'a CallTable,
    summary: &'a FunctionSummary,
    tree: &'a Tree,
    lines: Vec<SourceLine>,
    bytes: usize,
    limited: bool,
    call_site_evidence: bool,
    explicit_call_arguments: bool,
    precise_noreturn: bool,
    qualified_abi_header: bool,
    /// Printed number of each variable, or zero.
    names: Vec<u32>,
    next_name: u32,
    declared: Vec<bool>,
    /// Variables declared at the top of the function because some
    /// statement outside the block of their first assignment names them.
    hoisted: Vec<bool>,
    /// Whether each block opened so far is still open, by the number it
    /// was given, and the numbers of the open ones, innermost last.
    block_open: Vec<bool>,
    open_blocks: Vec<u32>,
    /// The block each variable is declared in.
    declared_in: Vec<u32>,
    /// Variables named outside the block that declares them.
    escaped: Vec<bool>,
    cited: Vec<bool>,
    unknown_seen: Vec<bool>,
    /// A variable printed as the value a dropped statement put into it.
    substitute: Option<Returned>,
    stats: EmitStats,
    /// Record what each line runs, for the check of the printed text.
    record: bool,
    /// Statements that print nothing, waiting for the next line.
    hidden: Vec<Piece>,
    /// What each pushed line runs, when recording.
    runs: Vec<Vec<Piece>>,
    /// Hidden stores and memory joins attached to no line.
    orphans: usize,
    orphan_joins: usize,
    /// The condensed forms (`condense`): calls folded into the statement
    /// after them, statements run but not printed.
    condensed: condense::Plan,
    /// Folded calls waiting for the read of their result: the variable, the
    /// effect and its result.
    folded: Vec<(VarIx, ValueId, ValueId)>,
    /// Variables declared on one line after the function's header, because
    /// they are first named in a nested block or read before assigned.
    top_declared: Vec<bool>,
    /// Index of the first line after the header.
    header_end: usize,
    /// A folded call was not printed by its reader.
    fold_failed: bool,
    /// Types from known prototypes (`library_types`).
    types: Option<&'a super::library_types::Rendered<'a>>,
    /// A typed pointer's byte step prints in its elements, or through
    /// `char*` (`SemanticProfile::scales_typed_pointer_steps`).
    scales_pointer_steps: bool,
    /// The readable-text layer (`readable_text`): implicit conversions,
    /// plain C idioms and stack buffers.
    readable_text: bool,
    /// The inferred-types layer (`inferred_types`): casts C makes
    /// implicit, narrower declarations and typed pointers.
    inferred_types: bool,
    /// The declarations the inferred-types layer gives variables and
    /// parameters (`inferred_types`).
    decls: &'a super::inferred_types::Inferred,
    /// The readable-structure layer (`structure_merge`): an arithmetic
    /// right shift by a constant prints as C's `>>` of the signed type.
    readable_structure: bool,
    /// The exact-casts layer (`PassSet::EXACT_CASTS`): casts C's implicit
    /// conversions make exact are not printed.
    exact_casts: bool,
    /// The readable-declarations layer (`readable_declarations`): why a
    /// function the summary has return a value is declared `void`.
    void_return: Option<super::readable_declarations::VoidReturn>,
    /// The return-types layer's evidence (`return_uses`) that every caller
    /// ignores the result: the text states that the return value is not
    /// shown, as `docs/pseudocode-semantics.md` promises.
    dropped_return: Option<&'a super::return_uses::UnreadResult>,
    /// The readable-declarations layer and a `void` definition: a tail
    /// call prints as `f(...); return;`, as C allows in a `void` function.
    void_tail_calls: bool,
    /// Semantic row 83: the function is a register thunk, and its tail
    /// call says that every register passes through
    /// (`xmm_results::thunk_note`).
    thunk_note: bool,
    /// What a return statement gives its value to (`Dest`).
    return_dest: Dest,
    /// Which named frame slots and globals the text printed.
    named_used: Vec<bool>,
    /// Which arrays at fixed addresses the text printed (array-types).
    arrays_used: Vec<bool>,
    /// The array-types layer: a library field is read only through a
    /// pointer the text holds (a variable or a leaf), never through
    /// address arithmetic printed in place (`(rsp - 0x1d8)->st_dev`).
    array_types: bool,
    /// The cast-types layer (`PassSet::CAST_TYPES`): casts C's own
    /// conversions or an exact type already make are not printed.
    cast_types: bool,
    /// A value about to be printed where a typed pointer is read as a
    /// pointer (`inferred_types`): an address, a call argument, a
    /// comparison with 0, a pointer variable's value.
    pointer_ok: Option<ValueId>,
    /// The propagated-types layer (`PassSet::PROPAGATED_TYPES`).
    propagated_types: bool,
    /// The use-types layer (`PassSet::USE_TYPES`): signed parameters, and
    /// the exact types of the casts the text prints.
    use_types: bool,
    /// True when the function uses R5900 128-bit GPRs.
    r5900_has_gpr: bool,
    /// PowerPC rules of semantic row 85: a 32-bit addend from 0x8000_0000
    /// to 0xf000_0000 is an address (GameCube/Wii MEM1 is 0x8000_0000 on)
    /// and prints as itself, `x + 0x80004000`, not as `x - 0x7fffc000`.
    /// A larger one still prints as a subtraction (`r1 - 0x18`).
    positive_addresses: bool,
    /// Per-value flag: whether bits 64..128 of this 128-bit R5900 value are
    /// ever observed (e.g. by a 128-bit store, high-half extract, or 128-bit
    /// bitwise op). Values with `false` print 64-into-128 low inserts as their
    /// 64-bit scalar value.
    r5900_upper_observed: &'a [bool],
}

fn r5900_upper_observed_map(function: &Function) -> (bool, Vec<bool>) {
    let has_r5900 = function.vars.iter().any(|var| {
        matches!(
            &var.variable,
            crate::ssa::Variable::Register { root } if root.starts_with("r5900_r")
        )
    });
    if !has_r5900 {
        return (false, Vec::new());
    }
    let mut observed = vec![false; function.values.len()];
    let mut worklist: Vec<ValueId> = Vec::new();
    let mark = |id: ValueId, observed: &mut [bool], worklist: &mut Vec<ValueId>| {
        if let Some(slot) = observed.get_mut(id as usize)
            && !*slot
        {
            *slot = true;
            worklist.push(id);
        }
    };
    for value in &function.values {
        match &value.op {
            Op::Store { v, .. } if function.value(*v).bits > 64 => {
                mark(*v, &mut observed, &mut worklist);
            }
            Op::Extract { v, lo } if u16::from(*lo) + value.bits > 64 => {
                mark(*v, &mut observed, &mut worklist);
            }
            Op::Bin(_, a, b) if value.bits > 64 => {
                mark(*a, &mut observed, &mut worklist);
                mark(*b, &mut observed, &mut worklist);
            }
            Op::Cmp { a, b, .. }
                if function.value(*a).bits > 64 || function.value(*b).bits > 64 =>
            {
                mark(*a, &mut observed, &mut worklist);
                mark(*b, &mut observed, &mut worklist);
            }
            Op::Not(a) | Op::Neg(a) if value.bits > 64 => {
                mark(*a, &mut observed, &mut worklist);
            }
            Op::Intrinsic { name, args } => {
                let is_scalar_r5900 =
                    function
                        .intrinsics
                        .get(*name as usize)
                        .is_some_and(|intrinsic| {
                            matches!(
                                intrinsic,
                                IntrinsicDef::Effect { effect, .. }
                                    if matches!(
                                        effect.as_ref(),
                                        Effect::R5900Unaligned { .. }
                                            | Effect::R5900Float { .. }
                                            | Effect::R5900System { .. }
                                    )
                            )
                        });
                if !is_scalar_r5900 {
                    for &arg in args {
                        if function.value(arg).bits > 64 {
                            mark(arg, &mut observed, &mut worklist);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    while let Some(id) = worklist.pop() {
        let Some(value) = function.values.get(id as usize) else {
            continue;
        };
        match &value.op {
            Op::Phi { inputs, .. } => {
                for &(_, arg) in inputs {
                    mark(arg, &mut observed, &mut worklist);
                }
            }
            Op::Insert { into, lo: 0, .. } => mark(*into, &mut observed, &mut worklist),
            Op::Insert { into, v, .. } => {
                mark(*into, &mut observed, &mut worklist);
                mark(*v, &mut observed, &mut worklist);
            }
            Op::Select { t, f, .. } => {
                mark(*t, &mut observed, &mut worklist);
                mark(*f, &mut observed, &mut worklist);
            }
            _ => {}
        }
    }
    (true, observed)
}

/// What a value is given to, for the readable-text layer's implicit
/// conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dest {
    /// A variable, a store or a return of this unsigned integer width.
    Unsigned(u16),
    /// A pointer-typed variable or a pointer return.
    Pointer,
    /// A variable the inferred-types layer declares `bool`.
    Bool,
    /// A variable the inferred-types layer declares a pointer to elements
    /// of this width.
    TypedPointer(u16),
    /// A variable the struct-types layer declares a pointer to the
    /// structure of this index.
    StructPointer(u16),
    /// Anything else: the value keeps its form.
    Other,
}

/// The use-types layer's spelling of a call-result variable the
/// inferred-types layer declares `uintN_t`: the callee's documented unsigned
/// result type of that width (`DWORD`), which C reads alike.
fn narrow_result_type<'t>(
    types: Option<&'t super::library_types::Rendered<'t>>,
    decls: &super::inferred_types::Inferred,
    var: VarIx,
) -> Option<&'t str> {
    let (spelling, bits) = types?.narrow_result_type(var)?;
    (decls.var(var) == Some(super::inferred_types::Decl::Uint(bits))).then_some(spelling)
}

/// The address a global the inferred-types layer names stands for, so a
/// saved global name reaches its declaration and its uses.
fn place_entity(place: super::inferred_types::Place) -> Option<EntityRef> {
    match place {
        super::inferred_types::Place::Frame(_) => None,
        super::inferred_types::Place::Global(address) => Some(EntityRef::Address { address }),
    }
}

impl Printer<'_> {
    fn token(
        &mut self,
        line: &mut Line,
        text: &str,
        kind: TokenKind,
        origin: OriginId,
        basis: Basis,
    ) {
        self.token_with(line, text, kind, origin, basis, None, None);
    }

    #[allow(clippy::too_many_arguments)]
    fn token_with(
        &mut self,
        line: &mut Line,
        text: &str,
        kind: TokenKind,
        origin: OriginId,
        basis: Basis,
        entity: Option<EntityRef>,
        assumption: Option<AssumptionId>,
    ) {
        line.tokens.push(Token {
            start: line.text.len() as u32,
            len: text.len().min(usize::from(u16::MAX)) as u16,
            kind,
            origin,
            basis,
            origin_truncated: self.function.origins.truncated(origin),
            entity,
            assumption,
        });
        line.text.push_str(text);
    }

    fn span(&self, instruction: InsnIx) -> Option<SourceSpan> {
        let source = super::original_instruction(self.ir, self.function, instruction)?;
        Some(SourceSpan {
            address: source.address,
            size: source.size,
            bytes: source.bytes.as_str().to_owned(),
        })
    }

    fn record_call_site(&self, line: &mut Line, instruction: InsnIx, target: Target, tail: bool) {
        if self.call_site_evidence
            && let Some(site) =
                super::call_site_evidence(self.ir, self.function, instruction, target, tail)
        {
            line.add_call_site(site);
        }
    }

    fn record_unrecovered_call_site(
        &self,
        line: &mut Line,
        origin: OriginId,
        target: Target,
        tail: bool,
    ) {
        if let Some(&instruction) = self.function.origins.members(origin).first() {
            self.record_call_site(line, instruction, target, tail);
        }
    }

    /// Append a finished line. Nothing is appended once the output limit
    /// is reached.
    fn push(&mut self, line: Line) {
        if self.limited {
            return;
        }
        self.bytes +=
            line.text.len() + 1 + line.tokens.len() * 16 + call_site_bytes(&line.call_sites);
        if self.bytes > MAX_TEXT_BYTES - 64 || self.lines.len() >= MAX_LINES - 1 {
            self.limited = true;
            return;
        }
        // The line's source is its lowest-address instruction.
        let mut lowest: Option<(u64, InsnIx)> = None;
        for token in &line.tokens {
            for &instruction in self.function.origins.members(token.origin) {
                if let Some(cited) = self.cited.get_mut(instruction as usize) {
                    *cited = true;
                }
                if let Some(insn) = self.function.insns.get(instruction as usize)
                    && lowest.is_none_or(|(address, _)| insn.address < address)
                {
                    lowest = Some((insn.address, instruction));
                }
            }
        }
        self.stats.tokens += line.tokens.len() as u32;
        if self.record {
            let mut pieces = std::mem::take(&mut self.hidden);
            pieces.extend(line.pieces);
            self.runs.push(pieces);
        }
        let source = lowest.and_then(|(_, instruction)| self.span(instruction));
        self.lines.push(SourceLine {
            text: line.text,
            source,
            call_sites: line.call_sites,
            stack_accesses: Vec::new(),
            tokens: line.tokens,
        });
    }

    fn plain(&mut self, indent: usize, text: &str) {
        let mut line = Line::new(indent);
        line.text.push_str(text);
        self.push(line);
    }

    fn number(&mut self, var: VarIx) -> u32 {
        let slot = var as usize;
        if self.names[slot] == 0 {
            self.next_name += 1;
            self.names[slot] = self.next_name;
        }
        self.names[slot]
    }

    fn var_name(&mut self, var: VarIx) -> String {
        format!("v{}", self.number(var))
    }

    /// Note that a statement here names a variable: one declared in a
    /// block that has ended is out of scope where C is concerned.
    fn named(&mut self, var: VarIx) {
        let slot = var as usize;
        if self.declared[slot] && !self.block_open[self.declared_in[slot] as usize] {
            self.escaped[slot] = true;
        }
    }

    /// Declare a join or hoisted variable after the header, unless the
    /// text already declared it.
    fn declare_at_top(&mut self, var: VarIx) {
        let slot = var as usize;
        let shared = self.tree.vars.get(slot).is_some_and(|info| info.web)
            || self.hoisted.get(slot).copied().unwrap_or(false);
        if shared && !self.declared[slot] {
            self.declared[slot] = true;
            self.top_declared[slot] = true;
            self.declared_in[slot] = 0;
        }
    }

    /// The statements of a nested block: declarations made in it end
    /// with it.
    fn block(&mut self, nodes: &[Node], indent: usize) {
        let number = self.block_open.len() as u32;
        self.block_open.push(true);
        self.open_blocks.push(number);
        self.nodes(nodes, indent);
        self.open_blocks.pop();
        self.block_open[number as usize] = false;
    }

    /// A read of a variable, citing the value read through it.
    fn var_read(&mut self, line: &mut Line, var: VarIx, value: ValueId) {
        if let Some(position) = self.folded.iter().position(|&(folded, ..)| folded == var) {
            // The call that put the value there, printed in its place.
            let (_, effect, bind) = self.folded.remove(position);
            self.effect_expression(line, effect, bind);
            return;
        }
        if let Some(returned) = self.substitute
            && returned.var() == var
        {
            // The value just put into the variable, printed in its place.
            self.substitute = None;
            match returned {
                // A name or a constant needs no brackets.
                Returned::Operand(_, source) if !self.is_inline(source) => {
                    self.operand(line, source, TOP);
                }
                Returned::Operand(_, source) => {
                    line.text.push('(');
                    self.operand(line, source, TOP);
                    line.text.push(')');
                }
                Returned::Operation(_, source) => {
                    line.text.push('(');
                    self.operation(line, source, TOP);
                    line.text.push(')');
                }
            }
            return;
        }
        self.declare_at_top(var);
        self.named(var);
        // A read the text places before the variable's declaration (a
        // label reached by a jump, printed ahead of the block that assigns
        // the variable) names it out of scope as well: it is hoisted.
        if !self.declared[var as usize] {
            self.escaped[var as usize] = true;
        }
        let name = self.var_name(var);
        let source = self.function.value(value);
        let number = self.names[var as usize];
        self.token_with(
            line,
            &name,
            TokenKind::Local,
            source.origin,
            source.basis,
            Some(EntityRef::Variable { id: number }),
            None,
        );
    }

    /// A write of a variable, with its type the first time a variable
    /// that is not declared at the top is written.
    fn var_write(&mut self, line: &mut Line, var: VarIx, origin: OriginId, basis: Basis) {
        let info = self.tree.vars[var as usize];
        // A variable declared once for the whole function is declared at
        // its first assignment when that is the first time the text names
        // it and stands in the function's own block; anywhere else it is
        // declared after the header.
        if self.open_blocks.len() > 1 {
            self.declare_at_top(var);
        }
        self.named(var);
        if !std::mem::replace(&mut self.declared[var as usize], true) {
            self.declared_in[var as usize] = self.open_blocks.last().copied().unwrap_or(0);
            let typed = self
                .types
                .and_then(|types| types.var_type(var))
                .or_else(|| narrow_result_type(self.types, self.decls, var));
            let inferred = self.decls.var(var).map(|decl| self.decls.spelling(decl));
            let name = typed
                .map(str::to_owned)
                .or(inferred.clone())
                .unwrap_or_else(|| self.type_of(info.bits, info.class));
            let basis = if typed.is_some() || inferred.is_some() {
                Basis::Assumed
            } else {
                Basis::Derived
            };
            self.token(line, &name, TokenKind::Type, origin, basis);
            if !name.ends_with('*') {
                line.text.push(' ');
            }
        }
        let name = self.var_name(var);
        let number = self.names[var as usize];
        self.token_with(
            line,
            &name,
            TokenKind::Local,
            origin,
            basis,
            Some(EntityRef::Variable { id: number }),
            None,
        );
    }

    fn type_of(&self, bits: u16, class: Class) -> String {
        match class {
            Class::Flags => "flags_t".to_owned(),
            _ => type_name(bits),
        }
    }

    fn label_name(&self, block: BlockId) -> String {
        label_name(self.function, block)
    }

    fn landing_name(&self, block: BlockId, target: BlockId) -> String {
        landing_name(self.function, block, target)
    }

    /// The origin of the instruction that ends a block.
    fn end_origin(&self, block: BlockId) -> OriginId {
        match self.function.blocks.get(block as usize) {
            Some(source) if source.insn_count > 0 => self
                .function
                .origins
                .find_single(source.first_insn + source.insn_count - 1),
            _ => EMPTY_ORIGIN,
        }
    }

    /// A recovered call can end a block without a recorded continuation.
    /// Its transfer bytes are evidence for the call, not a trap instruction.
    fn ends_in_call(&self, block: BlockId) -> bool {
        let block = &self.function.blocks[block as usize];
        block.insn_count > 0
            && super::original_instruction(
                self.ir,
                self.function,
                block.first_insn + block.insn_count - 1,
            )
            .is_some_and(|instruction| {
                instruction
                    .effects
                    .iter()
                    .any(|effect| matches!(effect, Effect::Call { .. } | Effect::AbiCall { .. }))
            })
    }

    /// Whether the block ends at a PS2 kernel call that never returns: its
    /// intrinsic line already shows where the path ends.
    fn ends_in_r5900_exit(&self, block: BlockId) -> bool {
        let block = &self.function.blocks[block as usize];
        block.insn_count > 0
            && super::original_instruction(
                self.ir,
                self.function,
                block.first_insn + block.insn_count - 1,
            )
            .is_some_and(|instruction| {
                instruction.effects.iter().any(|effect| {
                    matches!(
                        effect,
                        Effect::R5900System {
                            op: crate::ir::R5900SystemOp::ExitSyscall,
                            ..
                        }
                    )
                })
            })
    }

    /// The use-types layer's structure return: the structure every return
    /// of the function gives a pointer to, when each return shows a
    /// variable the struct-types layer declares a pointer to it, or the
    /// constant 0 (at least one a variable), and no exit leaves the
    /// function another way (a tail call, an unrecovered jump).
    fn struct_return(&self) -> Option<u16> {
        if !self.use_types || !self.readable_text {
            return None;
        }
        let function = self.function;
        let mut found: Option<u16> = None;
        for block in &function.blocks {
            match &block.term {
                Terminator::Return { values, .. } => {
                    if emit::float_returned_lane(function, values).is_some() {
                        return None;
                    }
                    let value = emit::returned(function, values)?;
                    if self.bits(value) != 64 {
                        return None;
                    }
                    if self.tree.var(value).is_none() && self.constant(value) == Some(0) {
                        continue;
                    }
                    let index = self.struct_pointer(value)?;
                    if found.is_some_and(|found| found != index) {
                        return None;
                    }
                    found = Some(index);
                }
                Terminator::TailCall { .. } | Terminator::Unrecovered { .. } => return None,
                Terminator::IndirectJump { targets, .. } if targets.is_empty() => return None,
                _ => {}
            }
        }
        found
    }

    /// The block's last instruction is x86 `int 0x2c` (`cd 2c`).
    fn ends_in_int2c(&self, block: BlockId) -> bool {
        let block = &self.function.blocks[block as usize];
        block.insn_count > 0
            && super::original_instruction(
                self.ir,
                self.function,
                block.first_insn + block.insn_count - 1,
            )
            .is_some_and(|instruction| {
                instruction.size == 2 && instruction.bytes.as_str() == "cd2c"
            })
    }

    fn bits(&self, id: ValueId) -> u16 {
        self.function.value(id).bits
    }

    fn constant(&self, id: ValueId) -> Option<u128> {
        match self.function.value(id).op {
            Op::Const(constant) => Some(constant & mask(self.bits(id))),
            _ => None,
        }
    }

    fn is_inline(&self, id: ValueId) -> bool {
        self.tree.var(id).is_none()
            && !matches!(self.tree.kind.get(id as usize), Some(Kind::Leaf) | None)
    }

    fn leaf(&mut self, line: &mut Line, id: ValueId) {
        let function = self.function;
        let calls = self.calls;
        let value = function.value(id);
        match &value.op {
            Op::Const(constant) => {
                // A constant address printed as what it points at (`literals`).
                if let Some(shown) = calls.constants.get(id) {
                    let (kind, entity) = super::literals::token_of(shown);
                    self.token_with(
                        line,
                        &shown.text,
                        kind,
                        value.origin,
                        value.basis.weakest(Basis::Assumed),
                        entity,
                        None,
                    );
                    line.text.push_str(&shown.comment);
                    return;
                }
                let text = literal(*constant & mask(value.bits));
                self.token(line, &text, TokenKind::Literal, value.origin, value.basis);
            }
            Op::LiveIn(var) => {
                let name = self
                    .types
                    .and_then(|types| types.param_name(*var))
                    .map_or_else(|| function.var_name(*var), str::to_owned);
                let parameter = self
                    .summary
                    .params
                    .iter()
                    .any(|param| param.place == ParamPlace::Register(*var));
                let kind = if parameter {
                    TokenKind::Param
                } else {
                    TokenKind::Global
                };
                self.token(line, &name, kind, value.origin, value.basis);
            }
            Op::Unknown { var, cause } => {
                let address = function
                    .insns
                    .get(*cause as usize)
                    .map_or(0, |insn| insn.address);
                let name = function.var_name(*var);
                let whole = function
                    .vars
                    .get(usize::from(*var))
                    .is_none_or(|var| var.class == value.class);
                let text = if whole {
                    format!("unknown_{name}_{address:x}")
                } else {
                    format!("undefined_{name}_bit_{address:x}_{id}")
                };
                if !std::mem::replace(&mut self.unknown_seen[id as usize], true) {
                    self.stats.live_unknowns += 1;
                }
                self.token(
                    line,
                    &text,
                    TokenKind::Unknown,
                    value.origin,
                    Basis::Unknown,
                );
            }
            _ => self.token(
                line,
                "__invalid_leaf",
                TokenKind::Unknown,
                value.origin,
                Basis::Unknown,
            ),
        }
    }

    /// A value as an operand: its variable, its name, or its expression.
    fn operand(&mut self, line: &mut Line, id: ValueId, min: u8) {
        // The inferred-types layer: a typed pointer read as an integer is
        // converted to one (`(uint64_t)p`), as C requires; where a pointer
        // is read as a pointer the reader says so first (`pointer_ok`).
        if self.inferred_types {
            let pointer_ok = self.pointer_ok.take() == Some(id);
            if !pointer_ok && self.pointer_expression(id) {
                self.cast(line, id, "uint64_t");
                self.pointer_ok = Some(id);
                self.operand(line, id, UNARY);
                return;
            }
        }
        if let Some(var) = self.tree.var(id) {
            self.var_read(line, var, id);
        } else if self.function.value(id).op.is_leaf() {
            self.leaf(line, id);
        } else {
            self.operation(line, id, min);
        }
    }

    fn call_like(&mut self, line: &mut Line, id: ValueId, name: &str, args: &[ValueId]) {
        let value = self.function.value(id);
        self.token(line, name, TokenKind::Intrinsic, value.origin, value.basis);
        line.text.push('(');
        for (index, &arg) in args.iter().enumerate() {
            if index > 0 {
                line.text.push_str(", ");
            }
            self.operand(line, arg, TERNARY + 1);
        }
        line.text.push(')');
    }

    fn infix(
        &mut self,
        line: &mut Line,
        id: ValueId,
        symbol: &str,
        left: (ValueId, u8),
        right: (ValueId, u8),
    ) {
        let value = self.function.value(id);
        self.operand(line, left.0, left.1);
        line.text.push(' ');
        self.token(line, symbol, TokenKind::Operator, value.origin, value.basis);
        line.text.push(' ');
        self.operand(line, right.0, right.1);
    }

    /// `(type)` as a token of the value that needs the conversion.
    /// Whether `operand` prints `id` as a cast to the `bits`-wide integer
    /// type: an unsigned extension or a low-bits extract printed in place.
    fn prints_cast_to(&self, id: ValueId, bits: u16) -> bool {
        let value = self.function.value(id);
        if self.tree.var(id).is_some() || value.op.is_leaf() || value.bits != bits {
            return false;
        }
        if !is_standard(bits) {
            return false;
        }
        match value.op {
            Op::Ext { signed: false, v } => {
                let from = self.bits(v);
                is_standard(from) || from == 1
            }
            Op::Extract { lo: 0, v } => {
                let from = self.bits(v);
                is_standard(from) || from == 128
            }
            _ => false,
        }
    }

    /// `/*float*/ ` or `/*double*/ ` before a value an XMM register passes
    /// or returns, by the width of the instruction that wrote its low
    /// lane; the register's name where no scalar instruction did. That the
    /// register passes a floating-point value at all is the convention's,
    /// an assumption.
    fn float_label(
        &mut self,
        line: &mut Line,
        lane: FloatLane,
        register: &str,
        origin: OriginId,
        assumption: Option<AssumptionId>,
    ) {
        line.text.push_str("/*");
        let name = match lane {
            FloatLane::Float => "float",
            FloatLane::Double => "double",
            FloatLane::Register => register,
        };
        self.token_with(
            line,
            name,
            TokenKind::Type,
            origin,
            Basis::Assumed,
            None,
            assumption,
        );
        line.text.push_str("*/ ");
    }

    /// The lane of a floating-point value: `id` itself when it is the
    /// lane or the lane is not known, its low bits otherwise.
    fn float_operand(&mut self, line: &mut Line, id: ValueId, lane: FloatLane, min: u8) {
        if lane != FloatLane::Register && self.bits(id) > lane.bits() {
            self.cast(line, id, &type_name(lane.bits()));
            self.operand(line, id, UNARY);
        } else {
            self.operand(line, id, min);
        }
    }

    fn cast(&mut self, line: &mut Line, id: ValueId, name: &str) {
        let value = self.function.value(id);
        let text = format!("({name})");
        self.token(line, &text, TokenKind::Type, value.origin, value.basis);
    }

    /// An empty token citing what `id` computes where the readable-text
    /// layer prints it implicitly (a conversion C makes by itself, an idiom
    /// shown as the operation it is): the instructions stay cited.
    fn cite(&mut self, line: &mut Line, id: ValueId) {
        let value = self.function.value(id);
        self.token(line, "", TokenKind::Type, value.origin, value.basis);
    }

    /// The operand of a signed comparison at `bits`, after its `(intN_t)`
    /// cast. Under the readable-text layer the low bits of a wider value
    /// are the value itself there: `(int32_t)(uint32_t)v` is `(int32_t)v`.
    fn signed_operand(&mut self, line: &mut Line, id: ValueId, bits: u16) {
        if self.inferred() {
            // `(intN_t)` reads the low bits itself.
            self.print_low(line, id, bits, UNARY, false);
            return;
        }
        let shown = match self.function.value(id).op {
            Op::Extract { lo: 0, v }
                if self.readable_text
                    && self.tree.var(id).is_none()
                    && is_standard(self.bits(v))
                    && self.bits(v) > bits =>
            {
                self.cite(line, id);
                v
            }
            _ => id,
        };
        self.operand(line, shown, UNARY);
    }

    /// The exact-casts layer: the constant a return prints for `value`, an
    /// unsigned extension of the variable a copy just before the return
    /// put a constant into (`returned`), when the return type is unsigned
    /// and at least as wide: C converts the literal to it by the same
    /// value. None otherwise.
    fn returned_constant(&self, value: ValueId, returned: Returned) -> Option<u128> {
        let Dest::Unsigned(bits) = self.return_dest else {
            return None;
        };
        if self.tree.var(value).is_some() || self.bits(value) != bits {
            return None;
        }
        let Op::Ext { signed: false, v } = self.function.value(value).op else {
            return None;
        };
        // The variable, or a cut of it printed in place.
        let held = match self.function.value(v).op {
            Op::Extract { lo: 0, v: whole } if self.tree.var(v).is_none() => whole,
            _ => v,
        };
        if self.tree.var(held) != Some(returned.var()) {
            return None;
        }
        let from = self.bits(v);
        if !is_standard(from) || from > bits {
            return None;
        }
        let source = match returned {
            Returned::Operand(_, source) | Returned::Operation(_, source) => source,
        };
        if self.tree.var(source).is_some() || self.calls.constants.get(source).is_some() {
            return None;
        }
        match self.function.value(source).op {
            Op::Const(_) => self.constant(source).map(|constant| constant & mask(from)),
            Op::Extract { lo: 0, v: inner }
                if self.tree.var(inner).is_none() && self.calls.constants.get(inner).is_none() =>
            {
                self.constant(inner)
                    .map(|constant| constant & mask(self.bits(source)) & mask(from))
            }
            _ => None,
        }
    }

    /// The readable-text layer's destination of an assignment to `var`.
    fn var_dest(&self, var: VarIx) -> Dest {
        if !self.readable_text {
            return Dest::Other;
        }
        match self.decls.var(var) {
            Some(super::inferred_types::Decl::Uint(bits)) => return Dest::Unsigned(bits),
            // C converts to `int32_t` by the same 32 bits.
            Some(super::inferred_types::Decl::Int32) => return Dest::Unsigned(32),
            Some(super::inferred_types::Decl::Int64) => return Dest::Unsigned(64),
            Some(super::inferred_types::Decl::Bool) => return Dest::Bool,
            Some(super::inferred_types::Decl::Pointer(bits)) => return Dest::TypedPointer(bits),
            Some(super::inferred_types::Decl::Struct(index)) => return Dest::StructPointer(index),
            // The propagated-types layer: `const char *`.
            Some(super::inferred_types::Decl::String) => return Dest::Pointer,
            None => {}
        }
        // A signed library type (named-types layer): C converts to it by
        // the same bits, as to `int32_t`.
        if let Some(bits) = self.types.and_then(|types| types.var_signed(var)) {
            return Dest::Unsigned(bits);
        }
        // The exact-casts layer: an unsigned library type (`DWORD`) is
        // assigned as the `uintN_t` of its width is.
        if self.exact_casts
            && let Some(bits) = self.types.and_then(|types| types.var_unsigned(var))
            && bits == self.tree.vars[var as usize].bits
        {
            return Dest::Unsigned(bits);
        }
        match self.types.and_then(|types| types.var_type(var)) {
            Some(ty) if ty.ends_with('*') => Dest::Pointer,
            Some(_) => Dest::Other,
            None => {
                let info = self.tree.vars[var as usize];
                let narrow = self.inferred_types && matches!(info.bits, 8 | 16);
                if info.class == Class::Int && (matches!(info.bits, 32 | 64) || narrow) {
                    Dest::Unsigned(info.bits)
                } else {
                    Dest::Other
                }
            }
        }
    }

    /// The use-types layer: a function's address stored to a slot declared
    /// `code_ptr_t` (`propagated_types`) prints as the function designator,
    /// without the integer cast it takes as a value. Returns whether `id`
    /// was printed.
    fn code_designator(&mut self, line: &mut Line, id: ValueId) -> bool {
        let value = self.function.value(id);
        if self.tree.var(id).is_some() || !matches!(value.op, Op::Const(_)) {
            return false;
        }
        let Some(shown) = self.calls.constants.get(id) else {
            return false;
        };
        let Some(bare) = super::inferred_types::function_designator(&shown.text, value.bits) else {
            return false;
        };
        let (kind, entity) = super::literals::token_of(shown);
        let basis = value.basis.weakest(Basis::Assumed);
        self.token_with(line, bare, kind, value.origin, basis, entity, None);
        line.text.push_str(&shown.comment);
        true
    }

    /// A value given to `dest`, as `operation` (the value's own operation)
    /// or `operand` prints it. Under the readable-text layer, an unsigned
    /// extension to the destination's width loses its cast, since C
    /// converts an unsigned value (or a non-negative `int`) to a wider
    /// unsigned type by the same zero extension; and a string or data name
    /// given to a pointer loses its integer cast.
    fn give(&mut self, line: &mut Line, id: ValueId, dest: Dest, min: u8, operation: bool) {
        // The inferred-types layer: a destination of M bits reads the low
        // M bits of what it is given.
        if let Dest::Unsigned(bits) = dest
            && self.inferred()
            && self.bits(id) >= bits
        {
            if self.exact_casts && self.sign_extended(line, id, bits, operation) {
                return;
            }
            // The cast-types layer: the readable sign-extension idiom is
            // the narrower signed value.
            if self.given_sign_extension(line, id, bits, operation)
                || self.pointer_difference(line, id, bits, min, operation)
            {
                return;
            }
            self.print_low(line, id, bits, min, operation);
            return;
        }
        if dest == Dest::Bool {
            self.print_bool(line, id, min, operation);
            return;
        }
        // The struct-types layer: a join of the pointer's group or 0 is a
        // pointer to the structure; anything else is converted to one.
        if let Dest::StructPointer(index) = dest {
            // A load of a field that points to the structure is one too.
            if operation
                && (self.pointer_field_load(id) == Some(index)
                    || self.named_slot_load(id) == Some(super::inferred_types::Decl::Struct(index)))
            {
                self.operation(line, id, min);
                return;
            }
            let pointer = !operation
                && (self.struct_pointer(id) == Some(index)
                    || (self.tree.var(id).is_none()
                        && matches!(self.function.value(id).op, Op::Const(c) if c.get() == 0)));
            if pointer {
                self.pointer_ok = Some(id);
                self.operand(line, id, min);
                self.pointer_ok = None;
            } else {
                let spelling = self
                    .decls
                    .spelling(super::inferred_types::Decl::Struct(index));
                self.cast(line, id, &spelling);
                if self.data_address_pointer(line, id, operation) {
                } else if operation {
                    self.operation(line, id, UNARY);
                } else {
                    self.operand(line, id, UNARY);
                }
            }
            return;
        }
        if let Dest::TypedPointer(bits) = dest {
            if self.data_address_pointer(line, id, operation) {
                return;
            }
            // A join or step of the pointer's group, a load of it, or 0 is
            // a pointer; anything else is converted to one.
            let pointer = if operation {
                self.decls.pointer_loads.contains_key(&id) || self.pointer_step_of(id)
            } else {
                (self.pointer_expression(id) && self.decls.taken_slot(id).is_none())
                    || (self.tree.var(id).is_none()
                        && matches!(self.function.value(id).op, Op::Const(c) if c.get() == 0))
            };
            if pointer {
                if !operation {
                    self.pointer_ok = Some(id);
                }
                if operation {
                    self.operation(line, id, min);
                } else {
                    self.operand(line, id, min);
                }
                self.pointer_ok = None;
            } else {
                self.cast(line, id, &format!("uint{bits}_t *"));
                if operation {
                    self.operation(line, id, UNARY);
                } else {
                    self.operand(line, id, UNARY);
                }
            }
            return;
        }
        let inline = operation || self.tree.var(id).is_none();
        if dest == Dest::Pointer {
            // The propagated-types layer: a choice between two strings is
            // the strings, and a string variable is a pointer as it is.
            if inline && self.string_choice(line, id, min, operation) {
                return;
            }
            if self.propagated_types && !operation && self.string_var(id) {
                self.pointer_ok = Some(id);
                self.operand(line, id, min);
                self.pointer_ok = None;
                return;
            }
        }
        if self.readable_text && inline {
            let value = self.function.value(id);
            match (dest, &value.op) {
                (Dest::Pointer, Op::Const(_) | Op::Load { .. }) => {
                    // A constant, or (the use-types layer) a load of an
                    // import pointer slot.
                    let shown = match value.op {
                        Op::Const(_) => self.calls.constants.get(id),
                        _ => self.calls.constants.slot_value(id),
                    };
                    if let Some(shown) = shown
                        && let Some(bare) = without_integer_cast(&shown.text, value.bits)
                    {
                        let (kind, entity) = super::literals::token_of(shown);
                        let comment = shown.comment.clone();
                        self.token_with(
                            line,
                            bare,
                            kind,
                            value.origin,
                            value.basis.weakest(Basis::Assumed),
                            entity,
                            None,
                        );
                        line.text.push_str(&comment);
                        return;
                    }
                }
                (Dest::Unsigned(bits), &Op::Ext { signed: false, v })
                    if value.bits == bits && is_standard(bits) && bits >= 32 =>
                {
                    let from = self.bits(v);
                    // A field of a laid-out structure may be signed: its
                    // load keeps the cast that says how it is widened.
                    let field = match self.function.value(v).op {
                        Op::Load { addr, .. } => self
                            .types
                            .and_then(|types| types.field(addr, from))
                            .is_some(),
                        _ => false,
                    };
                    if (is_standard(from) || from == 1) && from < bits && !field {
                        self.cite(line, id);
                        // A constant cut to the width it already fits.
                        if self.tree.var(v).is_none()
                            && let Op::Extract { lo: 0, v: source } = self.function.value(v).op
                            && let Some(constant) = self.constant(source)
                            && constant <= mask(from)
                        {
                            self.cite(line, v);
                            let shown = self.function.value(source);
                            self.token(
                                line,
                                &literal(constant),
                                TokenKind::Literal,
                                shown.origin,
                                shown.basis,
                            );
                            return;
                        }
                        self.operand(line, v, min);
                        return;
                    }
                }
                _ => {}
            }
        }
        if operation {
            self.operation(line, id, min);
        } else {
            self.operand(line, id, min);
        }
    }

    /// A frame address inside a stack buffer of the readable-text layer:
    /// `buf_418` or `buf_418 + 2`.
    fn buffer_address(&mut self, line: &mut Line, id: ValueId, name: &str, offset: i64, min: u8) {
        let value = self.function.value(id);
        let parens = offset != 0 && ADD < min;
        if parens {
            line.text.push('(');
        }
        self.token_with(
            line,
            name,
            TokenKind::Local,
            value.origin,
            Basis::Assumed,
            None,
            None,
        );
        if offset != 0 {
            line.text.push_str(" + ");
            self.token(
                line,
                &literal(offset as u128),
                TokenKind::Literal,
                value.origin,
                value.basis,
            );
        }
        if parens {
            line.text.push(')');
        }
    }

    /// The readable-text layer's forms of an operation, when one applies:
    /// a frame address inside a stack buffer, an exact sign-extension idiom
    /// as the cast it is, an insertion into zero as the inserted field.
    fn readable_operation(&mut self, line: &mut Line, id: ValueId, min: u8) -> bool {
        let function = self.function;
        let value = function.value(id);
        if let Some((name, offset)) = self.types.and_then(|types| types.buffer(id)) {
            self.buffer_address(line, id, &name, offset, min);
            return true;
        }
        let tree = self.tree;
        if let Some((extended, from)) =
            super::readable_text::sign_extension(function, id, |v| tree.var(v).is_some())
        {
            self.sign_extension_text(line, id, extended, from, true);
            return true;
        }
        if let Op::Insert { lo, into, v } = value.op
            && matches!(value.bits, 32 | 64)
            && let Some(base) = self.constant(into)
            && self.tree.var(into).is_none()
        {
            let width = self.bits(v);
            if (is_standard(width) || width == 1) && width < value.bits {
                let keep = mask(value.bits) & !(mask(width) << lo);
                if base & keep == 0 {
                    // `(0 & m) | field` is the field.
                    self.cite(line, into);
                    match self.constant(v) {
                        Some(constant) => {
                            let field = function.value(v);
                            self.token(
                                line,
                                &literal((constant << lo) & mask(value.bits)),
                                TokenKind::Literal,
                                field.origin,
                                field.basis,
                            );
                        }
                        None => {
                            let parens = lo > 0 && SHIFT < min;
                            if parens {
                                line.text.push('(');
                            }
                            self.cast(line, id, &type_name(value.bits));
                            self.operand(line, v, UNARY);
                            if lo > 0 {
                                let _ = write!(line.text, " << {lo}");
                            }
                            if parens {
                                line.text.push(')');
                            }
                        }
                    }
                    return true;
                }
            }
        }
        false
    }

    /// The least precedence of the left operand of a bitwise operator:
    /// its own when the operand continues the chain, unary otherwise.
    fn chain(&self, op: BinaryOp, left: ValueId, precedence: u8) -> u8 {
        let continues = self.is_inline(left)
            && self.bits(left) >= 32
            && matches!(self.function.value(left).op, Op::Bin(inner, ..) if inner == op);
        if continues { precedence } else { UNARY }
    }

    /// A constant byte step on a pointer the text gives a declared type:
    /// C scales pointer arithmetic by the element's size, so a whole number
    /// of elements prints in elements, and any other step through a
    /// `char*`, which C does not scale.
    fn pointer_add(
        &mut self,
        line: &mut Line,
        id: ValueId,
        op: BinaryOp,
        base: ValueId,
        constant: ValueId,
        count: u128,
        element: u64,
        min: u8,
    ) {
        let all = mask(self.bits(id));
        let count_negative = count > all / 2;
        let negative = count_negative != (op == BinaryOp::Subtract);
        let magnitude = if count_negative {
            all.wrapping_sub(count).wrapping_add(1) & all
        } else {
            count
        };
        let element = u128::from(element);
        let whole = element != 0 && magnitude % element == 0;
        let parens = ADD < min;
        if parens {
            line.text.push('(');
        }
        let value = self.function.value(id);
        let symbol = if negative { "-" } else { "+" };
        // The base is read as the pointer its type says, not converted to
        // an integer by the inferred-types layer.
        if whole {
            self.pointer_ok = Some(base);
            self.operand(line, base, ADD);
        } else {
            self.cast(line, id, "char*");
            self.pointer_ok = Some(base);
            self.operand(line, base, UNARY);
        }
        self.pointer_ok = None;
        line.text.push(' ');
        self.token(line, symbol, TokenKind::Operator, value.origin, value.basis);
        line.text.push(' ');
        let step = if whole {
            magnitude / element
        } else {
            magnitude
        };
        let constant_value = self.function.value(constant);
        self.token(
            line,
            &literal(step),
            TokenKind::Literal,
            constant_value.origin,
            constant_value.basis,
        );
        if parens {
            line.text.push(')');
        }
    }

    /// The byte size of the element `id` points at, when the text gives
    /// it a pointer type the library-types layer declares: a variable of
    /// the tree, or a parameter read directly by its register name.
    fn typed_element(&self, id: ValueId) -> Option<u64> {
        if !self.scales_pointer_steps {
            return None;
        }
        let types = self.types?;
        if let Some(var) = self.tree.var(id) {
            return types.var_element_bytes(var);
        }
        match self.function.value(id).op {
            Op::LiveIn(var) => types.param_element_bytes(var),
            _ => None,
        }
    }

    /// Whether `id` prints as a typed pointer stepped in its elements
    /// (`p + 1` for four bytes of a `uint32_t *p`, see `pointer_add`): an
    /// expression whose value C treats as that pointer, so arithmetic on
    /// it is scaled again.
    fn element_step(&self, id: ValueId) -> bool {
        if !self.is_inline(id) {
            return false;
        }
        let &Op::Bin(BinaryOp::Add | BinaryOp::Subtract, base, step) = &self.function.value(id).op
        else {
            return false;
        };
        let Some(element) = self.typed_element(base) else {
            return false;
        };
        let Some(count) = self.constant(step) else {
            return false;
        };
        let all = mask(self.bits(id));
        let magnitude = if count > all / 2 {
            all.wrapping_sub(count).wrapping_add(1) & all
        } else {
            count
        };
        let element = u128::from(element);
        element != 0 && magnitude % element == 0
    }

    fn binary(
        &mut self,
        line: &mut Line,
        id: ValueId,
        op: BinaryOp,
        a: ValueId,
        b: ValueId,
        min: u8,
    ) {
        let bits = self.bits(id);
        let count = self.constant(b);
        // Byte arithmetic on a typed pointer's element step (`p + 1`): C
        // would scale the other operand by the element size, so the step is
        // taken through a `char*`, which C does not scale:
        // `(char*)(p + 1) + i` adds the bytes the IR adds.
        if matches!(op, BinaryOp::Add | BinaryOp::Subtract) && self.element_step(a) {
            let parens = ADD < min;
            if parens {
                line.text.push('(');
            }
            self.cast(line, id, "char*");
            self.pointer_ok = Some(a);
            self.operand(line, a, UNARY);
            self.pointer_ok = None;
            let symbol = if op == BinaryOp::Add { '+' } else { '-' };
            let _ = write!(line.text, " {symbol} ");
            self.operand(line, b, MULTIPLY);
            if parens {
                line.text.push(')');
            }
            return;
        }
        if op == BinaryOp::Add && self.element_step(b) {
            let parens = ADD < min;
            if parens {
                line.text.push('(');
            }
            self.operand(line, a, ADD);
            let _ = write!(line.text, " + ");
            self.cast(line, id, "char*");
            self.pointer_ok = Some(b);
            self.operand(line, b, UNARY);
            self.pointer_ok = None;
            if parens {
                line.text.push(')');
            }
            return;
        }
        let x86_count = count.map(|count| count & if bits == 64 { 63 } else { 31 });
        // A declared pointer type scales C's arithmetic: the IR adds bytes,
        // so a constant step prints in elements (`out + 1` for four bytes
        // of a `uint32_t *`). A step that is no whole number of elements is
        // taken through a `char*`, which C does not scale. A step that is
        // not a constant is byte arithmetic too, and a pointer-typed step
        // operand is an address.
        if matches!(op, BinaryOp::Add | BinaryOp::Subtract)
            && let Some(element) = self.typed_element(a)
        {
            if let Some(count) = count {
                self.pointer_add(line, id, op, a, b, count, element, min);
                return;
            }
            let parens = ADD < min;
            if parens {
                line.text.push('(');
            }
            self.cast(line, id, "char*");
            self.pointer_ok = Some(a);
            self.operand(line, a, UNARY);
            self.pointer_ok = None;
            let symbol = if op == BinaryOp::Add { '+' } else { '-' };
            let _ = write!(line.text, " {symbol} ");
            if self.typed_element(b).is_some() {
                self.cast(line, id, "uintptr_t");
                self.pointer_ok = Some(b);
                self.operand(line, b, UNARY);
                self.pointer_ok = None;
            } else {
                self.operand(line, b, MULTIPLY);
            }
            if parens {
                line.text.push(')');
            }
            return;
        }
        // The same byte arithmetic with the declared pointer on the right:
        // C would scale the integer by the element size, so the pointer is
        // cast to `char*`.
        if op == BinaryOp::Add && self.typed_element(b).is_some() {
            let parens = ADD < min;
            if parens {
                line.text.push('(');
            }
            self.operand(line, a, ADD);
            let _ = write!(line.text, " + ");
            self.cast(line, id, "char*");
            self.pointer_ok = Some(b);
            self.operand(line, b, UNARY);
            self.pointer_ok = None;
            if parens {
                line.text.push(')');
            }
            return;
        }
        // The operator C gives the exact result for, with its precedence
        // and the least precedence of each operand.
        let form: Option<(&str, u8, u8, u8)> = match op {
            BinaryOp::Add => Some(("+", ADD, ADD, MULTIPLY)),
            BinaryOp::Subtract => Some(("-", ADD, ADD, MULTIPLY)),
            BinaryOp::Multiply if bits >= 32 => Some(("*", MULTIPLY, MULTIPLY, UNARY)),
            // C ranks these below comparison, which invites misreading: an
            // operand is bracketed unless it is a chain of the same operator.
            BinaryOp::And => Some(("&", AND, self.chain(op, a, AND), UNARY)),
            BinaryOp::Or => Some(("|", OR, self.chain(op, a, OR), UNARY)),
            BinaryOp::Xor => Some(("^", XOR, self.chain(op, a, XOR), UNARY)),
            BinaryOp::ShiftLeft if count.is_some_and(|count| count < u128::from(bits)) => {
                Some(("<<", SHIFT, UNARY, UNARY))
            }
            BinaryOp::ShiftRight if count.is_some_and(|count| count < u128::from(bits)) => {
                Some((">>", SHIFT, UNARY, UNARY))
            }
            BinaryOp::X86ShiftLeft if x86_count.is_some_and(|count| count < u128::from(bits)) => {
                Some(("<<", SHIFT, UNARY, UNARY))
            }
            BinaryOp::X86ShiftRight if x86_count.is_some_and(|count| count < u128::from(bits)) => {
                Some((">>", SHIFT, UNARY, UNARY))
            }
            _ => None,
        };
        // An arithmetic right shift by a constant below the width is C's
        // `>>` of the signed type, read back as the unsigned value of the
        // same bits: `(uint32_t)((int32_t)x >> 1)` (the shift of a negative
        // value is arithmetic on every target zword decompiles).
        let arithmetic = match op {
            BinaryOp::ShiftArithmeticRight => count,
            BinaryOp::X86ShiftArithmeticRight => x86_count,
            _ => None,
        };
        if self.readable_structure
            && matches!(bits, 32 | 64)
            && let Some(count) = arithmetic.filter(|&count| count < u128::from(bits))
        {
            let parens = UNARY < min;
            if parens {
                line.text.push('(');
            }
            self.cast(line, id, &type_name(bits));
            line.text.push('(');
            // The use-types layer: a value already of the signed type is
            // shifted as it is.
            if self.use_types && self.signed_already(a, bits) {
                self.cite(line, id);
            } else {
                self.cast(line, id, &format!("int{bits}_t"));
            }
            self.signed_operand(line, a, bits);
            let _ = write!(line.text, " >> {count})");
            if parens {
                line.text.push(')');
            }
            return;
        }
        // An x86 shift by a variable count shifts by the count modulo the
        // width: `x << (n & 0x3f)`, which C computes exactly for an
        // unsigned operand of the width.
        if self.readable_structure
            && matches!(bits, 32 | 64)
            && count.is_none()
            && matches!(op, BinaryOp::X86ShiftLeft | BinaryOp::X86ShiftRight)
            && self.bits(a) == bits
            && self.bits(b) == bits
        {
            let symbol = if op == BinaryOp::X86ShiftLeft {
                "<<"
            } else {
                ">>"
            };
            let parens = SHIFT < min;
            if parens {
                line.text.push('(');
            }
            // The cast makes the shifted operand unsigned of the width,
            // whatever type the text gives it. The use-types layer spells a
            // 64-bit literal unsigned by its suffix (`1ull`).
            if !self.unsigned_literal(line, a, bits) {
                self.cast(line, id, &type_name(bits));
                self.operand(line, a, UNARY);
            }
            let _ = write!(line.text, " {symbol} (");
            let count = self.masked_count(line, b);
            self.operand(line, count, AND + 1);
            let _ = write!(line.text, " & {:#x}))", bits - 1);
            if !parens {
                line.text.pop();
            }
            return;
        }
        let one_bit_logic = bits == 1 && matches!(op, BinaryOp::And | BinaryOp::Or | BinaryOp::Xor);
        let exact = is_standard(bits) || bits == 128 || one_bit_logic;
        let Some((symbol, precedence, left, right)) = form.filter(|_| exact) else {
            let name = format!("__{}{bits}", snake(&format!("{op:?}")));
            self.call_like(line, id, &name, &[a, b]);
            return;
        };
        // C computes narrower operands as `int`: the cast restores the width.
        let narrow = bits == 8 || bits == 16;
        let parens = narrow || precedence < min;
        if narrow {
            self.cast(line, id, &type_name(bits));
        }
        if parens {
            line.text.push('(');
        }
        // The inferred-types layer: the cast of an 8- or 16-bit operation
        // whose low bits depend only on the low bits of its operands reads
        // those bits itself.
        let low = narrow
            && self.inferred()
            && matches!(
                op,
                BinaryOp::Add
                    | BinaryOp::Subtract
                    | BinaryOp::And
                    | BinaryOp::Or
                    | BinaryOp::Xor
                    | BinaryOp::ShiftLeft
                    | BinaryOp::X86ShiftLeft
            );
        // `x + 0xff..f8` reads better as `x - 8`, and is the same value.
        let half = 1u128 << (bits - 1);
        match (op, count) {
            (BinaryOp::Add, Some(constant))
                if bits >= 8
                    && constant >= half
                    && !(self.positive_addresses && bits == 32 && constant <= 0xf000_0000) =>
            {
                let value = self.function.value(id);
                let negated = (mask(bits) - constant + 1) & mask(bits);
                if low {
                    self.print_low(line, a, bits, left, false);
                } else {
                    self.operand(line, a, left);
                }
                line.text.push(' ');
                self.token(line, "-", TokenKind::Operator, value.origin, value.basis);
                line.text.push(' ');
                let constant_value = self.function.value(b);
                self.token(
                    line,
                    &literal(negated),
                    TokenKind::Literal,
                    constant_value.origin,
                    constant_value.basis,
                );
            }
            (BinaryOp::X86ShiftLeft | BinaryOp::X86ShiftRight, _) => {
                let value = self.function.value(id);
                if low {
                    self.print_low(line, a, bits, left, false);
                } else {
                    self.operand(line, a, left);
                }
                line.text.push(' ');
                self.token(line, symbol, TokenKind::Operator, value.origin, value.basis);
                line.text.push(' ');
                let constant_value = self.function.value(b);
                self.token(
                    line,
                    &literal(x86_count.unwrap_or(0)),
                    TokenKind::Literal,
                    constant_value.origin,
                    constant_value.basis,
                );
            }
            _ if !narrow
                && self.inferred()
                && self.widening(line, id, symbol, (a, left), (b, right)) => {}
            _ if low => {
                let value = self.function.value(id);
                self.print_low(line, a, bits, left, false);
                line.text.push(' ');
                self.token(line, symbol, TokenKind::Operator, value.origin, value.basis);
                line.text.push(' ');
                self.print_low(line, b, bits, right, false);
            }
            _ => self.infix(line, id, symbol, (a, left), (b, right)),
        }
        if parens {
            line.text.push(')');
        }
    }

    fn compare(
        &mut self,
        line: &mut Line,
        id: ValueId,
        pred: Pred,
        a: ValueId,
        b: ValueId,
        min: u8,
    ) {
        let bits = self.bits(a);
        let value = self.function.value(id);
        let signed = matches!(pred, Pred::Slt | Pred::Sle | Pred::Sgt | Pred::Sge);
        let equality = matches!(pred, Pred::Eq | Pred::Ne);
        let exact = if signed {
            is_standard(bits)
        } else {
            equality || is_standard(bits) || bits == 128
        };
        if !exact {
            let name = format!("__{}{bits}", snake(&format!("{pred:?}")));
            self.call_like(line, id, &name, &[a, b]);
            return;
        }
        let (symbol, precedence) = match pred {
            Pred::Eq => ("==", EQUAL),
            Pred::Ne => ("!=", EQUAL),
            Pred::Ult | Pred::Slt => ("<", RELATION),
            Pred::Ule | Pred::Sle => ("<=", RELATION),
            Pred::Ugt | Pred::Sgt => (">", RELATION),
            Pred::Uge | Pred::Sge => (">=", RELATION),
        };
        let parens = precedence < min;
        if parens {
            line.text.push('(');
        }
        if signed {
            let name = format!("int{bits}_t");
            if self.inferred()
                && (self.signed_already(a, bits) || self.promoted_nonnegative(a, bits))
            {
                self.cite(line, id);
            } else {
                self.cast(line, id, &name);
            }
            self.signed_operand(line, a, bits);
            line.text.push(' ');
            self.token(line, symbol, TokenKind::Operator, value.origin, value.basis);
            line.text.push(' ');
            match self.constant(b) {
                // A constant is printed as the signed number it stands for.
                Some(constant) => {
                    let text = signed_literal(constant, bits);
                    let constant_value = self.function.value(b);
                    self.token(
                        line,
                        &text,
                        TokenKind::Literal,
                        constant_value.origin,
                        constant_value.basis,
                    );
                }
                None => {
                    if self.inferred()
                        && (self.signed_already(b, bits) || self.promoted_nonnegative(b, bits))
                    {
                        self.cite(line, id);
                    } else {
                        self.cast(line, id, &name);
                    }
                    self.signed_operand(line, b, bits);
                }
            }
        } else if self.inferred() {
            // A typed pointer compared with 0 is compared as a pointer.
            let null = |side: ValueId| {
                self.tree.var(side).is_none()
                    && matches!(self.function.value(side).op, Op::Const(c) if c.get() == 0)
            };
            if equality && null(b) {
                self.pointer_ok = Some(a);
            }
            // The use-types layer: a cut printed as a signed integer of the
            // compared width (a parameter declared `int32_t`) compared for
            // equality: C converts both sides to one type of that width, so
            // they are equal exactly when their bits are.
            if equality && self.signed_cut(a, bits) {
                self.print_low(line, a, bits, ADD, false);
            } else {
                self.compared(line, a, ADD);
            }
            self.pointer_ok = None;
            line.text.push(' ');
            self.token(line, symbol, TokenKind::Operator, value.origin, value.basis);
            line.text.push(' ');
            if equality && null(a) {
                self.pointer_ok = Some(b);
            }
            if equality && self.signed_cut(b, bits) {
                self.print_low(line, b, bits, ADD, false);
            } else {
                self.compared(line, b, ADD);
            }
            self.pointer_ok = None;
        } else {
            self.infix(line, id, symbol, (a, ADD), (b, ADD));
        }
        if parens {
            line.text.push(')');
        }
    }

    /// The operation of a value, parenthesised when it binds looser than
    /// `min`.
    fn operation(&mut self, line: &mut Line, id: ValueId, min: u8) {
        let function = self.function;
        let value = function.value(id);
        let bits = value.bits;
        // The use-types layer: a load of a pointer slot the loader binds
        // to an import is the import's address (`Constants::slot_value`);
        // the address of an access, like a data symbol's, takes no cast.
        if let Some(shown) = self.calls.constants.slot_value(id) {
            let text = match without_integer_cast(&shown.text, bits) {
                Some(bare) if self.pointer_ok == Some(id) => bare,
                _ => shown.text.as_str(),
            };
            let (kind, entity) = super::literals::token_of(shown);
            let basis = value.basis.weakest(Basis::Assumed);
            self.token_with(line, text, kind, value.origin, basis, entity, None);
            line.text.push_str(&shown.comment);
            return;
        }
        if self.inferred() && self.pointer_step(line, id, min) {
            return;
        }
        // The address of a named frame slot passed to a call.
        if self.inferred()
            && let Some((index, named)) = self.decls.taken_slot(id)
        {
            // The use-types layer: an address inside a frame object is
            // the address of the field that starts there.
            let name = match self.decls.inner_fields.get(&id) {
                Some(field) => format!("&{}.{}", named.name(), field.name()),
                None => format!("&{}", named.name()),
            };
            self.token(line, &name, TokenKind::Local, value.origin, value.basis);
            self.named_used[index] = true;
            return;
        }
        if self.folded_operation(line, id, min) {
            return;
        }
        if self.readable_text && self.readable_operation(line, id, min) {
            return;
        }
        match &value.op {
            Op::Const(_) | Op::LiveIn(_) | Op::Unknown { .. } => self.leaf(line, id),
            Op::Bin(op, a, b) => self.binary(line, id, *op, *a, *b, min),
            Op::Cmp { pred, a, b } => self.compare(line, id, *pred, *a, *b, min),
            Op::Not(v) | Op::Neg(v) => {
                let not = matches!(value.op, Op::Not(_));
                if bits == 1 && not {
                    self.token(line, "!", TokenKind::Operator, value.origin, value.basis);
                    self.operand(line, *v, UNARY);
                } else if is_standard(bits) || bits == 128 {
                    let narrow = bits < 32;
                    if narrow {
                        self.cast(line, id, &type_name(bits));
                    }
                    let symbol = if not { "~" } else { "-" };
                    self.token(line, symbol, TokenKind::Operator, value.origin, value.basis);
                    self.operand(line, *v, UNARY);
                } else {
                    let name = format!("__{}{bits}", if not { "not" } else { "neg" });
                    self.call_like(line, id, &name, &[*v]);
                }
            }
            Op::Ext { signed, v } => {
                let from = self.bits(*v);
                let wide = is_standard(bits) || bits == 128;
                // The inferred-types layer: an unsigned extension of an
                // unsigned extension is one extension.
                let chained = match function.value(*v).op {
                    Op::Ext {
                        signed: false,
                        v: inner,
                    } if !*signed
                        && self.inferred()
                        && self.tree.var(*v).is_none()
                        && (is_standard(self.bits(inner)) || self.bits(inner) == 1)
                        && is_standard(from) =>
                    {
                        Some(inner)
                    }
                    _ => None,
                };
                if let Some(inner) = chained.filter(|_| wide) {
                    self.cast(line, id, &type_name(bits));
                    self.cite(line, *v);
                    self.operand(line, inner, UNARY);
                } else if !*signed && wide && (is_standard(from) || from == 1) {
                    self.cast(line, id, &type_name(bits));
                    self.operand(line, *v, UNARY);
                } else if *signed && wide && is_standard(from) {
                    self.cast(line, id, &type_name(bits));
                    if self.inferred() && self.signed_already(*v, from) {
                        self.cite(line, id);
                        self.signed_operand(line, *v, from);
                    } else {
                        self.cast(line, id, &format!("int{from}_t"));
                        self.operand(line, *v, UNARY);
                    }
                } else {
                    let name = format!("__{}{from}_{bits}", if *signed { "sext" } else { "zext" });
                    self.call_like(line, id, &name, &[*v]);
                }
            }
            Op::Extract { lo: 0, .. } if self.inferred() && self.inferred_cut(line, id, min) => {}
            Op::Extract { lo, v } => {
                let from = self.bits(*v);
                let source = is_standard(from) || from == 128;
                if is_standard(bits) && source && *lo == 0 {
                    self.cast(line, id, &type_name(bits));
                    self.operand(line, *v, UNARY);
                } else if is_standard(bits) && source && from >= 32 {
                    self.cast(line, id, &type_name(bits));
                    line.text.push('(');
                    self.operand(line, *v, UNARY);
                    line.text.push(' ');
                    self.token(line, ">>", TokenKind::Operator, value.origin, value.basis);
                    let _ = write!(line.text, " {lo})");
                } else if bits == 1 && source && from >= 32 {
                    let parens = AND < min;
                    if parens {
                        line.text.push('(');
                    }
                    if *lo == 0 {
                        self.operand(line, *v, UNARY);
                    } else {
                        line.text.push('(');
                        self.operand(line, *v, UNARY);
                        line.text.push(' ');
                        self.token(line, ">>", TokenKind::Operator, value.origin, value.basis);
                        let _ = write!(line.text, " {lo})");
                    }
                    line.text.push(' ');
                    self.token(line, "&", TokenKind::Operator, value.origin, value.basis);
                    line.text.push_str(" 1");
                    if parens {
                        line.text.push(')');
                    }
                } else {
                    let name = format!("__extract{from}_{bits}_at{lo}");
                    self.call_like(line, id, &name, &[*v]);
                }
            }
            Op::Insert { lo, into, v } => {
                let width = self.bits(*v);
                if matches!(bits, 32 | 64) && (is_standard(width) || width == 1) && width < bits {
                    let parens = OR < min;
                    if parens {
                        line.text.push('(');
                    }
                    let keep = mask(bits) & !(mask(width) << lo);
                    line.text.push('(');
                    self.operand(line, *into, UNARY);
                    line.text.push(' ');
                    self.token(line, "&", TokenKind::Operator, value.origin, value.basis);
                    let _ = write!(line.text, " {}) ", literal(keep));
                    self.token(line, "|", TokenKind::Operator, value.origin, value.basis);
                    line.text.push(' ');
                    if let Some(constant) = self.constant(*v) {
                        // A constant field is printed in place.
                        let field = self.function.value(*v);
                        self.token(
                            line,
                            &literal(constant << lo),
                            TokenKind::Literal,
                            field.origin,
                            field.basis,
                        );
                    } else if *lo == 0
                        && let Some(root) = self.field_root(*v)
                    {
                        // The cast-types layer: C converts a field printed
                        // as an unsigned or non-negative value to the
                        // operation's unsigned type by zero extension.
                        self.cite(line, id);
                        self.print_zext_chain(line, *v, root, UNARY);
                    } else {
                        if *lo > 0 {
                            line.text.push('(');
                        }
                        self.cast(line, id, &type_name(bits));
                        self.operand(line, *v, UNARY);
                        if *lo > 0 {
                            let _ = write!(line.text, " << {lo})");
                        }
                    }
                    if parens {
                        line.text.push(')');
                    }
                } else if self.r5900_has_gpr
                    && bits == 128
                    && width == 64
                    && *lo == 0
                    && !self
                        .r5900_upper_observed
                        .get(id as usize)
                        .copied()
                        .unwrap_or(false)
                {
                    self.cite(line, id);
                    self.operand(line, *v, min);
                } else {
                    let name = format!("__insert{width}_into{bits}_at{lo}");
                    self.call_like(line, id, &name, &[*into, *v]);
                }
            }
            Op::Flags {
                rule,
                op,
                a,
                b,
                prev,
            } => {
                let name = format!(
                    "__flags_{}_{}{bits}",
                    snake(&format!("{rule:?}")),
                    snake(&format!("{op:?}"))
                );
                let mut args = vec![*a, *b];
                args.extend(*prev);
                self.call_like(line, id, &name, &args);
            }
            Op::FlagBit { which, flags } => {
                let name = format!("__flag_{}", snake(&format!("{which:?}")));
                self.call_like(line, id, &name, &[*flags]);
            }
            Op::Cond { cc, flags } => {
                let name = match cc {
                    CondCode::X86(code) => format!("__x86_cond_{}", code.name()),
                    CondCode::Aarch64(code) => format!(
                        "__a64_cond_{}",
                        ARM_CONDITIONS.get(usize::from(*code)).unwrap_or(&"invalid")
                    ),
                    CondCode::Arm32(code) => format!(
                        "__arm_cond_{}",
                        ARM_CONDITIONS.get(usize::from(*code)).unwrap_or(&"invalid")
                    ),
                };
                self.call_like(line, id, &name, &[*flags]);
            }
            Op::FloatCmp { pred, .. } => {
                let mut args = Vec::new();
                emit::printed_operands(function, self.calls, id, &mut args);
                let name = format!("__float_{}", snake(&format!("{pred:?}")));
                self.call_like(line, id, &name, &args);
            }
            Op::Select { c, t, f } => {
                // Two literal arms would give the expression the type C
                // gives the literals, `int` for small ones, and an
                // operator applied to it would compute at that type. The
                // cast states the width.
                let literal_arm = |id: ValueId| {
                    self.tree.var(id).is_none() && matches!(function.value(id).op, Op::Const(_))
                };
                let untyped = bits >= 32 && is_standard(bits) && literal_arm(*t) && literal_arm(*f);
                if untyped {
                    self.cast(line, id, &type_name(bits));
                }
                let parens = untyped || TERNARY < min;
                if parens {
                    line.text.push('(');
                }
                self.operand(line, *c, TERNARY + 1);
                line.text.push(' ');
                self.token(line, "?", TokenKind::Operator, value.origin, value.basis);
                line.text.push(' ');
                self.operand(line, *t, TERNARY + 1);
                line.text.push_str(" : ");
                self.operand(line, *f, TERNARY + 1);
                if parens {
                    line.text.push(')');
                }
            }
            Op::Load { addr, .. } => {
                // In big-endian code `*(T*)p` reads in the target's byte
                // order; a load the IR keeps in little-endian order (one
                // whose value is not swapped where it is printed) says so.
                if bits > 8 && is_standard(bits) && emit::big_endian_memory(self.summary.convention)
                {
                    let name = format!("__load_le{bits}");
                    self.call_like(line, id, &name, &[*addr]);
                } else if is_standard(bits) || bits == 128 {
                    self.dereference(line, id, bits, *addr);
                } else {
                    let name = format!("__load{bits}");
                    self.call_like(line, id, &name, &[*addr]);
                }
            }
            Op::Intrinsic { name, .. } => {
                // Big-endian code: a swapped little-endian load printed in
                // place is a load in the target's byte order.
                let target_order_load = emit::big_endian_memory(self.summary.convention)
                    .then(|| emit::whole_byte_swap(function, id))
                    .flatten()
                    .filter(|&inner| self.tree.var(inner).is_none())
                    .and_then(|inner| match function.value(inner).op {
                        Op::Load { addr, .. } if function.value(inner).bits == bits => {
                            Some((inner, addr))
                        }
                        _ => None,
                    });
                if let Some((inner, addr)) = target_order_load {
                    self.dereference(line, inner, bits, addr);
                } else if let Some(divide) = emit::mips_division(function, id) {
                    self.mips_division(line, id, &divide);
                } else if self.repeated_constant(line, id) {
                } else {
                    let text = match function.intrinsics.get(*name as usize) {
                        Some(IntrinsicDef::Value {
                            op: super::hir::ValueOp::Aarch64Aes { op },
                        }) => format!("__aarch64_{}", op.mnemonic()),
                        Some(IntrinsicDef::Value {
                            op: super::hir::ValueOp::Aarch64Intrinsic { op },
                        }) => format!("__aarch64_{}", op.name()),
                        Some(IntrinsicDef::Value {
                            op: super::hir::ValueOp::PowerSingle { widen },
                        }) => if *widen {
                            "__ppc_single_to_double"
                        } else {
                            "__ppc_double_to_single"
                        }
                        .to_owned(),
                        Some(IntrinsicDef::Value { op }) => format!("__{}_{bits}", label(op)),
                        _ => "__invalid_intrinsic".to_owned(),
                    };
                    let mut args = Vec::new();
                    emit::printed_operands(function, self.calls, id, &mut args);
                    self.call_like(line, id, &text, &args);
                }
            }
            Op::SlotAddr(slot) => {
                let text = format!("__slot_address({slot})");
                self.token(line, &text, TokenKind::Intrinsic, value.origin, value.basis);
            }
            // These are statements or results of statements, and have a
            // variable wherever something reads them.
            Op::Phi { .. }
            | Op::Store { .. }
            | Op::Aarch64DitWrite { .. }
            | Op::Call(_)
            | Op::CallResult { .. }
            | Op::Result { .. }
            | Op::OpaqueEffect { .. } => self.token(
                line,
                "__invalid_operand",
                TokenKind::Unknown,
                value.origin,
                Basis::Unknown,
            ),
        }
    }

    fn mips_division(&mut self, line: &mut Line, id: ValueId, divide: &emit::RenderedMipsDivision) {
        let value = self.function.value(id);
        if divide.guarded() {
            line.text.push('(');
        }
        if divide.check_zero {
            self.operand(line, divide.right, RELATION);
            line.text.push_str(" == 0");
            if divide.check_overflow {
                line.text.push_str(" || ");
            }
        }
        if divide.check_overflow {
            line.text.push('(');
            self.operand(line, divide.left, RELATION);
            line.text.push_str(" == 0x80000000 && ");
            self.operand(line, divide.right, RELATION);
            line.text.push_str(" == 0xffffffff)");
        }
        if divide.guarded() {
            line.text.push_str(" ? ");
        }
        if divide.guarded() || divide.undefined {
            if !std::mem::replace(&mut self.unknown_seen[id as usize], true) {
                self.stats.live_unknowns += 1;
            }
            let name = if divide.remainder {
                "__unmodeled_mips_remainder"
            } else {
                "__unmodeled_mips_quotient"
            };
            self.token(line, name, TokenKind::Unknown, value.origin, Basis::Unknown);
            line.text.push('(');
            self.operand(line, divide.left, TERNARY + 1);
            line.text.push_str(", ");
            self.operand(line, divide.right, TERNARY + 1);
            line.text.push(')');
            if divide.undefined {
                return;
            }
            line.text.push_str(" : ");
        }
        // Cast to the target's operand type before the operator, then return
        // its 32-bit pattern. The enclosing conditional guards C's exceptional
        // division inputs even if this expression is assigned to a temporary.
        let operand_type = if divide.signed { "int32_t" } else { "uint32_t" };
        self.cast(line, id, "uint32_t");
        line.text.push('(');
        self.cast(line, id, operand_type);
        self.operand(line, divide.left, UNARY);
        line.text.push(' ');
        self.token(
            line,
            if divide.remainder { "%" } else { "/" },
            TokenKind::Operator,
            value.origin,
            value.basis,
        );
        line.text.push(' ');
        self.cast(line, id, operand_type);
        self.operand(line, divide.right, UNARY);
        line.text.push(')');
        if divide.guarded() {
            line.text.push(')');
        }
    }

    /// `*(type*)address` as a token of the load or store `id`.
    fn dereference(&mut self, line: &mut Line, id: ValueId, bits: u16, address: ValueId) {
        let value = self.function.value(id);
        if let Some((base, field)) = self.types.and_then(|types| types.field(address, bits))
            && !(self.array_types
                && self.tree.var(base).is_none()
                && matches!(self.function.value(base).op, Op::Bin(..)))
        {
            // `->` cites the address computation the field name replaces.
            let computed = self.function.value(address);
            self.operand(line, base, PRIMARY);
            self.token(
                line,
                "->",
                TokenKind::Operator,
                computed.origin,
                computed.basis,
            );
            self.token(
                line,
                &field[2..],
                TokenKind::Field,
                value.origin,
                Basis::Assumed,
            );
            return;
        }
        // A field of a structure the struct-types layer recovered.
        if self.inferred()
            && let Some((base, index, field)) = self.decls.struct_field(address, bits)
            && self.struct_pointer(base) == Some(index as u16)
        {
            let computed = self.function.value(address);
            self.pointer_ok = Some(base);
            self.operand(line, base, PRIMARY);
            self.pointer_ok = None;
            self.token(
                line,
                "->",
                TokenKind::Operator,
                computed.origin,
                computed.basis,
            );
            self.token(
                line,
                &field.name(),
                TokenKind::Field,
                value.origin,
                Basis::Assumed,
            );
            return;
        }
        // An element of an array at a fixed address (array-types layer).
        if self.inferred()
            && let Some(&(array, element)) = self.decls.array_at.get(&address)
        {
            let computed = self.function.value(address);
            let base = self.decls.global_arrays[array].0;
            self.token_with(
                line,
                &self.decls.array_name(base),
                TokenKind::Global,
                computed.origin,
                computed.basis,
                Some(EntityRef::Address { address: base }),
                None,
            );
            if let Op::Bin(_, a, b) = computed.op {
                // The constant and the scaling C makes by itself.
                self.cite(line, a);
                self.cite(line, b);
            }
            line.text.push('[');
            self.operand(line, element, TOP);
            self.token(line, "]", TokenKind::Operator, value.origin, value.basis);
            self.arrays_used[array] = true;
            return;
        }
        // The use-types layer: a store of 0 to several fields or objects
        // of the frame is a store of 0 to each
        // (`inferred_types/frame.rs`): `local_110 = local_10c`, before
        // the ` = 0` of the store.
        if self.inferred()
            && !self.decls.zero_stores.is_empty()
            && let Some(targets) = self.decls.zero_stores.get(&id).cloned()
        {
            self.cite(line, address);
            for (position, (index, field)) in targets.into_iter().enumerate() {
                let Some(named) = self.decls.named.get(index).copied() else {
                    continue;
                };
                if position > 0 {
                    line.text.push_str(" = ");
                }
                self.token_with(
                    line,
                    &named.name(),
                    TokenKind::Local,
                    value.origin,
                    value.basis,
                    place_entity(named.place),
                    None,
                );
                if let Some(field) = field {
                    line.text.push('.');
                    self.token(
                        line,
                        &field.name(),
                        TokenKind::Field,
                        value.origin,
                        Basis::Assumed,
                    );
                }
                self.named_used[index] = true;
            }
            return;
        }
        // The use-types layer: a field of a frame object
        // (`inferred_types/frame.rs`), `local_48.field_8`; a load of
        // fewer bits is the field's low bits, and one kept in a typed
        // pointer is converted to it.
        if self.inferred()
            && !self.decls.object_at.is_empty()
            && let Some((index, field, low)) = self.decls.object_field(address, bits)
            && let Some(named) = self.decls.named.get(index)
        {
            match self.decls.pointer_loads.get(&id) {
                Some(&width) => self.cast(line, id, &format!("uint{width}_t *")),
                None if low => self.cast(line, id, &type_name(bits)),
                None => {}
            }
            self.cite(line, address);
            self.token_with(
                line,
                &named.name(),
                TokenKind::Local,
                value.origin,
                value.basis,
                place_entity(named.place),
                None,
            );
            line.text.push('.');
            self.token(
                line,
                &field.name(),
                TokenKind::Field,
                value.origin,
                Basis::Assumed,
            );
            self.named_used[index] = true;
            return;
        }
        // The use-types layer: a reload of a spilled entry value is the
        // entry value.
        if self.inferred()
            && let Some(&entry) = self.decls.forwarded.get(&id)
        {
            self.cite(line, id);
            self.leaf(line, entry);
            return;
        }
        // The use-types layer: the low bits of a wider frame slot.
        if self.inferred()
            && !self.decls.pointer_loads.contains_key(&id)
            && let Some(&index) = self.decls.narrow_at.get(&(address, bits))
            && let Some(named) = self.decls.named.get(index)
        {
            self.cast(line, id, &type_name(bits));
            self.cite(line, address);
            self.token_with(
                line,
                &named.name(),
                TokenKind::Local,
                value.origin,
                value.basis,
                place_entity(named.place),
                None,
            );
            self.named_used[index] = true;
            return;
        }
        // A frame slot or a global the inferred-types layer names.
        if self.inferred()
            && (!self.decls.pointer_loads.contains_key(&id)
                || self.decls.named_pointers.contains(&id))
            && let Some((index, named)) = self.decls.named_access(address, bits)
        {
            let name = self.decls.named_name(named);
            let kind = match named.place {
                super::inferred_types::Place::Frame(_) => TokenKind::Local,
                super::inferred_types::Place::Global(_) => TokenKind::Global,
            };
            let entity = place_entity(named.place);
            self.cite(line, address);
            self.token_with(line, &name, kind, value.origin, value.basis, entity, None);
            self.named_used[index] = true;
            return;
        }
        if self.inferred()
            && !self.decls.pointer_loads.contains_key(&id)
            && self.typed_dereference(line, id, bits, address)
        {
            return;
        }
        if self.exact_casts
            && !self.decls.pointer_loads.contains_key(&id)
            && self.library_dereference(line, id, bits, address)
        {
            return;
        }
        let text = match self.decls.pointer_loads.get(&id) {
            // The value of a pointer the inferred-types layer types.
            Some(&width) if self.inferred() => format!("*(uint{width}_t **)"),
            _ => format!("*({}*)", type_name(bits)),
        };
        self.token(line, &text, TokenKind::Operator, value.origin, value.basis);
        // The start of a stack buffer is a name (`readable_text`).
        let buffer_start = self.readable_text
            && self.tree.var(address).is_none()
            && self
                .types
                .and_then(|types| types.buffer(address))
                .is_some_and(|(_, offset)| offset == 0);
        // An import's address (`Constants::slot_value`) is one token.
        let simple = self.tree.var(address).is_some()
            || self.function.value(address).op.is_leaf()
            || buffer_start
            || self.calls.constants.slot_value(address).is_some();
        // A typed pointer is an address as it is (`inferred_types`).
        self.pointer_ok = Some(address);
        if let Some(shown) = self.calls.constants.place(address) {
            // A data address the names layer names (`names::resolve`).
            let value = self.function.value(address);
            let (kind, entity) = super::literals::token_of(shown);
            let text = shown.text.clone();
            self.token_with(
                line,
                &text,
                kind,
                value.origin,
                value.basis.weakest(Basis::Assumed),
                entity,
                None,
            );
        } else if simple {
            self.operand(line, address, PRIMARY);
        } else {
            line.text.push('(');
            self.operand(line, address, TOP);
            line.text.push(')');
        }
        self.pointer_ok = None;
    }

    fn condition(&mut self, line: &mut Line, cond: Cond) {
        self.atom(line, cond, TOP);
    }

    /// A condition of a control line, recorded as one atom.
    fn atom(&mut self, line: &mut Line, cond: Cond, min: u8) {
        let start = line.text.len() as u32;
        // The second printing below substitutes what the first did.
        let before = self.record.then(|| (self.folded.clone(), self.substitute));
        self.condition_at(line, cond, min);
        if let Some((folded, substitute)) = before {
            let stats = self.stats;
            let end = line.text.len() as u32;
            let after = (
                std::mem::replace(&mut self.folded, folded),
                std::mem::replace(&mut self.substitute, substitute),
            );
            let plain = cond.negate.then(|| {
                let mut scratch = Line::new(0);
                self.condition_at(
                    &mut scratch,
                    Cond {
                        value: cond.value,
                        negate: false,
                    },
                    min,
                );
                scratch.text
            });
            (self.folded, self.substitute) = after;
            self.stats = stats;
            let integer = matches!(self.function.value(cond.value).op, Op::Cmp { .. });
            line.pieces.push(Piece::Atom {
                cond,
                start,
                end,
                plain,
                integer,
            });
        }
    }

    /// A condition as an operand that binds at least as tightly as `min`.
    fn condition_at(&mut self, line: &mut Line, cond: Cond, min: u8) {
        if !cond.negate {
            self.operand(line, cond.value, min);
            return;
        }
        let value = self.function.value(cond.value);
        if self.is_inline(cond.value)
            && let Op::Cmp { pred, a, b } = value.op
        {
            self.compare(line, cond.value, inverted(pred), a, b, min);
            return;
        }
        self.token(line, "!", TokenKind::Operator, value.origin, value.basis);
        self.operand(line, cond.value, UNARY);
    }

    /// Conditions joined by `&&` or `||`, each citing its own branch.
    /// `pre` is what runs without printing before each is tested.
    fn conditions(
        &mut self,
        line: &mut Line,
        conds: &[(BlockId, Cond)],
        pre: &[Vec<Stmt>],
        joiner: &str,
    ) {
        let min = if conds.len() > 1 { LOGICAL } else { TOP };
        for (index, &(block, cond)) in conds.iter().enumerate() {
            if index > 0 {
                line.text.push(' ');
                let origin = self.end_origin(block);
                self.token(line, joiner, TokenKind::Operator, origin, Basis::Derived);
                line.text.push(' ');
            }
            if self.record {
                for statement in pre.get(index).into_iter().flatten() {
                    line.pieces.push(Piece::Stmt {
                        stmt: statement.clone(),
                        prefix: false,
                    });
                }
            }
            self.atom(line, cond, min);
        }
    }

    /// `name(args)` of a recovered call, or `(*target)(args)`.
    fn call(
        &mut self,
        line: &mut Line,
        call: &RecoveredCall,
        site_origin: OriginId,
        target: Target,
    ) {
        self.call_with(line, call, site_origin, target, &[]);
    }

    /// A call with `further` results, each written as `&register=var`
    /// after the arguments.
    fn call_with(
        &mut self,
        line: &mut Line,
        call: &RecoveredCall,
        site_origin: OriginId,
        target: Target,
        further: &[(ValueId, VarIx)],
    ) {
        self.record_call_site(line, call.instruction, target, call.tail);
        self.stats.calls += 1;
        if matches!(call.kind, CalleeKind::Import | CalleeKind::Symbol) {
            self.stats.named_calls += 1;
        }
        let args = call.displayed_arguments();
        if !args.is_empty() {
            self.stats.calls_with_arguments += 1;
        }
        let function = self.function;
        // The callee's name is read from the image for an import or a
        // symbol; `sub_<address>` restates the decoded target.
        let (kind, basis) = match call.kind {
            CalleeKind::Import => (TokenKind::Import, Basis::Observed),
            CalleeKind::Symbol => (TokenKind::Function, Basis::Observed),
            CalleeKind::Address | CalleeKind::Indirect => (TokenKind::Function, Basis::Derived),
        };
        let entity = match (call.kind, call.import, call.target) {
            (CalleeKind::Import, Some(import), _) => {
                function
                    .imports
                    .get(import as usize)
                    .map(|import| EntityRef::Address {
                        address: import.target.slot_address,
                    })
            }
            (_, _, Some(address)) => Some(EntityRef::Address { address }),
            _ => None,
        };
        // The convention is an assumption about the callee: the brackets
        // that hold the argument list carry it.
        let assumed = if call.convention.is_some() {
            Basis::Assumed
        } else {
            Basis::Derived
        };
        // A Control Flow Guard dispatch nothing names (row 81): a call
        // through the target the dispatcher is handed, not of the
        // dispatcher; the dispatcher is named in a note after the call.
        let dispatched = call.carried.filter(|_| call.cfg_dispatch);
        let carried = call.carried.filter(|_| !call.cfg_dispatch);
        match (&call.name, target) {
            (Some(_), _) if dispatched.is_some() => {
                let Some(target) = dispatched else {
                    unreachable!("checked by the guard")
                };
                line.text.push_str("(*");
                self.operand(line, target.value, UNARY);
                line.text.push(')');
                self.token_with(
                    line,
                    "(",
                    TokenKind::Punct,
                    site_origin,
                    assumed,
                    None,
                    call.assumption,
                );
            }
            (Some(name), _) => {
                self.token_with(line, name, kind, site_origin, basis, entity, None);
                // The instructions that computed a target the name
                // replaces are cited by the opening bracket.
                let origin = match target {
                    Target::Indirect { value } => function.value(value).origin,
                    Target::Direct { .. } => site_origin,
                };
                self.token_with(
                    line,
                    "(",
                    TokenKind::Punct,
                    origin,
                    assumed,
                    None,
                    call.assumption,
                );
            }
            (None, Target::Indirect { value }) => {
                line.text.push_str("(*");
                self.operand(line, value, UNARY);
                line.text.push(')');
                self.token_with(
                    line,
                    "(",
                    TokenKind::Punct,
                    site_origin,
                    assumed,
                    None,
                    call.assumption,
                );
            }
            (None, Target::Direct { address }) => {
                let name = format!("sub_{address:x}");
                self.token_with(line, &name, kind, site_origin, basis, entity, None);
                line.text.push('(');
            }
        }
        let unknown_arguments = self.explicit_call_arguments
            && (call.hide_arguments
                || call.incomplete_arguments
                || matches!(call.arity, Source::Unknown | Source::AbiDefault)
                || (call.arity == Source::Heuristic && args.is_empty()));
        for (index, arg) in args.iter().enumerate() {
            if index > 0 {
                line.text.push_str(", ");
            }
            if arg.confidence == Confidence::Low {
                self.stats.low_confidence_arguments += 1;
                line.text.push_str("/*?*/ ");
            }
            // A floating-point argument: its lane, under the type the
            // width of the instruction that wrote it gives.
            if let Some(lane) = arg.float {
                let register = match arg.place {
                    ArgPlace::Register(var) => function.var_name(var),
                    ArgPlace::Stack { .. } => String::new(),
                };
                let origin = function.value(arg.value).origin;
                self.float_label(line, lane, &register, origin, call.assumption);
                self.float_operand(line, arg.value, lane, TERNARY + 1);
                continue;
            }
            // An Objective-C send prints its selector argument as the
            // selector's string literal (docs/pseudocode-semantics.md).
            if index == 1
                && let Some(selector) = &call.selector
            {
                let origin = function.value(arg.value).origin;
                let text = c_string_literal(selector);
                self.token_with(
                    line,
                    &text,
                    TokenKind::Literal,
                    origin,
                    Basis::Observed,
                    None,
                    None,
                );
                continue;
            }
            // A pointer to a string of a read-only string section prints
            // as the string, with the address it stands for after it.
            if let Some((_, string, wide)) = call
                .arg_strings
                .iter()
                .find(|(position, ..)| *position as usize == index)
                .filter(|_| !self.calls.constants.contains(arg.value))
            {
                let origin = function.value(arg.value).origin;
                let mut text = c_string_literal(string);
                if *wide {
                    text.insert(0, 'L');
                }
                self.token_with(
                    line,
                    &text,
                    TokenKind::Literal,
                    origin,
                    Basis::Observed,
                    None,
                    None,
                );
                if let Op::Const(address) = function.value(arg.value).op {
                    let _ = write!(line.text, " /* {address:#x} */");
                }
                continue;
            }
            // A typed pointer is passed as it is (`inferred_types`).
            self.pointer_ok = Some(arg.value);
            let value = function.value(arg.value);
            let converts = self
                .types
                .is_none_or(|types| types.argument_converts(call.instruction, arg.value));
            let integer = self
                .types
                .is_some_and(|types| types.integer_argument(arg.value));
            if !integer && self.string_choice(line, arg.value, TERNARY, false) {
                // The propagated-types layer: a choice between two strings
                // passed where no prototype wants an integer.
            } else if self.exact_casts && converts && value.class == Class::Int && value.bits == 64
            {
                // The exact-casts layer: an argument is its 64-bit register
                // as C converts the printed value to `uint64_t`.
                self.give(line, arg.value, Dest::Unsigned(64), TERNARY + 1, false);
            } else {
                self.operand(line, arg.value, TERNARY + 1);
            }
            self.pointer_ok = None;
            if index == 0 && call.show_objc_receiver {
                line.text.push_str(" /* inferred receiver */");
            }
            // The data object a symbol table names at a constant argument.
            if let Some((_, name)) = call
                .arg_symbols
                .iter()
                .find(|(position, _)| *position as usize == index)
                .filter(|_| !self.calls.constants.contains(arg.value))
            {
                let _ = write!(line.text, " /* &{name} */");
            }
            // The class an argument's class reference names.
            if let Some((_, class)) = call
                .arg_classes
                .iter()
                .find(|(position, _)| *position as usize == index)
            {
                let _ = write!(line.text, " /* {} */", super::callees::c_identifier(class));
            }
        }
        if unknown_arguments {
            if !args.is_empty() {
                line.text.push_str(", ");
            }
            if call.hide_arguments {
                self.token(line, "...", TokenKind::Unknown, site_origin, Basis::Unknown);
                line.text.push_str(" /* argument count unknown */");
            } else {
                self.token(line, "?", TokenKind::Unknown, site_origin, Basis::Unknown);
            }
        }
        let has_arguments = !args.is_empty() || unknown_arguments;
        // The return register is no argument of the convention: it is
        // shown under its name, after the arguments.
        if let Some(carried) = carried {
            if has_arguments {
                line.text.push_str(", ");
            }
            if let ArgPlace::Register(var) = carried.place {
                let _ = write!(line.text, "{}=", function.var_name(var));
            }
            self.operand(line, carried.value, TERNARY + 1);
        }
        let mut first = !has_arguments && carried.is_none();
        for &(bind, var) in further {
            let Op::CallResult {
                loc: RetLoc::Live(register),
                ..
            } = function.value(bind).op
            else {
                continue;
            };
            if !std::mem::replace(&mut first, false) {
                line.text.push_str(", ");
            }
            let _ = write!(line.text, "&{}=", function.var_name(register));
            self.var_read(line, var, bind);
        }
        if call.tail && !has_arguments && carried.is_none() {
            line.text.push_str("/* forwarded */");
        }
        self.token_with(
            line,
            ")",
            TokenKind::Punct,
            site_origin,
            assumed,
            None,
            call.assumption,
        );
        if self.explicit_call_arguments && call.arity == Source::Heuristic && !args.is_empty() {
            line.text.push_str(" /* arguments inferred */");
        }
        // The routine the instruction calls when the name is the target it
        // forwards to (a CFG dispatch).
        if dispatched.is_some()
            && let Some(name) = &call.name
        {
            let _ = write!(
                line.text,
                " /* via {}, the Control Flow Guard dispatch */",
                super::callees::c_identifier(name)
            );
        } else if let Some(via) = &call.via {
            let _ = write!(
                line.text,
                " /* via {} */",
                super::callees::c_identifier(via)
            );
        }
    }

    /// `__effect(reg=value, ...)` of an effect intrinsic: with `.reg` for
    /// one result, or `&reg=var` arguments for several.
    fn intrinsic_effect(&mut self, line: &mut Line, id: ValueId, results: &[(ValueId, VarIx)]) {
        let function = self.function;
        let value = function.value(id);
        let Op::Intrinsic { name, args } = &value.op else {
            line.text.push_str("__invalid_intrinsic()");
            return;
        };
        let Some(IntrinsicDef::Effect {
            effect,
            reads,
            writes,
            ..
        }) = function.intrinsics.get(*name as usize)
        else {
            line.text.push_str("__invalid_intrinsic()");
            return;
        };
        let written = |bind: ValueId| {
            match function.value(bind).op {
                Op::Result { index, .. } => writes
                    .get(usize::from(index))
                    .map(|&var| function.var_name(var)),
                _ => None,
            }
            .unwrap_or_else(|| "result".to_owned())
        };
        // A cumulative floating-point status register (AArch64 FPSR, the
        // x86 MXCSR exception flags) that the effect reads only to add its
        // own exception flags to: when nothing reads the updated flags, the
        // old ones reach nothing the text shows, and they are not printed.
        let status_only = |var: super::hir::VarId| {
            (function.var_is(var, "fpsr") || function.var_is(var, "mxcsr_status"))
                && writes.contains(&var)
                && !results.iter().any(|&(bind, _)| {
                    matches!(function.value(bind).op,
                        Op::Result { index, .. } if writes.get(usize::from(index)) == Some(&var))
                })
        };
        let mut first = true;
        if let Effect::X86BitCount {
            op,
            destination,
            source,
        } = effect.as_ref()
        {
            first = self.x86_bit_count(line, id, *op, destination, source, reads, args);
        } else if let Effect::SpuLocalStoreQuadword {
            address,
            lanes,
            store,
        } = effect.as_ref()
        {
            let name = if *store {
                "__spu_store_quadword"
            } else {
                "__spu_load_quadword"
            };
            self.token(line, name, TokenKind::Intrinsic, value.origin, value.basis);
            line.text.push('(');
            let read_of = |root: &str| {
                reads.iter().zip(args.iter()).find_map(|(&variable, &arg)| {
                    match &function.vars.get(usize::from(variable))?.variable {
                        Variable::Register { root: input } if input == root => Some(arg),
                        _ => None,
                    }
                })
            };
            self.spu_quadword_address(line, id, address, &read_of, 0);
            if *store {
                for lane in lanes.iter() {
                    line.text.push_str(", ");
                    if let Some(word) = read_of(&lane.root) {
                        self.operand(line, word, TERNARY + 1);
                    } else {
                        line.text.push_str("__invalid_intrinsic()");
                    }
                }
            }
            first = false;
        } else if let Effect::X86Float {
            op,
            bits,
            integer_bits,
            register,
            source,
        } = effect.as_ref()
        {
            let text = format!("__{}", label(effect.as_ref()));
            self.token(line, &text, TokenKind::Intrinsic, value.origin, value.basis);
            line.text.push('(');
            // The XMM register whose low lane is the left operand and keeps
            // its other lanes, and the MXCSR state; the source as `src=`.
            for (&var, &arg) in reads.iter().zip(args.iter()) {
                if function.value(arg).class == Class::Mem || status_only(var) {
                    continue;
                }
                let name = function.var_name(var);
                let shown = (name == register.root && !op.to_integer() && !op.is_packed())
                    || matches!(name.as_str(), "mxcsr" | "mxcsr_status");
                if !shown {
                    continue;
                }
                if !std::mem::replace(&mut first, false) {
                    line.text.push_str(", ");
                }
                let _ = write!(line.text, "{name}=");
                self.operand(line, arg, TERNARY + 1);
            }
            let source_bits = op.source_bits(*bits, *integer_bits).unwrap_or(*bits);
            if self.source_operand(line, source, source_bits, reads, args, !first) {
                first = false;
            }
        } else if let Effect::PowerFloat {
            op,
            single,
            operands,
            destination,
            ..
        } = effect.as_ref()
        {
            let text = format!("__ppc_{}", op.mnemonic(*single));
            self.token(line, &text, TokenKind::Intrinsic, value.origin, value.basis);
            line.text.push('(');
            let read_of = |root: &str| {
                reads.iter().zip(args.iter()).find_map(|(&variable, &arg)| {
                    match &function.vars.get(usize::from(variable))?.variable {
                        Variable::Register { root: input } if input == root => Some(arg),
                        _ => None,
                    }
                })
            };
            let emit_ea = |this: &mut Self, line: &mut Line, ea: &crate::ir::EffectiveAddress| {
                let mut wrote = false;
                if let Some(base) = &ea.base
                    && let Some(arg) = read_of(&base.root)
                {
                    this.operand(line, arg, ADD + 1);
                    wrote = true;
                }
                if let Some(index) = &ea.index
                    && let Some(arg) = read_of(&index.root)
                {
                    if wrote {
                        line.text.push_str(" + ");
                    }
                    this.operand(line, arg, ADD + 1);
                    wrote = true;
                }
                if ea.displacement != 0 || !wrote {
                    if wrote {
                        if ea.displacement < 0 {
                            let _ = write!(line.text, " - {:#x}", ea.displacement.unsigned_abs());
                        } else {
                            let _ = write!(line.text, " + {:#x}", ea.displacement);
                        }
                    } else if let Some(abs) = ea.absolute {
                        let _ = write!(line.text, "{abs:#x}");
                    } else {
                        let _ = write!(line.text, "{:#x}", ea.displacement);
                    }
                }
            };
            let mut printed_any = false;
            if let Some(Location::Memory { address, .. }) = destination {
                emit_ea(self, line, address);
                printed_any = true;
            }
            for operand in operands {
                let inner = match operand {
                    IrValue::ByteSwap { value, .. } => value.as_ref(),
                    other => other,
                };
                if let IrValue::Read { location } = inner {
                    match location.as_ref() {
                        Location::Register { slice } => {
                            if let Some(arg) = read_of(&slice.root) {
                                if printed_any {
                                    line.text.push_str(", ");
                                }
                                self.operand(line, arg, TERNARY + 1);
                                printed_any = true;
                            }
                        }
                        Location::Memory { address, .. } => {
                            if printed_any {
                                line.text.push_str(", ");
                            }
                            emit_ea(self, line, address);
                            printed_any = true;
                        }
                    }
                }
            }
            first = !printed_any;
        } else if let Effect::R5900Vector {
            op,
            mask,
            destination,
            sources,
        } = effect.as_ref()
        {
            let text = format!(
                "__r5900_v{}_{}",
                crate::ir::r5900_vector_name(*op),
                crate::ir::r5900_lane_mask_name(*mask)
            );
            self.token(line, &text, TokenKind::Intrinsic, value.origin, value.basis);
            line.text.push('(');
            for source in sources {
                if !std::mem::replace(&mut first, false) {
                    line.text.push_str(", ");
                }
                self.r5900_float_source(line, source, reads, args);
            }
            if *mask != 15 {
                // The lanes outside the mask keep the destination's value.
                line.text.push_str(", keep=");
                self.r5900_float_source(
                    line,
                    &IrValue::Read {
                        location: Box::new(Location::Register {
                            slice: destination.clone(),
                        }),
                    },
                    reads,
                    args,
                );
            }
        } else if let Effect::R5900System {
            op,
            immediate,
            source,
        } = effect.as_ref()
        {
            let text = op.intrinsic(*immediate);
            self.token(line, &text, TokenKind::Intrinsic, value.origin, value.basis);
            line.text.push('(');
            if let Some(source) = source {
                first = false;
                self.r5900_float_source(line, source, reads, args);
            }
            for root in op.argument_registers(*immediate) {
                if !std::mem::replace(&mut first, false) {
                    line.text.push_str(", ");
                }
                self.r5900_float_source(
                    line,
                    &IrValue::Read {
                        location: Box::new(Location::Register {
                            slice: crate::ir::RegisterSlice {
                                root: (*root).into(),
                                low_bit: 0,
                                bits: 64,
                            },
                        }),
                    },
                    reads,
                    args,
                );
            }
        } else if let Effect::R5900Float { op, sources, .. } = effect.as_ref() {
            let text = format!("__r5900_{}", op.name());
            self.token(line, &text, TokenKind::Intrinsic, value.origin, value.basis);
            line.text.push('(');
            for source in sources {
                if !std::mem::replace(&mut first, false) {
                    line.text.push_str(", ");
                }
                self.r5900_float_source(line, source, reads, args);
            }
        } else if let Effect::R5900Unaligned {
            op,
            address,
            register,
        } = effect.as_ref()
        {
            let text = format!("__r5900_{}", op.name());
            self.token(line, &text, TokenKind::Intrinsic, value.origin, value.basis);
            line.text.push('(');
            let read_of = |root: &str| {
                reads
                    .iter()
                    .zip(args.iter())
                    .find_map(|(&var, &arg)| (function.var_name(var) == root).then_some(arg))
            };
            if let Some(absolute) = address.absolute {
                let _ = write!(line.text, "{absolute:#x}");
            } else if let Some(base) = &address.base
                && let Some(arg) = read_of(&base.root)
            {
                self.operand(line, arg, TERNARY + 1);
                if address.displacement > 0 {
                    let _ = write!(line.text, " + {:#x}", address.displacement);
                } else if address.displacement < 0 {
                    let _ = write!(line.text, " - {:#x}", address.displacement.unsigned_abs());
                }
            } else {
                line.text.push_str("__invalid_intrinsic()");
            }
            line.text.push_str(", ");
            if *register == 0 {
                line.text.push('0');
            } else if let Some(arg) = read_of(&format!("r5900_r{register}")) {
                self.operand(line, arg, TERNARY + 1);
            } else {
                line.text.push_str("__invalid_intrinsic()");
            }
            first = false;
        } else {
            let text = match effect.as_ref() {
                Effect::Aarch64System {
                    op,
                    name,
                    immediate,
                    ..
                } => op.intrinsic(name, *immediate),
                other => format!("__{}", label(other)),
            };
            self.token(line, &text, TokenKind::Intrinsic, value.origin, value.basis);
            line.text.push('(');
            for (&var, &arg) in reads.iter().zip(args.iter()) {
                if function.value(arg).class == Class::Mem || status_only(var) {
                    continue;
                }
                if !std::mem::replace(&mut first, false) {
                    line.text.push_str(", ");
                }
                let _ = write!(line.text, "{}=", function.var_name(var));
                self.operand(line, arg, TERNARY + 1);
            }
        }
        if let Effect::Aarch64PointerAuth {
            modifier2: Some(second),
            ..
        } = effect.as_ref()
            && let IrValue::Constant {
                value: pc,
                bits: 64,
            } = second.as_ref()
        {
            if !std::mem::replace(&mut first, false) {
                line.text.push_str(", ");
            }
            line.text.push_str("pc_modifier=");
            self.token(
                line,
                &format!("{pc:#x}"),
                TokenKind::Literal,
                value.origin,
                value.basis,
            );
        }
        if results.len() > 1 {
            for &(bind, var) in results {
                if !std::mem::replace(&mut first, false) {
                    line.text.push_str(", ");
                }
                let _ = write!(line.text, "&{}=", written(bind));
                self.var_read(line, var, bind);
            }
            line.text.push(')');
        } else {
            line.text.push(')');
            if let Some(&(bind, _)) = results.first() {
                let _ = write!(line.text, ".{}", written(bind));
            }
        }
    }

    /// One source of an R5900 COP1 or VU0 intrinsic: a literal, the vector
    /// constant of `$vf0`, or a register (a lane of a vector register is
    /// shifted down; a wider value is narrowed to the slice).
    fn r5900_float_source(
        &mut self,
        line: &mut Line,
        source: &IrValue,
        reads: &[super::hir::VarId],
        args: &[ValueId],
    ) {
        let function = self.function;
        match source {
            IrValue::Constant { value, .. } => {
                let _ = write!(line.text, "{value:#x}");
            }
            // `$vf0`: (0.0, 0.0, 0.0, 1.0f).
            IrValue::Binary {
                op: BinaryOp::ShiftLeft,
                bits: 128,
                ..
            } => {
                let _ = write!(line.text, "{:#x}", 0x3f80_0000_u128 << 96);
            }
            IrValue::Read { location } => {
                if let Location::Register { slice } = location.as_ref()
                    && let Some(arg) = reads.iter().zip(args.iter()).find_map(|(&var, &arg)| {
                        (function.var_name(var) == slice.root).then_some(arg)
                    })
                {
                    if slice.low_bit != 0 {
                        let _ = write!(line.text, "(uint{}_t)(", slice.bits);
                        self.operand(line, arg, SHIFT);
                        let _ = write!(line.text, " >> {})", slice.low_bit);
                    } else if function.value(arg).bits > u16::from(slice.bits) {
                        let _ = write!(line.text, "(uint{}_t)", slice.bits);
                        self.operand(line, arg, UNARY);
                    } else {
                        self.operand(line, arg, TERNARY + 1);
                    }
                } else {
                    line.text.push_str("__invalid_intrinsic()");
                }
            }
            _ => line.text.push_str("__invalid_intrinsic()"),
        }
    }

    fn spu_quadword_address(
        &mut self,
        line: &mut Line,
        id: ValueId,
        value: &IrValue,
        read_of: &impl Fn(&str) -> Option<ValueId>,
        depth: u8,
    ) {
        match value {
            IrValue::Constant { value, bits: 32 } => {
                let source = self.function.value(id);
                self.token(
                    line,
                    &literal(u128::from(*value)),
                    TokenKind::Literal,
                    source.origin,
                    source.basis,
                );
            }
            IrValue::Read { location } => {
                if let Location::Register { slice } = location.as_ref()
                    && slice.low_bit == 0
                    && slice.bits == 32
                    && let Some(argument) = read_of(&slice.root)
                {
                    self.operand(line, argument, UNARY);
                } else {
                    line.text.push_str("__invalid_intrinsic()");
                }
            }
            IrValue::Binary {
                op: op @ (BinaryOp::And | BinaryOp::Add),
                left,
                right,
                bits: 32,
            } if depth < 4 => {
                let operator = match op {
                    BinaryOp::Add => {
                        line.text.push_str("(uint32_t)");
                        " + "
                    }
                    _ => " & ",
                };
                line.text.push('(');
                self.spu_quadword_address(line, id, left, read_of, depth + 1);
                line.text.push_str(operator);
                self.spu_quadword_address(line, id, right, read_of, depth + 1);
                line.text.push(')');
            }
            _ => line.text.push_str("__invalid_intrinsic()"),
        }
    }

    /// `__x86_bit_count_<op>_bits<N>(src=<source>[, <root>=<prior>]` of an
    /// x86 BSF, BSR, POPCNT, LZCNT or TZCNT: the operand width is in the
    /// name, the source is printed as the value the instruction reads (a
    /// register narrowed to the width, or a memory read at its address),
    /// and a 16-bit destination also names its root's prior value, whose
    /// upper bits the instruction keeps. A source whose address cannot be
    /// printed as a plain memory read (a segment override, a 16- or 32-bit
    /// address) prints no `src=`: the operation's input is then not in the
    /// text, and `include/zword.h` stops there. Returns whether nothing was
    /// printed after the parenthesis.
    #[allow(clippy::too_many_arguments)]
    fn x86_bit_count(
        &mut self,
        line: &mut Line,
        id: ValueId,
        op: X86BitCountOp,
        destination: &RegisterSlice,
        source: &IrValue,
        reads: &[super::hir::VarId],
        args: &[ValueId],
    ) -> bool {
        let function = self.function;
        let value = function.value(id);
        let bits = u16::from(destination.bits);
        let name = match op {
            X86BitCountOp::ForwardScan => "forward_scan",
            X86BitCountOp::ReverseScan => "reverse_scan",
            X86BitCountOp::Population => "population",
            X86BitCountOp::LeadingZeros => "leading_zeros",
            X86BitCountOp::TrailingZeros => "trailing_zeros",
        };
        let text = format!("__x86_bit_count_{name}_bits{bits}");
        self.token(line, &text, TokenKind::Intrinsic, value.origin, value.basis);
        line.text.push('(');
        // The value read before the instruction of one variable.
        let read_of = |variable: &Variable| {
            reads
                .iter()
                .zip(args.iter())
                .find(|&(&var, _)| {
                    function.vars.get(usize::from(var)).map(|v| &v.variable) == Some(variable)
                })
                .map(|(_, &arg)| arg)
        };
        let register = |slice: &RegisterSlice| Variable::Register {
            root: slice.root.as_str().to_owned(),
        };
        let mut first = !self.source_operand(line, source, bits, reads, args, false);
        if bits == 16
            && let Some(prior) = read_of(&register(destination))
        {
            if !std::mem::replace(&mut first, false) {
                line.text.push_str(", ");
            }
            let _ = write!(line.text, "{}=", destination.root);
            self.operand(line, prior, TERNARY + 1);
        }
        first
    }

    /// `src=<value>` of an operation's source as the value it reads: a
    /// register narrowed to `bits` (printed in place), or a memory read at
    /// its address. Nothing is printed for a source whose address cannot
    /// be printed as a plain memory read (a segment override, a 16- or
    /// 32-bit address); the operation's input is then not in the text.
    /// Returns whether `src=` was printed.
    fn source_operand(
        &mut self,
        line: &mut Line,
        source: &IrValue,
        bits: u16,
        reads: &[super::hir::VarId],
        args: &[ValueId],
        separate: bool,
    ) -> bool {
        let function = self.function;
        let read_of = |variable: &Variable| {
            reads
                .iter()
                .zip(args.iter())
                .find(|&(&var, _)| {
                    function.vars.get(usize::from(var)).map(|v| &v.variable) == Some(variable)
                })
                .map(|(_, &arg)| arg)
        };
        let register = |slice: &RegisterSlice| Variable::Register {
            root: slice.root.as_str().to_owned(),
        };
        let whole = |slice: &RegisterSlice| slice.low_bit == 0 && slice.bits == 64;
        let mut first = true;
        match source {
            IrValue::Read { location } => match location.as_ref() {
                Location::Register { slice } if slice.low_bit == 0 => {
                    if let Some(arg) = read_of(&register(slice)) {
                        if separate {
                            line.text.push_str(", ");
                        }
                        line.text.push_str("src=");
                        if bits < 64 || self.bits(arg) > bits {
                            // The register as a zero-extension printed in
                            // place: its low bits are the extended value's
                            // when that value is no wider than the count.
                            let narrow = match function.value(arg).op {
                                Op::Ext { signed: false, v }
                                    if self.tree.var(arg).is_none() && self.bits(v) <= bits =>
                                {
                                    v
                                }
                                _ => arg,
                            };
                            // An operand that prints its own cast to the
                            // count's width needs no second one.
                            if !self.prints_cast_to(narrow, bits) {
                                self.cast(line, arg, &type_name(bits));
                            }
                            self.operand(line, narrow, UNARY);
                        } else {
                            self.operand(line, arg, TERNARY + 1);
                        }
                        first = false;
                    }
                }
                Location::Memory { address, .. }
                    if address.segment.is_none()
                        && address.linear_bits.is_none()
                        && address.address_bits == 64
                        && address.base.as_ref().is_none_or(whole)
                        && address.index.as_ref().is_none_or(whole) =>
                {
                    let base = address.base.as_ref().map(|s| read_of(&register(s)));
                    let index = address.index.as_ref().map(|s| read_of(&register(s)));
                    if !matches!(base, Some(None)) && !matches!(index, Some(None)) {
                        if separate {
                            line.text.push_str(", ");
                        }
                        let _ = write!(line.text, "src=*({}*)", type_name(bits));
                        match address.absolute {
                            Some(absolute) => line.text.push_str(&literal(u128::from(absolute))),
                            None => {
                                line.text.push('(');
                                let mut terms = 0;
                                if let Some(Some(base)) = base {
                                    self.operand(line, base, ADD);
                                    terms += 1;
                                }
                                if let Some(Some(index)) = index {
                                    if terms > 0 {
                                        line.text.push_str(" + ");
                                    }
                                    if address.scale == 1 {
                                        self.operand(line, index, ADD + 1);
                                    } else {
                                        self.operand(line, index, MULTIPLY);
                                        let _ = write!(line.text, " * {}", address.scale);
                                    }
                                    terms += 1;
                                }
                                let displacement = address.displacement;
                                if terms == 0 {
                                    line.text
                                        .push_str(&literal(u128::from(displacement as u64)));
                                } else if displacement > 0 {
                                    let _ = write!(
                                        line.text,
                                        " + {}",
                                        literal(u128::from(displacement.unsigned_abs()))
                                    );
                                } else if displacement < 0 {
                                    let _ = write!(
                                        line.text,
                                        " - {}",
                                        literal(u128::from(displacement.unsigned_abs()))
                                    );
                                }
                                line.text.push(')');
                            }
                        }
                        first = false;
                    }
                }
                _ => {}
            },
            _ => {}
        }
        !first
    }

    /// The expression of a call or effect whose one result `bind` is read
    /// where the effect is folded into its reader.
    fn effect_expression(&mut self, line: &mut Line, id: ValueId, bind: ValueId) {
        let value = self.function.value(id);
        match &value.op {
            Op::Call(site) => match self.calls.of_value(id) {
                Some(call) => self.call(line, call, value.origin, site.target),
                None => {
                    self.record_unrecovered_call_site(line, value.origin, site.target, false);
                    self.token(
                        line,
                        "__unrecovered_call()",
                        TokenKind::Unknown,
                        value.origin,
                        Basis::Unknown,
                    );
                }
            },
            Op::Intrinsic { .. } => {
                let var = self.tree.var(bind).unwrap_or(0);
                self.intrinsic_effect(line, id, &[(bind, var)]);
            }
            _ => self.token(
                line,
                "__invalid_operand",
                TokenKind::Unknown,
                value.origin,
                Basis::Unknown,
            ),
        }
    }

    fn effect(&mut self, indent: usize, id: ValueId, binds: &[ValueId]) {
        let function = self.function;
        let value = function.value(id);
        let mut line = Line::new(indent);
        // Results something reads, with their variables.
        let results: Vec<(ValueId, VarIx)> = binds
            .iter()
            .filter_map(|&bind| self.tree.var(bind).map(|var| (bind, var)))
            .collect();
        let mut after: Vec<(ValueId, VarIx)> = Vec::new();
        match &value.op {
            Op::Store { addr, v, .. } => {
                let bits = self.bits(*v);
                let big_endian = bits > 8
                    && is_standard(bits)
                    && emit::big_endian_memory(self.summary.convention);
                if big_endian {
                    // Big-endian code stores the swap of the value; a store
                    // of anything else keeps the little-endian order.
                    match emit::whole_byte_swap(function, *v) {
                        Some(inner) => {
                            self.dereference(&mut line, id, bits, *addr);
                            line.text.push_str(" = ");
                            self.operand(&mut line, inner, TERNARY);
                        }
                        None => {
                            let name = format!("__store_le{bits}");
                            self.call_like(&mut line, id, &name, &[*addr, *v]);
                        }
                    }
                } else if is_standard(bits) || bits == 128 {
                    self.dereference(&mut line, id, bits, *addr);
                    line.text.push_str(" = ");
                    // A field keeps its declared type; a plain store is of
                    // the access's unsigned width.
                    let field = self
                        .types
                        .and_then(|types| types.field(*addr, bits))
                        .is_some();
                    let width =
                        matches!(bits, 32 | 64) || (self.inferred_types && matches!(bits, 8 | 16));
                    // The propagated-types layer: a slot or global of a
                    // library type or `const char *` is given its values
                    // as that type.
                    let named_type = self
                        .decls
                        .named_access(*addr, bits)
                        .and_then(|(index, _)| self.decls.named_types.get(&index))
                        .filter(|_| self.propagated_types);
                    // The cast-types layer: a slot or global declared an
                    // inferred pointer is given its values as that pointer.
                    let named_decl = self
                        .decls
                        .named_access(*addr, bits)
                        .and_then(|(index, _)| self.decls.named_decls.get(&index))
                        .filter(|_| self.cast_types);
                    let dest = if let Some(&decl) = named_decl {
                        match decl {
                            super::inferred_types::Decl::Struct(index) => {
                                Dest::StructPointer(index)
                            }
                            super::inferred_types::Decl::Pointer(width) => {
                                Dest::TypedPointer(width)
                            }
                            _ => Dest::Other,
                        }
                    } else if let Some(ty) = named_type {
                        if ty.ends_with('*') {
                            Dest::Pointer
                        } else {
                            Dest::Other
                        }
                    } else if let Some(pointee) = self.pointer_field(*addr, bits) {
                        // A field that points to a recovered structure.
                        Dest::StructPointer(pointee)
                    } else if self.readable_text && !field && width {
                        Dest::Unsigned(bits)
                    } else {
                        Dest::Other
                    };
                    // The use-types layer: a function's address given to a
                    // code-pointer slot is the function designator.
                    let code =
                        named_type.is_some_and(|ty| ty == super::inferred_types::CODE_POINTER_TYPE);
                    if !(code && self.code_designator(&mut line, *v)) {
                        self.give(&mut line, *v, dest, TERNARY, false);
                    }
                } else {
                    let name = format!("__store{bits}");
                    self.call_like(&mut line, id, &name, &[*addr, *v]);
                }
            }
            Op::Call(site) => {
                // The first result is the statement's value. A further
                // result of Go's register convention is written through its
                // address after the arguments, `&x1=v2`, as an effect's; any
                // other further result (`super::call_results`) is printed
                // after the call as `__result_<register>()`.
                let further = |bind: ValueId| {
                    matches!(
                        function.value(bind).op,
                        Op::CallResult {
                            loc: RetLoc::Live(_),
                            ..
                        }
                    )
                };
                let mut others: Vec<(ValueId, VarIx)> = results
                    .iter()
                    .copied()
                    .filter(|&(bind, _)| further(bind))
                    .collect();
                let go_results = site
                    .convention
                    .map_or(&[][..], super::ssa_build::go_further_result_registers);
                let (in_call, later): (Vec<_>, Vec<_>) =
                    others
                        .into_iter()
                        .partition(|&(bind, _)| match function.value(bind).op {
                            Op::CallResult {
                                loc: RetLoc::Live(register),
                                ..
                            } => go_results.contains(&function.var_name(register).as_str()),
                            _ => false,
                        });
                others = in_call;
                after.extend(later);
                // In the convention's result order.
                others.sort_by_key(|&(bind, _)| match function.value(bind).op {
                    Op::CallResult {
                        loc: RetLoc::Live(register),
                        ..
                    } => go_result_position(&function.var_name(register)),
                    _ => usize::MAX,
                });
                for &(bind, var) in &others {
                    // As for an effect's several results: a variable shared
                    // across blocks is declared after the header, not here.
                    if self.open_blocks.len() > 1 {
                        self.declare_at_top(var);
                    }
                    if !self.declared[var as usize] {
                        let mut declaration = Line::new(indent);
                        let source = function.value(bind);
                        self.var_write(&mut declaration, var, source.origin, source.basis);
                        declaration.text.push(';');
                        self.push(declaration);
                    }
                }
                if let Some(&(result, var)) = results.iter().find(|&&(bind, _)| !further(bind)) {
                    let source = function.value(result);
                    self.var_write(&mut line, var, source.origin, source.basis);
                    line.text.push_str(" = ");
                    // A pointer the inferred-types layer declares, from
                    // the integer the call returns.
                    if self.inferred()
                        && let Some(
                            decl @ (super::inferred_types::Decl::Pointer(_)
                            | super::inferred_types::Decl::Struct(_)),
                        ) = self.decls.var(var)
                    {
                        let spelling = self.decls.spelling(decl);
                        self.cast(&mut line, result, &spelling);
                    }
                }
                match self.calls.of_value(id) {
                    Some(call) => {
                        self.call_with(&mut line, call, value.origin, site.target, &others)
                    }
                    None => {
                        self.record_unrecovered_call_site(
                            &mut line,
                            value.origin,
                            site.target,
                            false,
                        );
                        self.token(
                            &mut line,
                            "__unrecovered_call()",
                            TokenKind::Unknown,
                            value.origin,
                            Basis::Unknown,
                        );
                    }
                }
            }
            Op::Aarch64DitWrite { value: argument } => {
                self.token(
                    &mut line,
                    "__aarch64_write_dit",
                    TokenKind::Intrinsic,
                    value.origin,
                    value.basis,
                );
                line.text.push('(');
                self.operand(&mut line, *argument, TERNARY + 1);
                line.text.push(')');
            }
            Op::OpaqueEffect { reason, memory } => {
                let reason = function
                    .symbols
                    .get(*reason as usize)
                    .map_or("", String::as_str)
                    .replace(['"', '\\', '\n', '\r'], " ");
                let text = format!(
                    "__opaque(\"{reason}\"{})",
                    if *memory { ", memory" } else { "" }
                );
                self.token(
                    &mut line,
                    &text,
                    TokenKind::Unknown,
                    value.origin,
                    Basis::Unknown,
                );
            }
            Op::Intrinsic { name, .. } => {
                let Some(IntrinsicDef::Effect { .. }) = function.intrinsics.get(*name as usize)
                else {
                    self.token(
                        &mut line,
                        "__invalid_intrinsic()",
                        TokenKind::Unknown,
                        value.origin,
                        Basis::Unknown,
                    );
                    line.text.push(';');
                    self.push(line);
                    return;
                };
                // One result is the value of the statement; several are
                // written through their addresses.
                if results.len() > 1 {
                    for &(bind, var) in &results {
                        if self.open_blocks.len() > 1 {
                            self.declare_at_top(var);
                        }
                        if !self.declared[var as usize] {
                            let mut declaration = Line::new(indent);
                            let source = function.value(bind);
                            self.var_write(&mut declaration, var, source.origin, source.basis);
                            declaration.text.push(';');
                            self.push(declaration);
                        }
                    }
                } else if let Some(&(bind, var)) = results.first() {
                    let source = function.value(bind);
                    self.var_write(&mut line, var, source.origin, source.basis);
                    line.text.push_str(" = ");
                }
                self.intrinsic_effect(&mut line, id, &results);
            }
            _ => self.token(
                &mut line,
                "__invalid_statement()",
                TokenKind::Unknown,
                value.origin,
                Basis::Unknown,
            ),
        }
        line.text.push(';');
        self.notes(&mut line, condense::NoteHost::Effect(id));
        self.push(line);
        for (bind, var) in after {
            let source = function.value(bind);
            let Op::CallResult {
                loc: RetLoc::Live(register),
                ..
            } = source.op
            else {
                continue;
            };
            let mut line = Line::new(indent);
            self.var_write(&mut line, var, source.origin, source.basis);
            line.text.push_str(" = ");
            let text = format!("__result_{}()", function.var_name(register));
            self.token(
                &mut line,
                &text,
                TokenKind::Intrinsic,
                source.origin,
                source.basis,
            );
            line.text.push(';');
            self.push(line);
        }
    }

    /// The function's last top-level node and its block, when it is a
    /// `return;` of a `void` function that nothing jumps to: the position
    /// of that exit. A label before it would be left before the brace.
    fn trailing_return(&self, nodes: &[Node]) -> Option<(usize, BlockId)> {
        if !matches!(self.summary.returns, Returns::Nothing) && self.void_return.is_none() {
            return None;
        }
        let at = nodes.len().checked_sub(1)?;
        let Node::Exit { block } = nodes[at] else {
            return None;
        };
        let Terminator::Return { target, values, .. } = &self.function.blocks[block as usize].term
        else {
            return None;
        };
        if emit::pac_lr_return_target(self.function, *target).is_some()
            || emit::returned(self.function, values).is_some()
        {
            return None;
        }
        // The node before it prints something that falls through into it,
        // or nothing at all.
        let before = nodes[..at].iter().rev().find(|node| match node {
            Node::Stmt(statement) => !self.silent(statement),
            Node::Label(label) => self.tree.label_used[*label as usize],
            _ => true,
        });
        match before {
            Some(Node::Label(_)) => None,
            _ => Some((at, block)),
        }
    }

    /// The closing brace of a function whose last statement is `return;`:
    /// it runs what waits for it and then returns, citing the return.
    fn closing_return(&mut self, block: BlockId) {
        let mut line = Line::new(0);
        if self.record {
            line.pieces.push(Piece::Exit { block });
        }
        let origin = self.end_origin(block);
        self.token(&mut line, "}", TokenKind::Keyword, origin, Basis::Assumed);
        self.push(line);
    }

    /// The reasons of the opaque effects that run without a line of their
    /// own (`condense::Plan::notes`), as comments citing them.
    fn notes(&mut self, line: &mut Line, host: condense::NoteHost) {
        let notes: Vec<ValueId> = self.condensed.notes_on(host).collect();
        for value in notes {
            let source = self.function.value(value);
            let Op::OpaqueEffect { reason, memory } = source.op else {
                continue;
            };
            let reason = self
                .function
                .symbols
                .get(reason as usize)
                .map_or("", String::as_str)
                .replace(['\n', '\r'], " ")
                .replace("*/", "* /");
            let text = format!(
                "/* opaque{}: {reason} */",
                if memory { " memory" } else { "" }
            );
            line.text.push(' ');
            self.token(
                line,
                &text,
                TokenKind::Unknown,
                source.origin,
                Basis::Unknown,
            );
        }
    }

    fn statement(&mut self, indent: usize, statement: &Stmt) {
        let mark = self.lines.len();
        self.statement_text(indent, statement);
        if self.record && !self.silent(statement) {
            let piece = Piece::Stmt {
                stmt: statement.clone(),
                prefix: false,
            };
            match self.runs.last_mut() {
                Some(run) if self.lines.len() > mark => run.push(piece),
                // Nothing was printed: the output limit.
                _ => {}
            }
        }
    }

    /// Queue a statement that prints nothing for the next line, when
    /// recording.
    fn hide(&mut self, statement: &Stmt) {
        if self.record {
            self.hidden.push(Piece::Stmt {
                stmt: statement.clone(),
                prefix: true,
            });
        }
    }

    fn statement_text(&mut self, indent: usize, statement: &Stmt) {
        let function = self.function;
        match statement {
            Stmt::MemJoin { .. } | Stmt::HiddenSave { .. } => self.hide(statement),
            Stmt::Assign { var, value } => {
                let source = function.value(*value);
                let mut line = Line::new(indent);
                self.var_write(&mut line, *var, source.origin, source.basis);
                line.text.push_str(" = ");
                let dest = self.var_dest(*var);
                self.give(&mut line, *value, dest, TERNARY, true);
                line.text.push(';');
                self.push(line);
            }
            Stmt::Copy { var, source } => {
                let value = function.value(*source);
                let mut line = Line::new(indent);
                self.var_write(&mut line, *var, value.origin, value.basis);
                line.text.push_str(" = ");
                let dest = self.var_dest(*var);
                self.give(&mut line, *source, dest, TERNARY, false);
                line.text.push(';');
                self.push(line);
            }
            Stmt::Move { dst, src } => {
                let mut line = Line::new(indent);
                self.declare_at_top(*src);
                self.var_write(&mut line, *dst, EMPTY_ORIGIN, Basis::Derived);
                line.text.push_str(" = ");
                self.named(*src);
                let name = self.var_name(*src);
                line.text.push_str(&name);
                line.text.push(';');
                self.push(line);
            }
            Stmt::Effect { value, .. } if self.condensed.is_quiet(*value) => self.hide(statement),
            Stmt::Effect { value, binds } => self.effect(indent, *value, binds),
        }
    }

    /// Whether a statement prints nothing.
    fn silent(&self, statement: &Stmt) -> bool {
        self.condensed.silent(statement)
    }

    fn exit(&mut self, indent: usize, block: BlockId, landings: &[BlockId]) {
        let mut line = Line::new(indent);
        self.exit_into(&mut line, block, landings, None);
        self.push(line);
    }

    /// The statement of a block's own terminator, appended to `line`. A
    /// returned value is printed as `returned` when one is given: the
    /// value a copy just before the return put into the returned variable.
    fn exit_into(
        &mut self,
        line: &mut Line,
        block: BlockId,
        landings: &[BlockId],
        returned: Option<Returned>,
    ) {
        let function = self.function;
        if self.record {
            line.pieces.push(Piece::Exit { block });
        }
        let origin = self.end_origin(block);
        let name = |printer: &Self, target: BlockId| {
            if landings.contains(&target) {
                printer.landing_name(block, target)
            } else {
                printer.label_name(target)
            }
        };
        match &function.blocks[block as usize].term {
            Terminator::Return { target, values, .. } => {
                let target = emit::pac_lr_return_target(function, *target);
                if let Some(target) = target {
                    // The symbolic transfer keeps the authenticated address
                    // separate from the function's data return value.
                    self.token(
                        line,
                        "__return_to",
                        TokenKind::Keyword,
                        origin,
                        Basis::Derived,
                    );
                    line.text.push('(');
                    self.operand(line, target, TERNARY + 1);
                } else {
                    self.token(line, "return", TokenKind::Keyword, origin, Basis::Assumed);
                }
                if let Some(value) = emit::returned(function, values)
                    && let Some(lane) = emit::float_returned_lane(function, values)
                {
                    // The floating-point register's value, under the type
                    // its writer's width gives.
                    let register =
                        emit::float_returned_register(function, values).unwrap_or_default();
                    line.text
                        .push_str(if target.is_some() { ", " } else { " " });
                    self.float_label(line, lane, &register, origin, None);
                    self.float_operand(line, value, lane, TOP);
                } else if let Some(value) = emit::returned(function, values) {
                    line.text
                        .push_str(if target.is_some() { ", " } else { " " });
                    // The exact-casts layer: a constant just put into the
                    // variable whose unsigned extension is returned is the
                    // constant, which C converts to the return type.
                    if self.exact_casts
                        && let Some(returned) = returned
                        && let Some(constant) = self.returned_constant(value, returned)
                    {
                        let source = match returned {
                            Returned::Operand(_, source) | Returned::Operation(_, source) => source,
                        };
                        self.cite(line, value);
                        if let Op::Ext { v: cut, .. } = function.value(value).op
                            && self.tree.var(cut).is_none()
                        {
                            self.cite(line, cut);
                        }
                        if let Op::Extract { v, .. } = function.value(source).op {
                            self.cite(line, source);
                            self.cite(line, v);
                        } else {
                            self.cite(line, source);
                        }
                        let shown = function.value(source);
                        self.token(
                            line,
                            &literal(constant),
                            TokenKind::Literal,
                            shown.origin,
                            shown.basis,
                        );
                    } else {
                        match returned {
                            Some(returned) if self.tree.var(value) != Some(returned.var()) => {
                                // The returned expression reads the variable.
                                self.substitute = Some(returned);
                                self.operand(line, value, TOP);
                                self.substitute = None;
                            }
                            Some(Returned::Operand(_, source)) => {
                                self.give(line, source, self.return_dest, TOP, false)
                            }
                            Some(Returned::Operation(_, source)) => {
                                self.give(line, source, self.return_dest, TOP, true)
                            }
                            None => self.give(line, value, self.return_dest, TOP, false),
                        }
                    }
                }
                if target.is_some() {
                    line.text.push(')');
                }
                line.text.push(';');
            }
            Terminator::TailCall { site, .. } => {
                // In a `void` function (readable-declarations layer) the
                // call is a statement and `return;` follows it.
                let statement = self.void_tail_calls;
                if !statement {
                    self.token(line, "return", TokenKind::Keyword, origin, Basis::Assumed);
                    line.text.push(' ');
                }
                match self.calls.of_block(block) {
                    // A call through a pointer is bracketed whole, so that
                    // `return` is never read as applied to the pointer.
                    Some(call)
                        if call.name.is_none()
                            && matches!(site.target, Target::Indirect { .. }) =>
                    {
                        line.text.push('(');
                        self.call(line, call, origin, site.target);
                        line.text.push(')');
                    }
                    Some(call) => self.call(line, call, origin, site.target),
                    None => {
                        self.record_unrecovered_call_site(line, origin, site.target, true);
                        line.text.push_str("__unrecovered_call()");
                    }
                }
                if statement {
                    line.text.push_str("; ");
                    self.token(line, "return", TokenKind::Keyword, origin, Basis::Assumed);
                }
                line.text.push_str(if self.thunk_note {
                    "; /* tail call: thunk; every register, floating-point included, passes through unchanged */"
                } else {
                    "; /* tail call */"
                });
            }
            Terminator::IndirectJump {
                target, targets, ..
            } => {
                self.token(
                    line,
                    "__jump_indirect",
                    TokenKind::Unknown,
                    origin,
                    Basis::Unknown,
                );
                line.text.push('(');
                self.operand(line, *target, TOP);
                line.text.push_str(");");
                if !targets.is_empty() {
                    let mut sorted = targets.clone();
                    sorted.sort_unstable();
                    sorted.dedup();
                    let names: Vec<String> =
                        sorted.iter().map(|&target| name(self, target)).collect();
                    let _ = write!(line.text, " /* inferred: {} */", names.join(", "));
                }
            }
            Terminator::Unrecovered {
                target: Some(target),
                targets,
                ..
            } if targets.is_empty() && {
                let info = &self.function.blocks[block as usize];
                (info.first_insn + info.insn_count)
                    .checked_sub(1)
                    .and_then(|last| self.function.insns.get(last as usize))
                    .is_some_and(|insn| self.function.fragment_exits.contains(&insn.address))
            } =>
            {
                // A compiler-split part continuing in the function it
                // belongs to, in that function's frame.
                let text = format!("__continue_in_parent(0x{target:x})");
                self.token(line, &text, TokenKind::Keyword, origin, Basis::Derived);
                line.text.push(';');
                self.notes(line, condense::NoteHost::Exit(block));
            }
            // The use-types layer: `int 0x2c`, Windows' assertion trap,
            // under the name of the MSVC intrinsic that emits it. What runs
            // after it is still not recovered, and the replay stops there.
            Terminator::Unrecovered {
                target: None,
                targets,
                ..
            } if targets.is_empty() && self.use_types && self.ends_in_int2c(block) => {
                self.token(line, "__int2c", TokenKind::Unknown, origin, Basis::Unknown);
                line.text.push_str("();");
                self.notes(line, condense::NoteHost::Exit(block));
            }
            Terminator::Unrecovered {
                target, targets, ..
            } => {
                let text = match target {
                    Some(target) => format!("__jump_unrecovered(0x{target:x})"),
                    None => {
                        let mut sorted = targets.clone();
                        sorted.sort_unstable();
                        sorted.dedup();
                        let names: Vec<String> =
                            sorted.iter().map(|&target| name(self, target)).collect();
                        format!("__unknown_continuation({})", names.join(", "))
                    }
                };
                self.token(line, &text, TokenKind::Unknown, origin, Basis::Unknown);
                line.text.push(';');
                self.notes(line, condense::NoteHost::Exit(block));
            }
            Terminator::NoReturn if self.precise_noreturn && self.ends_in_call(block) => {
                self.token(
                    line,
                    "__no_fallthrough",
                    TokenKind::Keyword,
                    EMPTY_ORIGIN,
                    Basis::Derived,
                );
                line.text.push_str("(); /* inferred after call */");
            }
            Terminator::NoReturn if self.ends_in_r5900_exit(block) => {
                line.text.push_str("/* does not return */");
            }
            Terminator::NoReturn => {
                self.token(line, "__trap", TokenKind::Keyword, origin, Basis::Derived);
                line.text.push_str("();");
            }
            Terminator::Switch { sel, cases, .. } => {
                self.token(line, "__switch", TokenKind::Unknown, origin, Basis::Unknown);
                line.text.push('(');
                self.operand(line, *sel, TOP);
                let _ = write!(line.text, "); /* {} cases */", cases.len());
            }
            Terminator::Jump(_) | Terminator::Branch { .. } => {
                self.token(
                    line,
                    "__invalid_exit()",
                    TokenKind::Unknown,
                    origin,
                    Basis::Unknown,
                );
                line.text.push(';');
            }
        }
    }

    fn keyword_line(&mut self, indent: usize, keyword: &str, block: BlockId, rest: &str) {
        let origin = self.end_origin(block);
        let mut line = Line::new(indent);
        self.token(
            &mut line,
            keyword,
            TokenKind::Keyword,
            origin,
            Basis::Derived,
        );
        line.text.push_str(rest);
        self.push(line);
    }

    fn label(&mut self, indent: usize, name: &str) {
        let mut line = Line::new(indent.saturating_sub(1));
        self.token(
            &mut line,
            name,
            TokenKind::Label,
            EMPTY_ORIGIN,
            Basis::Derived,
        );
        line.text.push(':');
        self.push(line);
    }

    /// The nodes of a list that print something: labels only where a jump
    /// names them.
    fn shown<'n>(&self, nodes: &'n [Node]) -> Vec<&'n Node> {
        nodes
            .iter()
            .filter(|node| match node {
                Node::Label(block) => self.tree.label_used[*block as usize],
                Node::Stmt(statement) => !self.silent(statement),
                _ => true,
            })
            .collect()
    }

    /// Whether control never runs past the end of a node list.
    fn ends_explicitly(&self, nodes: &[Node]) -> bool {
        match self.shown(nodes).last() {
            Some(
                Node::Exit { .. } | Node::Break { .. } | Node::Continue { .. } | Node::Goto { .. },
            ) => true,
            Some(Node::If { then_, else_, .. }) => {
                self.ends_explicitly(then_) && self.ends_explicitly(else_)
            }
            Some(Node::Loop { body, .. }) => !contains_break(body),
            _ => false,
        }
    }

    /// The value printed in place of a returned variable when the copy at
    /// `index` only feeds the return that follows it: `v = x; return v;`
    /// prints as `return x;`. Nothing but statements that print nothing
    /// may stand between the two, and in particular no label.
    fn returned_copy(&self, nodes: &[Node], index: usize) -> Option<(Returned, usize)> {
        let (var, returned) = match nodes.get(index)? {
            Node::Stmt(Stmt::Copy { var, source }) => (*var, Returned::Operand(*var, *source)),
            Node::Stmt(Stmt::Assign { var, value }) => (*var, Returned::Operation(*var, *value)),
            _ => return None,
        };
        let mut next = index + 1;
        // A label no jump names prints nothing, and nothing enters there.
        loop {
            match nodes.get(next) {
                Some(Node::Stmt(statement)) if self.silent(statement) => next += 1,
                Some(Node::Label(label)) if !self.tree.label_used[*label as usize] => next += 1,
                _ => break,
            }
        }
        let Node::Exit { block } = nodes.get(next)? else {
            return None;
        };
        let Terminator::Return { target, values, .. } = &self.function.blocks[*block as usize].term
        else {
            return None;
        };
        if emit::pac_lr_return_target(self.function, *target).is_some() {
            return None;
        }
        let value = emit::returned(self.function, values)?;
        // A floating-point return prints its lane, not the copied value.
        if emit::float_returned(self.function, values).is_some() {
            return None;
        }
        (self.tree.var(value) == Some(var) || self.reads(value, var, 0) == 1)
            .then_some((returned, next))
    }

    /// How many times the printed expression of `id` reads `var`.
    fn reads(&self, id: ValueId, var: VarIx, depth: usize) -> usize {
        if self.tree.var(id) == Some(var) {
            return 1;
        }
        if depth > 32 || !self.is_inline(id) {
            return 0;
        }
        let mut operands = Vec::new();
        emit::printed_operands(self.function, self.calls, id, &mut operands);
        operands
            .iter()
            .map(|&operand| self.reads(operand, var, depth + 1))
            .sum()
    }

    /// Whether two arms print the same statements, so that one `if` can
    /// stand for both. Under the use-types layer an arm may hold `if`s,
    /// the same tests of the same blocks with the same arms (`same_nodes`).
    fn same_arm(&self, a: &[Node], b: &[Node]) -> bool {
        let (a, b) = (self.shown(a), self.shown(b));
        a.len() == b.len()
            && a.iter().zip(&b).all(|(x, y)| match (x, y) {
                (Node::Exit { block: p }, Node::Exit { block: q }) => p == q,
                (Node::Break { .. }, Node::Break { .. })
                | (Node::Continue { .. }, Node::Continue { .. }) => true,
                (Node::Goto { target: p, .. }, Node::Goto { target: q, .. }) => p == q,
                (
                    Node::Stmt(Stmt::Copy { var: p, source: x }),
                    Node::Stmt(Stmt::Copy { var: q, source: y }),
                ) => p == q && self.same_operand(*x, *y),
                (
                    Node::Stmt(Stmt::Assign { var: p, value: x }),
                    Node::Stmt(Stmt::Assign { var: q, value: y }),
                ) => p == q && x == y,
                (
                    Node::Stmt(Stmt::Effect { value: x, .. }),
                    Node::Stmt(Stmt::Effect { value: y, .. }),
                ) => x == y,
                (Node::If { .. }, Node::If { .. }) if self.use_types => {
                    self.same_nodes(std::slice::from_ref(x), std::slice::from_ref(y))
                }
                _ => false,
            })
    }

    /// Whether two node lists are copies of one another: the same
    /// statements of the same blocks, with edge copies of the same values.
    fn same_nodes(&self, a: &[Node], b: &[Node]) -> bool {
        let (a, b) = (self.shown(a), self.shown(b));
        a.len() == b.len()
            && a.iter().zip(&b).all(|(x, y)| match (x, y) {
                (
                    Node::Stmt(Stmt::Copy { var: p, source: x }),
                    Node::Stmt(Stmt::Copy { var: q, source: y }),
                ) => p == q && self.same_operand(*x, *y),
                (
                    Node::If {
                        block: p,
                        cond: c,
                        then_: t,
                        else_: e,
                    },
                    Node::If {
                        block: q,
                        cond: d,
                        then_: u,
                        else_: f,
                    },
                ) => p == q && c == d && self.same_nodes(t, u) && self.same_nodes(e, f),
                (x, y) => x == y,
            })
    }

    /// Whether two operands print as the same text and mean the same.
    fn same_operand(&self, a: ValueId, b: ValueId) -> bool {
        if a == b {
            return true;
        }
        let (x, y) = (self.function.value(a), self.function.value(b));
        if x.bits != y.bits || self.tree.var(a).is_some() || self.tree.var(b).is_some() {
            return self.tree.var(a).is_some() && self.tree.var(a) == self.tree.var(b);
        }
        match (&x.op, &y.op) {
            (Op::Const(p), Op::Const(q)) => p.get() & mask(x.bits) == q.get() & mask(y.bits),
            (Op::LiveIn(p), Op::LiveIn(q)) => p == q,
            _ => false,
        }
    }

    /// An arm that is one statement leaving the construct: printed on the
    /// line of its `if`. Returns the exit's block and the substituted
    /// returned value, or the jump node.
    fn one_line_jump<'n>(&self, nodes: &'n [Node]) -> Option<(&'n Node, Option<Returned>)> {
        let shown = self.shown(nodes);
        let jump = |node: &Node| match node {
            Node::Exit { block } => matches!(
                self.function.blocks[*block as usize].term,
                Terminator::Return { .. } | Terminator::NoReturn | Terminator::Unrecovered { .. }
            ),
            Node::Break { .. } | Node::Continue { .. } | Node::Goto { .. } => true,
            _ => false,
        };
        match shown[..] {
            [node] if jump(node) => Some((node, None)),
            [
                Node::Stmt(Stmt::Copy { .. } | Stmt::Assign { .. }),
                node @ Node::Exit { .. },
            ] if jump(node) => {
                let index = nodes.iter().position(|candidate| {
                    matches!(
                        candidate,
                        Node::Stmt(Stmt::Copy { .. } | Stmt::Assign { .. })
                    )
                })?;
                let (source, _) = self.returned_copy(nodes, index)?;
                Some((node, Some(source)))
            }
            _ => None,
        }
    }

    /// Append a jump statement to `line`.
    fn jump_into(&mut self, line: &mut Line, node: &Node, returned: Option<Returned>) {
        match node {
            Node::Exit { block } => self.exit_into(line, *block, &[], returned),
            Node::Break { block } | Node::Continue { block } => {
                let keyword = if matches!(node, Node::Break { .. }) {
                    "break"
                } else {
                    "continue"
                };
                let origin = self.end_origin(*block);
                self.token(line, keyword, TokenKind::Keyword, origin, Basis::Derived);
                line.text.push(';');
            }
            Node::Goto { block, target } => {
                let origin = self.end_origin(*block);
                self.token(line, "goto", TokenKind::Keyword, origin, Basis::Derived);
                let _ = write!(line.text, " {};", self.label_name(*target));
            }
            _ => {}
        }
    }

    /// `if (cond) {` with the arms. Nested `if`s without `else` print as
    /// one `&&` condition, an `else if` chain stays flat, an `else` after
    /// an arm that never falls through prints after the `if`, and an arm
    /// that is one jump prints on the `if` line.
    fn if_(&mut self, indent: usize, block: BlockId, cond: Cond, then_: &[Node], else_: &[Node]) {
        self.if_chain(
            indent,
            &[(block, cond)],
            vec![Vec::new()],
            "&&",
            then_,
            else_,
        );
    }

    /// `pre` holds, for each condition, what runs without printing just
    /// before it is tested: what stood between it and the test before.
    fn if_chain(
        &mut self,
        indent: usize,
        conds: &[(BlockId, Cond)],
        mut pre: Vec<Vec<Stmt>>,
        joiner: &str,
        then_: &[Node],
        else_: &[Node],
    ) {
        let mut conds: Vec<(BlockId, Cond)> = conds.to_vec();
        let (mut then_, mut else_) = (then_, else_);
        let mut joiner = joiner;
        // `if (a) { if (b) X else Y } else Y` is `if (a && b) X else Y`,
        // and `if (a) X else { if (b) X else Y }` is `if (a || b) X else
        // Y`: the copies of an arm print once.
        loop {
            let (inner_then, inner_else) = (self.shown(then_), self.shown(else_));
            if joiner == "&&"
                && let [
                    Node::If {
                        block,
                        cond,
                        then_: inner,
                        else_: other,
                    },
                ] = inner_then[..]
                && self.same_nodes(other, else_)
            {
                // The inner `else` prints once, as the outer one.
                let (before, after) = split_hidden(&self.condensed, then_);
                self.orphan(other);
                self.orphan(after);
                pre.push(before);
                conds.push((*block, *cond));
                then_ = inner;
                continue;
            }
            if (joiner == "||" || conds.len() == 1)
                && let [
                    Node::If {
                        block,
                        cond,
                        then_: other,
                        else_: inner,
                    },
                ] = inner_else[..]
                && self.same_nodes(other, then_)
            {
                let (before, after) = split_hidden(&self.condensed, else_);
                self.orphan(other);
                self.orphan(after);
                pre.push(before);
                joiner = "||";
                conds.push((*block, *cond));
                else_ = inner;
                continue;
            }
            break;
        }
        // `if (c) X else Y` where only Y never falls through prints as
        // `if (!c) Y` followed by X.
        if let [(block, cond)] = conds[..]
            && !self.shown(else_).is_empty()
            && !self.ends_explicitly(then_)
            && self.ends_explicitly(else_)
        {
            conds[0] = (
                block,
                Cond {
                    value: cond.value,
                    negate: !cond.negate,
                },
            );
            (then_, else_) = (else_, then_);
        } else if let [(block, cond)] = conds[..]
            && self.ends_explicitly(then_)
            && self.ends_explicitly(else_)
            && self.one_line_jump(then_).is_none()
            && self.one_line_jump(else_).is_some()
        {
            // Both arms leave and only Y is one jump: `if (c) X else Y`
            // prints as `if (!c) Y` followed by X, one brace fewer.
            conds[0] = (
                block,
                Cond {
                    value: cond.value,
                    negate: !cond.negate,
                },
            );
            (then_, else_) = (else_, then_);
        }
        let origin = self.end_origin(conds[0].0);
        let mut line = Line::new(indent);
        // What waits for a line runs before the test, not inside its arm.
        line.pieces = std::mem::take(&mut self.hidden);
        self.token(&mut line, "if", TokenKind::Keyword, origin, Basis::Derived);
        line.text.push_str(" (");
        self.conditions(&mut line, &conds, &pre, joiner);
        line.text.push(')');
        let flatten = self.ends_explicitly(then_);
        if (flatten || self.shown(else_).is_empty())
            && let Some((jump, returned)) = self.one_line_jump(then_)
        {
            line.text.push(' ');
            if self.record {
                // What the arm runs before its jump: statements that print
                // nothing, and the copy a returned value stands for.
                for node in then_ {
                    if let Node::Stmt(statement) = node
                        && (self.silent(statement)
                            || returned.is_some_and(|returned| {
                                matches!(statement,
                                    Stmt::Copy { var, .. } | Stmt::Assign { var, .. }
                                        if *var == returned.var())
                            }))
                    {
                        line.pieces.push(Piece::Stmt {
                            stmt: statement.clone(),
                            prefix: false,
                        });
                    }
                }
            }
            self.jump_into(&mut line, jump, returned);
            self.push(line);
            self.nodes(else_, indent);
            return;
        }
        if self.shown(else_).is_empty()
            && let [Node::Stmt(statement)] = self.shown(then_)[..]
            && self.declares_nothing(statement)
        {
            // One statement that declares nothing: on the `if` line.
            let mark = self.lines.len();
            // The arm is a block of its own for what it names.
            let number = self.block_open.len() as u32;
            self.block_open.push(true);
            self.open_blocks.push(number);
            self.statement(indent + 1, statement);
            self.open_blocks.pop();
            self.block_open[number as usize] = false;
            if self.lines.len() == mark + 1 {
                let body = self.lines.pop().expect("the statement line");
                if self.record {
                    // The arm's statements in their order: those that print
                    // nothing, and the one on the line.
                    let mut run = self.runs.pop().unwrap_or_default();
                    for node in then_ {
                        match node {
                            Node::Stmt(hidden) if self.silent(hidden) => {
                                line.pieces.push(Piece::Stmt {
                                    stmt: hidden.clone(),
                                    prefix: false,
                                });
                            }
                            Node::Stmt(shown) if shown == statement => {
                                line.pieces.append(&mut run);
                            }
                            _ => {}
                        }
                    }
                    line.pieces.append(&mut run);
                }
                let skip = (indent + 1) * 4;
                line.text.push(' ');
                let offset = line.text.len() as u32 - skip as u32;
                line.text.push_str(body.text.get(skip..).unwrap_or(""));
                for mut token in body.tokens {
                    token.start = token.start.saturating_add(offset);
                    line.tokens.push(token);
                }
                for site in body.call_sites {
                    line.add_call_site(site);
                }
                self.push(line);
            } else {
                // The output limit: whatever was printed stays braced.
                line.text.push_str(" {");
                self.push(line);
                if let Some(head) = self.lines.pop() {
                    self.lines.insert(mark, head);
                    if self.record
                        && let Some(run) = self.runs.pop()
                    {
                        self.runs.insert(mark, run);
                    }
                }
                self.plain(indent, "}");
            }
            return;
        }
        line.text.push_str(" {");
        self.push(line);
        self.block(then_, indent + 1);
        let shown = self.shown(else_);
        if shown.is_empty() {
            self.plain(indent, "}");
            return;
        }
        if flatten {
            // The `then` arm never falls through: what the `else` holds
            // follows the `if`.
            self.plain(indent, "}");
            self.nodes(else_, indent);
            return;
        }
        // An else arm that is exactly one `if` continues the chain, unless
        // that `if` prints as a joined condition of its own.
        if let [
            Node::If {
                block,
                cond,
                then_,
                else_: inner_else,
            },
        ] = shown[..]
            && !self.joins_second_test(then_, inner_else)
        {
            let origin = self.end_origin(*block);
            let mut line = Line::new(indent);
            self.else_hidden(&mut line, else_);
            line.text.push_str("} else ");
            self.token(&mut line, "if", TokenKind::Keyword, origin, Basis::Derived);
            // Print the rest of the chain as an `if` of its own whose first
            // line is this one.
            self.else_if(indent, line, *block, *cond, then_, inner_else);
            return;
        }
        self.plain(indent, "} else {");
        self.block(else_, indent + 1);
        self.plain(indent, "}");
    }

    /// Whether printing a statement declares no variable: each variable it
    /// writes is already declared.
    fn declares_nothing(&self, statement: &Stmt) -> bool {
        // A variable shared by several blocks is declared after the header
        // when a nested block names it first.
        let declared = |var: VarIx| {
            let slot = var as usize;
            self.declared[slot] || self.tree.vars[slot].web || self.hoisted[slot]
        };
        match statement {
            Stmt::Assign { var, .. } | Stmt::Copy { var, .. } => declared(*var),
            Stmt::Move { dst, .. } => declared(*dst),
            Stmt::Effect { value, binds } => {
                !self.condensed.folds(*value)
                    && binds
                        .iter()
                        .filter_map(|&bind| self.tree.var(bind))
                        .all(declared)
            }
            Stmt::MemJoin { .. } | Stmt::HiddenSave { .. } => false,
        }
    }

    /// The `if` of an `else if`, whose line starts with `} else if`.
    fn else_if(
        &mut self,
        indent: usize,
        mut line: Line,
        block: BlockId,
        cond: Cond,
        then_: &[Node],
        else_: &[Node],
    ) {
        line.text.push_str(" (");
        self.conditions(&mut line, &[(block, cond)], &[], "&&");
        line.text.push_str(") {");
        self.push(line);
        self.block(then_, indent + 1);
        let shown = self.shown(else_);
        if shown.is_empty() {
            self.plain(indent, "}");
            return;
        }
        if let [
            Node::If {
                block,
                cond,
                then_,
                else_: inner_else,
            },
        ] = shown[..]
            && !self.joins_second_test(then_, inner_else)
        {
            let origin = self.end_origin(*block);
            let mut line = Line::new(indent);
            self.else_hidden(&mut line, else_);
            line.text.push_str("} else ");
            self.token(&mut line, "if", TokenKind::Keyword, origin, Basis::Derived);
            self.else_if(indent, line, *block, *cond, then_, inner_else);
            return;
        }
        self.plain(indent, "} else {");
        self.block(else_, indent + 1);
        self.plain(indent, "}");
    }

    /// Whether `if (a) then_ else else_` prints as `if (a || b)`: the else
    /// arm is one `if` whose own `then` arm is a copy of `then_`.
    fn joins_second_test(&self, then_: &[Node], else_: &[Node]) -> bool {
        matches!(
            self.shown(else_)[..],
            [Node::If { then_: other, .. }] if self.same_nodes(other, then_)
        )
    }

    /// Count the statements at the top of `nodes` that print nothing and
    /// that no recorded line runs: memory joins apart from stores.
    fn orphan(&mut self, nodes: &[Node]) {
        for node in nodes {
            match node {
                // The arms of an `if` of an arm printed once for two tests
                // (`same_arm`, use-types layer) run on no line either.
                Node::If { then_, else_, .. } if self.use_types => {
                    self.orphan(then_);
                    self.orphan(else_);
                }
                Node::Stmt(Stmt::MemJoin { .. }) => self.orphan_joins += 1,
                Node::Stmt(Stmt::HiddenSave { .. }) => self.orphans += 1,
                Node::Stmt(statement) if self.silent(statement) => self.orphans += 1,
                _ => {}
            }
        }
    }

    /// What an `else` arm that prints as `else if` runs before its test
    /// without printing anything, recorded on the line of the test.
    fn else_hidden(&mut self, line: &mut Line, else_: &[Node]) {
        if !self.record {
            return;
        }
        let (before, after) = split_hidden(&self.condensed, else_);
        for statement in before {
            line.pieces.push(Piece::Stmt {
                stmt: statement,
                prefix: false,
            });
        }
        // Statements after the `if` in the arm run on no line.
        self.orphan(after);
    }

    fn nodes(&mut self, nodes: &[Node], indent: usize) {
        let mut index = 0;
        // A folded call's result, with the node that must read it.
        let mut waiting: Vec<(usize, VarIx)> = Vec::new();
        while index < nodes.len() {
            self.check_folded(&mut waiting, index);
            if self.limited {
                return;
            }
            let node = &nodes[index];
            index += 1;
            match node {
                Node::Stmt(Stmt::Effect { value, binds }) if self.condensed.folds(*value) => {
                    // `v = f(); g(v);` is `g(f());`: the call runs on the
                    // line of its reader, before it.
                    let reader = (index..nodes.len()).find(|&at| match &nodes[at] {
                        Node::Stmt(statement) => !self.silent(statement),
                        Node::Label(block) => self.tree.label_used[*block as usize],
                        _ => true,
                    });
                    let bound = binds
                        .iter()
                        .find_map(|&bind| self.tree.var(bind).map(|var| (bind, var)));
                    match (reader, bound) {
                        (Some(reader), Some((bind, var))) => {
                            // A call folded into this one is printed where
                            // this one is: `h(g(f()))`.
                            for entry in waiting.iter_mut() {
                                if entry.0 == index - 1 {
                                    entry.0 = reader;
                                }
                            }
                            if self.record {
                                self.hidden.push(Piece::Stmt {
                                    stmt: Stmt::Effect {
                                        value: *value,
                                        binds: binds.clone(),
                                    },
                                    prefix: false,
                                });
                            }
                            self.folded.push((var, *value, bind));
                            waiting.push((reader, var));
                        }
                        _ => {
                            self.fold_failed = true;
                            if let Node::Stmt(statement) = node {
                                self.statement(indent, statement);
                            }
                        }
                    }
                }
                Node::Stmt(statement) => {
                    if let Some(end) = self.store_chain(nodes, index - 1) {
                        // `*a = 0; *b = 0;` is `*a = *b = 0;`.
                        self.chained_stores(indent, &nodes[index - 1..end]);
                        index = end;
                    } else if let Some((source, exit)) = self.returned_copy(nodes, index - 1)
                        && let Node::Exit { block } = &nodes[exit]
                    {
                        // `v = x; return v;` is `return x;`. The copy still
                        // runs on the line of the return.
                        if self.record {
                            self.hidden.push(Piece::Stmt {
                                stmt: statement.clone(),
                                prefix: false,
                            });
                        }
                        for skipped in &nodes[index..exit] {
                            if let Node::Stmt(statement) = skipped {
                                self.statement(indent, statement);
                            }
                        }
                        let mut line = Line::new(indent);
                        self.exit_into(&mut line, *block, &[], Some(source));
                        self.push(line);
                        index = exit + 1;
                    } else {
                        self.statement(indent, statement);
                    }
                }
                Node::Label(block) => {
                    if self.tree.label_used[*block as usize] {
                        let name = self.label_name(*block);
                        self.label(indent, &name);
                    }
                }
                Node::Landing { block, target } => {
                    let name = self.landing_name(*block, *target);
                    self.label(indent, &name);
                }
                Node::If {
                    block,
                    cond,
                    then_,
                    else_,
                } => {
                    // `if (a) X; if (b) X;` where X never falls through is
                    // `if (a || b) X;`.
                    let mut conds = vec![(*block, *cond)];
                    let mut pre = vec![Vec::new()];
                    let mut last_else: &[Node] = else_;
                    if self.shown(else_).is_empty() && self.ends_explicitly(then_) {
                        let mut next = index;
                        // What prints nothing between two tests runs just
                        // before the second.
                        let mut between = Vec::new();
                        loop {
                            while let Some(Node::Stmt(hidden)) = nodes.get(next)
                                && self.silent(hidden)
                            {
                                next += 1;
                                between.push(hidden.clone());
                            }
                            match nodes.get(next) {
                                Some(Node::Label(label))
                                    if !self.tree.label_used[*label as usize] =>
                                {
                                    next += 1;
                                }
                                Some(Node::If {
                                    block: other,
                                    cond: other_cond,
                                    then_: other_then,
                                    else_: other_else,
                                }) if self.same_arm(then_, other_then) => {
                                    // The second arm prints as the first;
                                    // what it runs without printing runs
                                    // on no line.
                                    self.orphan(other_then);
                                    pre.push(std::mem::take(&mut between));
                                    conds.push((*other, *other_cond));
                                    last_else = other_else;
                                    next += 1;
                                    index = next;
                                    if !self.shown(other_else).is_empty() {
                                        break;
                                    }
                                }
                                _ => break,
                            }
                        }
                    }
                    if conds.len() > 1 {
                        self.if_chain(indent, &conds, pre, "||", then_, last_else);
                    } else {
                        self.if_(indent, *block, *cond, then_, else_);
                    }
                }
                Node::While {
                    header,
                    prelude,
                    cond,
                    body,
                } => {
                    let (waiting, mark) = (self.hidden.len(), self.lines.len());
                    self.nodes(prelude, indent);
                    if self.record {
                        // What the prelude runs without printing is part of
                        // each test; what waited before the loop runs once.
                        let start = if self.lines.len() > mark { 0 } else { waiting };
                        for piece in &mut self.hidden[start.min(waiting)..] {
                            if let Piece::Stmt { stmt, .. } = piece {
                                *piece = Piece::Head { stmt: stmt.clone() };
                            }
                        }
                    }
                    let origin = self.end_origin(*header);
                    let mut line = Line::new(indent);
                    self.token(
                        &mut line,
                        "while",
                        TokenKind::Keyword,
                        origin,
                        Basis::Derived,
                    );
                    line.text.push_str(" (");
                    self.condition(&mut line, *cond);
                    line.text.push_str(") {");
                    self.push(line);
                    self.block(body, indent + 1);
                    self.plain(indent, "}");
                }
                Node::DoWhile { latch, body, cond } => {
                    self.plain(indent, "do {");
                    self.block(body, indent + 1);
                    let origin = self.end_origin(*latch);
                    let mut line = Line::new(indent);
                    line.text.push_str("} ");
                    self.token(
                        &mut line,
                        "while",
                        TokenKind::Keyword,
                        origin,
                        Basis::Derived,
                    );
                    line.text.push_str(" (");
                    self.condition(&mut line, *cond);
                    line.text.push_str(");");
                    self.push(line);
                }
                Node::Loop { body, .. } => {
                    self.plain(indent, "while (true) {");
                    self.block(body, indent + 1);
                    self.plain(indent, "}");
                }
                Node::Switch {
                    block,
                    sel,
                    cases,
                    default,
                } => self.switch(indent, *block, *sel, cases, default.as_deref()),
                Node::Break { block } => self.keyword_line(indent, "break", *block, ";"),
                Node::Continue { block } => self.keyword_line(indent, "continue", *block, ";"),
                Node::Goto { block, target } => {
                    let rest = format!(" {};", self.label_name(*target));
                    self.keyword_line(indent, "goto", *block, &rest);
                }
                Node::Exit { block } => {
                    // The landings of this exit follow it directly.
                    let mut landings = Vec::new();
                    for later in &nodes[index..] {
                        match later {
                            Node::Landing {
                                block: from,
                                target,
                            } if from == block => landings.push(*target),
                            Node::Stmt(_) | Node::Goto { .. } => {}
                            _ => break,
                        }
                    }
                    self.exit(indent, *block, &landings);
                }
            }
        }
        self.check_folded(&mut waiting, usize::MAX);
    }

    /// The base and constant offset of an address: `base + c`, `base - c`,
    /// or the address itself at offset zero.
    fn base_offset(&self, addr: ValueId) -> (ValueId, i128) {
        let value = self.function.value(addr);
        let signed = |c: ValueId| {
            self.constant(c).map(|constant| {
                let bits = self.bits(c);
                if bits >= 128 {
                    constant as i128
                } else if constant >> (bits - 1) & 1 == 1 {
                    constant as i128 - (1i128 << bits)
                } else {
                    constant as i128
                }
            })
        };
        match value.op {
            Op::Bin(BinaryOp::Add, a, b) if self.tree.var(addr).is_none() => match signed(b) {
                Some(offset) => (a, offset),
                None => match signed(a) {
                    Some(offset) => (b, offset),
                    None => (addr, 0),
                },
            },
            Op::Bin(BinaryOp::Subtract, a, b) if self.tree.var(addr).is_none() => match signed(b) {
                Some(offset) => (a, -offset),
                None => (addr, 0),
            },
            _ => (addr, 0),
        }
    }

    /// Whether two bases print as the same name and hold the same value.
    fn same_base(&self, a: ValueId, b: ValueId) -> bool {
        if a == b {
            return true;
        }
        match (self.tree.var(a), self.tree.var(b)) {
            (Some(x), Some(y)) => x == y && !self.tree.vars[x as usize].web,
            (None, None) => matches!(
                (&self.function.value(a).op, &self.function.value(b).op),
                (Op::LiveIn(p), Op::LiveIn(q)) if p == q
            ),
            _ => false,
        }
    }

    /// A run of two or more stores, from `start`, of one value at one
    /// width to bytes that do not overlap, at constant offsets from one
    /// base that cannot change in between: printed as one chained
    /// assignment. C does not order the stores of `a = b = v`; with
    /// disjoint bytes the order does not matter. Returns the end of the run.
    fn store_chain(&self, nodes: &[Node], start: usize) -> Option<usize> {
        let store = |node: &Node| match node {
            Node::Stmt(Stmt::Effect { value, .. }) if !self.condensed.is_quiet(*value) => {
                match self.function.value(*value).op {
                    Op::Store { addr, v, .. } => {
                        let bits = self.bits(v);
                        (is_standard(bits) || bits == 128).then_some((addr, v, bits))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        let (addr, first, bits) = store(nodes.get(start)?)?;
        // A field that points to a recovered structure is given its value
        // on its own line (`effect`).
        if self.pointer_field(addr, bits).is_some() {
            return None;
        }
        // The value is evaluated once: a variable, a constant or an entry
        // value, nothing that reads memory.
        let simple = |v: ValueId| self.tree.var(v).is_some() || self.function.value(v).op.is_leaf();
        if !simple(first) {
            return None;
        }
        let same_value = |v: ValueId| {
            v == first
                || match (self.tree.var(v), self.tree.var(first)) {
                    (Some(x), Some(y)) => x == y,
                    (None, None) => {
                        self.bits(v) == self.bits(first)
                            && self.constant(v).is_some()
                            && self.constant(v) == self.constant(first)
                    }
                    _ => false,
                }
        };
        let bytes = i128::from(bits.div_ceil(8));
        let (base, offset) = self.base_offset(addr);
        let fixed = match self.tree.var(base) {
            Some(var) => !self.tree.vars[var as usize].web,
            None => self.function.value(base).op.is_leaf(),
        };
        if !fixed {
            return None;
        }
        let mut taken = vec![offset];
        let mut end = start + 1;
        while taken.len() < MAX_CHAINED_STORES
            && let Some((next, v, width)) = nodes.get(end).and_then(store)
        {
            let (other, at) = self.base_offset(next);
            if width != bits
                || self.pointer_field(next, width).is_some()
                || !same_value(v)
                || !self.same_base(base, other)
                || taken
                    .iter()
                    .any(|&known| known < at + bytes && at < known + bytes)
            {
                break;
            }
            taken.push(at);
            end += 1;
        }
        (end - start >= 2).then_some(end)
    }

    /// Print a run of stores that `store_chain` found as one line.
    fn chained_stores(&mut self, indent: usize, run: &[Node]) {
        let mut line = Line::new(indent);
        let mut last = None;
        for node in run {
            if let Node::Stmt(Stmt::Effect { value, .. }) = node
                && let Op::Store { addr, v, .. } = self.function.value(*value).op
            {
                self.dereference(&mut line, *value, self.bits(v), addr);
                line.text.push_str(" = ");
                last = Some(v);
            }
        }
        if let Some(v) = last {
            self.operand(&mut line, v, TERNARY);
        }
        line.text.push(';');
        let mark = self.lines.len();
        self.push(line);
        if self.record
            && self.lines.len() > mark
            && let Some(pieces) = self.runs.last_mut()
        {
            for node in run {
                if let Node::Stmt(statement) = node {
                    pieces.push(Piece::Stmt {
                        stmt: statement.clone(),
                        prefix: false,
                    });
                }
            }
        }
    }

    /// A folded call whose reader is behind `index` and did not print it is
    /// a planning error: the text is printed again without folds.
    fn check_folded(&mut self, waiting: &mut Vec<(usize, VarIx)>, index: usize) {
        if waiting.is_empty() {
            return;
        }
        let folded = &mut self.folded;
        let mut failed = false;
        waiting.retain(|&(reader, var)| {
            if reader >= index {
                return true;
            }
            if let Some(position) = folded.iter().position(|&(other, ..)| other == var) {
                folded.remove(position);
                failed = true;
            }
            false
        });
        self.fold_failed |= failed;
    }

    /// `switch (sel) {`, each case's labels on one line with its statements
    /// below them, and `}`. The `switch` cites the indirect jump and the
    /// bracket the computation of its address, which the switch replaces:
    /// both hold only while the table holds the bytes its evidence read.
    fn switch(
        &mut self,
        indent: usize,
        block: BlockId,
        sel: ValueId,
        cases: &[SwitchCase],
        default: Option<&[Node]>,
    ) {
        let function = self.function;
        let origin = self.end_origin(block);
        let computed = match &function.blocks[block as usize].term {
            Terminator::IndirectJump { target, .. } => function.value(*target).origin,
            _ => origin,
        };
        let mut line = Line::new(indent);
        self.token(
            &mut line,
            "switch",
            TokenKind::Keyword,
            origin,
            Basis::Assumed,
        );
        line.text.push(' ');
        self.token(&mut line, "(", TokenKind::Punct, computed, Basis::Assumed);
        let start = line.text.len() as u32;
        self.operand(&mut line, sel, TOP);
        if self.record {
            line.pieces.push(Piece::Sel {
                value: sel,
                start,
                end: line.text.len() as u32,
            });
        }
        line.text.push_str(") {");
        self.push(line);
        for case in cases {
            let mut line = Line::new(indent);
            line.text.push_str(&case_labels(&case.values));
            self.push(line);
            self.block(&case.body, indent + 1);
        }
        if let Some(default) = default {
            self.plain(indent, "default:");
            self.block(default, indent + 1);
        }
        self.plain(indent, "}");
    }

    /// Number variables in the order the text first assigns them.
    fn number_all(&mut self, nodes: &[Node]) {
        for (index, node) in nodes.iter().enumerate() {
            match node {
                Node::Stmt(Stmt::Copy { .. } | Stmt::Assign { .. })
                    if self.returned_copy(nodes, index).is_some() => {}
                Node::Stmt(Stmt::Assign { var, .. } | Stmt::Copy { var, .. }) => {
                    self.number(*var);
                }
                Node::Stmt(Stmt::Move { dst, src }) => {
                    self.number(*src);
                    self.number(*dst);
                }
                Node::Stmt(Stmt::Effect { value, .. }) if self.condensed.folds(*value) => {}
                Node::Stmt(Stmt::Effect { binds, .. }) => {
                    for &bind in binds {
                        if let Some(var) = self.tree.var(bind) {
                            self.number(var);
                        }
                    }
                }
                Node::If { then_, else_, .. } => {
                    self.number_all(then_);
                    self.number_all(else_);
                }
                Node::While { prelude, body, .. } => {
                    self.number_all(prelude);
                    self.number_all(body);
                }
                Node::DoWhile { body, .. } | Node::Loop { body, .. } => self.number_all(body),
                Node::Switch { cases, default, .. } => {
                    for case in cases {
                        self.number_all(&case.body);
                    }
                    if let Some(default) = default {
                        self.number_all(default);
                    }
                }
                _ => {}
            }
        }
    }

    fn header(&mut self) {
        let function = self.function;
        let assumed: Vec<&RecoveredCall> = self
            .calls
            .calls
            .iter()
            // The stack probe is called under its own contract, read from
            // its code, not under the convention.
            .filter(|call| !call.stack_probe)
            .filter(|call| {
                if self.qualified_abi_header {
                    call.assumption.is_some()
                } else {
                    call.convention.is_some()
                }
            })
            .collect();
        // What the text rests on, in one line.
        let mut parts = Vec::new();
        if let Some(first) = assumed.first() {
            parts.push(format!(
                "{} at {} call{} with inferred arguments",
                crate::x86_32_abi::header_conventions(assumed.iter().map(|call| call.convention))
                    .unwrap_or_else(|| first
                        .convention
                        .map_or("", |convention| convention.name())
                        .to_owned()),
                assumed.len(),
                if assumed.len() == 1 { "" } else { "s" }
            ));
        }
        // The inferred-types layer names frame slots although frame
        // addresses are passed to calls: what that rests on.
        if self.inferred()
            && self.decls.escapes_assumed
            && self
                .decls
                .named
                .iter()
                .any(|named| matches!(named.place, super::inferred_types::Place::Frame(_)))
        {
            parts.push("a callee given a frame address touches only the object there".to_owned());
        }
        // Callees named from their code by a library rule rather than by a
        // table: each name once, with the address it stands for.
        let mut identified: Vec<String> = Vec::new();
        for call in &self.calls.calls {
            if call
                .inferred
                .as_deref()
                .is_some_and(|evidence| evidence.starts_with("libid:"))
                && let (Some(name), Some(target)) = (&call.name, call.target)
            {
                let entry = format!("{name} = sub_{target:x}");
                if !identified.contains(&entry) {
                    identified.push(entry);
                }
            }
        }
        if !identified.is_empty() {
            parts.push(format!(
                "{} identified from {} code: {}",
                if identified.len() == 1 {
                    "callee"
                } else {
                    "callees"
                },
                if identified.len() == 1 {
                    "its"
                } else {
                    "their"
                },
                identified.join(", ")
            ));
        }
        let plural = |count: usize| if count == 1 { "" } else { "s" };
        let register_of = |call: &RecoveredCall| {
            call.convention
                .and_then(integer_return_register)
                .unwrap_or("the return register")
        };
        // A register the convention does not pass, set for a call: the
        // callee is not what the convention says it is. A register a Go
        // runtime routine's own contract reads (`Medium`) is no surprise.
        let carried: Vec<&RecoveredCall> = self
            .calls
            .calls
            .iter()
            .filter(|call| {
                call.carried
                    .is_some_and(|carried| carried.confidence == Confidence::Low)
            })
            .collect();
        if let Some(first) = carried.first() {
            parts.push(format!(
                "{} is set for {} call{}, which the convention does not pass",
                register_of(first),
                carried.len(),
                plural(carried.len())
            ));
        }
        let checks: Vec<&RecoveredCall> = self
            .calls
            .calls
            .iter()
            .filter(|call| call.keeps_result)
            .collect();
        if let Some(first) = checks.first() {
            parts.push(format!(
                "{} stack-cookie check{} taken to keep {}",
                checks.len(),
                plural(checks.len()),
                register_of(first)
            ));
        }
        if self.condensed.quiet_overwritten_stores > 0 {
            parts.push(format!(
                "{} store{} overwritten before any read not shown",
                self.condensed.quiet_overwritten_stores,
                plural(self.condensed.quiet_overwritten_stores)
            ));
        }
        if self.condensed.quiet_argument_stores > 0 {
            parts.push(format!(
                "{} store{} of stack arguments shown only as the arguments of their calls",
                self.condensed.quiet_argument_stores,
                plural(self.condensed.quiet_argument_stores)
            ));
        }
        if self.condensed.quiet_canary_stores > 0 {
            // The use-types layer: Darwin's guard is a variable of libSystem.
            let guard = if self.condensed.quiet_darwin_canary {
                "__stack_chk_guard"
            } else {
                "at fs:0x28"
            };
            parts.push(format!(
                "the stack canary {guard} is intact: its copy in the frame and its checks are not shown"
            ));
        }
        let quiet = self.condensed.quiet_checks;
        if quiet > 0 {
            parts.push(format!(
                "the stack cookie is intact: {quiet} check{}{} not shown",
                plural(quiet),
                match self.condensed.quiet_cookie_stores {
                    0 => String::new(),
                    1 => " and its store".to_owned(),
                    stores => format!(" and {stores} stores"),
                }
            ));
        }
        match self.condensed.quiet_probes.as_slice() {
            [] => {}
            [size] => parts.push(format!(
                "the stack probe of the 0x{size:x}-byte frame not shown"
            )),
            probes => parts.push(format!("{} stack probes not shown", probes.len())),
        }
        if function
            .assumptions
            .iter()
            .any(|known| known.kind == super::hir::AssumptionKind::AuthenticatedReturn)
        {
            parts.push("return-address authentication succeeds".to_owned());
        }
        if function
            .assumptions
            .iter()
            .any(|known| known.kind == super::hir::AssumptionKind::ExclusiveStoreSucceeds)
        {
            parts.push("retried exclusive stores succeed".to_owned());
        }
        if !self.tree.hidden_saves.is_empty() {
            parts.push(format!(
                "saves of {} not shown",
                self.tree.hidden_saves.join(", ")
            ));
        }
        // The return-types layer dropped the function's result because every
        // caller in the image ignores it: the text says the value is not
        // shown, with the evidence, as `docs/pseudocode-semantics.md`
        // promises. It joins the `// assumes:` line, which the function
        // would otherwise not have, rather than taking a line of its own.
        if let Some(unread) = self.dropped_return {
            let sites = unread.calls.len();
            parts.push(format!(
                "the return value is not shown: every call in the image ({sites} site{}) overwrites the result registers before reading them",
                plural(sites)
            ));
        }
        if !parts.is_empty() {
            let mut line = Line::new(0);
            let text = format!("// assumes: {}", parts.join("; "));
            self.token_with(
                &mut line,
                &text,
                TokenKind::Punct,
                EMPTY_ORIGIN,
                Basis::Assumed,
                None,
                assumed.first().and_then(|call| call.assumption),
            );
            self.push(line);
        }
        // The function's own name, when a table of the binary (or, marked,
        // a vtable slot or a library rule) gives one. A table that names
        // the function itself names its definition (below); a stub's or a
        // thunk's forwarded name, or an inferred one, is printed here and
        // the definition keeps `sub_<entry>`.
        if let Some((name, inferred)) = &self.calls.own_name
            && self.calls.definition_name.as_ref() != Some(name)
        {
            let mut line = Line::new(0);
            let text = if *inferred {
                format!("// name: {name} (inferred)")
            } else {
                format!("// name: {name}")
            };
            self.token_with(
                &mut line,
                &text,
                TokenKind::Punct,
                EMPTY_ORIGIN,
                Basis::Derived,
                Some(EntityRef::Address {
                    address: function.entry,
                }),
                None,
            );
            self.push(line);
        }
        let mut line = Line::new(0);
        let scalar_type = if self.summary.convention == Some(crate::ir::CallConvention::AvrGcc) {
            "uint16_t"
        } else if matches!(
            self.summary.convention,
            Some(
                crate::ir::CallConvention::MipsO32
                    | crate::ir::CallConvention::Ppc32Sysv
                    | crate::ir::CallConvention::Sparc32
                    | crate::ir::CallConvention::XtensaCall0
                    | crate::ir::CallConvention::XtensaWindowed
                    | crate::ir::CallConvention::Mips32O32
                    | crate::ir::CallConvention::Mips32O32Be
            )
        ) {
            "uint32_t"
        } else {
            "uint64_t"
        };
        let typed_return = self.types.and_then(|types| types.return_type());
        // The use-types layer: a function whose every return gives one
        // structure pointer variable (or 0) returns that pointer type.
        let struct_return = if typed_return.is_none() && scalar_type == "uint64_t" {
            self.struct_return()
        } else {
            None
        };
        let struct_spelling = struct_return.map(|index| {
            self.decls
                .spelling(super::inferred_types::Decl::Struct(index))
        });
        let returns = match self.summary.returns {
            // The readable-declarations layer: every exit leaves no value
            // or what a `void` callee left.
            _ if self.void_return.is_some() => "void",
            Returns::Value | Returns::Sometimes => typed_return
                .as_deref()
                .or(struct_spelling.as_deref())
                .unwrap_or(scalar_type),
            Returns::Nothing | Returns::NoReturn => "void",
        };
        // Returns that show XMM0: the function returns its lane when every
        // return that shows a value does. The lane is the scalar one the
        // returns agree on; a return that hands the register on whole says
        // nothing against it.
        let mut float_lanes: Vec<FloatLane> = Vec::new();
        let mut integer_returns = false;
        for block in &function.blocks {
            if let Terminator::Return { values, .. } = &block.term {
                match emit::float_returned_lane(function, values) {
                    Some(lane) => float_lanes.push(lane),
                    None => integer_returns |= emit::returned(function, values).is_some(),
                }
            }
        }
        let returns = match float_lanes.first() {
            Some(&first) if !integer_returns && returns != "void" => {
                let scalar = float_lanes
                    .iter()
                    .copied()
                    .find(|lane| *lane != FloatLane::Register)
                    .unwrap_or(first);
                let lane = if float_lanes
                    .iter()
                    .all(|lane| *lane == scalar || *lane == FloatLane::Register)
                {
                    scalar
                } else {
                    FloatLane::Register
                };
                // The convention's own return register: `xmm0` for the
                // Microsoft x64 and System V AMD64 rows, `v0` for AAPCS64.
                let register = self
                    .summary
                    .convention
                    .and_then(super::xmm_results::FloatConvention::of)
                    .map_or_else(
                        || {
                            function
                                .blocks
                                .iter()
                                .find_map(|block| match &block.term {
                                    Terminator::Return { values, .. } => {
                                        emit::float_returned_register(function, values)
                                    }
                                    _ => None,
                                })
                                .unwrap_or_else(|| "xmm0".to_owned())
                        },
                        |convention| convention.return_register().to_owned(),
                    );
                self.float_label(&mut line, lane, &register, EMPTY_ORIGIN, None);
                match lane {
                    FloatLane::Float => "uint32_t",
                    FloatLane::Double => "uint64_t",
                    FloatLane::Register => "uint128_t",
                }
            }
            _ => {
                // What a return statement gives its value to, for the
                // readable-text layer's implicit conversions.
                self.return_dest = if !self.readable_text || returns == "void" {
                    Dest::Other
                } else if let Some(index) = struct_return
                    && struct_spelling.as_deref() == Some(returns)
                {
                    Dest::StructPointer(index)
                } else if typed_return.as_deref() == Some(returns) {
                    if returns.ends_with('*') {
                        Dest::Pointer
                    } else {
                        Dest::Other
                    }
                } else {
                    match returns {
                        "uint64_t" => Dest::Unsigned(64),
                        "uint32_t" => Dest::Unsigned(32),
                        _ => Dest::Other,
                    }
                };
                returns
            }
        };
        self.token(
            &mut line,
            returns,
            TokenKind::Type,
            EMPTY_ORIGIN,
            Basis::Assumed,
        );
        // `char *name(`, as a pointer declaration is spelled elsewhere.
        if !(self.readable_text && returns.ends_with('*')) {
            line.text.push(' ');
        }
        let (name, basis) = match &self.calls.definition_name {
            Some(name) => (name.clone(), Basis::Observed),
            None => (format!("sub_{:x}", function.entry), Basis::Derived),
        };
        self.token_with(
            &mut line,
            &name,
            TokenKind::Function,
            EMPTY_ORIGIN,
            basis,
            Some(EntityRef::Address {
                address: function.entry,
            }),
            None,
        );
        line.text.push('(');
        let params = self.summary.params.clone();
        for (index, param) in params.iter().enumerate() {
            if index > 0 {
                line.text.push_str(", ");
            }
            // A parameter in an XMM register is the whole register, as
            // the text reads it; a library type never replaces that.
            let float = matches!(param.place, ParamPlace::Register(_))
                && float_parameter(self.summary.convention, &param.name);
            let (typed, renamed) = match (self.types, param.place) {
                (Some(types), ParamPlace::Register(var)) if !float => {
                    (types.param_type(var), types.param_name(var))
                }
                _ => (None, None),
            };
            let inferred = match param.place {
                ParamPlace::Register(var) if !float && typed.is_none() && renamed.is_none() => {
                    match self.decls.param(var) {
                        // The named-types layer: a narrow parameter whose
                        // low bits are read with one unsigned library type
                        // of that width is spelled with it.
                        Some(super::inferred_types::Decl::Uint(bits)) => self
                            .types
                            .and_then(|types| types.narrow_param_type(var, bits))
                            .map(str::to_owned)
                            .or(Some(super::inferred_types::Decl::Uint(bits).spelling())),
                        decl => decl.map(|decl| self.decls.spelling(decl)),
                    }
                }
                _ => None,
            };
            line.text.push_str(if float {
                "uint128_t"
            } else {
                typed.or(inferred.as_deref()).unwrap_or(scalar_type)
            });
            if !line.text.ends_with('*') {
                line.text.push(' ');
            }
            self.token(
                &mut line,
                renamed.unwrap_or(&param.name),
                TokenKind::Param,
                EMPTY_ORIGIN,
                Basis::Assumed,
            );
        }
        line.text.push_str(") {");
        self.push(line);
        // Variables shared by several blocks are declared here once the
        // body is printed: `declarations`.
        self.header_end = self.lines.len();
    }

    /// The use-types layer: a global or array named by its data symbol
    /// keeps the symbol's address in a comment after its declared name, as
    /// a constant the literals layer prints does after each use.
    fn symbol_comment(&self, line: &mut Line, name: &str, entity: Option<EntityRef>) {
        if let Some(EntityRef::Address { address }) = entity
            && self
                .decls
                .symbols
                .get(&address)
                .is_some_and(|symbol| symbol == name)
        {
            line.text.push_str(&format!(" /* {address:#x} */"));
        }
    }

    /// The declarations after the header: the variables that are assigned
    /// on several paths or named outside the block of their assignment,
    /// unless the function's own block declared them where it first
    /// assigns them. Inserted after the header, with nothing recorded.
    fn declarations(&mut self) {
        // A variable with a library type (`library_types`) is declared on a
        // line of its own after the others: `T *a, b` would not make `b`
        // a pointer.
        let types = self.types;
        let decls = self.decls;
        // A pointer the inferred-types layer declares is declared on a line
        // of its own, as a library type is.
        let typed = |var: usize| -> Option<String> {
            types
                .and_then(|types| types.var_type(var as VarIx))
                .or_else(|| narrow_result_type(types, decls, var as VarIx))
                .map(str::to_owned)
                .or_else(|| match decls.var(var as VarIx) {
                    Some(
                        decl @ (super::inferred_types::Decl::Pointer(_)
                        | super::inferred_types::Decl::Struct(_)
                        | super::inferred_types::Decl::Int32
                        | super::inferred_types::Decl::Int64
                        | super::inferred_types::Decl::String),
                    ) => Some(decls.spelling(decl)),
                    _ => None,
                })
        };
        // A variable the inferred-types layer declares narrower is declared
        // with the variables of that width.
        let width = |var: usize, info: &emit::VarInfo| match decls.var(var as VarIx) {
            Some(super::inferred_types::Decl::Uint(bits)) => bits,
            Some(super::inferred_types::Decl::Bool) => 1,
            _ => info.bits,
        };
        let mut widths: Vec<(u16, Class, Option<String>)> = Vec::new();
        for (var, info) in self.tree.vars.iter().enumerate() {
            let key = (width(var, info), info.class, typed(var));
            if self.top_declared[var] && self.names[var] != 0 && !widths.contains(&key) {
                widths.push(key);
            }
        }
        widths.sort_by(
            |(bits, class, typed), (other_bits, other_class, other_typed)| {
                (typed.is_some(), *class == Class::Flags, *bits, typed).cmp(&(
                    other_typed.is_some(),
                    *other_class == Class::Flags,
                    *other_bits,
                    other_typed,
                ))
            },
        );
        let mut lines = Vec::new();
        // The frame slots and globals the inferred-types layer names, by
        // width: `uint64_t local_28, local_30;`, `extern uint32_t g_6b094;`.
        for global in [false, true] {
            // 128 bits: a spilled vector register (the use-types layer).
            for bits in [8u16, 16, 32, 64, 128] {
                let names: Vec<(String, Option<EntityRef>)> = self
                    .decls
                    .named
                    .iter()
                    .enumerate()
                    .filter(|&(index, named)| {
                        self.named_used[index]
                            && named.bits == bits
                            && !self.decls.named_types.contains_key(&index)
                            && matches!(named.place, super::inferred_types::Place::Global(_))
                                == global
                    })
                    .map(|(_, named)| (self.decls.named_name(named), place_entity(named.place)))
                    .collect();
                if names.is_empty() {
                    continue;
                }
                let mut line = Line::new(1);
                if global {
                    line.text.push_str("extern ");
                }
                line.text.push_str(&type_name(bits));
                for (index, (name, entity)) in names.iter().enumerate() {
                    line.text.push_str(if index == 0 { " " } else { ", " });
                    let kind = if global {
                        TokenKind::Global
                    } else {
                        TokenKind::Local
                    };
                    let (origin, basis) = (EMPTY_ORIGIN, Basis::Assumed);
                    self.token_with(&mut line, name, kind, origin, basis, *entity, None);
                    self.symbol_comment(&mut line, name, *entity);
                }
                line.text.push(';');
                lines.push(line);
            }
        }
        // The array-types layer: arrays at fixed addresses, one per line
        // (`extern uint64_t g_78bda0[];`).
        for (index, &(base, bits)) in self.decls.global_arrays.iter().enumerate() {
            if !self.arrays_used[index] {
                continue;
            }
            let mut line = Line::new(1);
            line.text.push_str("extern ");
            line.text.push_str(&type_name(bits));
            line.text.push(' ');
            let name = self.decls.array_name(base);
            self.token_with(
                &mut line,
                &name,
                TokenKind::Global,
                EMPTY_ORIGIN,
                Basis::Assumed,
                Some(EntityRef::Address { address: base }),
                None,
            );
            line.text.push_str("[]");
            self.symbol_comment(&mut line, &name, Some(EntityRef::Address { address: base }));
            line.text.push(';');
            lines.push(line);
        }
        // The propagated-types layer: the slots and globals of a library
        // type or `const char *`, by type; a pointer spelled with `*` on a
        // line of its own (`T *a, b` would not make `b` a pointer).
        for global in [false, true] {
            let mut groups: Vec<(&str, Vec<(String, Option<EntityRef>)>)> = Vec::new();
            for (index, named) in self.decls.named.iter().enumerate() {
                let Some(ty) = self.decls.named_types.get(&index) else {
                    continue;
                };
                if !self.named_used[index]
                    || matches!(named.place, super::inferred_types::Place::Global(_)) != global
                {
                    continue;
                }
                match groups
                    .iter_mut()
                    .find(|(known, _)| *known == ty.as_str() && !ty.ends_with('*'))
                {
                    Some((_, names)) => {
                        names.push((self.decls.named_name(named), place_entity(named.place)))
                    }
                    None => groups.push((
                        ty.as_str(),
                        vec![(self.decls.named_name(named), place_entity(named.place))],
                    )),
                }
            }
            for (ty, names) in groups {
                let mut line = Line::new(1);
                if global {
                    line.text.push_str("extern ");
                }
                line.text.push_str(ty);
                let kind = if global {
                    TokenKind::Global
                } else {
                    TokenKind::Local
                };
                for (index, (name, entity)) in names.iter().enumerate() {
                    if index > 0 {
                        line.text.push_str(", ");
                    } else if !ty.ends_with('*') {
                        line.text.push(' ');
                    }
                    let (origin, basis) = (EMPTY_ORIGIN, Basis::Assumed);
                    self.token_with(&mut line, name, kind, origin, basis, *entity, None);
                    self.symbol_comment(&mut line, name, *entity);
                }
                line.text.push(';');
                lines.push(line);
            }
        }
        // The stack buffers of the readable-text layer, first.
        let buffers = if self.readable_text {
            types
                .map(|types| types.buffer_declarations())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        for declaration in buffers {
            let mut line = Line::new(1);
            let (ty, rest) = declaration
                .split_once(' ')
                .unwrap_or(("", declaration.as_str()));
            let (name, rest) = rest.split_once('[').unwrap_or((rest, ""));
            self.token(&mut line, ty, TokenKind::Type, EMPTY_ORIGIN, Basis::Assumed);
            line.text.push(' ');
            self.token(
                &mut line,
                name,
                TokenKind::Local,
                EMPTY_ORIGIN,
                Basis::Assumed,
            );
            line.text.push('[');
            line.text.push_str(rest);
            lines.push(line);
        }
        for (bits, class, ty) in widths {
            let mut names: Vec<u32> = self
                .tree
                .vars
                .iter()
                .enumerate()
                .filter(|(var, info)| {
                    self.top_declared[*var]
                        && width(*var, info) == bits
                        && info.class == class
                        && typed(*var).as_deref() == ty.as_deref()
                        && self.names[*var] != 0
                })
                .map(|(var, _)| self.names[var])
                .collect();
            names.sort_unstable();
            let groups: Vec<Vec<u32>> = match ty {
                Some(_) => names.into_iter().map(|name| vec![name]).collect(),
                None => vec![names],
            };
            for names in groups {
                let mut line = Line::new(1);
                match &ty {
                    Some(ty) => line.text.push_str(ty),
                    None => line.text.push_str(&self.type_of(bits, class)),
                }
                for (index, name) in names.iter().enumerate() {
                    let separator = match (index, line.text.ends_with('*')) {
                        (0, true) => "",
                        (0, false) => " ",
                        _ => ", ",
                    };
                    line.text.push_str(separator);
                    self.token_with(
                        &mut line,
                        &format!("v{name}"),
                        TokenKind::Local,
                        EMPTY_ORIGIN,
                        Basis::Derived,
                        Some(EntityRef::Variable { id: *name }),
                        None,
                    );
                }
                line.text.push(';');
                lines.push(line);
            }
        }
        if lines.is_empty() {
            return;
        }
        // The body gives way to the declarations at the output limits.
        let room = (MAX_LINES - 1).saturating_sub(lines.len());
        let size = |line: &SourceLine| {
            line.text.len() + 1 + line.tokens.len() * 16 + call_site_bytes(&line.call_sites)
        };
        let wanted: usize = lines
            .iter()
            .map(|line| line.text.len() + 1 + line.tokens.len() * 16)
            .sum();
        while self.lines.len() > self.header_end
            && (self.lines.len() > room || self.bytes + wanted > MAX_TEXT_BYTES - 64)
        {
            if let Some(line) = self.lines.pop() {
                self.bytes = self.bytes.saturating_sub(size(&line));
            }
            self.limited = true;
        }
        if self.record {
            self.runs.truncate(self.lines.len());
        }
        let at = self.header_end.min(self.lines.len());
        for (offset, line) in lines.into_iter().enumerate() {
            self.bytes += line.text.len() + 1 + line.tokens.len() * 16;
            self.stats.tokens += line.tokens.len() as u32;
            self.lines.insert(
                at + offset,
                SourceLine {
                    text: line.text,
                    source: None,
                    call_sites: Vec::new(),
                    stack_accesses: Vec::new(),
                    tokens: line.tokens,
                },
            );
            if self.record {
                self.runs
                    .insert((at + offset).min(self.runs.len()), Vec::new());
            }
        }
    }
}

/// A rendered constant (`literals`) without the `(uintN_t)` cast it carries
/// where its value is used as an integer: `"..."` or `&name`. An address
/// inside an object (`((uint64_t)&name + 0x10)`) keeps its form.
fn without_integer_cast(text: &str, bits: u16) -> Option<&str> {
    let bare = text.strip_prefix(&format!("(uint{bits}_t)"))?;
    (bare.starts_with('"') || bare.starts_with("L\"") || bare.starts_with('&')).then_some(bare)
}

/// The label a `goto` to `block` names.
/// The number of leading lines of a text that define the structures of the
/// struct-types layer (`struct s_<entry>_<n> {` ... `};`), which the printer
/// puts above the function and records no run for.
pub(crate) fn type_definition_lines(lines: &[&str]) -> usize {
    let mut at = 0;
    while lines
        .get(at)
        .is_some_and(|line| line.starts_with("struct s_") && line.ends_with(" {"))
    {
        match lines[at..].iter().position(|line| *line == "};") {
            Some(end) => at += end + 1,
            None => return 0,
        }
    }
    at
}

pub(crate) fn label_name(function: &Function, block: BlockId) -> String {
    match function.blocks.get(block as usize) {
        Some(target) => match target.kind {
            BlockKind::Code => format!("L_{:x}", target.start),
            BlockKind::EntryStub => "L_entry".to_owned(),
            BlockKind::Leave => format!("L_leave_{block}_{:x}", target.start),
        },
        None => format!("L_invalid_{block}"),
    }
}

/// The label of the landing of an indirect jump out of `block` to `target`.
pub(crate) fn landing_name(function: &Function, block: BlockId, target: BlockId) -> String {
    let from = function
        .blocks
        .get(block as usize)
        .map_or(0, |block| block.start);
    format!("{}_from_{from:x}", label_name(function, target))
}

/// The statements that print nothing in an arm whose only printed node is
/// an `if`: those before it, and the nodes after it.
fn split_hidden<'n>(plan: &condense::Plan, nodes: &'n [Node]) -> (Vec<Stmt>, &'n [Node]) {
    let at = nodes
        .iter()
        .position(|node| matches!(node, Node::If { .. }))
        .unwrap_or(nodes.len());
    let before = nodes[..at]
        .iter()
        .filter_map(|node| match node {
            Node::Stmt(hidden) if plan.silent(hidden) => Some(hidden.clone()),
            _ => None,
        })
        .collect();
    (before, nodes.get(at + 1..).unwrap_or(&[]))
}

/// The labels of one case: runs of three or more consecutive values as a
/// GNU C range `case a ... b:`, the others one by one.
pub(crate) fn case_labels(values: &[u64]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut labels = Vec::new();
    let mut index = 0;
    while index < sorted.len() {
        let start = sorted[index];
        let mut end = index;
        while end + 1 < sorted.len() && sorted[end + 1] == sorted[end].wrapping_add(1) {
            end += 1;
        }
        if end - index >= 2 {
            labels.push(format!(
                "case {} ... {}:",
                literal(u128::from(start)),
                literal(u128::from(sorted[end]))
            ));
            index = end + 1;
        } else {
            labels.push(format!("case {}:", literal(u128::from(start))));
            index += 1;
        }
    }
    labels.join(" ")
}

/// Whether `name` is an argument register of `convention` the text shows as
/// a floating-point value (semantic rows 74 and 83).
fn float_parameter(convention: Option<crate::ir::CallConvention>, name: &str) -> bool {
    convention
        .and_then(super::xmm_results::FloatConvention::of)
        .and_then(|convention| super::xmm_results::argument_register(convention, name))
        .is_some()
}

/// Where a register stands among Go's further integer result registers
/// (`ssa_build::go_further_result_registers`), on either architecture.
fn go_result_position(register: &str) -> usize {
    use crate::ir::CallConvention;
    [
        CallConvention::GoInternalArm64,
        CallConvention::GoInternalAmd64,
    ]
    .into_iter()
    .find_map(|convention| {
        super::ssa_build::go_further_result_registers(convention)
            .iter()
            .position(|&root| root == register)
    })
    .unwrap_or(usize::MAX)
}

/// Whether a loop body holds a `break` of its own loop.
fn contains_break(nodes: &[Node]) -> bool {
    nodes.iter().any(|node| match node {
        Node::Break { .. } => true,
        Node::If { then_, else_, .. } => contains_break(then_) || contains_break(else_),
        _ => false,
    })
}

/// Emit a simplified function as C-like pseudocode.
///
/// The decompilation's status is `Complete` unless an issue other than an
/// assumed call convention, a printed unknown value, an indirect or
/// unrecovered continuation, or the output limit makes it partial.
pub fn emit(
    ir: &FunctionIr,
    function: &Function,
    calls: &CallTable,
    summary: &FunctionSummary,
    profile: &SemanticProfile,
    jump_tables: &[(u64, JumpTableEvidence)],
    budget: Budget,
) -> Result<Emitted, EmitError> {
    emit_typed(
        ir,
        function,
        calls,
        summary,
        profile,
        jump_tables,
        budget,
        None,
    )
}

/// As `emit`, printing the types of `library_types` (see that module).
#[allow(clippy::too_many_arguments)]
pub fn emit_typed(
    ir: &FunctionIr,
    function: &Function,
    calls: &CallTable,
    summary: &FunctionSummary,
    profile: &SemanticProfile,
    jump_tables: &[(u64, JumpTableEvidence)],
    budget: Budget,
    types: Option<&super::library_types::Typing>,
) -> Result<Emitted, EmitError> {
    emit_with(
        ir,
        function,
        calls,
        summary,
        profile,
        jump_tables,
        budget,
        false,
        types,
    )
    .map(|(emitted, _)| emitted)
}

/// As `emit`, with what each printed line runs, for the check of the
/// printed text. The lines are the ones `emit` prints.
#[allow(clippy::too_many_arguments)]
pub fn emit_recorded(
    ir: &FunctionIr,
    function: &Function,
    calls: &CallTable,
    summary: &FunctionSummary,
    profile: &SemanticProfile,
    jump_tables: &[(u64, JumpTableEvidence)],
    budget: Budget,
    types: Option<&super::library_types::Typing>,
) -> Result<(Emitted, Recorded), EmitError> {
    let (emitted, recorded) = emit_with(
        ir,
        function,
        calls,
        summary,
        profile,
        jump_tables,
        budget,
        true,
        types,
    )?;
    Ok((
        emitted,
        recorded.ok_or(EmitError::Internal("nothing was recorded"))?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn emit_with(
    ir: &FunctionIr,
    function: &Function,
    calls: &CallTable,
    summary: &FunctionSummary,
    profile: &SemanticProfile,
    jump_tables: &[(u64, JumpTableEvidence)],
    budget: Budget,
    record: bool,
    types: Option<&super::library_types::Typing>,
) -> Result<(Emitted, Option<Recorded>), EmitError> {
    let switches = switch::recover(function, jump_tables);
    let tree = emit::build_declared(
        function,
        calls,
        summary.convention,
        &switches,
        budget,
        profile.is_readable(),
        profile.has_readable_structure(),
        profile.has_readable_declarations(),
        profile.has_use_types(),
    )?;
    let void_return = types
        .filter(|_| profile.has_readable_declarations())
        .and_then(|types| {
            super::readable_declarations::void_return(function, summary, types.void_exits())
        });
    let void_tail_calls = profile.has_readable_declarations()
        && (void_return.is_some() || matches!(summary.returns, Returns::Nothing));
    // The return-types layer dropped the function's result because every
    // caller in the image overwrites it: the text says so.
    let dropped_return = types
        .filter(|_| profile.has_return_types())
        .and_then(|types| types.void_exits().unread.as_ref());
    let mut coverage = Coverage {
        blocks: ir.blocks.len(),
        recorded_instructions: ir.blocks.iter().map(|block| block.instructions.len()).sum(),
        structured_diamonds: tree.stats.ifs as usize,
        structured_loops: tree.stats.loops as usize,
        ..Coverage::default()
    };
    for insn in &function.insns {
        coverage.rendered_instructions += 1;
        match insn.status {
            LiftStatus::Exact => coverage.rendered_exact += 1,
            LiftStatus::Partial => coverage.rendered_partial += 1,
            LiftStatus::Opaque => coverage.rendered_opaque += 1,
        }
    }
    let condensed = condense::plan(
        function,
        calls,
        &tree,
        summary.convention,
        profile.has_use_types(),
    );
    let rendered = types.map(|types| {
        types.for_tree(function, calls, &tree, &|id: ValueId| {
            condensed.fold.get(id as usize).copied().unwrap_or(false)
        })
    });
    let in_buffer = |value| {
        rendered
            .as_ref()
            .is_some_and(|rendered| rendered.in_buffer(value))
    };
    let typed_slot = |offset| {
        rendered
            .as_ref()
            .and_then(|rendered| rendered.stack_slot_bits(offset))
    };
    // The use-types layer: a taken frame slot of an unsigned library type
    // is declared with it.
    let slot_type = |offset| {
        rendered
            .as_ref()
            .filter(|_| profile.has_use_types())
            .and_then(|rendered| rendered.stack_slot_unsigned_type(offset))
    };
    // The use-types layer: the aggregate a prototype's structure pointer
    // says a frame address points to.
    let aggregate = |offset| {
        rendered
            .as_ref()
            .filter(|_| profile.has_use_types())
            .and_then(|rendered| rendered.stack_aggregate_bytes(offset))
    };
    // An entry value no library type or parameter name replaces.
    let plain_entry = |register| {
        rendered.as_ref().is_none_or(|rendered| {
            rendered.param_type(register).is_none() && rendered.param_name(register).is_none()
        })
    };
    let folded = |id: ValueId| condensed.fold.get(id as usize).copied().unwrap_or(false);
    let var_type = |var| {
        rendered
            .as_ref()
            .and_then(|rendered| rendered.var_type(var).map(str::to_owned))
    };
    let var_unsigned = |var| {
        rendered
            .as_ref()
            .is_some_and(|rendered| rendered.var_unsigned(var).is_some())
    };
    let var_word_type = |var| {
        rendered
            .as_ref()
            .and_then(|rendered| rendered.var_word_type(var).map(str::to_owned))
    };
    let integer_argument = |value| {
        rendered
            .as_ref()
            .is_some_and(|rendered| rendered.integer_argument(value))
    };
    let argument_type = |value, bytes| {
        rendered
            .as_ref()
            .and_then(|rendered| rendered.argument_type(value, bytes).map(str::to_owned))
    };
    let decls = if profile.has_readable_text() && profile.has_inferred_types() {
        super::inferred_types::infer(
            function,
            calls,
            &tree,
            |var| {
                rendered
                    .as_ref()
                    .is_some_and(|rendered| rendered.var_type(var).is_some())
            },
            // Only a parameter the header declares can take a type: any
            // other register is the entry value `include/zword.h` declares.
            |register| {
                let header = summary.params.iter().any(|param| {
                    param.place == ParamPlace::Register(register)
                        && !float_parameter(summary.convention, &param.name)
                });
                !header
                    || rendered.as_ref().is_some_and(|rendered| {
                        rendered.param_type(register).is_some()
                            || rendered.param_name(register).is_some()
                    })
            },
            // A pointer of big-endian code would read in the target's byte
            // order, which the text's loads do not.
            !emit::big_endian_memory(summary.convention),
            Some(super::inferred_types::FrameInputs {
                in_buffer: &in_buffer,
                buffers: rendered
                    .as_ref()
                    .map(|rendered| rendered.buffer_extents())
                    .unwrap_or_default(),
                typed_slot: &typed_slot,
                slot_type: &slot_type,
                home_space: summary.convention == Some(crate::ir::CallConvention::MicrosoftX64),
                plain_entry: &plain_entry,
                aggregate: &aggregate,
            }),
            profile.has_exact_casts(),
            // The struct-types layer names its structures after the entry.
            profile.has_struct_types().then_some(ir.entry),
            // The propagated-types layer reads the fold plan the text is
            // printed with (a second printing only folds less).
            (profile.has_exact_casts() && profile.has_propagated_types()).then_some(
                super::inferred_types::PropagateInputs {
                    folded: &folded,
                    var_type: &var_type,
                    var_unsigned: &var_unsigned,
                    var_word_type: &var_word_type,
                    integer_argument: &integer_argument,
                    argument_type: &argument_type,
                    uses: profile.has_cast_types() && profile.has_use_types(),
                },
            ),
            // The array-types layer: scaled indexes print as subscripts.
            profile.has_exact_casts() && profile.has_array_types(),
            // The cast-types layer: 64-bit signed variables.
            profile.has_exact_casts() && profile.has_cast_types(),
            // The use-types layer: signed parameters.
            profile.has_exact_casts() && profile.has_cast_types() && profile.has_use_types(),
        )
    } else {
        super::inferred_types::Inferred::default()
    };
    let (r5900_has_gpr, r5900_upper_observed) = r5900_upper_observed_map(function);
    let print = |hoisted: Vec<bool>, condensed: condense::Plan| {
        let mut printer = Printer {
            ir,
            function,
            calls,
            summary,
            tree: &tree,
            lines: Vec::new(),
            bytes: 0,
            limited: false,
            call_site_evidence: profile.has_call_site_evidence(),
            explicit_call_arguments: profile.has_explicit_call_arguments(),
            precise_noreturn: profile.has_precise_noreturn(),
            qualified_abi_header: profile.has_qualified_abi_header(),
            names: vec![0; tree.vars.len()],
            next_name: 0,
            declared: vec![false; tree.vars.len()],
            hoisted,
            // Block zero is the function body, which never ends.
            block_open: vec![true],
            open_blocks: vec![0],
            declared_in: vec![0; tree.vars.len()],
            escaped: vec![false; tree.vars.len()],
            cited: vec![false; function.insns.len()],
            unknown_seen: vec![false; function.values.len()],
            substitute: None,
            stats: EmitStats {
                tree: tree.stats,
                ..EmitStats::default()
            },
            record,
            hidden: Vec::new(),
            runs: Vec::new(),
            orphans: 0,
            orphan_joins: 0,
            condensed,
            folded: Vec::new(),
            fold_failed: false,
            top_declared: vec![false; tree.vars.len()],
            header_end: 0,
            types: rendered.as_ref(),
            readable_text: profile.has_readable_text(),
            inferred_types: profile.has_readable_text() && profile.has_inferred_types(),
            scales_pointer_steps: profile.scales_typed_pointer_steps(),
            decls: &decls,
            readable_structure: profile.has_readable_structure(),
            exact_casts: profile.has_readable_text()
                && profile.has_inferred_types()
                && profile.has_exact_casts(),
            void_return: void_return.clone(),
            dropped_return,
            void_tail_calls,
            thunk_note: super::xmm_results::thunk_note(profile, ir, summary.convention),
            return_dest: Dest::Other,
            pointer_ok: None,
            propagated_types: profile.has_readable_text()
                && profile.has_inferred_types()
                && profile.has_exact_casts()
                && profile.has_propagated_types(),
            named_used: vec![false; decls.named.len()],
            arrays_used: vec![false; decls.global_arrays.len()],
            array_types: profile.has_array_types(),
            cast_types: profile.has_exact_casts() && profile.has_cast_types(),
            use_types: profile.has_exact_casts()
                && profile.has_cast_types()
                && profile.has_use_types(),
            r5900_has_gpr,
            r5900_upper_observed: &r5900_upper_observed,
            positive_addresses: super::profile::has_power_float(profile.id),
        };
        printer.number_all(&tree.nodes);
        printer.header();
        match printer.trailing_return(&tree.nodes) {
            // A `void` function's last statement `return;` is its closing
            // brace: the brace cites the return and stands for it.
            Some((at, block)) => {
                printer.nodes(&tree.nodes[..at], 1);
                printer.closing_return(block);
            }
            None => {
                printer.nodes(&tree.nodes, 1);
                printer.plain(0, "}");
            }
        }
        printer.declarations();
        printer
    };
    // A variable is declared where it is first assigned. When a statement
    // outside that block names it too, the text is printed again with the
    // variable declared at the top: the second printing only moves
    // declarations, so nothing new can escape in it.
    //
    // A printing that is given up is released before the next one starts:
    // its lines and tokens are as large as the ones that replace them, and
    // a large function would otherwise hold both at once.
    //
    // The use-types layer: a spill whose reloads print as the entry value
    // it spilled runs where it stands but prints nothing.
    let mut condensed = condensed;
    for &store in &decls.forwarded_stores {
        if let Some(quiet) = condensed.quiet.get_mut(store as usize) {
            *quiet = true;
        }
    }
    let mut printer = print(vec![false; tree.vars.len()], condensed.clone());
    if printer.fold_failed {
        // A fold the plan made did not print: print without folds.
        drop(printer);
        let mut plain = condensed;
        plain.fold.iter_mut().for_each(|fold| *fold = false);
        printer = print(vec![false; tree.vars.len()], plain);
    }
    if printer.escaped.contains(&true) {
        // The rest of the first printing ends with this block.
        let (hoisted, plan) = {
            let first = printer;
            (first.escaped, first.condensed)
        };
        printer = print(hoisted, plan);
    }
    let Printer {
        mut lines,
        limited,
        cited,
        stats,
        runs,
        hidden,
        orphans,
        orphan_joins,
        names,
        ..
    } = printer;
    let mut library_types = rendered
        .as_ref()
        .and_then(|rendered| rendered.report(function, summary, &names));
    // The types the inferred-types layer printed, each labelled inferred.
    let mut inferred = Vec::new();
    for (var, &number) in names.iter().enumerate() {
        if let Some(decl) = decls.var(var as VarIx).filter(|_| number != 0) {
            inferred.push((format!("v{number}"), "local", decl));
        }
    }
    for param in &summary.params {
        if let ParamPlace::Register(register) = param.place
            && let Some(decl) = decls.param(register)
        {
            // The named-types layer's spelling of a narrow parameter, with
            // the evidence of its library type.
            let named = match decl {
                super::inferred_types::Decl::Uint(bits) => rendered.as_ref().and_then(|rendered| {
                    let ty = rendered.narrow_param_type(register, bits)?.to_owned();
                    Some((ty, rendered.narrow_param_evidence(register, bits)?))
                }),
                _ => None,
            };
            match named {
                Some((ty, (source, via, role))) => {
                    let report =
                        library_types.get_or_insert_with(|| super::library_types::LibraryTypes {
                            basis: "inferred".to_owned(),
                            ..super::library_types::LibraryTypes::default()
                        });
                    report.counts.typed_parameters += 1;
                    if report.variables.len() < super::library_types::MAX_REPORTED {
                        report.variables.push(super::library_types::TypedName {
                            name: param.name.clone(),
                            kind: "parameter".to_owned(),
                            ty,
                            c_type: decl.spelling(),
                            source,
                            via,
                            role: format!(
                                "{role}; the parameter's every read takes its low {} bits",
                                match decl {
                                    super::inferred_types::Decl::Uint(bits) => bits,
                                    _ => 0,
                                }
                            ),
                        });
                    }
                }
                None => inferred.push((param.name.clone(), "parameter", decl)),
            }
        }
    }
    if !inferred.is_empty() {
        let report = library_types.get_or_insert_with(|| super::library_types::LibraryTypes {
            basis: "inferred".to_owned(),
            ..super::library_types::LibraryTypes::default()
        });
        for (name, kind, decl) in inferred
            .into_iter()
            .take(super::library_types::MAX_REPORTED)
        {
            let ty = decls.spelling(decl);
            let role = decl.evidence().to_owned();
            report.inferred.push(super::library_types::TypedName {
                name,
                kind: kind.to_owned(),
                c_type: ty.clone(),
                ty,
                source: "inferred_from_use".to_owned(),
                via: Vec::new(),
                role,
            });
        }
    }
    // The use-types layer: the frame objects declared as structures, each
    // labelled inferred with its extent (`inferred_types/frame.rs`).
    let mut objects: Vec<(usize, usize)> = decls
        .objects
        .iter()
        .map(|(&slot, &structure)| (slot, structure))
        .collect();
    objects.sort_unstable();
    for (slot, structure) in objects {
        let (Some(named), Some(layout)) = (decls.named.get(slot), decls.structs.get(structure))
        else {
            continue;
        };
        let report = library_types.get_or_insert_with(|| super::library_types::LibraryTypes {
            basis: "inferred".to_owned(),
            ..super::library_types::LibraryTypes::default()
        });
        if report.inferred.len() >= super::library_types::MAX_REPORTED {
            break;
        }
        let ty = format!("struct {}", layout.name);
        report.inferred.push(super::library_types::TypedName {
            name: named.name(),
            kind: "local".to_owned(),
            c_type: ty.clone(),
            ty,
            source: "inferred_from_use".to_owned(),
            via: Vec::new(),
            role: format!(
                "a frame object of {:#x} bytes whose address is let go of; every access inside it is a field at a constant offset",
                layout.size
            ),
        });
    }
    // The readable-declarations layer's `void`, with its evidence: the
    // `void` callees whose tail calls end the function or whose leftover
    // results its returns would have shown, and its own prototype.
    let forgotten = types
        .filter(|_| profile.has_readable_declarations())
        .map(|types| types.void_exits().forgotten.clone())
        .unwrap_or_default();
    let void_header = void_return.is_some()
        || (!forgotten.is_empty() && matches!(summary.returns, Returns::Nothing));
    if void_header {
        let mut via: Vec<super::library_types::VoidCallee> = forgotten;
        if let Some(void) = &void_return {
            for callee in &void.via {
                if !via.contains(callee) {
                    via.push(callee.clone());
                }
            }
        }
        let own = void_return.as_ref().and_then(|void| void.own.clone());
        let by_symbol = own.is_some() || via.iter().any(|callee| callee.by_symbol);
        let mut names: Vec<String> = via.iter().map(|callee| callee.name.clone()).collect();
        names.extend(own.clone());
        names.sort();
        names.dedup();
        let role = match (&own, via.is_empty()) {
            (Some(own), true) => format!("the function's own prototype ({own}) declares no result"),
            (Some(own), false) => format!(
                "every exit leaves no value or what a void callee left; the function's own prototype ({own}) declares no result"
            ),
            (None, _) => "every exit leaves no value or what a void callee left".to_owned(),
        };
        let report = library_types.get_or_insert_with(|| super::library_types::LibraryTypes {
            basis: "inferred".to_owned(),
            ..super::library_types::LibraryTypes::default()
        });
        report.returns = Some(super::library_types::TypedName {
            name: "return".to_owned(),
            kind: "return".to_owned(),
            ty: "void".to_owned(),
            c_type: "void".to_owned(),
            // A callee whose own text is `void` (the callee-types layer) is
            // inferred: it names the source unless the function's own
            // prototype documents the result.
            source: if own.is_none() && via.iter().any(|callee| callee.from_body) {
                "callee_body"
            } else if by_symbol {
                "symbol"
            } else {
                "built_in_table"
            }
            .to_owned(),
            via: names,
            role,
        });
    }
    // The return-types layer's `void`, with its evidence: the call sites of
    // the image, every one of which ignores the result.
    if let Some(unread) = types
        .filter(|_| profile.has_return_types())
        .and_then(|types| types.void_exits().unread.as_ref())
    {
        let report = library_types.get_or_insert_with(|| super::library_types::LibraryTypes {
            basis: "inferred".to_owned(),
            ..super::library_types::LibraryTypes::default()
        });
        let sites = unread.calls.len();
        report.returns = Some(super::library_types::TypedName {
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
            role: format!(
                "every call in the image ({sites} site{}) overwrites the result registers before reading them, and nothing in the image may take the function's address",
                if sites == 1 { "" } else { "s" }
            ),
        });
    }
    let recorded = record.then(|| Recorded {
        lines: lines.clone(),
        runs,
        orphans,
        orphan_joins: orphan_joins + hidden.len(),
    });

    let mut result = Decompilation {
        schema_version: profile.decompilation_schema,
        ir_schema_version: ir.schema_version,
        ssa_schema_version: profile.ssa_schema,
        entry: ir.entry,
        status: DecompilationStatus::Complete,
        boundary_confidence: ir.boundary_confidence,
        coverage,
        lines: Vec::new(),
        unknowns: Vec::new(),
        omitted_unknowns: 0,
        confidence: None,
        library_types,
    };
    for issue in &function.issues {
        // An assumed convention is an assumption, counted on its own axis.
        if issue.kind != IssueKind::InferredCallAbi {
            result.unknown(issue.address, issue_reason(issue.kind));
        }
    }
    if function.omitted_issues > 0 {
        result.unknown(
            None,
            format!("{} further issues omitted", function.omitted_issues),
        );
    }
    for (index, block) in function.blocks.iter().enumerate() {
        // A dispatch laid out as a switch goes nowhere but its cases, unless
        // its table evidence takes more than the table's bytes for granted.
        let switched = switches
            .get(&(index as BlockId))
            .is_some_and(|switch| !switch.assumed);
        let address = (block.insn_count > 0)
            .then(|| {
                function
                    .insns
                    .get((block.first_insn + block.insn_count - 1) as usize)
            })
            .flatten()
            .map(|insn| insn.address);
        match &block.term {
            Terminator::IndirectJump { targets, .. } if !targets.is_empty() && !switched => result
                .unknown(
                    address,
                    "indirect jump may continue outside its inferred destinations",
                ),
            Terminator::Switch { .. } => {
                result.unknown(address, "switch dispatch is not structured")
            }
            _ => {}
        }
    }
    if stats.live_unknowns > 0 {
        result.unknown(
            None,
            format!("{} unknown values are read", stats.live_unknowns),
        );
    }
    if limited {
        result.coverage.output_limited = true;
        result.unknown(None, "pseudocode output limit reached");
        lines.push(SourceLine {
            text: "    /* output limit reached */".to_owned(),
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens: Vec::new(),
        });
    }
    // The struct-types layer: the structures the text names, defined
    // above the function. The lines cite nothing; the mechanised check
    // compares the text after them (`type_definition_lines`).
    let definitions: Vec<SourceLine> = decls
        .structs
        .iter()
        .filter(|structure| {
            // A pointer to it (`struct s_1 *v1`), or a frame object of
            // it (`struct s_1 local_48`, the use-types layer).
            let spelled = format!("struct {} ", structure.name);
            lines.iter().any(|line| line.text.contains(&spelled))
        })
        .flat_map(|structure| decls.definition(structure))
        .map(|text| SourceLine {
            text,
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens: Vec::new(),
        })
        .collect();
    if !definitions.is_empty() {
        lines.splice(0..0, definitions);
    }
    result.lines = lines;

    // What became of every instruction no token cites.
    let mut by_value = vec![false; function.insns.len()];
    for value in &function.values {
        for &instruction in function.origins.members(value.origin) {
            if let Some(slot) = by_value.get_mut(instruction as usize) {
                *slot = true;
            }
        }
    }
    let mut ends_block = vec![false; function.insns.len()];
    for block in &function.blocks {
        if block.insn_count > 0
            && matches!(block.term, Terminator::Jump(_) | Terminator::Branch { .. })
            && let Some(slot) =
                ends_block.get_mut((block.first_insn + block.insn_count - 1) as usize)
        {
            *slot = true;
        }
    }
    let mut elided = Vec::new();
    for (index, insn) in function.insns.iter().enumerate() {
        if cited[index] || !matches!(insn.fate, Fate::Lowered | Fate::Opaque) {
            continue;
        }
        let reason = if limited {
            Elimination::OutputLimit
        } else if by_value[index] {
            Elimination::Unobserved
        } else if ends_block[index] {
            Elimination::Structured
        } else {
            Elimination::Forwarded
        };
        elided.push((index as InsnIx, reason));
    }
    Ok((
        Emitted {
            decompilation: result,
            tree,
            elided,
            stats,
        },
        recorded,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::emit::tests::{run_profile, side, text};
    use crate::decompile::profile;
    use crate::decompile::ssa_build::tests::{instruction, read_bits, straight_line};

    #[test]
    fn a_rendered_constant_loses_only_its_integer_cast() {
        assert_eq!(
            without_integer_cast("(uint64_t)\"Max depth exceeded\\n\"", 64),
            Some("\"Max depth exceeded\\n\"")
        );
        assert_eq!(
            without_integer_cast("(uint64_t)L\"Notepad\"", 64),
            Some("L\"Notepad\"")
        );
        assert_eq!(
            without_integer_cast("(uint64_t)&_Py_NoneStruct", 64),
            Some("&_Py_NoneStruct")
        );
        // An interior address and a bare form keep theirs; the width must
        // be the value's.
        assert_eq!(without_integer_cast("((uint64_t)&_gTable + 0x8)", 64), None);
        assert_eq!(without_integer_cast("\"bare\"", 64), None);
        assert_eq!(without_integer_cast("(uint32_t)&name", 64), None);
    }

    #[test]
    fn spu_quadword_text_retains_direction_displacement_and_limit() {
        let constant = |value| IrValue::Constant { value, bits: 32 };
        let binary = |op, left, right| IrValue::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
            bits: 32,
        };
        let mask = |address| {
            binary(
                BinaryOp::And,
                binary(BinaryOp::And, address, read_bits("spu_lslr", 32)),
                constant(0xffff_fff0),
            )
        };
        let lanes = std::sync::Arc::new(std::array::from_fn(|word| RegisterSlice {
            root: format!("spu_r3_w{word}").into(),
            low_bit: 0,
            bits: 32,
        }));
        let mut ir = straight_line(vec![
            instruction(
                0,
                LiftStatus::Exact,
                vec![Effect::SpuLocalStoreQuadword {
                    address: std::sync::Arc::new(mask(binary(
                        BinaryOp::Add,
                        read_bits("spu_r3_w0", 32),
                        constant(0xffff_ffb0),
                    ))),
                    lanes: lanes.clone(),
                    store: false,
                }],
            ),
            instruction(
                4,
                LiftStatus::Exact,
                vec![Effect::SpuLocalStoreQuadword {
                    address: std::sync::Arc::new(mask(constant(0x3_fff0))),
                    lanes,
                    store: true,
                }],
            ),
            instruction(
                8,
                LiftStatus::Exact,
                vec![Effect::Return { stack_pop_bytes: 0 }],
            ),
        ]);
        ir.schema_version = profile::current().ir_schema;
        let output = run_profile(&ir, Some(side("elf", "cell_spu")), profile::current());
        let listing = text(&output);
        assert!(output.fallback.is_none(), "{listing}");
        assert!(
            listing.contains(
                "__spu_load_quadword((((uint32_t)(spu_r3_w0 + 0xffffffb0) & spu_lslr) & 0xfffffff0)"
            ),
            "{listing}"
        );
        assert!(
            listing.contains("__spu_store_quadword(((0x3fff0 & spu_lslr) & 0xfffffff0), "),
            "{listing}"
        );
    }
}
