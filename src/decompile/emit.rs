//! Statement tree of the C-like emitter.
//!
//! The emitter turns simplified HIR into a tree of statements and control
//! constructs, which `emit_text` prints and `eval::run_tree` executes. The
//! tree is the single description of the output: text and evaluation both
//! walk it, so a test that runs the tree runs the structure that is
//! printed.
//!
//! Three decisions shape the tree.
//!
//! Variables. A value read more than once, read in another block, or
//! merged at a join gets a variable. A join's value (phi) is one variable
//! that every incoming path assigns: either the value flowing in is
//! computed straight into it, when the two can share a variable without
//! one overwriting the other while it is still needed, or a copy is placed
//! on the edge. Copies of one edge are parallel: they are ordered so that
//! none reads a variable an earlier one wrote, through fresh temporaries
//! when they form a cycle.
//!
//! Expressions. A pure value with exactly one reader in its own block is
//! folded into that reader, up to a size bound. Folding moves evaluation
//! later, so a folded tree that loads from memory is written out before
//! the next call or other memory write, and before the next store unless
//! that store writes none of the bytes the tree's loads read
//! (`condense_alias`); a folded tree that reads a join variable is written
//! out before that variable is assigned. Nothing is ever moved across a
//! call or a store it could depend on.
//!
//! Control. Blocks are laid out along the dominator tree. A two-way branch
//! whose arms rejoin becomes `if`/`else`; one whose arms never rejoin
//! nests the arm it dominates and continues with the other. A natural loop
//! becomes `while`, `do`/`while` or `while (true)` with `break` and
//! `continue`. A jump-table dispatch whose guard bounds its selector
//! (`switch::recover`) becomes `switch`, whose cases fall into one another
//! where the layout has them meet and `break` to the switch's join
//! otherwise; the guard's out-of-range arm becomes its `default`. Every
//! other edge is a `goto`. No block is emitted twice.

use std::collections::HashMap;

use crate::ir::{Aarch64PacOp, BinaryOp, CallConvention, Effect};
use crate::ssa::Variable;

use super::calls::{CallTable, Frame, entry_stack_offset, stack_pointer};
use super::dom::{self, DomTree, NONE};
use super::hir::{
    BlockId, Class, Function, IntrinsicDef, IssueKind, Op, RetLoc, Target, Terminator, ValueId,
    ValueOp, VarId,
};
use super::id_hash::IdMap;
use super::limits::{Budget, LimitHit, Stage};
use super::liveness::{self, BitMatrix, SparseRows};
use super::origin::InsnIx;
use super::summary::returned_value;
use super::switch::Switches;

/// Nodes of one folded expression.
pub const MAX_TREE_NODES: u32 = 24;
/// Nesting depth of control constructs. Deeper regions stay flat.
pub const MAX_NESTING: usize = 64;
/// Folded values waiting for their reader in one block.
const MAX_PENDING: usize = 48;
/// Values folded into a return statement that is printed again wherever
/// a `goto` to it would be. Two values and their operands stay far below
/// the size at which a folded tree is split, so the statement is the same
/// text at every place.
const MAX_REPEATED_RETURN_NODES: u32 = 2;
/// Join values and their inputs considered for sharing a variable.
const MAX_WEB_CANDIDATES: usize = 4_096;
/// Values that may share one variable.
const MAX_WEB_MEMBERS: usize = 32;
/// Total members of all natural loops.
const MAX_LOOP_MEMBERS: usize = 4_000_000;

pub type VarIx = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitError {
    Limit(LimitHit),
    /// The planner and the tree builder disagreed. A bug, reported instead
    /// of emitting wrong text.
    Internal(&'static str),
}

impl From<LimitHit> for EmitError {
    fn from(limit: LimitHit) -> Self {
        Self::Limit(limit)
    }
}

/// A branch condition: the 1-bit `value`, inverted when `negate` is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cond {
    pub value: ValueId,
    pub negate: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stmt {
    /// `var = <the operation of value>`.
    Assign { var: VarIx, value: ValueId },
    /// `var = <source as an operand>`: a copy on a control-flow edge.
    Copy { var: VarIx, source: ValueId },
    /// `dst = src` between two variables.
    Move { dst: VarIx, src: VarIx },
    /// A store, call, opaque effect or effect intrinsic, run for what it
    /// does. `binds` are its results in the order they are defined.
    Effect { value: ValueId, binds: Vec<ValueId> },
    /// The memory state at a join. Nothing is printed for it.
    MemJoin { phi: ValueId },
    /// A store that saves a preserved register in the function's own
    /// frame, where nothing printed reads it. It runs; it is not printed.
    HiddenSave { value: ValueId },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Node {
    Stmt(Stmt),
    /// Start of a block: a label when a `goto` names it.
    Label(BlockId),
    If {
        block: BlockId,
        cond: Cond,
        then_: Vec<Node>,
        else_: Vec<Node>,
    },
    /// `prelude; while (cond) { body; prelude }`. The prelude holds only
    /// the header's label and memory joins.
    While {
        header: BlockId,
        prelude: Vec<Node>,
        cond: Cond,
        body: Vec<Node>,
    },
    DoWhile {
        latch: BlockId,
        body: Vec<Node>,
        cond: Cond,
    },
    /// `while (true) { body }`.
    Loop {
        header: BlockId,
        body: Vec<Node>,
    },
    Break {
        block: BlockId,
    },
    Continue {
        block: BlockId,
    },
    Goto {
        block: BlockId,
        target: BlockId,
    },
    /// Where an indirect jump out of `block` lands when it goes to
    /// `target` and values must be copied on the way. The copies and a
    /// `goto` to the target follow.
    Landing {
        block: BlockId,
        target: BlockId,
    },
    /// The block's own terminator: a return, tail call, indirect jump,
    /// unrecovered continuation or trap.
    Exit {
        block: BlockId,
    },
    /// `switch (sel) { case ...: body ... }`: the jump table dispatch that
    /// ends `block`. The cases are laid out in order and control falls from
    /// one into the next unless it leaves; a `break` inside leaves the
    /// switch. Without a default, a value no case lists continues after
    /// the switch, which the guard before the dispatch never lets happen.
    Switch {
        block: BlockId,
        sel: ValueId,
        cases: Vec<SwitchCase>,
        default: Option<Vec<Node>>,
    },
}

/// One `case` of a switch: every selector value that continues in `target`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchCase {
    pub values: Vec<u64>,
    pub target: BlockId,
    pub body: Vec<Node>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VarInfo {
    pub bits: u16,
    pub class: Class,
    /// A join variable: assigned on more than one path.
    pub web: bool,
}

/// How a value appears in the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Nothing printed reads it.
    Skip,
    /// A constant, entry value or unknown: printed by name.
    Leaf,
    /// An entry value plus or minus a constant: always printed in place.
    Trivial,
    /// Folded into its reader, or written to a temporary if that fails.
    Fold,
    /// Assigned to a variable where it is defined.
    Var,
    /// A statement run for its effect.
    Effect,
    /// A result of an effect statement.
    Bound,
    /// A memory state.
    Mem,
    Phi,
    /// A register save that is not printed.
    HiddenSave,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TreeStats {
    pub ifs: u32,
    pub loops: u32,
    pub gotos: u32,
    pub breaks: u32,
    pub continues: u32,
    pub edge_copies: u32,
    pub variables: u32,
    pub join_variables: u32,
    pub folded: u32,
    /// Returns printed again where a `goto` to a bare return would be.
    pub repeated_returns: u32,
    /// Short tails ending the function, printed again where a `goto` to
    /// them would be.
    pub duplicated_tails: u32,
    /// Short blocks that pass control on, printed again where a `goto` to
    /// them would be.
    pub duplicated_blocks: u32,
    /// Jump table dispatches laid out as `switch` statements.
    pub switches: u32,
    /// Copies of a tail printed once and jumped to instead
    /// (`structure_merge`): each is one of the `gotos`.
    pub merged_tails: u32,
}

/// Why the layout left an edge as a `goto`. Recorded beside the tree for
/// measurement only; nothing printed or stored reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GotoCause {
    /// An indirect jump's landing continues at its destination.
    Landing,
    /// The control constructs are nested as deep as the layout allows.
    NestingLimit,
    /// The edge goes back to a block that comes earlier and is no header
    /// of an enclosing loop the layout can `continue`: a cycle with more
    /// than one entry, or a back edge to an outer loop's header.
    Retreating,
    /// The edge continues or leaves a loop that encloses the innermost one.
    OuterLoop,
    /// The edge leaves the innermost loop for a block other than the one
    /// its `break` reaches.
    LoopExit,
    /// The edge enters a loop at a block other than its header.
    IntoLoop,
    /// The target is reached from several places and its region holds a
    /// loop, so it cannot be copied.
    SharedLoop,
    /// The target is reached from several places and its region is too
    /// long to copy.
    SharedLarge,
    /// Any other edge.
    Other,
    /// The jump replaces another copy of a tail printed once
    /// (`structure_merge`).
    SharedTail,
}

#[derive(Debug, Clone)]
pub struct Tree {
    pub nodes: Vec<Node>,
    /// The cause of each `goto` the layout made, in the order made.
    pub goto_causes: Vec<GotoCause>,
    /// Variable of each value, or `NONE`.
    pub var_of: Vec<u32>,
    pub kind: Vec<Kind>,
    pub vars: Vec<VarInfo>,
    /// Blocks some `goto` or indirect jump names.
    pub label_used: Vec<bool>,
    /// Preserved registers whose saves to the frame are not printed, in
    /// the order of their saves.
    pub hidden_saves: Vec<String>,
    /// The floats-and-saves layer: registers whose alignment pushes are
    /// not printed (`float_calls`), in the order of the pushes.
    pub hidden_pushes: Vec<String>,
    pub stats: TreeStats,
    /// Jump table bytes the switches of the tree take as the image's
    /// read-only memory, by address.
    pub image: Vec<(u64, u8)>,
    /// The source-returns layer laid the function out as an unoptimized
    /// frame (`source_returns`): the text prints the statements a test runs
    /// first in its condition.
    pub source_returns: bool,
}

impl Tree {
    pub fn var(&self, value: ValueId) -> Option<VarIx> {
        self.var_of
            .get(value as usize)
            .copied()
            .filter(|&var| var != NONE)
    }
}

pub(super) struct RenderedMipsDivision {
    pub left: ValueId,
    pub right: ValueId,
    pub signed: bool,
    pub remainder: bool,
    pub undefined: bool,
    pub check_zero: bool,
    pub check_overflow: bool,
}

impl RenderedMipsDivision {
    pub(super) fn guarded(&self) -> bool {
        self.check_zero || self.check_overflow
    }
}

/// Decide which exceptional inputs remain possible after constant propagation.
pub(super) fn mips_division(function: &Function, id: ValueId) -> Option<RenderedMipsDivision> {
    let Op::Intrinsic { name, args } = &function.value(id).op else {
        return None;
    };
    let IntrinsicDef::Value {
        op: ValueOp::MipsDivide { signed, remainder },
    } = function.intrinsics.get(*name as usize)?
    else {
        return None;
    };
    let [left, right] = args.as_ref() else {
        return None;
    };
    let constant = |id: ValueId| match function.value(id).op {
        Op::Const(value) => Some(value.get() as u32),
        _ => None,
    };
    let left_word = constant(*left);
    let right_word = constant(*right);
    let min = i32::MIN as u32;
    let signed_overflow = *signed && left_word == Some(min) && right_word == Some(u32::MAX);
    let undefined = right_word == Some(0) || signed_overflow;
    Some(RenderedMipsDivision {
        left: *left,
        right: *right,
        signed: *signed,
        remainder: *remainder,
        undefined,
        check_zero: right_word.is_none() && !undefined,
        check_overflow: *signed
            && !undefined
            && left_word.is_none_or(|word| word == min)
            && right_word.is_none_or(|word| word == u32::MAX),
    })
}

/// The operands of a value that the output shows, in print order.
pub fn printed_operands(
    function: &Function,
    calls: &CallTable,
    id: ValueId,
    out: &mut Vec<ValueId>,
) {
    out.clear();
    let value = function.value(id);
    match &value.op {
        Op::Call(site) => {
            let call = calls.of_value(id);
            if let Target::Indirect { value } = site.target
                && call.is_none_or(|call| call.name.is_none())
            {
                out.push(value);
            }
            if let Some(call) = call {
                out.extend(call.args.iter().map(|arg| arg.value));
                out.extend(call.carried.map(|arg| arg.value));
            }
        }
        Op::CallResult { .. }
        | Op::Result { .. }
        | Op::Phi { .. }
        | Op::OpaqueEffect { .. }
        | Op::Const(_)
        | Op::LiveIn(_)
        | Op::Unknown { .. }
        | Op::SlotAddr(_) => {}
        Op::Load { addr, .. } => out.push(*addr),
        Op::Store { addr, v, .. } => match super::vectors::vector_store(function, id) {
            Some((_, vector, address)) => out.extend([address, vector]),
            None => out.extend([*addr, *v]),
        },
        Op::Intrinsic { args, .. } => {
            if let Some(divide) = mips_division(function, id) {
                let (left, right) = (divide.left, divide.right);
                // Match the occurrences printed by the guards and both arms,
                // so a computation reused by the checks can get a variable.
                if divide.check_zero {
                    out.push(right);
                }
                if divide.check_overflow {
                    out.extend([left, right]);
                }
                if divide.guarded() {
                    out.extend([left, right]);
                }
                out.extend([left, right]);
            } else {
                out.extend(
                    args.iter()
                        .copied()
                        .filter(|&arg| function.value(arg).class != Class::Mem),
                );
            }
        }
        // The compare intrinsic holds the operands of the relation.
        Op::FloatCmp { compare, .. } => {
            if let Op::Intrinsic { args, .. } = &function.value(*compare).op {
                out.extend(
                    args.iter()
                        .copied()
                        .filter(|&arg| function.value(arg).class != Class::Mem),
                );
            }
        }
        op => op.for_each_operand(|operand| out.push(operand)),
    }
}

/// Whether `id` is an R5900 128-bit low-64 `Op::Insert` whose upper 64 bits
/// are never observed anywhere in `function`, so only its low 64-bit `v`
/// operand is shown.
pub(super) fn r5900_low64_insert(
    function: &Function,
    upper_observed: &[bool],
    id: ValueId,
) -> Option<ValueId> {
    if upper_observed.is_empty() {
        return None;
    }
    let value = function.value(id);
    if value.bits != 128 || upper_observed.get(id as usize).copied().unwrap_or(true) {
        return None;
    }
    match value.op {
        Op::Insert { lo: 0, v, .. } if function.value(v).bits == 64 => Some(v),
        _ => None,
    }
}

/// Like [`printed_operands`], omitting the untouched upper-64-bit `into`
/// operand of an R5900 128-bit low-64 `Op::Insert` when nothing in `function`
/// ever observes bits `64..128` of that value.
pub(super) fn printed_operands_with_r5900(
    function: &Function,
    calls: &CallTable,
    upper_observed: &[bool],
    id: ValueId,
    out: &mut Vec<ValueId>,
) {
    if let Some(low) = r5900_low64_insert(function, upper_observed, id) {
        out.clear();
        out.push(low);
        return;
    }
    printed_operands(function, calls, id, out);
}

/// Whether any 128-bit value in an R5900 function has its upper 64 bits
/// observed (quadword store, high extract, 128-bit arithmetic/compare, or
/// non-scalar intrinsic). Returns `(has_r5900_gpr, observed_per_value)`.
pub(super) fn r5900_upper_observed_map(function: &Function) -> (bool, Vec<bool>) {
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
    let source_reads_upper64 = |source: &crate::ir::Value| -> bool {
        matches!(
            source,
            crate::ir::Value::Read { location }
                if matches!(
                    location.as_ref(),
                    crate::ir::Location::Register { slice }
                        if u16::from(slice.low_bit) + u16::from(slice.bits) > 64
                )
        )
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
                                    if match effect.as_ref() {
                                        Effect::R5900Unaligned { .. }
                                        | Effect::R5900System { .. } => true,
                                        Effect::R5900Float { sources, .. } => {
                                            !sources.iter().any(source_reads_upper64)
                                        }
                                        _ => false,
                                    }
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

/// The operands of a block's terminator that the output shows.
pub fn terminator_operands(
    function: &Function,
    calls: &CallTable,
    block: BlockId,
    out: &mut Vec<ValueId>,
) {
    out.clear();
    match &function.blocks[block as usize].term {
        Terminator::Jump(_) | Terminator::Unrecovered { .. } | Terminator::NoReturn => {}
        Terminator::Branch { cond, then_, else_ } => {
            if then_ != else_ {
                out.push(*cond);
            }
        }
        Terminator::Switch { sel, .. } => out.push(*sel),
        Terminator::Return { target, values, .. } => {
            out.extend(pac_lr_return_target(function, *target));
            match pair_returned(function, values) {
                Some((low, high)) => out.extend([low, high]),
                None => out.extend(returned(function, values)),
            }
        }
        Terminator::TailCall { site, .. } => {
            let call = calls.of_block(block);
            if let Target::Indirect { value } = site.target
                && call.is_none_or(|call| call.name.is_none())
            {
                out.push(value);
            }
            if let Some(call) = call {
                out.extend(call.args.iter().map(|arg| arg.value));
            }
        }
        Terminator::IndirectJump { target, .. } => out.push(*target),
    }
}

/// A PAC-LR authentication that still determines the return target after
/// simplification. Keep its target observable in the symbolic decompilation.
pub(super) fn pac_lr_return_target(
    function: &Function,
    target: Option<ValueId>,
) -> Option<ValueId> {
    let target = target?;
    let Op::Result { of, index: 0 } = function.value(target).op else {
        return None;
    };
    let Op::Intrinsic { name, .. } = function.value(of).op else {
        return None;
    };
    let IntrinsicDef::Effect { effect, .. } = function.intrinsics.get(name as usize)? else {
        return None;
    };
    matches!(
        effect.as_ref(),
        Effect::Aarch64PointerAuth {
            op: Aarch64PacOp::Authenticate,
            modifier2: Some(_),
            ..
        }
    )
    .then_some(target)
}

/// The value a return statement shows: what reaches the integer return
/// register, when the function itself produced it, or what reaches XMM0
/// where the return observes it (see [`returned_at`]).
pub fn returned(function: &Function, values: &[(RetLoc, ValueId)]) -> Option<ValueId> {
    returned_at(function, values).map(|(_, value)| value)
}

/// Whether `target` is an operand of a value, or of a terminator other
/// than a return.
fn has_non_return_reader(function: &Function, target: ValueId) -> bool {
    function.values.iter().any(|value| {
        let mut read = false;
        value
            .op
            .for_each_operand(|operand| read |= operand == target);
        read
    }) || function.blocks.iter().any(|block| {
        let mut read = false;
        if !matches!(block.term, Terminator::Return { .. }) {
            block
                .term
                .for_each_operand(|operand| read |= operand == target);
        }
        read
    })
}

/// Whether `id` is the register result of a PowerPC floating-point
/// operation (`Effect::PowerFloat` other than a store or a compare).
fn power_float_result(function: &Function, id: ValueId) -> bool {
    let Op::Result { of, .. } = function.value(id).op else {
        return false;
    };
    let Op::Intrinsic { name, .. } = function.value(of).op else {
        return false;
    };
    matches!(
        function.intrinsics.get(name as usize),
        Some(IntrinsicDef::Effect { effect, .. })
            if matches!(effect.as_ref(), Effect::PowerFloat { op, .. }
                if !op.is_store() && !op.is_comparison())
    )
}

/// Whether the value F1 holds at a PowerPC return is the function's
/// floating-point result (the PowerPC profile layer). The PowerPC ABIs return `float`
/// and `double` alike in F1, in double format (a `float` result is a double
/// rounded to single precision), so the value is always shown as the
/// 64-bit `double` lane.
///
/// On every path into the return F1 must hold a value the function put
/// there: the result of a floating-point operation, a constant, another
/// register moved in (`fmr`), or a value loaded from memory. What a call
/// left in F1 (or an unknown) is no result. A computed result is returned
/// even when the function also stores or compares it. A value that was only
/// loaded is returned only when nothing else reads it: a copy helper
/// (`lfs f1, 0(r3); stfs f1, 0(r4)`) loads F1 to store it, not to return it.
fn power_f1_returned(function: &Function, value: ValueId) -> bool {
    let mut seen: Vec<ValueId> = Vec::new();
    let mut work = vec![(value, 0_u8)];
    let mut loaded = false;
    while let Some((id, depth)) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        match &function.value(id).op {
            Op::Phi { inputs, .. } if depth < 6 && seen.len() < 64 => {
                work.extend(inputs.iter().map(|&(_, input)| (input, depth + 1)));
            }
            Op::Phi { .. } | Op::CallResult { .. } | Op::Unknown { .. } => return false,
            Op::LiveIn(_) | Op::Const(_) => {}
            _ if power_float_result(function, id) => {}
            _ => loaded = true,
        }
    }
    !loaded
        || (!super::calls::leftover(function, value, true)
            && !has_non_return_reader(function, value))
}

/// Whether the V1 value `value` that reaches a return of Xbox 360 code is
/// the function's vector result: the function put it there on every path,
/// itself, and nothing else reads it.
fn power_v1_returned(function: &Function, value: ValueId) -> bool {
    let mut seen: Vec<ValueId> = Vec::new();
    let mut work = vec![value];
    let mut made = false;
    while let Some(id) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        if seen.len() >= 64 {
            return false;
        }
        seen.push(id);
        match &function.value(id).op {
            Op::Phi { inputs, .. } => work.extend(inputs.iter().map(|&(_, input)| input)),
            Op::CallResult { .. } | Op::Unknown { .. } => return false,
            Op::LiveIn(_) => {}
            _ => made = true,
        }
    }
    made && !has_non_return_reader(function, value)
}

/// Whether `id` is the register result of an R5900 floating-point or VU0
/// scalar/vector operation (`R5900Float`, `R5900Vector`).
fn r5900_float_result(function: &Function, id: ValueId) -> bool {
    let mut current = id;
    for _ in 0..4 {
        match function.value(current).op {
            Op::Extract { v, .. } | Op::Ext { v, .. } => current = v,
            Op::Result { of, .. } => {
                let Op::Intrinsic { name, .. } = function.value(of).op else {
                    return false;
                };
                return matches!(
                    function.intrinsics.get(name as usize),
                    Some(IntrinsicDef::Effect { effect, .. })
                        if matches!(
                            effect.as_ref(),
                            Effect::R5900Float { .. } | Effect::R5900Vector { .. }
                        )
                );
            }
            _ => return false,
        }
    }
    false
}

/// Whether the value `$f0` holds at an R5900 return is the function's
/// floating-point result: computed float/VU0 results (even if also stored or
/// compared) or constants/entry moves, plus loads that are not copied away.
fn r5900_f0_returned(function: &Function, value: ValueId) -> bool {
    let mut seen: Vec<ValueId> = Vec::new();
    let mut work = vec![(value, 0_u8)];
    let mut loaded = false;
    while let Some((id, depth)) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        match &function.value(id).op {
            Op::Phi { inputs, .. } if depth < 6 && seen.len() < 64 => {
                work.extend(inputs.iter().map(|&(_, input)| (input, depth + 1)));
            }
            Op::Phi { .. } | Op::CallResult { .. } | Op::Unknown { .. } => return false,
            Op::LiveIn(_) | Op::Const(_) => {}
            _ if r5900_float_result(function, id) => {}
            _ => loaded = true,
        }
    }
    !loaded
        || (!super::calls::leftover(function, value, true)
            && !has_non_return_reader(function, value))
}

/// [`returned`] with the register that holds the value.
///
/// A return observes a floating-point return register only where a value
/// reaches it that the function computed and nothing else shows (semantic
/// rows 74 and 83, `xmm_results`): a compiler leaves such a value there to
/// return it. The Microsoft x64 and System V AMD64 conventions return it in
/// XMM0, AAPCS64 in V0, so that value is what the return shows unless the
/// function also made a value in the integer return register for this
/// return alone. What the integer register holds is no such value when it
/// is a leftover (`calls::leftover`): the result an earlier call left
/// there, the entry stack pointer, a value an instruction of the function
/// reads. Where both registers hold a value made for the return, the two
/// contend, the integer one is shown as before and the function keeps its
/// floating-point issue.
///
/// A return that some path reaches with the floating-point register as the
/// function received it, or unknown, shows no floating-point value
/// (`returned_value`): whether that path returns the function's first
/// floating-point parameter or nothing is not known, and the function
/// keeps its issue.
///
/// A return that observes the second integer return register (the
/// pair-results layer) shows the integer register's value whatever it is:
/// it is the low half of the pair, and the register as the function
/// received it is a value the pair hands on.
pub fn returned_at(function: &Function, values: &[(RetLoc, ValueId)]) -> Option<(RetLoc, ValueId)> {
    returned_under(function, values, function.explicit_returns)
}

/// [`returned`] as it is without the explicit-returns layer: the value a
/// declaration is typed from. The layer states what a register holds at a
/// return that showed nothing; the function's declared result, which its
/// callers read without the layer, stays the one the other returns give.
pub fn declared_returned(function: &Function, values: &[(RetLoc, ValueId)]) -> Option<ValueId> {
    returned_under(function, values, false).map(|(_, value)| value)
}

fn returned_under(
    function: &Function,
    values: &[(RetLoc, ValueId)],
    explicit: bool,
) -> Option<(RetLoc, ValueId)> {
    let pair = values
        .iter()
        .any(|(loc, _)| matches!(loc, RetLoc::Second(_)));
    let integer = values.iter().find_map(|&(loc, value)| match loc {
        RetLoc::Integer(var) if pair || returned_value(function, var, value) => Some((loc, value)),
        _ => None,
    });
    let float = values.iter().find_map(|&(loc, value)| match loc {
        RetLoc::Vector(var) if returned_value(function, var, value) => {
            if function.var_is(var, "ppc_f1") {
                power_f1_returned(function, value).then_some((loc, value))
            } else if function.var_is(var, "ppc_v1") {
                power_v1_returned(function, value).then_some((loc, value))
            } else if function.var_is(var, "r5900_f0") {
                r5900_f0_returned(function, value).then_some((loc, value))
            } else if function.var_is(var, "xmm0")
                || function.var_is(var, "v0")
                || function.var_is(var, "arm_d0")
            {
                // The lane itself where the register holds it zero-extended;
                // nothing where it holds a vector.
                vector_lane(function, var, value).map(|(shown, _)| (loc, shown))
            } else {
                None
            }
        }
        _ => None,
    });
    match (integer, float) {
        (Some((_, value)), Some(float)) => {
            if super::calls::leftover(function, value, true) {
                Some(float)
            } else {
                integer
            }
        }
        // The explicit-returns layer: a return that would show nothing
        // states what the integer return register holds.
        (None, None) if explicit => left_integer(function, values, function.explicit_entry_returns),
        (None, float) => float,
        (integer, None) => integer,
    }
}

/// The integer return register of a return and the value it holds, where
/// the explicit-returns layer states it at a return that shows nothing
/// without the layer. With `entry` (the register is an argument register
/// of the convention) the register's entry value is stated. Without it
/// that value, alone or joined with other values, is not: no caller set
/// it, the path returns no result, and C has no `return` with a value
/// that leaves the register as it is. Under either, what a callee
/// declared without a result left in the register
/// (`Function::void_leftovers`) is not stated, alone or joined: the callee
/// set no result, so the path returns none either.
pub(super) fn left_integer(
    function: &Function,
    values: &[(RetLoc, ValueId)],
    entry: bool,
) -> Option<(RetLoc, ValueId)> {
    let (loc, value) = values
        .iter()
        .copied()
        .find(|(loc, _)| matches!(loc, RetLoc::Integer(_)))?;
    let RetLoc::Integer(var) = loc else {
        return None;
    };
    let unset = reaches(function, value, |op| match *op {
        Op::LiveIn(same) => !entry && same == var,
        Op::Unknown { var: same, cause } => same == var && function.void_leftovers.contains(&cause),
        _ => false,
    });
    (!unset).then_some((loc, value))
}

/// Whether `value` is one `found` accepts or a join that some path reaches
/// with one (the walk of `summary::returned_value`).
fn reaches(function: &Function, value: ValueId, found: impl Fn(&Op) -> bool) -> bool {
    let mut seen: smallvec::SmallVec<[ValueId; 16]> = smallvec::SmallVec::new();
    let mut work: smallvec::SmallVec<[(ValueId, u8); 16]> = smallvec::smallvec![(value, 0u8)];
    while let Some((id, depth)) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        match &function.value(id).op {
            op if found(op) => return true,
            Op::Phi { inputs, .. } if depth < 8 && seen.len() < 64 => {
                work.extend(inputs.iter().map(|&(_, input)| (input, depth + 1)));
            }
            _ => {}
        }
    }
    false
}

/// The register whose entry value a return shows only under the
/// explicit-returns layer (`explicit_returns`): the path left the integer
/// return register as the function received it, or (the flag) a join that
/// some path reaches with it so. The text names the parameter there, or
/// says that the register is none.
pub fn returned_entry_register(
    function: &Function,
    values: &[(RetLoc, ValueId)],
) -> Option<(VarId, bool)> {
    if !function.explicit_returns {
        return None;
    }
    let (RetLoc::Integer(var), value) = returned_at(function, values)? else {
        return None;
    };
    // Only a return the layer states: one that shows a value without it
    // reaches no entry value.
    if returned_under(function, values, false).is_some() {
        return None;
    }
    let entry = |op: &Op| matches!(*op, Op::LiveIn(same) if same == var);
    if entry(&function.value(value).op) {
        return Some((var, false));
    }
    reaches(function, value, entry).then_some((var, true))
}

/// The two halves a return statement shows as a pair (the pair-results
/// layer, `pair_results`): the integer return register's value and the
/// second integer return register's, when the return observes the second
/// and shows the first, not a floating-point value.
pub fn pair_returned(
    function: &Function,
    values: &[(RetLoc, ValueId)],
) -> Option<(ValueId, ValueId)> {
    let high = values.iter().find_map(|&(loc, value)| match loc {
        RetLoc::Second(_) => Some(value),
        _ => None,
    })?;
    match returned_at(function, values)? {
        (RetLoc::Integer(_), low) => Some((low, high)),
        _ => None,
    }
}

/// Whether the pairs the function's returns hold are proven: the
/// pair-results layer (`pair_results::settle`) left no issue of a second
/// register that may or may not hold a result.
pub fn pair_proven(function: &Function) -> bool {
    !function.issues.iter().any(|issue| {
        matches!(
            issue.kind,
            IssueKind::SecondResultInX1 | IssueKind::SecondResultInRdx
        )
    })
}

/// The halves a return statement prints as `zw_pair(low, high)`: a
/// [`pair_returned`] pair the evidence proves.
pub fn shown_pair(function: &Function, values: &[(RetLoc, ValueId)]) -> Option<(ValueId, ValueId)> {
    pair_returned(function, values).filter(|_| pair_proven(function))
}

/// The second register's value and name at a return whose pair is not
/// proven: the return statement prints the first register's value as
/// before and names this one in a comment after it.
pub fn unproven_second(
    function: &Function,
    values: &[(RetLoc, ValueId)],
) -> Option<(ValueId, String)> {
    let (_, high) = pair_returned(function, values)?;
    if pair_proven(function) {
        return None;
    }
    let register = values.iter().find_map(|&(loc, _)| match loc {
        RetLoc::Second(var) => Some(function.var_name(var)),
        _ => None,
    })?;
    Some((high, register))
}

/// Whether some return of the function prints a pair ([`shown_pair`]):
/// the function is declared `uint128_t`.
pub fn returns_pair(function: &Function) -> bool {
    function.blocks.iter().any(|block| {
        matches!(&block.term, Terminator::Return { values, .. }
            if shown_pair(function, values).is_some())
    })
}

/// The value a return statement shows when it is XMM0's.
pub fn float_returned(function: &Function, values: &[(RetLoc, ValueId)]) -> Option<ValueId> {
    match returned_at(function, values) {
        Some((RetLoc::Vector(_), value)) => Some(value),
        _ => None,
    }
}

/// The lane of the XMM0 value a return statement shows.
pub fn float_returned_lane(
    function: &Function,
    values: &[(RetLoc, ValueId)],
) -> Option<super::calls::FloatLane> {
    let (shown, _) = returned_at(function, values)?;
    float_returned(function, values)?;
    if function.var_is(shown.var(), "ppc_v1") {
        return Some(super::calls::FloatLane::Register);
    }
    values.iter().find_map(|&(loc, value)| match loc {
        RetLoc::Vector(var) if function.var_is(var, "ppc_f1") => {
            Some(super::calls::FloatLane::Double)
        }
        RetLoc::Vector(var) if function.var_is(var, "ppc_v1") => None,
        RetLoc::Vector(var) if function.var_is(var, "r5900_f0") => {
            Some(super::calls::FloatLane::Float)
        }
        RetLoc::Vector(var) => vector_lane(function, var, value).map(|(_, lane)| lane),
        _ => None,
    })
}

/// The value a return shows from its floating-point return register and
/// the value's lane: `calls::float_lane` for XMM0 and V0; for the AAPCS32
/// VFP register D0, [`arm32_d0_lane`].
fn vector_lane(
    function: &Function,
    var: VarId,
    value: ValueId,
) -> Option<(ValueId, super::calls::FloatLane)> {
    if function.var_is(var, "arm_d0") {
        arm32_d0_lane(function, value, 0)
    } else {
        super::calls::float_lane(function, value)
    }
}

/// The result the hard-float AAPCS32 returns in D0, and its lane: the
/// single-precision S0 (the low word) where the function last wrote S0
/// alone, the double-precision D0 where it wrote the whole register; at a
/// join, the lane every path agrees on, shown as the joined register.
/// Nothing where the last write was of S1 alone, or the paths disagree.
fn arm32_d0_lane(
    function: &Function,
    value: ValueId,
    depth: u8,
) -> Option<(ValueId, super::calls::FloatLane)> {
    use super::calls::FloatLane;
    if function.value(value).bits != 64 {
        return None;
    }
    match &function.value(value).op {
        Op::Insert { lo: 0, v, .. } if function.value(*v).bits == 32 => {
            Some((*v, FloatLane::Float))
        }
        Op::Insert { .. } | Op::LiveIn(_) | Op::Unknown { .. } => None,
        Op::Phi { inputs, .. } if depth < 4 && inputs.len() <= 16 => {
            let mut lane = None;
            for &(_, input) in inputs.iter() {
                if input == value {
                    continue;
                }
                let (_, here) = arm32_d0_lane(function, input, depth + 1)?;
                if lane.is_some_and(|lane| lane != here) {
                    return None;
                }
                lane = Some(here);
            }
            lane.map(|lane| (value, lane))
        }
        Op::Phi { .. } => None,
        _ => Some((value, FloatLane::Double)),
    }
}

/// The name of the floating-point return register a return statement
/// shows: `xmm0` for the Microsoft x64 and System V AMD64 conventions,
/// `v0` for AAPCS64.
pub fn float_returned_register(
    function: &Function,
    values: &[(RetLoc, ValueId)],
) -> Option<String> {
    float_returned(function, values)?;
    values.iter().find_map(|&(loc, _)| match loc {
        RetLoc::Vector(var) => Some(function.var_name(var)),
        _ => None,
    })
}

fn is_trivial(function: &Function, id: ValueId) -> bool {
    let leaf = |id: ValueId| matches!(function.value(id).op, Op::Const(_) | Op::LiveIn(_));
    match &function.value(id).op {
        Op::Bin(BinaryOp::Add | BinaryOp::Subtract, a, b) => leaf(*a) && leaf(*b),
        _ => false,
    }
}

/// Whether running the value changes memory or prevents moving a load past it.
pub(crate) fn writes_memory(function: &Function, id: ValueId) -> bool {
    match &function.value(id).op {
        Op::Store { .. } | Op::Call(_) | Op::Aarch64DitWrite { .. } => true,
        Op::OpaqueEffect { memory, .. } => *memory,
        Op::Intrinsic { name, .. } => match function.intrinsics.get(*name as usize) {
            Some(IntrinsicDef::Effect {
                writes,
                side_effect,
                ..
            }) => {
                *side_effect
                    || writes.iter().any(|&var| {
                        function
                            .vars
                            .get(usize::from(var))
                            .is_some_and(|var| var.class == Class::Mem)
                    })
            }
            _ => false,
        },
        _ => false,
    }
}

struct LoopInfo {
    latches: Vec<u32>,
    /// Sorted blocks of the natural loop, header included.
    members: Vec<u32>,
}

impl LoopInfo {
    fn contains(&self, block: u32) -> bool {
        self.members.binary_search(&block).is_ok()
    }
}

struct Graph {
    dom: DomTree,
    /// Immediate post-dominator, or `NONE` when paths from the block reach
    /// no common block before leaving the function.
    ipdom: Vec<u32>,
    /// Blocks each block dominates, itself included.
    subtree: Vec<u32>,
    loops: Vec<Option<LoopInfo>>,
}

/// Immediate post-dominators: dominators of the reversed graph from one
/// virtual exit that every block without a successor leads to.
///
/// With `dom`, the edges back to a loop's header are left out, so that
/// inside a loop the arms of a branch meet where one iteration's paths
/// meet. Without it, loops are kept whole, and a loop's header is
/// post-dominated by the block where the paths leaving the loop meet.
///
/// Edges into a block of `exits` are left out, and a block all of whose
/// successors are left out leads to the virtual exit instead, as does the
/// header of a loop all of whose exits are left out (`sealed`). Such a block
/// only leaves the function: it is nested where it is dominated or copied
/// to each place that reaches it, so a path through it never has to meet
/// the others. A branch whose other paths meet again is then laid out as
/// an `if` up to that meeting point, with the leaving path inside it.
fn post_dominators(
    function: &Function,
    dom: Option<&DomTree>,
    exits: &[bool],
    sealed: &[bool],
    open_cycles: Option<&[u32]>,
    budget: &mut Budget,
) -> Result<Vec<u32>, LimitHit> {
    let count = function.blocks.len();
    let exit = count as u32;
    let mut reversed_succs: Vec<dom::Edges> = vec![dom::Edges::new(); count + 1];
    let mut reversed_preds: Vec<dom::Edges> = vec![dom::Edges::new(); count + 1];
    for (index, block) in function.blocks.iter().enumerate() {
        let mut kept = 0;
        for &target in &block.succs {
            budget.spend(1)?;
            if exits.get(target as usize).copied().unwrap_or(false) {
                continue;
            } else if !dom.is_some_and(|dom| {
                dom.rpo_index[target as usize] <= dom.rpo_index[index]
                    && dom.dominates(target, index as u32)
            }) {
                kept += 1;
                reversed_succs[target as usize].push(index as u32);
                reversed_preds[index].push(target);
            }
        }
        if kept == 0 || sealed.get(index).copied().unwrap_or(false) {
            reversed_succs[count].push(index as u32);
            reversed_preds[index].push(exit);
        }
    }
    // A cycle none of whose kept edges leads on to the exit (one with more
    // than one entry, which no natural loop header seals, or one whose
    // every exit only leaves) leaves every block in front of it without a
    // post-dominator. The first such block in reverse postorder, the
    // cycle's first entry on the way from the function's entry, leads to
    // the exit too, as a sealed loop's header does; repeated until every
    // block reaches the exit.
    if let Some(order) = open_cycles {
        let mut reached = vec![false; count + 1];
        let mut work = vec![exit];
        reached[count] = true;
        fn spread(
            work: &mut Vec<u32>,
            reached: &mut [bool],
            reversed_succs: &[dom::Edges],
            budget: &mut Budget,
        ) -> Result<(), LimitHit> {
            while let Some(node) = work.pop() {
                for &next in &reversed_succs[node as usize] {
                    budget.spend(1)?;
                    if !std::mem::replace(&mut reached[next as usize], true) {
                        work.push(next);
                    }
                }
            }
            Ok(())
        }
        spread(&mut work, &mut reached, &reversed_succs, budget)?;
        let mut position = vec![u32::MAX; count];
        for (index, &block) in order.iter().enumerate() {
            if let Some(slot) = position.get_mut(block as usize) {
                *slot = index as u32;
            }
        }
        // The head of a cycle that does not reach the exit: the target of a
        // kept edge that goes back in reverse postorder, latest first, so
        // that a cycle every other one leads into is joined first.
        let mut heads: Vec<u32> = Vec::new();
        for (index, preds) in reversed_preds.iter().enumerate().take(count) {
            for &target in preds {
                budget.spend(1)?;
                if target != exit
                    && !reached[index]
                    && position[target as usize] <= position[index]
                    && position[target as usize] != u32::MAX
                {
                    heads.push(target);
                }
            }
        }
        heads.sort_unstable_by_key(|&head| std::cmp::Reverse(position[head as usize]));
        heads.dedup();
        let rest: Vec<u32> = order.to_vec();
        for block in heads.into_iter().chain(rest) {
            if (block as usize) < count && !reached[block as usize] {
                reversed_succs[count].push(block);
                reversed_preds[block as usize].push(exit);
                reached[block as usize] = true;
                work.push(block);
                spread(&mut work, &mut reached, &reversed_succs, budget)?;
            }
        }
    }
    let post = dom::dominators_from(&reversed_succs, &reversed_preds, exit, budget)?;
    Ok((0..count)
        .map(|index| match post.idom[index] {
            parent if parent == exit => NONE,
            parent => parent,
        })
        .collect())
}

/// Cycles with more than one entry, laid out as loops (readability layer).
///
/// For each edge that goes back in reverse postorder to a block that does
/// not dominate its source, the cycle is every block that both is reached
/// from that block and reaches it (its strongly connected component), and
/// the block is its header when it is the cycle's first block in reverse
/// postorder and heads no natural loop. The layout then reaches every
/// other entry from outside the cycle only by copying the short region
/// from that entry up to the header, which it does where the header is
/// what follows the enclosing construct, or by a `goto` as before. Running
/// the tree runs the same blocks in the same order either way.
fn irreducible_loops(
    succs: &[&[u32]],
    preds: &[&[u32]],
    dom: &DomTree,
    loops: &mut [Option<LoopInfo>],
    mut total: usize,
    budget: &mut Budget,
) -> Result<(), LimitHit> {
    let count = succs.len();
    let mut forward = vec![NONE; count];
    let mut backward = vec![NONE; count];
    let mut tried = vec![false; count];
    for (index, &block) in succs.iter().enumerate() {
        if dom.idom[index] == NONE {
            continue;
        }
        for &target in block {
            budget.spend(1)?;
            let head = target as usize;
            if dom.idom[head] == NONE
                || dom.rpo_index[head] > dom.rpo_index[index]
                || dom.dominates(target, index as u32)
                || loops[head].is_some()
                || std::mem::replace(&mut tried[head], true)
            {
                continue;
            }
            // The component of `target`.
            let stamp = target;
            let mut work = vec![target];
            forward[head] = stamp;
            while let Some(node) = work.pop() {
                for &next in succs[node as usize] {
                    budget.spend(1)?;
                    if forward[next as usize] != stamp && dom.idom[next as usize] != NONE {
                        forward[next as usize] = stamp;
                        work.push(next);
                    }
                }
            }
            let mut members = vec![target];
            backward[head] = stamp;
            work.push(target);
            while let Some(node) = work.pop() {
                for &prev in preds[node as usize] {
                    budget.spend(1)?;
                    if backward[prev as usize] != stamp
                        && forward[prev as usize] == stamp
                        && dom.idom[prev as usize] != NONE
                    {
                        backward[prev as usize] = stamp;
                        members.push(prev);
                        work.push(prev);
                    }
                }
            }
            // The header comes first among the members, and no member is
            // already a header: the cycle is laid out from its first block.
            if members.len() < 2
                || backward[index] != stamp
                || members.iter().any(|&member| {
                    dom.rpo_index[member as usize] < dom.rpo_index[head]
                        || (member != target
                            && loops[member as usize].as_ref().is_some_and(|inner| {
                                inner
                                    .members
                                    .iter()
                                    .any(|&block| backward[block as usize] != stamp)
                            }))
                })
            {
                continue;
            }
            total += members.len();
            if total > MAX_LOOP_MEMBERS {
                return Ok(());
            }
            members.sort_unstable();
            let latches = preds[head]
                .iter()
                .copied()
                .filter(|pred| members.binary_search(pred).is_ok())
                .collect();
            loops[head] = Some(LoopInfo { latches, members });
        }
    }
    Ok(())
}

impl Graph {
    fn new(function: &Function, budget: &mut Budget, readable: bool) -> Result<Self, LimitHit> {
        let count = function.blocks.len();
        let succs: Vec<&[u32]> = function
            .blocks
            .iter()
            .map(|block| block.succs.as_slice())
            .collect();
        let preds: Vec<&[u32]> = function
            .blocks
            .iter()
            .map(|block| block.preds.as_slice())
            .collect();
        let dom = dom::dominators_from(&succs, &preds, 0, budget)?;
        // Filled in once the blocks that only leave are known.
        let ipdom = Vec::new();
        let mut subtree = vec![1u32; count];
        for &node in dom.rpo.iter().rev() {
            let parent = dom.idom[node as usize];
            if parent != NONE && parent != node {
                subtree[parent as usize] += subtree[node as usize];
            }
        }
        // Natural loops: every edge to a block that dominates its source.
        let mut latches: Vec<Vec<u32>> = vec![Vec::new(); count];
        for (index, &block) in succs.iter().enumerate() {
            for &target in block {
                budget.spend(1)?;
                if dom.dominates(target, index as u32) {
                    latches[target as usize].push(index as u32);
                }
            }
        }
        let mut loops: Vec<Option<LoopInfo>> = (0..count).map(|_| None).collect();
        let mut stamp = vec![NONE; count];
        let mut total = 0usize;
        for header in 0..count {
            if latches[header].is_empty() {
                continue;
            }
            let mut members = vec![header as u32];
            stamp[header] = header as u32;
            let mut work = Vec::new();
            for &latch in &latches[header] {
                if stamp[latch as usize] != header as u32 {
                    stamp[latch as usize] = header as u32;
                    members.push(latch);
                    work.push(latch);
                }
            }
            while let Some(block) = work.pop() {
                for &pred in preds[block as usize] {
                    budget.spend(1)?;
                    // A predecessor the header does not dominate is not
                    // reachable from the entry.
                    if stamp[pred as usize] != header as u32 && dom.idom[pred as usize] != NONE {
                        stamp[pred as usize] = header as u32;
                        members.push(pred);
                        work.push(pred);
                    }
                }
            }
            total += members.len();
            if total > MAX_LOOP_MEMBERS {
                // The remaining loops stay unstructured.
                break;
            }
            members.sort_unstable();
            loops[header] = Some(LoopInfo {
                latches: std::mem::take(&mut latches[header]),
                members,
            });
        }
        if readable && total <= MAX_LOOP_MEMBERS {
            irreducible_loops(&succs, &preds, &dom, &mut loops, total, budget)?;
        }
        Ok(Self {
            dom,
            ipdom,
            subtree,
            loops,
        })
    }
}

/// Where each value is defined: block and position, a phi before every
/// body value.
struct Positions {
    block: Vec<u32>,
    index: Vec<i64>,
}

impl Positions {
    fn new(function: &Function) -> Self {
        let mut block = vec![NONE; function.values.len()];
        let mut index = vec![0i64; function.values.len()];
        for (number, source) in function.blocks.iter().enumerate() {
            for &phi in &source.phis {
                block[phi as usize] = number as u32;
                index[phi as usize] = -1;
            }
            for (position, &id) in source.body.iter().enumerate() {
                block[id as usize] = number as u32;
                index[id as usize] = position as i64;
            }
        }
        Self { block, index }
    }
}

#[derive(Clone)]
struct Plan {
    kind: Vec<Kind>,
    var_of: Vec<u32>,
    vars: Vec<VarInfo>,
    /// Results of each effect statement, in definition order.
    binds: IdMap<ValueId, Vec<ValueId>>,
    hidden_saves: Vec<String>,
    hidden_pushes: Vec<String>,
    r5900_upper_observed: Vec<bool>,
}

/// The operand of a byte swap of a whole value (`Value::ByteSwap` with one
/// lane), as the big-endian PowerPC lifter wraps every memory access.
pub(crate) fn whole_byte_swap(function: &Function, id: ValueId) -> Option<ValueId> {
    let value = function.value(id);
    let Op::Intrinsic { name, args } = &value.op else {
        return None;
    };
    let Some(IntrinsicDef::Value {
        op: ValueOp::ByteSwap { lane_bits },
    }) = function.intrinsics.get(*name as usize)
    else {
        return None;
    };
    match args.as_ref() {
        [arg] if *lane_bits == value.bits => Some(*arg),
        _ => None,
    }
}

/// Values whose every reader is a store of that value (not its address and
/// not a join, a terminator or any other operation).
fn read_only_as_stored_values(function: &Function) -> Vec<bool> {
    let count = function.values.len();
    let mut stored = vec![false; count];
    let mut other = vec![false; count];
    for block in &function.blocks {
        for &phi in &block.phis {
            function
                .value(phi)
                .op
                .for_each_operand(|operand| other[operand as usize] = true);
        }
        for &id in &block.body {
            let op = &function.value(id).op;
            match op {
                Op::Store { v, .. } => {
                    let mut seen = false;
                    op.for_each_operand(|operand| {
                        if operand == *v && !seen {
                            seen = true;
                        } else {
                            other[operand as usize] = true;
                        }
                    });
                    stored[*v as usize] = true;
                }
                _ => op.for_each_operand(|operand| other[operand as usize] = true),
            }
        }
        block
            .term
            .for_each_operand(|operand| other[operand as usize] = true);
    }
    stored
        .iter()
        .zip(&other)
        .map(|(&stored, &other)| stored && !other)
        .collect()
}

/// Code whose memory is big-endian (32-bit and big-endian 64-bit PowerPC,
/// big-endian MIPS): its loads and stores print in the target's byte order.
pub(crate) fn big_endian_memory(convention: Option<CallConvention>) -> bool {
    matches!(
        convention,
        Some(
            CallConvention::Ppc64ElfV1
                | CallConvention::Xbox360
                | CallConvention::Ppc32Sysv
                | CallConvention::Sparc32
                | CallConvention::Sparc64
                | CallConvention::M68kGcc
                | CallConvention::Mips32O32Be
                | CallConvention::MipsN32Be
                | CallConvention::MipsN64Be
        )
    )
}

/// Mark the stores that only save a preserved register, or AArch64's link
/// register (x30, the return address).
///
/// Such a store writes the entry value of a register the convention
/// preserves (or of x30) to a slot of the function's own frame, and nothing printed
/// loads from that slot or takes its address: the only reader is the
/// restore before a return, which is not printed either. Leaving the pair
/// out rests on two assumptions that the caller counts: no access through
/// another pointer reaches the slot, and a caller does not read below its
/// own frame after the return.
/// Whether a tail call of the function passes the entry value of `var` on
/// as an argument.
fn passes_on_entry_value(function: &Function, var: VarId) -> bool {
    function.blocks.iter().any(|block| match &block.term {
        Terminator::TailCall { site, .. } => site.args.iter().any(|arg| {
            arg.loc == super::hir::ArgLoc::Register(var)
                && matches!(function.value(arg.value).op, Op::LiveIn(same) if same == var)
        }),
        _ => false,
    })
}

/// The floats-and-saves layer's evidence for the saves `hide_saves` also
/// hides (`float_calls`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrameSaves {
    /// The XMM registers the function's x64 unwind codes save
    /// (`CalleeSource::saved_vector_registers`), when an exception
    /// directory entry starts at the function.
    pub unwound: Option<u16>,
    /// The instructions that push a 64-bit general register, with the
    /// register (`float_calls::pushes`).
    pub pushes: Vec<(InsnIx, &'static str)>,
    /// The values recovered calls take as stack arguments: a push of one
    /// of them may pass it, and is no alignment push.
    pub stack_arguments: Vec<ValueId>,
}

/// Whether the PowerPC rules of the PowerPC profile layer apply: the function was
/// lifted with IR schema 1061 (`POWER_FLOAT_IR_SCHEMA_VERSION`) or later.
pub(crate) fn power_float_rules(function: &Function) -> bool {
    function.source_schema_version >= crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION
}

/// The operand of a PowerPC single-precision conversion (`widen`: `lfs`'s
/// single to double; otherwise `stfs`'s double to single).
pub(crate) fn power_single_operand(
    function: &Function,
    id: ValueId,
    widen: bool,
) -> Option<ValueId> {
    let Op::Intrinsic { name, ref args } = function.value(id).op else {
        return None;
    };
    match (function.intrinsics.get(name as usize), args.as_ref()) {
        (
            Some(IntrinsicDef::Value {
                op: super::hir::ValueOp::PowerSingle { widen: found },
            }),
            [operand],
        ) if *found == widen => Some(*operand),
        _ => None,
    }
}

/// `home_spills` is the use-types layer: under Microsoft x64 a spill of a
/// register's entry value to the function's own home space (entry offsets
/// 8 to 0x28, which the convention gives the callee and no caller reads)
/// is hidden like a save when nothing printed reads its slot and its
/// address is not taken: only the function itself can read those bytes. So
/// is a spill below the entry stack pointer of a vector register whose
/// entry value a tail call passes on (`passes_on_entry_value`), which the tail-call
/// rule proved reloaded unchanged (`structure_tail::resolver_arguments`).
fn hide_saves(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    marked: &[bool],
    kind: &mut [Kind],
    home_spills: bool,
    lane_loads: bool,
    saves: Option<&FrameSaves>,
) -> (Vec<String>, Vec<String>) {
    let Some(convention) = convention else {
        return Default::default();
    };
    let Some(sp) = stack_pointer(convention).and_then(|root| {
        function.vars.iter().position(
            |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
        )
    }) else {
        return Default::default();
    };
    let sp = sp as VarId;
    let frame = Frame::new(function, sp);
    // Slots something printed loads from, including a callee's own reads
    // when mixed System V arguments left a stack argument unplaced.
    let mut pushes = saves.filter(|saves| !saves.pushes.is_empty());
    let mut read: Vec<(i64, i64)> = Vec::new();
    for (slot, value) in function.values.iter().enumerate() {
        if marked[slot]
            && let Some((addr, bytes)) = function.memory_read(slot as ValueId, lane_loads)
            && let Some(offset) = entry_stack_offset(function, addr, sp)
        {
            read.push((offset, bytes));
        } else if pushes.is_some()
            && let Op::Call(site) = &value.op
            && let Some(call) = calls.of_value(slot as ValueId)
            && call.unplaced_sysv_slots != 0
        {
            let Some(base) = site
                .args
                .iter()
                .find(|arg| arg.loc == super::hir::ArgLoc::Register(sp))
                .and_then(|arg| super::stack_arguments::deep_stack_offset(function, arg.value, sp))
            else {
                // An unknown stack pointer cannot rule out any push.
                pushes = None;
                continue;
            };
            let mut slots = call.unplaced_sysv_slots;
            while slots != 0 {
                read.push((
                    base.saturating_add(8 * i64::from(slots.trailing_zeros())),
                    8,
                ));
                slots &= slots - 1;
            }
        }
    }
    let mut hidden = Vec::new();
    let mut pushed = Vec::new();
    for block in &function.blocks {
        for &id in &block.body {
            let Op::Store { addr, v, .. } = function.value(id).op else {
                continue;
            };
            // A big-endian store writes the swapped register value; the
            // swap is then part of the save. On R5900 EABI64, `sd` saves the
            // low 64-bit slice of a 128-bit GPR root.
            let stored = v;
            let r5900 = convention == CallConvention::R5900Eabi64;
            let (v, swap) = match big_endian_memory(Some(convention))
                .then(|| whole_byte_swap(function, v))
                .flatten()
            {
                Some(inner) => (inner, Some(stored)),
                None if r5900 => match function.value(v) {
                    val if val.bits == 64 => match val.op {
                        Op::Extract { v: inner, lo: 0 } => (inner, Some(stored)),
                        _ => (v, None),
                    },
                    _ => (v, None),
                },
                None => (v, None),
            };
            // The Xbox 360 stores the 32-bit stack pointer and return address
            // from 64-bit registers.
            let xbox = convention == CallConvention::Xbox360;
            let (v, low_word) = match function.value(v).op {
                Op::Extract { v: inner, lo: 0 } if xbox && function.value(v).bits == 32 => {
                    (inner, Some(v))
                }
                _ => (v, None),
            };
            // A Gekko/Broadway `psq_st` save (IR schema 1061 on) stores each
            // paired-single slot narrowed to a single: the narrowing is
            // part of the save.
            let (v, narrow) = match power_float_rules(function)
                .then(|| power_single_operand(function, v, false))
                .flatten()
            {
                Some(inner) => (inner, Some(v)),
                None => (v, None),
            };
            // PowerPC: `mfcr` puts the condition register together from its
            // bits, and a prologue saves the word for `cr2` to `cr4`.
            if power_float_rules(function)
                && let Some(parts) = entry_condition_word(function, v)
                && let Some(offset) = entry_stack_offset(function, addr, sp)
                && !frame.escapes(offset)
                && !read
                    .iter()
                    .any(|&(start, bytes)| start < offset + 4 && offset < start + bytes)
            {
                kind[id as usize] = Kind::HiddenSave;
                // Each part is printed nowhere else when only hidden parts
                // read it; a part is listed after all of its readers.
                let mut skipped = vec![id];
                for part in swap.into_iter().chain(parts) {
                    let shown = function.values.iter().enumerate().any(|(reader, value)| {
                        let mut reads = false;
                        value
                            .op
                            .for_each_operand(|operand| reads |= operand == part);
                        reads && !skipped.contains(&(reader as ValueId))
                    });
                    if !shown {
                        kind[part as usize] = Kind::Skip;
                        skipped.push(part);
                    }
                }
                if !hidden.iter().any(|name| name == "ppc_cr") {
                    hidden.push("ppc_cr".to_owned());
                }
                continue;
            }
            // The word an APCS frame push stores for the PC (`arm32_apcs_ir`)
            // is part of the frame as the saves are, with a value the
            // function does not know.
            let (var, pc_word) = match function.value(v).op {
                Op::LiveIn(var) => (var, false),
                Op::Unknown { var, .. } => (var, true),
                _ => continue,
            };
            let Some(Variable::Register { root }) =
                function.vars.get(usize::from(var)).map(|var| &var.variable)
            else {
                continue;
            };
            if pc_word != (root.as_str() == crate::ir::ARM32_PC_STORE) {
                continue;
            }
            let Some(offset) = entry_stack_offset(function, addr, sp) else {
                continue;
            };
            let power = matches!(
                convention,
                CallConvention::Ppc64ElfV2
                    | CallConvention::Ppc64ElfV1
                    | CallConvention::Xbox360
                    | CallConvention::Ppc32Sysv
            );
            let mips = crate::mips64_ir::convention_variant(convention);
            let stored_bits = function.value(stored).bits;
            let power_fpr =
                power && power_float_rules(function) && crate::power_ir::is_float_root(root);
            // A narrowed store is a save only of a floating-point register
            // (a `psq_st` slot, next to the `stfd` that saves the double),
            // and like every save only where nothing reads the slot back.
            if narrow.is_some() && !power_fpr {
                continue;
            }
            // Preserved registers are saved whole.
            if low_word.is_some() && !matches!(root.as_str(), "ppc_r1" | "ppc_lr") {
                continue;
            }
            let width: u16 = if crate::power_ir::is_vector_root(root) {
                128
            } else if narrow.is_some() || low_word.is_some() {
                32
            } else if power_fpr {
                64
            } else if r5900 {
                if root.starts_with("r5900_f") {
                    32
                } else if matches!(stored_bits, 64 | 128) {
                    stored_bits
                } else {
                    64
                }
            } else if convention == CallConvention::Ppc32Sysv
                || matches!(
                    convention,
                    CallConvention::I386(_)
                        | CallConvention::Aapcs32
                        | CallConvention::Aapcs32Vfp
                        | CallConvention::M68kGcc
                )
            {
                32
            } else if let Some(variant) = mips {
                u16::from(variant.gpr_bits())
            } else {
                64
            };
            let end = offset.saturating_add(i64::from(width / 8));
            // The link register holds the return address at entry: its save
            // is the return address's, which only the return reads back,
            // as the stack slot a `call` pushes is on x86-64.
            // AArch64 X30, RISC-V `ra`, the PowerPC LR, MIPS `$ra` and the
            // AAPCS32 LR (r14) are link registers.
            let link = ((root == "x30"
                || (root == "ra" && convention == CallConvention::RiscvLp64))
                && stack_pointer(convention) == Some("sp"))
                || (power && matches!(root.as_str(), "ppc_lr" | "ppc32_lr"))
                || (mips.is_some() && matches!(root.as_str(), "mips32_r31" | "mips64_r31"))
                || (matches!(
                    convention,
                    CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp
                ) && root == "arm_r14")
                || (r5900 && root == "r5900_r31");
            // PowerPC's back chain: the entry stack pointer stored at the
            // new stack pointer by `stdu`/`stwu`, read only by unwinders.
            let back_chain = power && var == sp;
            let home_spill = home_spills
                && convention == CallConvention::MicrosoftX64
                && offset >= 8
                && end <= 0x28;
            // A whole-register spill below the entry stack pointer of a
            // vector register whose entry value a tail call passes on
            // (`structure_tail`'s resolver thunks, which reload it before
            // the jump). The convention passes no 128-bit value in a stack
            // argument slot (it passes it by reference), so the slot is no
            // callee's argument.
            let bits = function.value(v).bits;
            let spill_end = offset.saturating_add(i64::from(bits.div_ceil(8)));
            let frame_spill = home_spills
                && convention == CallConvention::MicrosoftX64
                && bits == 128
                && spill_end <= 0
                && passes_on_entry_value(function, var);
            let end = if frame_spill { spill_end } else { end };
            // The floats-and-saves layer (`float_calls`): a prologue's save
            // of XMM6-XMM15 under Microsoft x64, the whole register, which
            // the unwind codes name where the function has them, or which
            // the function loads back whole where it has none.
            if let Some(saves) = saves
                && convention == CallConvention::MicrosoftX64
                && bits == 128
                && let Some(number) = root
                    .strip_prefix("xmm")
                    .and_then(|number| number.parse::<u8>().ok())
                    .filter(|number| (6..16).contains(number))
                && convention.preserves_register(root)
                && function
                    .blocks
                    .first()
                    .is_some_and(|entry| entry.body.contains(&id))
                && spill_end <= 0
                && !frame.escapes(offset)
                && !frame.escapes(offset.saturating_add(8))
                && !read.iter().any(|&(start, bytes)| {
                    start < spill_end && offset < start.saturating_add(bytes)
                })
                && match saves.unwound {
                    Some(mask) => mask & (1 << number) != 0,
                    None => restored_whole(function, sp, offset),
                }
            {
                kind[id as usize] = Kind::HiddenSave;
                if !hidden.contains(root) {
                    hidden.push(root.clone());
                }
                continue;
            }
            // The floats-and-saves layer: an alignment push of a register
            // the convention does not preserve, whose slot nothing printed
            // reads.
            if let Some(saves) = pushes
                && let Some(register) =
                    super::float_calls::alignment_push(function, id, convention, &saves.pushes)
                && !frame.escapes(offset)
                && !read
                    .iter()
                    .any(|&(start, bytes)| start < end && offset < start.saturating_add(bytes))
                && !saves.stack_arguments.contains(&v)
            {
                kind[id as usize] = Kind::HiddenSave;
                if !pushed.contains(&register) {
                    pushed.push(register);
                }
                continue;
            }
            let compared_bits = if narrow.is_some() || low_word.is_some() || r5900 {
                stored_bits
            } else {
                bits
            };
            if (var == sp && !back_chain)
                || (compared_bits != width && !frame_spill)
                || !(convention.preserves_register(root)
                    || link
                    || home_spill
                    || frame_spill
                    || pc_word)
                // A 16-byte register (an Xbox 360 vector, an R5900 general
                // register) the function loads back whole is saved, whatever
                // else has an address in the frame.
                || (frame.escapes(offset) && !(width == 128 && restored_whole(function, sp, offset)))
                || read
                    .iter()
                    .any(|&(start, bytes)| start < end && offset < start.saturating_add(bytes))
            {
                continue;
            }
            kind[id as usize] = Kind::HiddenSave;
            // The swap a big-endian save stores is printed nowhere else
            // when the save is its only reader.
            for part in [swap, low_word, narrow].into_iter().flatten() {
                let mut readers = 0_usize;
                for value in &function.values {
                    value.op.for_each_operand(|operand| {
                        if operand == part {
                            readers += 1;
                        }
                    });
                }
                if readers == 1 {
                    kind[part as usize] = Kind::Skip;
                }
            }
            // The saves named are registers of the function's caller.
            if !pc_word && !hidden.contains(root) {
                hidden.push(root.clone());
            }
        }
    }
    (hidden, pushed)
}

/// The operations that put `word` together from the PowerPC condition
/// register's bits as they were at entry (`mfcr` in a prologue), each after
/// all of its readers among them; `None` for any other value.
fn entry_condition_word(function: &Function, word: ValueId) -> Option<Vec<ValueId>> {
    if !matches!(function.value(word).op, Op::Bin(BinaryOp::Or, ..)) {
        return None;
    }
    // Every bit of eight fields.
    let mut bits = std::collections::BTreeSet::new();
    let mut depth: std::collections::BTreeMap<ValueId, usize> = Default::default();
    let mut work = vec![(word, 0usize)];
    let mut steps = 0;
    while let Some((id, level)) = work.pop() {
        steps += 1;
        if steps > 512 {
            return None;
        }
        match &function.value(id).op {
            Op::LiveIn(var) if function.var_name(*var).starts_with("ppc_cr") => {
                bits.insert(*var);
                continue;
            }
            Op::Const(_) => continue,
            Op::Bin(BinaryOp::Or | BinaryOp::ShiftLeft, a, b) => {
                work.extend([(*a, level + 1), (*b, level + 1)]);
            }
            Op::Ext { v, .. } => work.push((*v, level + 1)),
            _ => return None,
        }
        let known = depth.entry(id).or_default();
        *known = level.max(*known);
    }
    if bits.len() != 32 {
        return None;
    }
    let mut parts: Vec<(usize, ValueId)> = depth.into_iter().map(|(id, at)| (at, id)).collect();
    parts.sort_unstable();
    Some(parts.into_iter().map(|(_, id)| id).collect())
}

/// Whether the function loads the 16 bytes at entry offset `offset` back
/// whole: the restore of an XMM save (`hide_saves`).
fn restored_whole(function: &Function, sp: VarId, offset: i64) -> bool {
    function.values.iter().any(|value| {
        matches!(value.op, Op::Load { addr, .. }
            if value.bits == 128 && entry_stack_offset(function, addr, sp) == Some(offset))
    })
}

const LAST: i64 = i64::MAX;

#[allow(clippy::too_many_arguments)]
fn plan(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    graph: &Graph,
    switches: &Switches,
    aliasing: Option<&super::condense_alias::Aliasing>,
    home_spills: bool,
    read_once: bool,
    lane_loads: bool,
    saves: Option<&FrameSaves>,
    budget: &mut Budget,
) -> Result<Plan, LimitHit> {
    let count = function.values.len();
    let (_, r5900_upper_observed) = r5900_upper_observed_map(function);
    let positions = Positions::new(function);
    let mut marked = vec![false; count];
    let mut uses = vec![0u32; count];
    let mut use_block = vec![NONE; count];
    let mut work: Vec<ValueId> = Vec::new();
    let mut operands = Vec::new();

    // Everything printed is reached from the statements that must stay and
    // from what the terminators show.
    let read = |id: ValueId,
                block: u32,
                marked: &mut Vec<bool>,
                uses: &mut Vec<u32>,
                use_block: &mut Vec<u32>,
                work: &mut Vec<ValueId>| {
        let slot = id as usize;
        uses[slot] += 1;
        if uses[slot] == 1 {
            use_block[slot] = block;
        }
        if !std::mem::replace(&mut marked[slot], true) {
            work.push(id);
        }
    };
    for (number, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            budget.spend(1)?;
            if function.is_root(id) && !std::mem::replace(&mut marked[id as usize], true) {
                work.push(id);
            }
        }
        match switches.get(&(number as u32)) {
            // A switch shows its selector, not the computed address.
            Some(switch) => {
                operands.clear();
                operands.push(switch.sel);
            }
            None => terminator_operands(function, calls, number as u32, &mut operands),
        }
        for &operand in &operands {
            read(
                operand,
                number as u32,
                &mut marked,
                &mut uses,
                &mut use_block,
                &mut work,
            );
        }
    }
    while let Some(id) = work.pop() {
        budget.spend(1)?;
        let value = function.value(id);
        match &value.op {
            Op::Phi { inputs, .. } => {
                for &(pred, input) in inputs.iter() {
                    read(
                        input,
                        pred,
                        &mut marked,
                        &mut uses,
                        &mut use_block,
                        &mut work,
                    );
                }
            }
            Op::Result { of, .. } => {
                if !std::mem::replace(&mut marked[*of as usize], true) {
                    work.push(*of);
                }
            }
            _ => {
                printed_operands_with_r5900(
                    function,
                    calls,
                    &r5900_upper_observed,
                    id,
                    &mut operands,
                );
                let block = positions.block[id as usize];
                for &operand in &operands {
                    read(
                        operand,
                        block,
                        &mut marked,
                        &mut uses,
                        &mut use_block,
                        &mut work,
                    );
                }
            }
        }
    }

    // A value live into an inferred ABI input may need a visible
    // assignment even when it is not printed as a call argument.
    for call in calls.calls.iter().filter(|call| call.hide_arguments) {
        budget.spend(call.args.len() as u64)?;
        for arg in &call.args {
            let uses = &mut uses[arg.value as usize];
            *uses = (*uses).max(2);
        }
    }

    let mut kind = vec![Kind::Skip; count];
    let mut var_of = vec![NONE; count];
    let mut vars: Vec<VarInfo> = Vec::new();
    let mut binds: IdMap<ValueId, Vec<ValueId>> = IdMap::default();
    for block in &function.blocks {
        for &id in block.phis.iter().chain(&block.body) {
            let value = function.value(id);
            let slot = id as usize;
            // A memory result is bookkeeping for the evaluator whether or
            // not anything printed reads it.
            if let Op::CallResult { call: of, .. } | Op::Result { of, .. } = value.op
                && (marked[slot] || value.class == Class::Mem)
                && marked[of as usize]
            {
                binds.entry(of).or_default().push(id);
            }
            // A store is a statement whose value is the memory it leaves.
            if value.class == Class::Mem && !matches!(value.op, Op::Store { .. }) {
                kind[slot] = Kind::Mem;
                continue;
            }
            if !marked[slot] {
                continue;
            }
            kind[slot] = match &value.op {
                Op::Phi { .. } => Kind::Phi,
                Op::Store { .. }
                | Op::Aarch64DitWrite { .. }
                | Op::Call(_)
                | Op::OpaqueEffect { .. } => Kind::Effect,
                Op::Intrinsic { .. } if value.class == Class::Tuple => Kind::Effect,
                Op::CallResult { .. } | Op::Result { .. } => Kind::Bound,
                _ if is_trivial(function, id) => Kind::Trivial,
                _ if uses[slot] == 1 && use_block[slot] == positions.block[slot] => Kind::Fold,
                _ => Kind::Var,
            };
            if matches!(kind[slot], Kind::Phi | Kind::Bound | Kind::Var) {
                var_of[slot] = vars.len() as u32;
                vars.push(VarInfo {
                    bits: value.bits,
                    class: value.class,
                    web: matches!(kind[slot], Kind::Phi),
                });
            }
        }
    }
    for (slot, value) in function.values.iter().enumerate() {
        if marked[slot] && value.op.is_leaf() {
            kind[slot] = Kind::Leaf;
        }
    }

    coalesce(
        function,
        graph,
        &positions,
        &mut kind,
        &mut var_of,
        &mut vars,
        budget,
    )?;
    inline_conversions(
        function,
        graph,
        &r5900_upper_observed,
        &mut kind,
        &mut var_of,
        &vars,
        budget,
    )?;
    super::condense_inline::inline_single_use(
        function,
        &graph.dom.rpo,
        &uses,
        &mut kind,
        &mut var_of,
        &vars,
        aliasing.is_some(),
        budget,
    )?;
    let (hidden_saves, hidden_pushes) = hide_saves(
        function,
        calls,
        convention,
        &marked,
        &mut kind,
        home_spills,
        lane_loads,
        saves,
    );
    super::condense_loads::rematerialize(
        function,
        calls,
        switches,
        &mut kind,
        &mut var_of,
        &vars,
        aliasing,
        read_once,
        budget,
    )?;
    if convention == Some(CallConvention::R5900Eabi64) {
        drop_unread_pure_values(function, calls, switches, &r5900_upper_observed, &mut kind);
    }
    Ok(Plan {
        kind,
        var_of,
        vars,
        binds,
        hidden_saves,
        hidden_pushes,
        r5900_upper_observed,
    })
}

/// R5900: a pure value folded into, or computed only for, a register save
/// the text hides (`Kind::HiddenSave`) has no reader left to print it in,
/// and would otherwise be printed on its own (`uint32_t v2 = r5900_r29 -
/// 0x10;`, the address of the `$ra` save). Such values, and then the pure
/// operands only they read, print nothing.
fn drop_unread_pure_values(
    function: &Function,
    calls: &CallTable,
    switches: &Switches,
    r5900_upper_observed: &[bool],
    kind: &mut [Kind],
) {
    let pure = |id: ValueId| {
        matches!(
            function.value(id).op,
            Op::Bin(..) | Op::Ext { .. } | Op::Extract { .. } | Op::Insert { .. }
        )
    };
    let mut readers = vec![0_u32; function.values.len()];
    let mut operands = Vec::new();
    for (number, block) in function.blocks.iter().enumerate() {
        match switches.get(&(number as u32)) {
            Some(switch) => readers[switch.sel as usize] += 1,
            None => {
                terminator_operands(function, calls, number as u32, &mut operands);
                for &operand in &operands {
                    readers[operand as usize] += 1;
                }
            }
        }
        for &id in block.phis.iter().chain(&block.body) {
            if matches!(kind[id as usize], Kind::Skip | Kind::HiddenSave) {
                continue;
            }
            if let Op::Phi { inputs, .. } = &function.value(id).op {
                for &(_, input) in inputs.iter() {
                    readers[input as usize] += 1;
                }
                continue;
            }
            printed_operands_with_r5900(function, calls, r5900_upper_observed, id, &mut operands);
            for &operand in &operands {
                readers[operand as usize] += 1;
            }
        }
    }
    for call in calls.calls.iter().filter(|call| call.hide_arguments) {
        for arg in &call.args {
            readers[arg.value as usize] += 1;
        }
    }
    let mut work: Vec<ValueId> = (0..function.values.len() as ValueId)
        .filter(|&id| {
            readers[id as usize] == 0
                && matches!(kind[id as usize], Kind::Fold | Kind::Trivial)
                && pure(id)
        })
        .collect();
    while let Some(id) = work.pop() {
        if kind[id as usize] == Kind::Skip {
            continue;
        }
        kind[id as usize] = Kind::Skip;
        printed_operands_with_r5900(function, calls, r5900_upper_observed, id, &mut operands);
        for &operand in &operands {
            let slot = operand as usize;
            readers[slot] = readers[slot].saturating_sub(1);
            if readers[slot] == 0
                && matches!(kind[slot], Kind::Fold | Kind::Trivial)
                && pure(operand)
            {
                work.push(operand);
            }
        }
    }
}

/// Nodes of an expression printed again at each reader.
const MAX_INLINE_NODES: u8 = 4;

/// Print a width conversion, or an operation with a constant, of a value
/// that never changes again in place of a variable of its own:
/// `(uint32_t)v1` at each reader instead of `uint32_t v2 = (uint32_t)v1;`.
///
/// The operand is a constant, an entry value, or a variable assigned only
/// where its value is defined. The conversion's definition is dominated by
/// the operand's, and each reader by the conversion's, so on every path to
/// a reader the operand's last assignment came before the conversion's
/// last evaluation: rereading the operand there yields the same value.
fn inline_conversions(
    function: &Function,
    graph: &Graph,
    r5900_upper_observed: &[bool],
    kind: &mut [Kind],
    var_of: &mut [u32],
    vars: &[VarInfo],
    budget: &mut Budget,
) -> Result<(), LimitHit> {
    let fixed = |id: ValueId, kind: &[Kind], var_of: &[u32]| match kind[id as usize] {
        Kind::Leaf | Kind::Trivial => true,
        Kind::Var | Kind::Bound => {
            let var = var_of[id as usize];
            var != NONE && !vars[var as usize].web
        }
        _ => false,
    };
    // Nodes each inlined expression prints, so that inlining stays small.
    let mut size = vec![1u8; function.values.len()];
    let only_stored = if power_float_rules(function) {
        read_only_as_stored_values(function)
    } else {
        Vec::new()
    };
    // Operands before their readers.
    for &block in &graph.dom.rpo {
        for &id in &function.blocks[block as usize].body {
            budget.spend(1)?;
            let slot = id as usize;
            let var = var_of[slot];
            if kind[slot] != Kind::Var || var == NONE || vars[var as usize].web {
                continue;
            }
            let (operand, constant) = match &function.value(id).op {
                Op::Ext { v, .. } | Op::Extract { v, .. } => (*v, false),
                _ if let Some(low) = r5900_low64_insert(function, r5900_upper_observed, id) => {
                    (low, false)
                }
                Op::Bin(
                    BinaryOp::Add
                    | BinaryOp::Subtract
                    | BinaryOp::And
                    | BinaryOp::Or
                    | BinaryOp::ShiftLeft
                    | BinaryOp::ShiftRight,
                    a,
                    b,
                ) if matches!(function.value(*b).op, Op::Const(_)) => (*a, true),
                _ if power_float_rules(function)
                    && let Some(inner) = whole_byte_swap(function, id)
                    && !matches!(function.value(inner).op, Op::Load { .. }) =>
                {
                    if fixed(inner, kind, var_of) {
                        kind[slot] = Kind::Trivial;
                        var_of[slot] = NONE;
                    } else if kind[inner as usize] == Kind::Fold
                        && function.value(inner).class == Class::Int
                    {
                        // Move the variable from the unwrapped ByteSwap to
                        // its inner value so big-endian stores print the
                        // variable once without a dead ByteSwap temporary or
                        // duplicated loads. Never touch `ByteSwap(Op::Load)`,
                        // which `emit_text` prints directly as a big-endian
                        // dereference only while the Load has no variable.
                        kind[inner as usize] = Kind::Var;
                        var_of[inner as usize] = var;
                        kind[slot] = Kind::Trivial;
                        var_of[slot] = NONE;
                    } else if only_stored.get(slot).copied().unwrap_or(false) {
                        // Only big-endian stores read the swap, and they
                        // print its operand: a variable for it would be a
                        // dead `vN = __byte_swap(...)` line.
                        kind[slot] = Kind::Trivial;
                        var_of[slot] = NONE;
                    }
                    continue;
                }
                _ => continue,
            };
            let total = size[operand as usize]
                .saturating_add(u8::from(constant))
                .saturating_add(1);
            if function.value(operand).class != Class::Int
                || !fixed(operand, kind, var_of)
                || total > MAX_INLINE_NODES
            {
                continue;
            }
            size[slot] = total;
            kind[slot] = Kind::Trivial;
            var_of[slot] = NONE;
        }
    }
    Ok(())
}

/// Let a join value and the values flowing into it share one variable
/// where that is safe.
///
/// Two values can share a variable when neither is still needed at the
/// point the other is defined. Liveness is taken from every HIR use,
/// printed or not, which can only add conflicts.
#[allow(clippy::too_many_arguments)]
fn coalesce(
    function: &Function,
    graph: &Graph,
    positions: &Positions,
    kind: &mut [Kind],
    var_of: &mut [u32],
    vars: &mut Vec<VarInfo>,
    budget: &mut Budget,
) -> Result<(), LimitHit> {
    let count = function.values.len();
    let eligible = |id: ValueId, kind: &[Kind]| {
        matches!(
            kind[id as usize],
            Kind::Phi | Kind::Var | Kind::Bound | Kind::Fold
        )
    };
    // Candidates: printed joins and their eligible inputs.
    let mut number = vec![NONE; count];
    let mut candidates: Vec<ValueId> = Vec::new();
    let add = |id: ValueId, number: &mut Vec<u32>, candidates: &mut Vec<ValueId>| {
        if number[id as usize] == NONE {
            number[id as usize] = candidates.len() as u32;
            candidates.push(id);
        }
    };
    for block in &function.blocks {
        for &phi in &block.phis {
            if kind[phi as usize] != Kind::Phi {
                continue;
            }
            add(phi, &mut number, &mut candidates);
            let Op::Phi { inputs, .. } = &function.value(phi).op else {
                continue;
            };
            let (bits, class) = (function.value(phi).bits, function.value(phi).class);
            for &(_, input) in inputs.iter() {
                let value = function.value(input);
                if eligible(input, kind) && value.bits == bits && value.class == class {
                    add(input, &mut number, &mut candidates);
                }
            }
        }
    }
    if candidates.is_empty() || candidates.len() > MAX_WEB_CANDIDATES {
        return Ok(());
    }
    let blocks = function.blocks.len();
    let total = candidates.len();
    // A block reads and defines few of the candidates: its uses and
    // definitions are listed, not kept as rows of `total` bits.
    let mut uses = SparseRows::new(total);
    let mut defs = SparseRows::new(total);
    let mut exit_uses = BitMatrix::new(blocks, total);
    // Last position in each block at which a candidate is read.
    let mut last_use: HashMap<(u32, u32), i64> = HashMap::new();
    for (index, block) in function.blocks.iter().enumerate() {
        let mut touch = |operand: ValueId, at: i64, uses: &mut SparseRows| {
            let candidate = number[operand as usize];
            if candidate == NONE {
                return;
            }
            if positions.block[operand as usize] != index as u32 {
                uses.set(candidate as usize);
            }
            let slot = last_use.entry((candidate, index as u32)).or_insert(at);
            *slot = (*slot).max(at);
        };
        for &phi in &block.phis {
            budget.spend(1)?;
            if number[phi as usize] != NONE {
                defs.set(number[phi as usize] as usize);
            }
        }
        for (position, &id) in block.body.iter().enumerate() {
            budget.spend(1)?;
            function
                .value(id)
                .op
                .for_each_operand(|operand| touch(operand, position as i64, &mut uses));
            if number[id as usize] != NONE {
                defs.set(number[id as usize] as usize);
            }
        }
        block
            .term
            .for_each_operand(|operand| touch(operand, LAST, &mut uses));
        // A value flowing into a successor's join is read at the very end
        // of this block.
        for &successor in &block.succs {
            for &phi in &function.blocks[successor as usize].phis {
                let Op::Phi { inputs, .. } = &function.value(phi).op else {
                    continue;
                };
                for &(pred, input) in inputs.iter() {
                    budget.spend(1)?;
                    let candidate = number[input as usize];
                    if pred == index as u32 && candidate != NONE {
                        exit_uses.set(index, candidate as usize);
                        last_use.insert((candidate, index as u32), LAST);
                    }
                }
            }
        }
        uses.end_row();
        defs.end_row();
    }
    let succs: Vec<&[u32]> = function
        .blocks
        .iter()
        .map(|block| block.succs.as_slice())
        .collect();
    let preds: Vec<&[u32]> = function
        .blocks
        .iter()
        .map(|block| block.preds.as_slice())
        .collect();
    // Only `live_out` is read from here on.
    let live_out = liveness::solve_live_out(&succs, &preds, &uses, &defs, exit_uses, budget)?;
    drop((uses, defs, succs, preds));

    // Whether `a` is still needed just after `b` is defined.
    let live_after = |a: ValueId, b: ValueId| {
        let candidate = number[a as usize];
        let block = positions.block[b as usize];
        if candidate == NONE || block == NONE {
            return true;
        }
        live_out.get(block as usize, candidate as usize)
            || last_use
                .get(&(candidate, block))
                .is_some_and(|&at| at > positions.index[b as usize])
    };
    let defined_before = |a: ValueId, b: ValueId| {
        let (block_a, block_b) = (positions.block[a as usize], positions.block[b as usize]);
        if block_a == block_b {
            positions.index[a as usize] < positions.index[b as usize]
        } else {
            graph.dom.dominates(block_a, block_b)
        }
    };
    let interfere = |a: ValueId, b: ValueId| {
        let (block_a, block_b) = (positions.block[a as usize], positions.block[b as usize]);
        if block_a == block_b && positions.index[a as usize] == positions.index[b as usize] {
            // Two joins of one block are defined together.
            return true;
        }
        if defined_before(a, b) {
            live_after(a, b)
        } else if defined_before(b, a) {
            live_after(b, a)
        } else {
            // Neither definition dominates the other, so the two are never
            // needed at the same time.
            false
        }
    };

    // Union-find over candidates, each class with its member list.
    let mut parent: Vec<u32> = (0..total as u32).collect();
    let mut members: Vec<Vec<ValueId>> = candidates.iter().map(|&id| vec![id]).collect();
    fn find(parent: &mut [u32], mut node: u32) -> u32 {
        while parent[node as usize] != node {
            parent[node as usize] = parent[parent[node as usize] as usize];
            node = parent[node as usize];
        }
        node
    }
    for block in &function.blocks {
        for &phi in &block.phis {
            if kind[phi as usize] != Kind::Phi {
                continue;
            }
            let Op::Phi { inputs, .. } = &function.value(phi).op else {
                continue;
            };
            for &(_, input) in inputs.iter() {
                if input == phi || number[input as usize] == NONE {
                    continue;
                }
                let a = find(&mut parent, number[phi as usize]);
                let b = find(&mut parent, number[input as usize]);
                if a == b {
                    continue;
                }
                let (left, right) = (&members[a as usize], &members[b as usize]);
                if left.len() + right.len() > MAX_WEB_MEMBERS {
                    continue;
                }
                budget.spend((left.len() * right.len()) as u64)?;
                if left.iter().any(|&x| right.iter().any(|&y| interfere(x, y))) {
                    continue;
                }
                let moved = std::mem::take(&mut members[b as usize]);
                members[a as usize].extend(moved);
                parent[b as usize] = a;
            }
        }
    }
    for (index, class) in members.iter().enumerate() {
        if class.len() < 2 {
            continue;
        }
        // The class takes the variable of its first join.
        let Some(&root) = class.iter().find(|&&id| kind[id as usize] == Kind::Phi) else {
            continue;
        };
        debug_assert_eq!(find(&mut parent, index as u32), index as u32);
        let var = var_of[root as usize];
        vars[var as usize].web = true;
        for &id in class {
            var_of[id as usize] = var;
            if kind[id as usize] == Kind::Fold {
                kind[id as usize] = Kind::Var;
            }
        }
    }
    Ok(())
}

struct Pending {
    value: ValueId,
    size: u32,
    /// Loads the folded tree evaluates where it is read.
    loads: TreeLoads,
    /// Join variables the folded tree reads.
    reads: TreeVars,
}

/// The loads and join variables of one folded tree: most trees read a
/// few, held inline.
type TreeLoads = smallvec::SmallVec<[ValueId; 4]>;
type TreeVars = smallvec::SmallVec<[VarIx; 4]>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    /// The sequence continues with this block.
    Inline(BlockId),
    Done,
}

#[derive(Debug, Clone, Copy)]
struct LoopCtx {
    header: BlockId,
    exit: Option<BlockId>,
    /// `continue` reaches the header: true for every form but `do`/`while`.
    continue_ok: bool,
    /// The loop leaves to several blocks that meet again at `exit`: one
    /// of them is laid out where the loop leaves for it, followed by a
    /// `break`.
    stubs: bool,
}

/// A two-test condition: the first test goes to `shared` or `second`, and
/// `second` goes to `shared` when its condition is `second_to_shared_when`,
/// otherwise to `other`.
#[derive(Debug, Clone, Copy)]
struct Compound {
    shared: BlockId,
    second: BlockId,
    other: BlockId,
    second_cond: ValueId,
    second_to_shared_when: bool,
}

#[cfg(test)]
thread_local! {
    /// Steps `order_copies` took on this thread.
    static ORDER_STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// One waiting copy of an edge: the variable written, the value copied and
/// the variables that value reads.
type EdgeCopy = (VarIx, ValueId, TreeVars);

/// Put the copies of one edge in an order that acts as one parallel
/// assignment. A copy may run once no other waiting copy reads what it
/// overwrites; of the copies that may run, the earliest goes first. The
/// second list is what remains when none may run (a cycle), in its order.
///
/// Searching the waiting list for a ready copy after each step was cubic in
/// the copies of an edge (P2-M10). Instead each variable counts the waiting
/// copies that read it; a copy becomes ready when the count for its target
/// falls to zero, or to one when that one reader is the copy itself.
/// Readiness never ends, so taking the lowest ready index each time gives
/// the same order as the search did.
fn order_copies(copies: Vec<EdgeCopy>) -> (Vec<(VarIx, ValueId)>, Vec<(VarIx, ValueId)>) {
    use std::collections::BTreeSet;
    #[cfg(test)]
    let step = || ORDER_STEPS.with(|steps| steps.set(steps.get() + 1));
    #[cfg(not(test))]
    let step = || {};
    // The distinct variables each copy reads, and per variable the copies
    // that read it and the copies that write it.
    let mut reading: IdMap<VarIx, Vec<usize>> = IdMap::default();
    let mut writing: IdMap<VarIx, Vec<usize>> = IdMap::default();
    let mut distinct = Vec::with_capacity(copies.len());
    for (index, (target, _, reads)) in copies.iter().enumerate() {
        let mut vars = reads.clone();
        vars.sort_unstable();
        vars.dedup();
        for &var in &vars {
            step();
            reading.entry(var).or_default().push(index);
        }
        writing.entry(*target).or_default().push(index);
        distinct.push(vars);
    }
    let mut readers: IdMap<VarIx, usize> = reading
        .iter()
        .map(|(&var, list)| (var, list.len()))
        .collect();
    let reads_own_target = |index: usize| distinct[index].binary_search(&copies[index].0).is_ok();
    let mut ready: BTreeSet<usize> = (0..copies.len())
        .filter(|&index| {
            let count = readers.get(&copies[index].0).copied().unwrap_or(0);
            count == usize::from(reads_own_target(index))
        })
        .collect();
    let mut done = vec![false; copies.len()];
    let mut ordered = Vec::with_capacity(copies.len());
    while let Some(index) = ready.pop_first() {
        done[index] = true;
        ordered.push((copies[index].0, copies[index].1));
        for var in &distinct[index] {
            step();
            let count = readers.get_mut(var).expect("every read is counted");
            *count -= 1;
            match *count {
                0 => {
                    for &writer in writing.get(var).into_iter().flatten() {
                        step();
                        if !done[writer] {
                            ready.insert(writer);
                        }
                    }
                }
                1 => {
                    // The one waiting reader is ready if it writes `var`.
                    for &reader in &reading[var] {
                        step();
                        if !done[reader] && copies[reader].0 == *var {
                            ready.insert(reader);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let cyclic = copies
        .into_iter()
        .zip(done)
        .filter(|(_, done)| !done)
        .map(|((var, source, _), _)| (var, source))
        .collect();
    (ordered, cyclic)
}

#[cfg(test)]
mod order_tests {
    use super::*;

    /// The definition: repeatedly take the earliest copy whose target no
    /// other waiting copy reads.
    fn reference(mut copies: Vec<EdgeCopy>) -> (Vec<(VarIx, ValueId)>, Vec<(VarIx, ValueId)>) {
        let mut ordered = Vec::new();
        loop {
            let ready = (0..copies.len()).find(|&index| {
                let target = copies[index].0;
                copies
                    .iter()
                    .enumerate()
                    .all(|(other, (_, _, reads))| other == index || !reads.contains(&target))
            });
            let Some(index) = ready else {
                break;
            };
            let (var, source, _) = copies.remove(index);
            ordered.push((var, source));
        }
        let rest = copies
            .into_iter()
            .map(|(var, source, _)| (var, source))
            .collect();
        (ordered, rest)
    }

    /// P2-M10: ordering the copies of an edge takes a number of steps in
    /// proportion to their reads, also when only the last may run.
    #[test]
    fn ordering_a_chain_of_copies_is_not_cubic() {
        const COPIES: u32 = 256;
        // Copy `i` writes variable `i`, which copy `i + 1` reads.
        let chain: Vec<EdgeCopy> = (0..COPIES)
            .map(|index| {
                (
                    index,
                    1000 + index,
                    smallvec::smallvec![index.wrapping_sub(1)],
                )
            })
            .collect();
        ORDER_STEPS.with(|steps| steps.set(0));
        let (ordered, cyclic) = order_copies(chain.clone());
        let steps = ORDER_STEPS.with(std::cell::Cell::get);
        assert!(cyclic.is_empty());
        assert_eq!(ordered.len(), COPIES as usize);
        assert_eq!(ordered[0], (COPIES - 1, 1000 + COPIES - 1));
        assert_eq!((ordered, cyclic), reference(chain));
        assert!(steps <= 64 * u64::from(COPIES), "{steps} steps");
    }

    /// The order is the one the definition gives, cycles, shared targets,
    /// repeated reads and self reads included.
    #[test]
    fn ordering_matches_the_definition() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for round in 0..4000 {
            let count = 1 + next(if round % 8 == 0 { 40 } else { 7 });
            let vars = 1 + next(count + 3);
            let copies: Vec<EdgeCopy> = (0..count)
                .map(|index| {
                    let reads = (0..next(4)).map(|_| next(vars) as VarIx).collect();
                    (next(vars) as VarIx, index as ValueId, reads)
                })
                .collect();
            assert_eq!(
                order_copies(copies.clone()),
                reference(copies.clone()),
                "{copies:?}"
            );
        }
    }
}

/// What reading one operand adds to the tree being formed.
#[derive(Default)]
struct Reads {
    size: u32,
    loads: TreeLoads,
    vars: TreeVars,
}

struct Builder<'a> {
    function: &'a Function,
    calls: &'a CallTable,
    graph: &'a Graph,
    switches: &'a Switches,
    plan: Plan,
    emitted: Vec<bool>,
    reserved: Vec<u32>,
    label_used: Vec<bool>,
    /// Blocks that print nothing but a return or a trap.
    bare_exit: Vec<bool>,
    /// Starts of short tails that are copied wherever they are reached
    /// from more than one place.
    tail: Vec<bool>,
    /// The successor of each short block that only jumps on, which is
    /// copied where a `goto` to it would be.
    passing: Vec<Option<BlockId>>,
    /// Blocks copied at least once.
    copied: Vec<bool>,
    /// Blocks from which every path leaves the function, as `tails` finds.
    leaving: Vec<bool>,
    /// Post-dominators within one iteration of each loop.
    iteration: Vec<u32>,
    /// The header of the innermost loop of each block, or `NONE`.
    innermost: Vec<u32>,
    loops: Vec<LoopCtx>,
    /// Two-test conditions may be laid out as one `if` (`compound`).
    compound_ok: bool,
    /// Tree nodes the two-test conditions laid out so far copied. A shared
    /// region that holds such a condition of its own is copied with it, so
    /// nested conditions double the tree at each level: past
    /// `MAX_COMPOUND_COPIED_NODES` the tree is built again without them.
    compound_copied: u32,
    /// The copies went past their bound: this tree is not used.
    compound_overflow: bool,
    depth: usize,
    pending: Vec<Pending>,
    /// Which plain stores a pending load may be read past.
    aliasing: &'a super::condense_alias::Aliasing,
    stats: TreeStats,
    budget: Budget,
    scratch: Vec<ValueId>,
    goto_causes: Vec<GotoCause>,
    /// The readability layer of the profile.
    readable: bool,
    /// Lines of the longer region copies the readability layer made, and
    /// the most it may make (`region_copyable`).
    extra_copied: u32,
    extra_copy_budget: u32,
    /// The blocks the region copies in progress have laid out, each with
    /// the end it was copied towards (`copy_region`): a copy that comes
    /// back to one of them would repeat itself without end.
    copy_path: Vec<(BlockId, BlockId)>,
    /// The readable-structure layer: copied tails rejoin where their arms
    /// meet (`joins`), and each copied block starts with its label so that
    /// `structure_merge` can find the copies.
    structured: bool,
    /// Plain post-dominators (`NONE` for the virtual exit), under the
    /// readable-structure layer only.
    joins: Vec<u32>,
    /// The source-structure layer (`build_shaped`).
    source: bool,
    /// The source-returns layer found an unoptimized frame
    /// (`source_returns`): returns stand where the binary has them.
    source_returns: bool,
    /// The lane-loads layer (`PassSet::LANE_LOADS`): a vector lane load
    /// reads memory as a load does, so a tree that reads one is written
    /// out before memory changes.
    lane_loads: bool,
    /// Under that layer, the arm each two-way branch falls through to
    /// (`NONE` where unknown).
    fall: Vec<u32>,
    /// Under that layer, the short tails and passing blocks as they are
    /// without it: where the only other way to reach one is a `goto`, it
    /// is printed again instead (`transfer`, `goto`).
    fallback_tail: Vec<bool>,
    fallback_passing: Vec<Option<BlockId>>,
}

/// Whether a pending tree must be written out before `store` runs: it
/// reads memory that the store may write. Any other memory write than a
/// plain store is passed as `None` and writes everything.
fn clobbered(
    aliasing: &super::condense_alias::Aliasing,
    function: &Function,
    entry: &Pending,
    store: Option<ValueId>,
) -> bool {
    match store {
        None => !entry.loads.is_empty(),
        Some(store) => entry
            .loads
            .iter()
            .any(|&load| !aliasing.store_misses_load(function, store, load)),
    }
}

impl Builder<'_> {
    /// Whether the value itself reads memory: a load, or under the
    /// lane-loads layer a vector lane load.
    fn reads_memory(&self, value: ValueId) -> bool {
        self.function.memory_read(value, self.lane_loads).is_some()
    }

    fn temp(&mut self, value: ValueId) -> VarIx {
        let source = self.function.value(value);
        let var = self.plan.vars.len() as VarIx;
        self.plan.vars.push(VarInfo {
            bits: source.bits,
            class: source.class,
            web: false,
        });
        var
    }

    /// Write a folded value out to a temporary at this point.
    fn flush(&mut self, pending: Pending, out: &mut Vec<Node>) {
        let var = self.temp(pending.value);
        self.plan.var_of[pending.value as usize] = var;
        self.plan.kind[pending.value as usize] = Kind::Var;
        out.push(Node::Stmt(Stmt::Assign {
            var,
            value: pending.value,
        }));
    }

    fn flush_where(&mut self, test: impl Fn(&Pending) -> bool, out: &mut Vec<Node>) {
        if !self.pending.iter().any(&test) {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        for entry in pending {
            if test(&entry) {
                self.flush(entry, out);
            } else {
                self.pending.push(entry);
            }
        }
    }

    fn flush_all(&mut self, out: &mut Vec<Node>) {
        for entry in std::mem::take(&mut self.pending) {
            self.flush(entry, out);
        }
    }

    /// Account for one operand of the statement or tree being formed.
    fn consume(
        &mut self,
        operand: ValueId,
        reads: &mut Reads,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        let slot = operand as usize;
        match self.plan.kind[slot] {
            Kind::Leaf => reads.size += 1,
            Kind::Trivial => {
                reads.size += 3;
                // A load printed at each reader (`condense_loads`): a tree
                // that reads it is written out before memory changes.
                if self.reads_memory(operand) {
                    reads.loads.push(operand);
                }
            }
            Kind::Var | Kind::Bound | Kind::Phi => {
                reads.size += 1;
                let var = self.plan.var_of[slot];
                if var == NONE {
                    return Err(EmitError::Internal("a variable value has no variable"));
                }
                if self.plan.vars[var as usize].web && !reads.vars.contains(&var) {
                    reads.vars.push(var);
                }
            }
            Kind::Fold => {
                let Some(position) = self.pending.iter().position(|entry| entry.value == operand)
                else {
                    return Err(EmitError::Internal("a folded value is read out of place"));
                };
                let entry = self.pending.remove(position);
                if reads.size + entry.size <= MAX_TREE_NODES {
                    reads.size += entry.size;
                    reads.loads.extend(entry.loads);
                    for var in entry.reads {
                        if !reads.vars.contains(&var) {
                            reads.vars.push(var);
                        }
                    }
                    self.stats.folded += 1;
                } else {
                    self.flush(entry, out);
                    reads.size += 1;
                }
            }
            Kind::Skip | Kind::Effect | Kind::Mem | Kind::HiddenSave => {
                return Err(EmitError::Internal("a statement is read as an operand"));
            }
        }
        Ok(())
    }

    fn consume_all(
        &mut self,
        operands: &[ValueId],
        reads: &mut Reads,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        for &operand in operands {
            self.consume(operand, reads, out)?;
        }
        Ok(())
    }

    /// The statements of one block, in order.
    fn block_statements(&mut self, block: BlockId, out: &mut Vec<Node>) -> Result<(), EmitError> {
        debug_assert!(self.pending.is_empty());
        let function = self.function;
        let source = &function.blocks[block as usize];
        for &phi in &source.phis {
            if function.value(phi).class == Class::Mem {
                out.push(Node::Stmt(Stmt::MemJoin { phi }));
            }
        }
        for &id in &source.body {
            self.budget.spend(1)?;
            let kind = self.plan.kind[id as usize];
            if kind == Kind::HiddenSave {
                // It runs here, so a folded load of the bytes it writes must
                // be read before it.
                let (aliasing, function) = (self.aliasing, self.function);
                self.flush_where(|entry| clobbered(aliasing, function, entry, Some(id)), out);
                out.push(Node::Stmt(Stmt::HiddenSave { value: id }));
                continue;
            }
            if !matches!(kind, Kind::Fold | Kind::Var | Kind::Effect) {
                continue;
            }
            let mut operands = std::mem::take(&mut self.scratch);
            printed_operands_with_r5900(
                function,
                self.calls,
                &self.plan.r5900_upper_observed,
                id,
                &mut operands,
            );
            let mut reads = Reads {
                size: 1,
                loads: TreeLoads::new(),
                vars: TreeVars::new(),
            };
            if self.reads_memory(id) {
                reads.loads.push(id);
            }
            let consumed = self.consume_all(&operands, &mut reads, out);
            self.scratch = operands;
            consumed?;
            match kind {
                Kind::Fold => {
                    self.pending.push(Pending {
                        value: id,
                        size: reads.size,
                        loads: reads.loads,
                        reads: reads.vars,
                    });
                    if self.pending.len() > MAX_PENDING {
                        let oldest = self.pending.remove(0);
                        self.flush(oldest, out);
                    }
                }
                Kind::Var => {
                    let var = self.plan.var_of[id as usize];
                    if self.plan.vars[var as usize].web {
                        // The old content of the variable is gone after
                        // this assignment.
                        self.flush_where(|entry| entry.reads.contains(&var), out);
                    }
                    out.push(Node::Stmt(Stmt::Assign { var, value: id }));
                }
                Kind::Effect => {
                    let binds = self.plan.binds.get(&id).cloned().unwrap_or_default();
                    let assigned: Vec<VarIx> = binds
                        .iter()
                        .map(|&bind| self.plan.var_of[bind as usize])
                        .filter(|&var| var != NONE && self.plan.vars[var as usize].web)
                        .collect();
                    let writes = writes_memory(function, id);
                    // A plain store passes the folded loads of other bytes.
                    let store = matches!(function.value(id).op, Op::Store { .. }).then_some(id);
                    let aliasing = self.aliasing;
                    self.flush_where(
                        |entry| {
                            (writes && clobbered(aliasing, function, entry, store))
                                || entry.reads.iter().any(|var| assigned.contains(var))
                        },
                        out,
                    );
                    out.push(Node::Stmt(Stmt::Effect { value: id, binds }));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The copies that carry values into the joins of `to` along the edge
    /// from `from`, ordered so that they act as one parallel assignment.
    fn edge_copies(&mut self, from: BlockId, to: BlockId) -> Result<Vec<Node>, EmitError> {
        let function = self.function;
        let mut copies: Vec<EdgeCopy> = Vec::new();
        let mut out = Vec::new();
        for &phi in &function.blocks[to as usize].phis {
            if self.plan.kind[phi as usize] != Kind::Phi {
                continue;
            }
            let Op::Phi { inputs, .. } = &function.value(phi).op else {
                continue;
            };
            let Some(&(_, input)) = inputs.iter().find(|(pred, _)| *pred == from) else {
                return Err(EmitError::Internal("a join lacks an input for an edge"));
            };
            let var = self.plan.var_of[phi as usize];
            if self.plan.var_of[input as usize] == var {
                continue;
            }
            let mut reads = Reads {
                size: 1,
                ..Reads::default()
            };
            self.consume(input, &mut reads, &mut out)?;
            copies.push((var, input, reads.vars));
        }
        self.stats.edge_copies += copies.len() as u32;
        let (ordered, cyclic) = order_copies(copies);
        for (var, source) in ordered {
            out.push(Node::Stmt(Stmt::Copy { var, source }));
        }
        // A cycle: read every source first, then assign.
        let mut moves = Vec::with_capacity(cyclic.len());
        for (var, source) in cyclic {
            let temp = self.temp(source);
            out.push(Node::Stmt(Stmt::Copy { var: temp, source }));
            moves.push((var, temp));
        }
        for (dst, src) in moves {
            out.push(Node::Stmt(Stmt::Move { dst, src }));
        }
        Ok(out)
    }

    fn reserve(&mut self, block: BlockId) {
        self.reserved[block as usize] += 1;
    }

    fn release(&mut self, block: BlockId) {
        self.reserved[block as usize] -= 1;
    }

    fn goto(
        &mut self,
        from: BlockId,
        target: BlockId,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        // A short tail that only leads out of the function is cheaper to
        // repeat than to jump to: its statements and its return are
        // printed here again, which is what running it from here does.
        // Under the source-returns layer a tail it does not copy is copied
        // here all the same: the jump would be a `goto`.
        if self.tail[target as usize]
            || (self.source_returns && self.fallback_tail[target as usize])
        {
            if self.bare_exit[target as usize] {
                self.stats.repeated_returns += 1;
            } else {
                self.stats.duplicated_tails += 1;
            }
            self.depth += 1;
            let result = self.duplicate(target, out);
            self.depth -= 1;
            return result;
        }
        self.label_used[target as usize] = true;
        self.stats.gotos += 1;
        let cause = self.goto_cause(from, target);
        self.goto_causes.push(cause);
        out.push(Node::Goto {
            block: from,
            target,
        });
        Ok(())
    }

    /// Whether `block` ends the function's text where it ends: a return,
    /// a tail call or a trap, and under the readability layer also an
    /// unrecovered continuation that names no successor block, which the
    /// text prints as one statement wherever it is copied.
    fn exits_at(&self, block: BlockId) -> bool {
        ends_function(&self.function.blocks[block as usize].term, self.readable)
    }

    /// Why the edge from `from` to `target` is a `goto`, from the graph's
    /// facts alone. Measurement only: the layout does not read it.
    fn goto_cause(&self, from: BlockId, target: BlockId) -> GotoCause {
        let rpo = &self.graph.dom.rpo_index;
        if self.depth >= MAX_NESTING {
            return GotoCause::NestingLimit;
        }
        if matches!(
            self.function.blocks[from as usize].term,
            Terminator::IndirectJump { .. }
        ) || !self.function.blocks[from as usize].succs.contains(&target)
        {
            return GotoCause::Landing;
        }
        let enclosing = self.loops.len().saturating_sub(1);
        if self.loops[..enclosing]
            .iter()
            .any(|ctx| ctx.header == target || ctx.exit == Some(target))
        {
            return GotoCause::OuterLoop;
        }
        if rpo[target as usize] <= rpo[from as usize] {
            return GotoCause::Retreating;
        }
        let header = self.innermost[from as usize];
        if header != NONE && !self.in_loop(header, target) {
            return GotoCause::LoopExit;
        }
        let target_loop = self.innermost[target as usize];
        if target_loop != NONE && target_loop != target && !self.in_loop(target_loop, from) {
            return GotoCause::IntoLoop;
        }
        if self.function.blocks[target as usize].preds.len() > 1 {
            let mut work = vec![target];
            let mut seen = vec![target];
            while let Some(block) = work.pop() {
                if self.graph.loops[block as usize].is_some() || seen.len() > 4096 {
                    return GotoCause::SharedLoop;
                }
                for &next in &self.function.blocks[block as usize].succs {
                    if !seen.contains(&next) && !self.leaving[next as usize] {
                        seen.push(next);
                        work.push(next);
                    }
                }
            }
            return GotoCause::SharedLarge;
        }
        GotoCause::Other
    }

    /// Lay out a copy of the tail that starts at `block`, whose edge
    /// copies are already out. A tail has no cycle and ends only in
    /// returns, tail calls and traps, so the copy is complete: it carries
    /// no label and nothing jumps into it.
    fn duplicate(&mut self, block: BlockId, out: &mut Vec<Node>) -> Result<(), EmitError> {
        self.duplicate_to(block, NONE, out)
    }

    /// As `duplicate`, up to `stop` (`NONE`: to the exits): a path that
    /// reaches `stop` ends after the copies of its edge into it. Under the
    /// readable-structure layer each copied block starts with its label,
    /// which nothing names yet, and a branch whose paths all meet again
    /// before leaving copies its two arms up to where they meet and goes on
    /// from there once: every path from the branch passes that block.
    fn duplicate_to(
        &mut self,
        block: BlockId,
        stop: BlockId,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        let function = self.function;
        let mut block = block;
        loop {
            self.budget.spend(1)?;
            if block == stop {
                return Ok(());
            }
            if self.structured {
                self.copied[block as usize] = true;
                out.push(Node::Label(block | super::structure_merge::COPY_MARK));
            }
            self.block_statements(block, out)?;
            match &function.blocks[block as usize].term {
                Terminator::Jump(target) => {
                    let target = *target;
                    let copies = self.edge_copies(block, target)?;
                    self.flush_all(out);
                    out.extend(copies);
                    block = target;
                }
                Terminator::Branch { then_, else_, .. } if then_ == else_ => {
                    let target = *then_;
                    let copies = self.edge_copies(block, target)?;
                    self.flush_all(out);
                    out.extend(copies);
                    block = target;
                }
                Terminator::Branch { cond, then_, else_ }
                    if self.structured
                        && self.depth < MAX_NESTING
                        && self.joins.get(block as usize).is_some_and(|&join| {
                            join != NONE && !self.bare_exit[join as usize]
                        }) =>
                {
                    let (cond, then_, else_) = (*cond, *then_, *else_);
                    let join = self.joins[block as usize];
                    let mut reads = Reads::default();
                    self.consume(cond, &mut reads, out)?;
                    let mut then_arm = self.edge_copies(block, then_)?;
                    let mut else_arm = self.edge_copies(block, else_)?;
                    self.flush_all(out);
                    self.depth += 1;
                    let copied = self
                        .duplicate_to(then_, join, &mut then_arm)
                        .and_then(|()| self.duplicate_to(else_, join, &mut else_arm));
                    self.depth -= 1;
                    copied?;
                    self.stats.ifs += 1;
                    let (negate, then_arm, else_arm) =
                        if !printable(&then_arm) && printable(&else_arm) {
                            (true, else_arm, then_arm)
                        } else {
                            (false, then_arm, else_arm)
                        };
                    out.push(Node::If {
                        block,
                        cond: Cond {
                            value: cond,
                            negate,
                        },
                        then_: then_arm,
                        else_: else_arm,
                    });
                    block = join;
                }
                Terminator::Branch { cond, then_, else_ } => {
                    let (cond, then_, else_) = (*cond, *then_, *else_);
                    let mut reads = Reads::default();
                    self.consume(cond, &mut reads, out)?;
                    let mut arm = self.edge_copies(block, then_)?;
                    let else_copies = self.edge_copies(block, else_)?;
                    self.flush_all(out);
                    self.duplicate_to(then_, stop, &mut arm)?;
                    self.stats.ifs += 1;
                    out.push(Node::If {
                        block,
                        cond: Cond {
                            value: cond,
                            negate: false,
                        },
                        then_: arm,
                        else_: Vec::new(),
                    });
                    out.extend(else_copies);
                    block = else_;
                }
                Terminator::Return { .. }
                | Terminator::TailCall { .. }
                | Terminator::NoReturn
                | Terminator::Unrecovered { .. }
                    if self.exits_at(block) =>
                {
                    let mut operands = std::mem::take(&mut self.scratch);
                    terminator_operands(function, self.calls, block, &mut operands);
                    let mut reads = Reads::default();
                    let consumed = self.consume_all(&operands, &mut reads, out);
                    self.scratch = operands;
                    consumed?;
                    self.flush_all(out);
                    out.push(Node::Exit { block });
                    return Ok(());
                }
                _ => return Err(EmitError::Internal("a copied tail leaves by another exit")),
            }
        }
    }

    /// Leave for `to` by `continue`, `break` or `goto`: never by falling
    /// through.
    fn explicit(
        &mut self,
        from: BlockId,
        to: BlockId,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        if let Some(ctx) = self.loops.last().copied() {
            if ctx.continue_ok && ctx.header == to {
                self.stats.continues += 1;
                out.push(Node::Continue { block: from });
                return Ok(());
            }
            if let Some(exit) = ctx.exit
                && self.same_exit(to, exit)
            {
                // The blocks that only jump on from `to` to where the exit
                // goes print nothing: the `break` stands for them, and they
                // need no text of their own unless a jump names them.
                let mut block = to;
                for _ in 0..MAX_EMPTY_JUMPS {
                    if block == exit {
                        break;
                    }
                    match self.empty_jump(block) {
                        Some(next) => {
                            self.copied[block as usize] = true;
                            block = next;
                        }
                        None => break,
                    }
                }
                self.stats.breaks += 1;
                out.push(Node::Break { block: from });
                return Ok(());
            }
        }
        self.goto(from, to, out)
    }

    /// Whether every path from `block` ends in one and the same call that
    /// does not return (`Terminator::NoReturn`), without passing a block
    /// twice: an error path, however it chooses what to report before it
    /// stops. Paths that end in two different such calls (a usage message
    /// and an exit) are not one error path.
    fn stops_at_one(&self, block: BlockId) -> bool {
        let function = self.function;
        let mut stop = NONE;
        let mut work = vec![block];
        let mut seen: Vec<BlockId> = Vec::new();
        while let Some(current) = work.pop() {
            if seen.contains(&current) {
                continue;
            }
            if seen.len() == MAX_STOP_BLOCKS {
                return false;
            }
            seen.push(current);
            let next = &function.blocks[current as usize];
            match next.term {
                Terminator::NoReturn => {
                    if stop != NONE && stop != current {
                        return false;
                    }
                    stop = current;
                }
                Terminator::Jump(_) | Terminator::Branch { .. } => {
                    for &successor in &next.succs {
                        // A path back to a block it came through is a cycle.
                        if successor == block || self.graph.dom.dominates(successor, current) {
                            return false;
                        }
                        work.push(successor);
                    }
                }
                _ => return false,
            }
        }
        stop != NONE
    }

    /// Whether leaving for `to` is leaving for `exit`: the same block, or
    /// under the source-structure layer two blocks that print nothing and
    /// only jump on, without copies, to the same block. A compiler places
    /// such a block where a `break` and a loop's own test leave for one
    /// place by different jumps.
    fn same_exit(&self, to: BlockId, exit: BlockId) -> bool {
        (to == exit || (self.source && self.through_empty(to) == self.through_empty(exit)))
            && !self.returns_where_set(to)
    }

    /// Under the source-structure layer, a short tail that only returns the
    /// join of the values its ways in set, through blocks that print nothing
    /// and only jump on: a `return` is printed where each value is set, as a
    /// source writes `return x;` where it has `x`, instead of the paths
    /// meeting before one `return`. A compiler that joins the returns of a
    /// function into one epilogue leaves such a join.
    fn returns_where_set(&self, block: BlockId) -> bool {
        if !self.source || !self.tail[block as usize] {
            return false;
        }
        let function = self.function;
        if function.blocks[block as usize].preds.len() < 2 {
            return false;
        }
        let quiet = |id: &ValueId| matches!(self.plan.kind[*id as usize], Kind::Skip | Kind::Mem);
        let mut end = block;
        for _ in 0..MAX_EMPTY_JUMPS {
            let current = &function.blocks[end as usize];
            match current.term {
                Terminator::Return { .. } => break,
                Terminator::Jump(next) if next != end && current.body.iter().all(quiet) => {
                    end = next;
                }
                _ => return false,
            }
        }
        if !self.bare_exit[end as usize] {
            return false;
        }
        let Terminator::Return { values, .. } = &function.blocks[end as usize].term else {
            return false;
        };
        let Some(value) = returned(function, values) else {
            return false;
        };
        function.blocks[block as usize].phis.contains(&value)
            && self.plan.kind[value as usize] == Kind::Phi
    }

    /// The block control reaches from `block` through blocks that print
    /// nothing, join nothing and jump on with no copies.
    fn through_empty(&self, mut block: BlockId) -> BlockId {
        for _ in 0..MAX_EMPTY_JUMPS {
            match self.empty_jump(block) {
                Some(next) => block = next,
                None => break,
            }
        }
        block
    }

    /// The successor of a block that prints nothing, has no join of its
    /// own and passes every variable on as it is.
    fn empty_jump(&self, block: BlockId) -> Option<BlockId> {
        let function = self.function;
        let source = &function.blocks[block as usize];
        let next = match source.term {
            Terminator::Jump(next) => next,
            Terminator::Branch { then_, else_, .. } if then_ == else_ => then_,
            _ => return None,
        };
        if block == 0 || next == block || self.graph.loops[block as usize].is_some() {
            return None;
        }
        let quiet = |id: &ValueId| matches!(self.plan.kind[*id as usize], Kind::Skip | Kind::Mem);
        if !source.body.iter().all(quiet) || !source.phis.iter().all(quiet) {
            return None;
        }
        for &phi in &function.blocks[next as usize].phis {
            if self.plan.kind[phi as usize] != Kind::Phi {
                continue;
            }
            let Op::Phi { inputs, .. } = &function.value(phi).op else {
                return None;
            };
            let (_, input) = inputs.iter().find(|(pred, _)| *pred == block)?;
            if self.plan.var_of[*input as usize] != self.plan.var_of[phi as usize] {
                return None;
            }
        }
        Some(next)
    }

    /// Continue from `from` to `to`, whose edge copies are already out.
    /// `inline` says whether `to` may be laid out right here.
    fn transfer(
        &mut self,
        from: BlockId,
        to: BlockId,
        follow: Option<BlockId>,
        inline: bool,
        out: &mut Vec<Node>,
    ) -> Result<Flow, EmitError> {
        let (mut from, mut to, mut inline) = (from, to, inline);
        let mut copies = 0;
        loop {
            if follow == Some(to) {
                return Ok(Flow::Done);
            }
            if let Some(ctx) = self.loops.last().copied()
                && ((ctx.continue_ok && ctx.header == to)
                    || ctx.exit.is_some_and(|exit| self.same_exit(to, exit)))
            {
                self.explicit(from, to, out)?;
                return Ok(Flow::Done);
            }
            // A block outside the loop from which control goes on to
            // where the loop's exits meet: laid out here, then `break`.
            if inline
                && let Some(ctx) = self.loops.last().copied()
                && ctx.stubs
                && ctx.exit.is_some()
                && !self.tail[to as usize]
                && !self.in_loop(ctx.header, to)
                && !self.emitted[to as usize]
                && self.reserved[to as usize] == 0
                && self.depth < MAX_NESTING
            {
                self.stub(to, ctx.exit, out)?;
                return Ok(Flow::Done);
            }
            if inline
                && !self.emitted[to as usize]
                && self.reserved[to as usize] == 0
                && self.depth < MAX_NESTING
            {
                return Ok(Flow::Inline(to));
            }
            // A short block that only passes control on is printed again
            // here instead of being jumped to, and control continues from
            // its successor. A copy runs exactly what the block runs on
            // this path; nothing jumps into it.
            if let Some(next) = self.passing[to as usize]
                && !self.tail[to as usize]
                && copies < MAX_PASSING_COPIES
                && self.depth < MAX_NESTING
            {
                copies += 1;
                self.copied[to as usize] = true;
                self.stats.duplicated_blocks += 1;
                self.block_statements(to, out)?;
                let edge = self.edge_copies(to, next)?;
                self.flush_all(out);
                out.extend(edge);
                (from, to, inline) = (to, next, false);
                continue;
            }
            // A short region from which every path reaches the end of
            // the enclosing construct, leaves the innermost loop or leaves
            // the function: printed again here. Where the jump is the
            // second test of a short-circuit condition, the copy is the
            // other arm of the first test, and the text prints the two as
            // one `&&` or `||` condition. Inside a loop the region may
            // also end where the loop is left or continued, which the copy
            // does by `break` or `continue`.
            let end = follow.unwrap_or(NONE);
            let short = self.short_circuit(from, to);
            if (follow.is_some() || !self.loops.is_empty() || short)
                && !self.tail[to as usize]
                && self.depth < MAX_NESTING
                && self.region_copyable(to, end, short)
            {
                self.stats.duplicated_blocks += 1;
                self.depth += 1;
                let result = self.copy_region(to, end, out);
                self.depth -= 1;
                result?;
                return Ok(Flow::Done);
            }
            // Under the source-returns layer a block with statements is
            // printed once where it can be. Where the only other way to
            // reach it from here is a `goto`, a short block or region is
            // printed again instead, as without the layer: up to the end
            // of the enclosing construct where there is one, as the other
            // paths there run it, else a short tail to the function's exits
            // (`goto`).
            let bounded = follow.is_some() || !self.loops.is_empty();
            if self.source_returns
                && self.depth < MAX_NESTING
                && !self.tail[to as usize]
                && (bounded || !self.fallback_tail[to as usize])
            {
                if let Some(next) = self.fallback_passing[to as usize]
                    && copies < MAX_PASSING_COPIES
                {
                    copies += 1;
                    self.copied[to as usize] = true;
                    self.stats.duplicated_blocks += 1;
                    // The copy names the block it copies, as a copied
                    // region does.
                    if self.structured {
                        out.push(Node::Label(to | super::structure_merge::COPY_MARK));
                    }
                    self.block_statements(to, out)?;
                    let edge = self.edge_copies(to, next)?;
                    self.flush_all(out);
                    out.extend(edge);
                    (from, to, inline) = (to, next, false);
                    continue;
                }
                // The bounds a copy has without the layer.
                if bounded && self.region_copyable(to, end, true) {
                    self.stats.duplicated_blocks += 1;
                    self.depth += 1;
                    let result = self.copy_region(to, end, out);
                    self.depth -= 1;
                    result?;
                    return Ok(Flow::Done);
                }
            }
            self.goto(from, to, out)?;
            return Ok(Flow::Done);
        }
    }

    /// Whether `from` is the second test of a short-circuit condition
    /// whose first test also leads to `to`: its only predecessor branches
    /// to `from` and `to`, and `from` prints nothing but its own test.
    fn short_circuit(&self, from: BlockId, to: BlockId) -> bool {
        let source = &self.function.blocks[from as usize];
        let &[first] = source.preds.as_slice() else {
            return false;
        };
        matches!(
            self.function.blocks[first as usize].term,
            Terminator::Branch { then_, else_, .. }
                if (then_ == to && else_ == from) || (then_ == from && else_ == to)
        ) && matches!(source.term, Terminator::Branch { then_, else_, .. } if then_ != else_)
            && source
                .body
                .iter()
                .all(|&id| !matches!(self.plan.kind[id as usize], Kind::Var | Kind::Effect))
            && source
                .phis
                .iter()
                .all(|&phi| self.plan.kind[phi as usize] != Kind::Phi)
    }

    /// Where a path of a copied region stops: at the end of the enclosing
    /// construct, or by leaving the loop or the function.
    fn region_stops(&self, block: BlockId, end: BlockId) -> bool {
        block == end
            || self.tail[block as usize]
            || self.loops.last().is_some_and(|ctx| {
                (ctx.continue_ok && ctx.header == block) || ctx.exit == Some(block)
            })
    }

    /// Whether the region at `start`, up to `end`, can be copied: written
    /// out along every path, it holds no loop header and no other exit
    /// than returns, tail calls and traps, and prints at most
    /// `MAX_REGION_COST` lines.
    fn region_fits(&self, start: BlockId, end: BlockId, limit: u32) -> bool {
        self.region_cost(start, end, limit).is_some()
    }

    /// Whether the region can be copied here. Up to `MAX_REGION_COST`
    /// lines it always can; under the readability layer a longer region,
    /// up to `READABLE_REGION_COST`, is copied while the extra lines of all
    /// such copies stay within half the function's own statements (at
    /// least one such copy), so that copies do not grow a function's text
    /// much in place of its `goto`s.
    fn region_copyable(&mut self, start: BlockId, end: BlockId, short: bool) -> bool {
        // Under the source-returns layer no block with statements is
        // printed twice: only the other arm of a short-circuit condition,
        // which the text prints once, is copied.
        if self.source_returns && !short && self.region_states(start, end) {
            return false;
        }
        if self.region_fits(start, end, MAX_REGION_COST) {
            return true;
        }
        if !self.readable {
            return false;
        }
        match self.region_cost(start, end, READABLE_REGION_COST) {
            Some(cost) if self.extra_copied.saturating_add(cost) <= self.extra_copy_budget => {
                self.extra_copied += cost;
                true
            }
            _ => false,
        }
    }

    /// Whether a block of the region at `start`, up to `end`, prints a
    /// statement or a copy into a join (or the region cannot be walked).
    fn region_states(&self, start: BlockId, end: BlockId) -> bool {
        let function = self.function;
        let mut work = vec![start];
        let mut seen = vec![start];
        while let Some(block) = work.pop() {
            if seen.len() > MAX_JOIN_WALK {
                return true;
            }
            let source = &function.blocks[block as usize];
            let prints = source
                .body
                .iter()
                .any(|&id| matches!(self.plan.kind[id as usize], Kind::Var | Kind::Effect));
            if prints {
                return true;
            }
            for &next in &source.succs {
                if function.blocks[next as usize]
                    .phis
                    .iter()
                    .any(|&phi| self.plan.kind[phi as usize] == Kind::Phi)
                {
                    return true;
                }
                if !self.region_stops(next, end) && !seen.contains(&next) {
                    seen.push(next);
                    work.push(next);
                }
            }
        }
        false
    }

    /// The lines the region at `start`, up to `end`, prints along all of
    /// its paths, or `None` when it cannot be copied or prints more than
    /// `limit`.
    fn region_cost(&self, start: BlockId, end: BlockId, limit: u32) -> Option<u32> {
        let function = self.function;
        let mut cost = 0u32;
        let mut work = vec![start];
        while let Some(block) = work.pop() {
            let slot = block as usize;
            if self.graph.loops[slot].is_some() || block == 0 {
                return None;
            }
            let source = &function.blocks[slot];
            cost += 1 + source
                .body
                .iter()
                .filter(|&&id| matches!(self.plan.kind[id as usize], Kind::Var | Kind::Effect))
                .count() as u32;
            match &source.term {
                Terminator::Jump(_) => {}
                Terminator::Branch { then_, else_, .. } => {
                    if then_ != else_ {
                        cost += 2;
                    }
                }
                Terminator::Return { .. }
                | Terminator::TailCall { .. }
                | Terminator::NoReturn
                | Terminator::Unrecovered { .. }
                    if self.exits_at(block) => {}
                _ => return None,
            }
            for &next in &source.succs {
                cost += function.blocks[next as usize]
                    .phis
                    .iter()
                    .filter(|&&phi| self.plan.kind[phi as usize] == Kind::Phi)
                    .count() as u32;
                if !self.region_stops(next, end) {
                    work.push(next);
                }
            }
            if cost > limit {
                return None;
            }
        }
        Some(cost)
    }

    /// Lay out a copy of the region at `block` up to `end`, whose edge
    /// copies are already out. Paths that reach `end` fall out of the
    /// copy; the others leave explicitly.
    ///
    /// `region_copyable` bounds the paths of the region, but a copy also
    /// goes on from where the arms of a branch meet (`region_join`), and a
    /// branch's post-dominator can lie behind it on a cycle that no arm
    /// takes. The copy would then lay out the same blocks again and again,
    /// each time one call deeper, until the stack ran out (issue #4). What a
    /// copy does next depends only on the block and the end it copies
    /// towards, so a copy that reaches a pair already on its path stops
    /// with an internal error. As for any layout the readable-structure
    /// layer's builder rejects, `build_declared` then makes the tree again
    /// without that layer (and only if every layout fails is the flat
    /// listing printed, with the function partial and the reason noted).
    fn copy_region(
        &mut self,
        block: BlockId,
        end: BlockId,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        let base = self.copy_path.len();
        let copied = self.copy_region_from(block, end, out);
        self.copy_path.truncate(base);
        copied
    }

    fn copy_region_from(
        &mut self,
        block: BlockId,
        end: BlockId,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        let function = self.function;
        let mut block = block;
        loop {
            self.budget.spend(1)?;
            if self.copy_path.contains(&(block, end)) {
                #[cfg(test)]
                COPY_CYCLES.with(|cycles| cycles.set(cycles.get() + 1));
                return Err(EmitError::Internal(
                    "a copied region returns to a block it is already copying",
                ));
            }
            if self.copy_path.len() >= MAX_COPY_PATH {
                return Err(EmitError::Internal("a copied region is too long"));
            }
            self.copy_path.push((block, end));
            self.copied[block as usize] = true;
            if self.structured {
                out.push(Node::Label(block | super::structure_merge::COPY_MARK));
            }
            self.block_statements(block, out)?;
            match &function.blocks[block as usize].term {
                Terminator::Jump(target) => {
                    let target = *target;
                    let copies = self.edge_copies(block, target)?;
                    self.flush_all(out);
                    out.extend(copies);
                    if self.region_stops(target, end) {
                        return self.region_leave(block, target, end, out);
                    }
                    block = target;
                }
                Terminator::Branch { then_, else_, .. } if then_ == else_ => {
                    let target = *then_;
                    let copies = self.edge_copies(block, target)?;
                    self.flush_all(out);
                    out.extend(copies);
                    if self.region_stops(target, end) {
                        return self.region_leave(block, target, end, out);
                    }
                    block = target;
                }
                Terminator::Branch { cond, then_, else_ } => {
                    let (cond, then_, else_) = (*cond, *then_, *else_);
                    let mut reads = Reads::default();
                    self.consume(cond, &mut reads, out)?;
                    let mut then_arm = self.edge_copies(block, then_)?;
                    let mut else_arm = self.edge_copies(block, else_)?;
                    self.flush_all(out);
                    // Under the readable-structure layer the arms stop where
                    // all their paths meet again before the region ends,
                    // and the copy goes on from there once.
                    let join = self.region_join(block, then_, else_, end);
                    let arm_end = join.unwrap_or(end);
                    for (arm, target) in [(&mut then_arm, then_), (&mut else_arm, else_)] {
                        if self.region_stops(target, arm_end) {
                            self.region_leave(block, target, arm_end, arm)?;
                        } else {
                            self.copy_region(target, arm_end, arm)?;
                        }
                    }
                    self.stats.ifs += 1;
                    if let Some(join) = join {
                        let (negate, then_arm, else_arm) =
                            if !printable(&then_arm) && printable(&else_arm) {
                                (true, else_arm, then_arm)
                            } else {
                                (false, then_arm, else_arm)
                            };
                        out.push(Node::If {
                            block,
                            cond: Cond {
                                value: cond,
                                negate,
                            },
                            then_: then_arm,
                            else_: else_arm,
                        });
                        block = join;
                        continue;
                    }
                    let (negate, then_arm, else_arm) =
                        if !printable(&then_arm) && printable(&else_arm) {
                            (true, else_arm, then_arm)
                        } else {
                            (false, then_arm, else_arm)
                        };
                    out.push(Node::If {
                        block,
                        cond: Cond {
                            value: cond,
                            negate,
                        },
                        then_: then_arm,
                        else_: else_arm,
                    });
                    return Ok(());
                }
                Terminator::Return { .. }
                | Terminator::TailCall { .. }
                | Terminator::NoReturn
                | Terminator::Unrecovered { .. }
                    if self.exits_at(block) =>
                {
                    let mut operands = std::mem::take(&mut self.scratch);
                    terminator_operands(function, self.calls, block, &mut operands);
                    let mut reads = Reads::default();
                    let consumed = self.consume_all(&operands, &mut reads, out);
                    self.scratch = operands;
                    consumed?;
                    self.flush_all(out);
                    out.push(Node::Exit { block });
                    return Ok(());
                }
                _ => {
                    return Err(EmitError::Internal(
                        "a copied region leaves by another exit",
                    ));
                }
            }
        }
    }

    /// Under the readable-structure layer, where the two arms of the branch
    /// ending `block` in a copied region meet again: the branch's plain
    /// post-dominator, when no path from either arm reaches `end` without
    /// passing it (a path may still leave the region explicitly first).
    fn region_join(
        &self,
        block: BlockId,
        then_: BlockId,
        else_: BlockId,
        end: BlockId,
    ) -> Option<BlockId> {
        if !self.structured || self.depth >= MAX_NESTING {
            return None;
        }
        let join = *self.joins.get(block as usize)?;
        // A join that is only a return reads better repeated in each arm.
        if join == NONE
            || join == block
            || self.bare_exit[join as usize]
            || self.region_stops(join, end)
        {
            return None;
        }
        let mut work = vec![then_, else_];
        let mut seen = vec![then_, else_];
        while let Some(at) = work.pop() {
            if at == join {
                continue;
            }
            if at == end || seen.len() > MAX_JOIN_WALK {
                return None;
            }
            if self.region_stops(at, end) {
                continue;
            }
            for &next in &self.function.blocks[at as usize].succs {
                if !seen.contains(&next) {
                    seen.push(next);
                    work.push(next);
                }
            }
        }
        Some(join)
    }

    /// The end of one path of a copied region.
    fn region_leave(
        &mut self,
        from: BlockId,
        to: BlockId,
        end: BlockId,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        if to == end {
            return Ok(());
        }
        if self.tail[to as usize] {
            return self.goto(from, to, out);
        }
        self.explicit(from, to, out)
    }

    /// Whether `ancestor` post-dominates `block`, walking a bounded part of
    /// the post-dominator chain.
    fn post_dominates(&self, ancestor: BlockId, block: BlockId) -> bool {
        let mut node = block;
        for _ in 0..MAX_POST_DOMINATOR_WALK {
            node = self.graph.ipdom[node as usize];
            if node == NONE {
                return false;
            }
            if node == ancestor {
                return true;
            }
        }
        false
    }

    fn dominated_child(&self, parent: BlockId, child: BlockId) -> bool {
        self.graph.dom.idom[child as usize] == parent && child != parent
    }

    fn nested(
        &mut self,
        start: BlockId,
        follow: Option<BlockId>,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        self.depth += 1;
        let result = self.sequence(start, follow, out);
        self.depth -= 1;
        result
    }

    /// Lay out blocks from `start` until control leaves or reaches
    /// `follow`, which the caller lays out next.
    fn sequence(
        &mut self,
        start: BlockId,
        follow: Option<BlockId>,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        let mut block = start;
        loop {
            self.budget.spend(1)?;
            if self.emitted[block as usize] {
                return Err(EmitError::Internal("a block is laid out twice"));
            }
            let flow = if self.graph.loops[block as usize].is_some() && self.depth < MAX_NESTING {
                self.loop_(block, follow, out)?
            } else {
                self.emitted[block as usize] = true;
                out.push(Node::Label(block));
                self.block_statements(block, out)?;
                self.finish(block, follow, out)?
            };
            match flow {
                Flow::Inline(next) => block = next,
                Flow::Done => return Ok(()),
            }
        }
    }

    /// Lay out what follows the statements of `block`.
    fn finish(
        &mut self,
        block: BlockId,
        follow: Option<BlockId>,
        out: &mut Vec<Node>,
    ) -> Result<Flow, EmitError> {
        let function = self.function;
        if let Some((dispatch, default, intermediates)) = self.folded_guard(block) {
            return self.switch_(dispatch, follow, out, Some((block, default, intermediates)));
        }
        if self.switches.contains_key(&block) {
            return self.switch_(block, follow, out, None);
        }
        let (cond, then_, else_) = match &function.blocks[block as usize].term {
            Terminator::Jump(target) => {
                let target = *target;
                return self.jump(block, target, follow, out);
            }
            Terminator::Branch { then_, else_, .. } if then_ == else_ => {
                let target = *then_;
                return self.jump(block, target, follow, out);
            }
            Terminator::Branch { cond, then_, else_ } => (*cond, *then_, *else_),
            term => {
                let mut operands = std::mem::take(&mut self.scratch);
                terminator_operands(function, self.calls, block, &mut operands);
                let mut reads = Reads::default();
                let consumed = self.consume_all(&operands, &mut reads, out);
                self.scratch = operands;
                consumed?;
                // Destinations inferred for an indirect jump are named by
                // the statement and laid out later. Values a destination's
                // joins take from this block are copied on a landing of
                // their own, so that no other destination sees the copy.
                let mut targets = term.successors();
                targets.sort_unstable();
                targets.dedup();
                let mut landings = Vec::new();
                for &target in &targets {
                    let copies = self.edge_copies(block, target)?;
                    if !copies.is_empty() {
                        landings.push((target, copies));
                    }
                }
                self.flush_all(out);
                for target in targets {
                    self.label_used[target as usize] = true;
                }
                out.push(Node::Exit { block });
                for (target, copies) in landings {
                    out.push(Node::Landing { block, target });
                    out.extend(copies);
                    self.goto(block, target, out)?;
                }
                return Ok(Flow::Done);
            }
        };
        let mut reads = Reads::default();
        self.consume(cond, &mut reads, out)?;
        let then_copies = self.edge_copies(block, then_)?;
        let else_copies = self.edge_copies(block, else_)?;
        self.flush_all(out);
        let cond = Cond {
            value: cond,
            negate: false,
        };
        let inverted = Cond {
            value: cond.value,
            negate: true,
        };
        if self.depth >= MAX_NESTING {
            let mut arm = then_copies;
            self.explicit(block, then_, &mut arm)?;
            self.stats.ifs += 1;
            out.push(Node::If {
                block,
                cond,
                then_: arm,
                else_: Vec::new(),
            });
            out.extend(else_copies);
            return self.transfer(block, else_, follow, false, out);
        }
        // An arm that leaves the innermost loop is a `break` or `continue`
        // under the condition, and the other arm follows it.
        if let Some(ctx) = self.loops.last().copied() {
            // An arm that reaches what follows the construct anyway falls
            // through to it instead.
            let leaves = |to: BlockId| {
                ((ctx.continue_ok && ctx.header == to)
                    || ctx.exit.is_some_and(|exit| self.same_exit(to, exit)))
                    && follow != Some(to)
            };
            let leave_then = leaves(then_) && !leaves(else_) && follow != Some(else_)
                || leaves(then_) && follow == Some(else_);
            let leave_else = leaves(else_) && !leaves(then_) && follow != Some(then_)
                || leaves(else_) && follow == Some(then_);
            if leave_then || leave_else {
                let (target, rest, mut arm, rest_copies, cond) = if leave_then {
                    (then_, else_, then_copies, else_copies, cond)
                } else {
                    (else_, then_, else_copies, then_copies, inverted)
                };
                self.explicit(block, target, &mut arm)?;
                self.stats.ifs += 1;
                out.push(Node::If {
                    block,
                    cond,
                    then_: arm,
                    else_: Vec::new(),
                });
                out.extend(rest_copies);
                let inline = self.dominated_child(block, rest);
                return self.transfer(block, rest, follow, inline, out);
            }
        }
        if let Some(shape) = self.compound_shape(block, then_, else_, follow) {
            return self.compound(block, cond, shape, then_copies, else_copies, follow, out);
        }
        let mut join = self.branch_join(block, then_, else_, follow);
        // Under the source-returns layer an arm that is only the jump to a
        // void return's `nop` block, where the other arm does not meet it,
        // is `if (c) return;`: it is nested, and the other arm goes on.
        let early = if self.source_returns && join != NONE {
            self.early_return(then_, else_, join)
        } else {
            None
        };
        if early.is_some() {
            join = NONE;
        }
        if join != NONE && follow != Some(join) && self.returns_where_set(join) {
            // Each arm returns its own value where it has it.
            join = NONE;
        }
        if join != NONE {
            // Both arms run until the block where they meet again.
            self.reserve(join);
            let mut arms = [then_copies, else_copies];
            for (arm, target) in arms.iter_mut().zip([then_, else_]) {
                let inline = self.dominated_child(block, target);
                if let Flow::Inline(next) = self.transfer(block, target, Some(join), inline, arm)? {
                    self.nested(next, Some(join), arm)?;
                }
            }
            self.release(join);
            let [then_arm, else_arm] = arms;
            // Neither arm reaches the join by falling through: each copied
            // what follows or left by a jump. Laid out after the `if`, the
            // join would never run there; it is laid out where a jump to
            // it is, if one ever is, as every block reached only by jumps.
            // A join that jumps already name and that can be laid out here
            // stays here, after the jumps to it.
            let laid_out_here = self.label_used[join as usize]
                && !self.emitted[join as usize]
                && self.reserved[join as usize] == 0
                && self.depth < MAX_NESTING
                && follow != Some(join)
                && self.dominated_child(block, join)
                && !self.loops.last().is_some_and(|ctx| {
                    (ctx.continue_ok && ctx.header == join) || ctx.exit == Some(join)
                });
            if never_falls_through(&then_arm) && never_falls_through(&else_arm) && !laid_out_here {
                self.stats.ifs += 1;
                out.push(Node::If {
                    block,
                    cond,
                    then_: then_arm,
                    else_: else_arm,
                });
                return Ok(Flow::Done);
            }
            // An arm that only passes through blocks without statements
            // holds nothing but their labels. Those belong where the arm
            // ends, after the `if`: a jump to one of them continues at
            // the join, not at the test.
            match (passes_through(&then_arm), passes_through(&else_arm)) {
                (true, true) => {
                    out.extend(then_arm);
                    out.extend(else_arm);
                }
                (true, false) => {
                    self.stats.ifs += 1;
                    out.push(Node::If {
                        block,
                        cond: inverted,
                        then_: else_arm,
                        else_: Vec::new(),
                    });
                    out.extend(then_arm);
                }
                (false, true) => {
                    self.stats.ifs += 1;
                    out.push(Node::If {
                        block,
                        cond,
                        then_: then_arm,
                        else_: Vec::new(),
                    });
                    out.extend(else_arm);
                }
                (false, false) => {
                    self.stats.ifs += 1;
                    out.push(Node::If {
                        block,
                        cond,
                        then_: then_arm,
                        else_: else_arm,
                    });
                }
            }
            let inline = self.dominated_child(block, join);
            return self.transfer(block, join, follow, inline, out);
        }
        // The arms never meet again: nest one, continue with the other.
        let nestable = |builder: &Self, target: BlockId| {
            !builder.emitted[target as usize]
                && builder.reserved[target as usize] == 0
                && builder.dominated_child(block, target)
                && follow != Some(target)
        };
        let (nest_then, nest_else) = (nestable(self, then_), nestable(self, else_));
        let shared = |target: BlockId| {
            self.tail[target as usize] && self.function.blocks[target as usize].preds.len() > 1
        };
        let (tail_then, tail_else) = (shared(then_), shared(else_));
        // Under the source-structure layer an arm all of whose paths end in
        // one call that does not return is the one nested, as a source writes
        // an error path (`if (bad) { report(); exit(1); }`), and the path
        // that goes on continues after it.
        let noreturn_arm = if self.source {
            match (self.stops_at_one(then_), self.stops_at_one(else_)) {
                (true, false) if nest_then => Some(true),
                (false, true) if nest_else => Some(false),
                _ => None,
            }
        } else {
            None
        };
        // Under the source-returns layer the arm nested is a return the
        // layout prints again where several places reach it, else the arm
        // the branch falls through to, where an unoptimized compiler lays
        // out the arm of an `if` (`source_arm`).
        let source_arm = if early.is_some() {
            early
        } else if self.source_returns {
            self.source_arm(block, then_, else_, nest_then, nest_else, follow)
        } else {
            None
        };
        // A short tail reached from elsewhere too is the arm: it is copied
        // under the condition, and the rest continues at this level.
        let then_is_arm = match (nest_then, nest_else) {
            _ if source_arm.is_some() => source_arm == Some(true),
            _ if noreturn_arm.is_some() => noreturn_arm == Some(true),
            _ if tail_then != tail_else && follow != Some(then_) && follow != Some(else_) => {
                tail_then
            }
            (true, false) => true,
            (false, true) => false,
            (true, true) => {
                self.graph.subtree[then_ as usize] <= self.graph.subtree[else_ as usize]
            }
            (false, false) => follow != Some(then_),
        };
        let (arm_target, rest, mut arm, rest_copies, cond) = if then_is_arm {
            (then_, else_, then_copies, else_copies, cond)
        } else {
            (else_, then_, else_copies, then_copies, inverted)
        };
        if nestable(self, arm_target) {
            self.nested(arm_target, None, &mut arm)?;
        } else if self.readable {
            // As any other jump: a short block or region is copied before a
            // `goto` is written.
            self.transfer(block, arm_target, None, false, &mut arm)?;
        } else {
            self.explicit(block, arm_target, &mut arm)?;
        }
        self.stats.ifs += 1;
        out.push(Node::If {
            block,
            cond,
            then_: arm,
            else_: Vec::new(),
        });
        out.extend(rest_copies);
        let inline = self.dominated_child(block, rest);
        self.transfer(block, rest, follow, inline, out)
    }

    /// Under the source-returns layer, whether the `then` arm of a branch
    /// whose arms meet at `join` is a jump to a void return's `nop` block
    /// that is not that join (`if (c) return;`), or the `else` arm is.
    fn early_return(&self, then_: BlockId, else_: BlockId, join: BlockId) -> Option<bool> {
        let nop = |target: BlockId| {
            target != join
                && self.tail[target as usize]
                && source_returns::nop_block(self.function, &self.plan, target)
        };
        match (nop(then_), nop(else_)) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        }
    }

    /// Under the source-returns layer, whether the `then` arm of the branch
    /// that ends `block`, whose arms never meet, is the one nested: a bare
    /// return printed again where it is reached from several places (a void
    /// return's `nop` block, which a test whose arm is `return;` jumps to,
    /// or the return a chain of tests shares), else the arm the branch falls
    /// through to when it can be nested, else a bare return. `None` leaves
    /// the choice to the readability rules.
    fn source_arm(
        &self,
        block: BlockId,
        then_: BlockId,
        else_: BlockId,
        nest_then: bool,
        nest_else: bool,
        follow: Option<BlockId>,
    ) -> Option<bool> {
        if follow == Some(then_) || follow == Some(else_) {
            return None;
        }
        let bare = |target: BlockId| self.tail[target as usize] && self.leaving[target as usize];
        let empty = |target: BlockId| {
            self.tail[target as usize]
                && (source_returns::nop_block(self.function, &self.plan, target)
                    || (self.leaving[target as usize]
                        && self.function.blocks[target as usize].preds.len() > 1))
        };
        match (empty(then_), empty(else_)) {
            (true, false) => return Some(true),
            (false, true) => return Some(false),
            _ => {}
        }
        let fall = self.fall.get(block as usize).copied().unwrap_or(NONE);
        if fall == then_ && nest_then {
            return Some(true);
        }
        if fall == else_ && nest_else {
            return Some(false);
        }
        match (bare(then_), bare(else_)) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        }
    }

    fn jump(
        &mut self,
        block: BlockId,
        target: BlockId,
        follow: Option<BlockId>,
        out: &mut Vec<Node>,
    ) -> Result<Flow, EmitError> {
        let copies = self.edge_copies(block, target)?;
        self.flush_all(out);
        out.extend(copies);
        // Under the source-returns layer a void return's `nop` block is a
        // `return;` where it stands, even where the arms around it meet in
        // the epilogue it jumps to.
        if self.source_returns
            && self.tail[target as usize]
            && source_returns::nop_block(self.function, &self.plan, block)
        {
            self.goto(block, target, out)?;
            return Ok(Flow::Done);
        }
        let inline = self.dominated_child(block, target);
        self.transfer(block, target, follow, inline, out)
    }

    /// Where the arms of the branch that ends `block` meet again: inside a
    /// loop, where they meet within the iteration, if they do; otherwise
    /// where they meet with the loop taken whole.
    fn branch_join(
        &self,
        block: BlockId,
        then_: BlockId,
        else_: BlockId,
        follow: Option<BlockId>,
    ) -> u32 {
        let mut join = self.graph.ipdom[block as usize];
        let header = self.innermost[block as usize];
        let local = self.iteration[block as usize];
        let in_iteration = header != NONE && local != NONE && self.in_loop(header, local);
        if in_iteration {
            join = local;
        }
        // Where the enclosing construct ends before the arms would meet,
        // the arms run until that end: a path that goes further leaves the
        // construct explicitly whichever way it is laid out. The header of
        // the loop is no such end for a join within one iteration: the
        // header comes before the branch in the iteration, and the paths
        // reach it again only by the loop's back edges, after the join.
        if let Some(end) = follow
            && join != NONE
            && join != end
            && (then_ == end
                || else_ == end
                || (!(in_iteration && end == header) && self.post_dominates(join, end)))
        {
            join = end;
        }
        join
    }

    /// Whether the branch that ends `block` is the first test of a
    /// two-test condition `a || b`: one arm goes to the block `shared`,
    /// the other to a block `second` that prints nothing but its own test
    /// and goes either to `shared` too or to `other`. The two edges into
    /// `shared` must carry the same copies, read from values that print
    /// the same at both places, and `shared` must be reached from these
    /// two edges only, so that it is laid out once under both tests.
    fn compound_shape(
        &self,
        block: BlockId,
        then_: BlockId,
        else_: BlockId,
        follow: Option<BlockId>,
    ) -> Option<Compound> {
        if !self.compound_ok || self.compound_overflow {
            return None;
        }
        let function = self.function;
        let leaves = |to: BlockId| {
            self.loops
                .last()
                .is_some_and(|ctx| (ctx.continue_ok && ctx.header == to) || ctx.exit == Some(to))
        };
        for (shared, second) in [(then_, else_), (else_, then_)] {
            let test = &function.blocks[second as usize];
            let Terminator::Branch {
                cond: second_cond,
                then_: second_then,
                else_: second_else,
            } = test.term
            else {
                continue;
            };
            let other = if second_then == shared {
                second_else
            } else if second_else == shared {
                second_then
            } else {
                continue;
            };
            let target = &function.blocks[shared as usize];
            // Under the source-returns layer a second test may run
            // statements first where it falls through to `shared`, as an
            // unoptimized compiler lays out `if (a || (s, b)) shared`: the
            // text prints them in its condition.
            let led =
                self.source_returns && self.fall.get(second as usize).copied() == Some(shared);
            let quiet = test
                .body
                .iter()
                .all(|&id| match self.plan.kind[id as usize] {
                    Kind::Var | Kind::Effect => led,
                    Kind::HiddenSave => false,
                    _ => true,
                })
                && test
                    .phis
                    .iter()
                    .all(|&phi| self.plan.kind[phi as usize] != Kind::Phi);
            let mut preds = target.preds.clone();
            preds.sort_unstable();
            let mut expected = vec![block, second];
            expected.sort_unstable();
            if other == shared
                || other == second
                || second == block
                || shared == block
                || !quiet
                || test.preds.as_slice() != [block]
                || preds != expected
                || self.graph.loops[second as usize].is_some()
                || self.graph.loops[shared as usize].is_some()
                || self.emitted[second as usize]
                || self.emitted[shared as usize]
                || self.reserved[second as usize] != 0
                || self.reserved[shared as usize] != 0
                || self.tail[shared as usize]
                || follow == Some(shared)
                || follow == Some(second)
                || leaves(shared)
                || leaves(second)
                || !self.dominated_child(block, second)
                || !self.dominated_child(block, shared)
                || self.switches.contains_key(&second)
                || self.folded_guard(second).is_some()
                || self.depth + 2 >= MAX_NESTING
            {
                continue;
            }
            // The copies of both edges into `shared` must be the same.
            let same_copies = target.phis.iter().all(|&phi| {
                if self.plan.kind[phi as usize] != Kind::Phi {
                    return true;
                }
                let Op::Phi { inputs, .. } = &function.value(phi).op else {
                    return false;
                };
                let input = |from: BlockId| {
                    inputs
                        .iter()
                        .find(|(pred, _)| *pred == from)
                        .map(|&(_, value)| value)
                };
                match (input(block), input(second)) {
                    (Some(a), Some(b)) => self.same_input(a, b),
                    _ => false,
                }
            });
            if !same_copies {
                continue;
            }
            let join = self.branch_join(block, shared, second, follow);
            if join == shared || join == second {
                continue;
            }
            return Some(Compound {
                shared,
                second,
                other,
                second_cond,
                second_to_shared_when: second_then == shared,
            });
        }
        None
    }

    /// Whether two values copied on two edges print as the same operand
    /// and hold the same value at both places: one value that is not
    /// folded into its reader, or two equal constants.
    fn same_input(&self, a: ValueId, b: ValueId) -> bool {
        let kind = |value: ValueId| self.plan.kind[value as usize];
        if a == b {
            return matches!(
                kind(a),
                Kind::Leaf | Kind::Trivial | Kind::Var | Kind::Bound | Kind::Phi
            );
        }
        let (x, y) = (self.function.value(a), self.function.value(b));
        match (&x.op, &y.op) {
            (Op::Const(p), Op::Const(q)) => {
                x.bits == y.bits && kind(a) == Kind::Leaf && kind(b) == Kind::Leaf && p == q
            }
            _ => false,
        }
    }

    /// Lay out the two-test condition `compound_shape` found: `if (a || b)
    /// shared else other`, as the tree `if (a) shared else { if (b) shared
    /// else other }` whose two `shared` arms are one laid-out region and
    /// its copy. The text prints them once, under the joined condition;
    /// running the tree runs the copy where the second test leads to it,
    /// which is what the function does there.
    #[allow(clippy::too_many_arguments)]
    fn compound(
        &mut self,
        block: BlockId,
        cond: Cond,
        shape: Compound,
        then_copies: Vec<Node>,
        else_copies: Vec<Node>,
        follow: Option<BlockId>,
        out: &mut Vec<Node>,
    ) -> Result<Flow, EmitError> {
        let Compound {
            shared,
            second,
            other,
            second_cond,
            second_to_shared_when,
        } = shape;
        let then_is_shared = match self.function.blocks[block as usize].term {
            Terminator::Branch { then_, .. } => then_ == shared,
            _ => return Err(EmitError::Internal("a compound test without its branch")),
        };
        let (shared_copies, mut rest) = if then_is_shared {
            (then_copies, else_copies)
        } else {
            (else_copies, then_copies)
        };
        // The paths meet where the first test's do.
        let join = self.branch_join(block, shared, second, follow);
        let end = (join != NONE).then_some(join);
        if let Some(join) = end {
            self.reserve(join);
        }
        self.reserve(shared);
        // The second test, laid out in the first one's other arm.
        self.emitted[second as usize] = true;
        rest.push(Node::Label(second));
        let mut result = self.block_statements(second, &mut rest);
        let mut inner_shared = Vec::new();
        let mut inner_other = Vec::new();
        if result.is_ok() {
            result = (|| {
                let mut reads = Reads::default();
                self.consume(second_cond, &mut reads, &mut rest)?;
                inner_shared = self.edge_copies(second, shared)?;
                inner_other = self.edge_copies(second, other)?;
                self.flush_all(&mut rest);
                Ok(())
            })();
        }
        self.release(shared);
        // The shared region, once.
        let mut region = Vec::new();
        if result.is_ok() {
            self.depth += 1;
            result = match self.transfer(block, shared, end, true, &mut region) {
                Ok(Flow::Inline(next)) => self.nested(next, end, &mut region),
                Ok(Flow::Done) => Ok(()),
                Err(error) => Err(error),
            };
            self.depth -= 1;
        }
        // The other arm of the second test.
        if result.is_ok() {
            self.depth += 1;
            let inline = self.dominated_child(second, other);
            result = match self.transfer(second, other, end, inline, &mut inner_other) {
                Ok(Flow::Inline(next)) => self.nested(next, end, &mut inner_other),
                Ok(Flow::Done) => Ok(()),
                Err(error) => Err(error),
            };
            self.depth -= 1;
        }
        if let Some(join) = end {
            self.release(join);
        }
        result?;
        // The copy of the shared region is bounded: past the bound the
        // tree is discarded and built again without two-test conditions.
        let remaining = MAX_COMPOUND_COPIED_NODES.saturating_sub(self.compound_copied);
        let size = count_nodes_up_to(&region, remaining.saturating_add(1));
        self.budget.spend(u64::from(size))?;
        if size > remaining {
            self.compound_overflow = true;
        } else {
            self.compound_copied += size;
            inner_shared.extend(region.iter().cloned());
        }
        let mut shared_arm = shared_copies;
        shared_arm.extend(region);
        self.stats.ifs += 2;
        let falls = !never_falls_through(&shared_arm) || !never_falls_through(&inner_other);
        rest.push(Node::If {
            block: second,
            cond: Cond {
                value: second_cond,
                negate: !second_to_shared_when,
            },
            then_: inner_shared,
            else_: inner_other,
        });
        out.push(Node::If {
            block,
            cond: Cond {
                value: cond.value,
                negate: !then_is_shared,
            },
            then_: shared_arm,
            else_: rest,
        });
        match end {
            Some(join) if falls => {
                let inline = self.dominated_child(block, join);
                self.transfer(block, join, follow, inline, out)
            }
            _ => Ok(Flow::Done),
        }
    }

    /// Where the paths from `block` meet again, as `finish` takes it for a
    /// branch: within one iteration of the innermost loop where they meet
    /// there, and no further than the end of the enclosing construct.
    fn join_of(&self, block: BlockId, follow: Option<BlockId>) -> u32 {
        let mut join = self.graph.ipdom[block as usize];
        let header = self.innermost[block as usize];
        let local = self.iteration[block as usize];
        let in_iteration = header != NONE && local != NONE && self.in_loop(header, local);
        if in_iteration {
            join = local;
        }
        if let Some(end) = follow
            && join != NONE
            && join != end
            && !(in_iteration && end == header)
            && self.post_dominates(join, end)
        {
            join = end;
        }
        join
    }

    /// The dispatch and the out-of-range destination of a guard that the
    /// switch at its in-range arm can take over as its `default`: the
    /// dispatch prints nothing of its own and the other arm is not where
    /// the innermost loop continues or ends, which only the loop's own
    /// `continue` or `break` reaches.
    fn folded_guard(&self, guard: BlockId) -> Option<(BlockId, BlockId, Vec<BlockId>)> {
        let Terminator::Branch { then_, else_, .. } = self.function.blocks[guard as usize].term
        else {
            return None;
        };
        let is_quiet = |bid: BlockId| {
            let source = &self.function.blocks[bid as usize];
            // The dispatch's own read of the selector (unoptimized switches)
            // prints in the switch's head, not as a statement of its own.
            let sel = self.switches.get(&bid).map(|switch| switch.sel);
            source.phis.is_empty()
                && source.body.iter().all(|&id| {
                    Some(id) == sel
                        || matches!(
                            self.plan.kind[id as usize],
                            Kind::Skip | Kind::Leaf | Kind::Trivial | Kind::Mem
                        )
                })
        };
        let allow_linear_hops = self.function.vars.iter().any(|var| {
            matches!(
                &var.variable,
                crate::ssa::Variable::Register { root } if root.starts_with("r5900_")
            )
        });
        let (dispatch, default, intermediates) = [(then_, else_), (else_, then_)]
            .into_iter()
            .find_map(|(arm, default)| {
                if self
                    .switches
                    .get(&arm)
                    .is_some_and(|switch| switch.guard == guard)
                {
                    return Some((arm, default, Vec::new()));
                }
                if !allow_linear_hops {
                    return None;
                }
                let mut cur = arm;
                let mut mids = Vec::new();
                for _ in 0..4 {
                    if cur == default
                        || self.emitted[cur as usize]
                        || self.reserved[cur as usize] != 0
                        || self.function.blocks[cur as usize].preds.len() != 1
                        || !is_quiet(cur)
                    {
                        return None;
                    }
                    let Terminator::Jump(next) = self.function.blocks[cur as usize].term else {
                        return None;
                    };
                    mids.push(cur);
                    if self
                        .switches
                        .get(&next)
                        .is_some_and(|switch| switch.guard == guard)
                    {
                        return Some((next, default, mids));
                    }
                    if mids.contains(&next) {
                        return None;
                    }
                    cur = next;
                }
                None
            })?;
        if dispatch == default || self.emitted[dispatch as usize] {
            return None;
        }
        let quiet = is_quiet(dispatch);
        let loop_edge = self.loops.last().is_some_and(|ctx| {
            ctx.exit == Some(default) || (ctx.continue_ok && ctx.header == default)
        });
        (quiet && !loop_edge).then_some((dispatch, default, intermediates))
    }

    /// Lay out the jump table dispatch that ends `block` as a `switch`.
    ///
    /// Each destination is one `case` listing every selector value that
    /// continues there, in the order of the destinations' addresses. A
    /// case runs until the block where the paths from the dispatch meet,
    /// which follows the switch, and leaves for it by `break`; where the
    /// next case's destination is laid out at the start of that case and
    /// nothing is copied on its edge, the case falls into it instead.
    /// With `guard`, the switch stands for the guard's test too: the guard's
    /// other arm is the `default`, which also takes the selector values
    /// whose entries lead there.
    fn switch_(
        &mut self,
        block: BlockId,
        follow: Option<BlockId>,
        out: &mut Vec<Node>,
        guard: Option<(BlockId, BlockId, Vec<BlockId>)>,
    ) -> Result<Flow, EmitError> {
        let Some(switch) = self.switches.get(&block) else {
            return Err(EmitError::Internal("a switch without its dispatch"));
        };
        let sel = switch.sel;
        // With the guard taken over, values that go where the guard sends
        // the others are the default's too.
        let fallback = guard.as_ref().map(|&(_, default, _)| default);
        let mut groups: Vec<(BlockId, Vec<u64>)> = Vec::new();
        for &(value, target) in &switch.cases {
            if fallback == Some(target) {
                continue;
            }
            match groups.iter_mut().find(|(known, _)| *known == target) {
                Some((_, values)) => values.push(value),
                None => groups.push((target, vec![value])),
            }
        }
        groups.sort_by_key(|&(target, _)| (self.function.blocks[target as usize].start, target));
        // The paths meet where the guard's do, when the switch stands for it.
        let from = guard.as_ref().map_or(block, |&(guard, _, _)| guard);
        if let Some((guard, _, intermediates)) = guard.as_ref() {
            let Terminator::Branch { cond, .. } = self.function.blocks[*guard as usize].term else {
                return Err(EmitError::Internal("a guard without its test"));
            };
            // The test is the switch's choice of the default: not printed.
            let mut unused = Reads::default();
            let mut dropped = Vec::new();
            self.consume(cond, &mut unused, &mut dropped)?;
            if printable(&dropped) {
                out.extend(dropped);
            }
            self.flush_all(out);
            for &mid in intermediates {
                self.emitted[mid as usize] = true;
                out.push(Node::Label(mid));
                self.block_statements(mid, out)?;
            }
            self.emitted[block as usize] = true;
            out.push(Node::Label(block));
            self.block_statements(block, out)?;
        }
        let mut reads = Reads::default();
        self.consume(sel, &mut reads, out)?;
        let mut copies = Vec::with_capacity(groups.len());
        for &(target, _) in &groups {
            copies.push(self.edge_copies(block, target)?);
        }
        let default_copies = match guard.as_ref() {
            Some(&(guard, default, _)) => Some(self.edge_copies(guard, default)?),
            None => None,
        };
        self.flush_all(out);
        let mut join = self.join_of(from, follow);
        if join == block
            || guard
                .as_ref()
                .is_some_and(|(_, _, intermediates)| intermediates.contains(&join))
        {
            // The guard's other arm only leaves: the paths of the guard meet
            // nowhere before the dispatch, whose own paths meet further on.
            join = self.join_of(block, follow);
        }
        let exit = (join != NONE).then_some(join);
        let enclosing = self.loops.last().copied();
        self.loops.push(LoopCtx {
            header: enclosing.map_or(NONE, |ctx| ctx.header),
            exit,
            continue_ok: enclosing.is_some_and(|ctx| ctx.continue_ok),
            stubs: false,
        });
        if let Some(join) = exit {
            self.reserve(join);
        }
        for &(target, _) in &groups {
            self.reserve(target);
        }
        if let Some(default) = fallback {
            self.reserve(default);
        }
        let mut cases = Vec::with_capacity(groups.len());
        let mut result = Ok(());
        for (index, ((target, values), arm)) in groups.iter().zip(copies).enumerate() {
            self.release(*target);
            if result.is_err() {
                continue;
            }
            // The next case's destination, when this case may fall into it.
            let next = groups
                .get(index + 1)
                .map(|&(next, _)| next)
                .filter(|&next| {
                    exit != Some(next)
                        && self.reserved[next as usize] == 1
                        && !self.emitted[next as usize]
                        && self.dominated_child(block, next)
                        && self.depth < MAX_NESTING
                        && self.function.blocks[next as usize]
                            .phis
                            .iter()
                            .all(|&phi| self.plan.kind[phi as usize] != Kind::Phi)
                });
            let end = next.or(exit);
            let mut body = arm;
            let inline = self.dominated_child(block, *target);
            result = match self.transfer(block, *target, end, inline, &mut body) {
                Ok(Flow::Inline(start)) => self.nested(start, end, &mut body),
                Ok(Flow::Done) => Ok(()),
                Err(error) => Err(error),
            };
            if next.is_none() && exit.is_some() && !never_falls_through(&body) {
                self.stats.breaks += 1;
                body.push(Node::Break { block });
            }
            cases.push(SwitchCase {
                values: values.clone(),
                target: *target,
                body,
            });
        }
        // The guard's other arm, last: falling off its end leaves the switch.
        let default = match (guard, default_copies) {
            (Some((guard, default, _)), Some(arm)) => {
                self.release(default);
                let mut body = arm;
                if result.is_ok() {
                    let inline = self.dominated_child(guard, default);
                    result = match self.transfer(guard, default, exit, inline, &mut body) {
                        Ok(Flow::Inline(start)) => self.nested(start, exit, &mut body),
                        Ok(Flow::Done) => Ok(()),
                        Err(error) => Err(error),
                    };
                }
                // A default that prints nothing ends with `break`, which
                // leaves the switch as falling off its end would: C labels
                // a statement, and `default:` right before `}` labels none
                // (C11 6.8.1).
                if !printable(&body) {
                    self.stats.breaks += 1;
                    body.push(Node::Break { block });
                }
                Some(body)
            }
            _ => None,
        };
        self.loops.pop();
        if let Some(join) = exit {
            self.release(join);
        }
        result?;
        self.stats.switches += 1;
        out.push(Node::Switch {
            block,
            sel,
            cases,
            default,
        });
        match exit {
            None => Ok(Flow::Done),
            Some(join) => {
                let inline = self.dominated_child(from, join);
                self.transfer(from, join, follow, inline, out)
            }
        }
    }

    fn in_loop(&self, header: BlockId, block: BlockId) -> bool {
        self.graph.loops[header as usize]
            .as_ref()
            .is_some_and(|info| info.contains(block))
    }

    /// Lay out the region at `to`, which leaves the innermost loop, up to
    /// `exit`, where the loop's exits meet; then leave the loop.
    fn stub(
        &mut self,
        to: BlockId,
        exit: Option<BlockId>,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        let start = out.len();
        self.nested(to, exit, out)?;
        // An `if` whose arms both leave ends the region too: a `break`
        // after it would never run.
        if !never_falls_through(&out[start..]) {
            self.stats.breaks += 1;
            out.push(Node::Break { block: to });
        }
        Ok(())
    }

    /// Where the loop's exits meet, when it leaves for more than one block
    /// that does not only leave the function: the first block outside the
    /// loop on the header's post-dominator chain, if it post-dominates
    /// every exit. `None` when the loop has fewer such exits or they never
    /// meet.
    fn exits_meet(&self, header: BlockId, info: &LoopInfo) -> Option<BlockId> {
        let mut targets: Vec<BlockId> = info
            .members
            .iter()
            .flat_map(|&member| self.function.blocks[member as usize].succs.iter().copied())
            .filter(|&target| !info.contains(target) && !self.leaving[target as usize])
            .collect();
        targets.sort_unstable();
        targets.dedup();
        if targets.len() < 2 {
            return None;
        }
        let up = |block: BlockId| self.graph.ipdom[block as usize];
        let mut meet = up(header);
        let mut steps = 0;
        while meet != NONE && info.contains(meet) && steps < MAX_POST_DOMINATOR_WALK {
            meet = up(meet);
            steps += 1;
        }
        if meet == NONE || info.contains(meet) {
            return None;
        }
        let reaches = |target: BlockId| {
            let mut node = target;
            for _ in 0..MAX_POST_DOMINATOR_WALK {
                if node == meet {
                    return true;
                }
                node = up(node);
                if node == NONE {
                    return false;
                }
            }
            false
        };
        targets
            .iter()
            .all(|&target| reaches(target))
            .then_some(meet)
    }

    /// Leave the loop from `from` for `to`, whose edge copies are in
    /// `out`: `break` when `to` is where the loop's exits meet, otherwise
    /// the region at `to` and then `break`, or a jump.
    fn leave_loop(
        &mut self,
        from: BlockId,
        to: BlockId,
        exit: BlockId,
        out: &mut Vec<Node>,
    ) -> Result<(), EmitError> {
        if to == exit {
            self.stats.breaks += 1;
            out.push(Node::Break { block: from });
            return Ok(());
        }
        let inline = self.dominated_child(from, to);
        if let Flow::Inline(next) = self.transfer(from, to, None, inline, out)? {
            if self.leaving[next as usize] {
                // Every path from it leaves the function: it ends here.
                self.nested(next, None, out)?;
            } else {
                // Only reached when the region cannot be laid out as a stub.
                self.goto(from, next, out)?;
            }
        }
        Ok(())
    }

    /// Where a loop tested at its head or latch should `break` to instead
    /// of the block its test leaves for, `tested`: when that block only
    /// leaves the function and the loop also leaves for a block that goes
    /// on, the test's arm is laid out where the test leaves and the loop
    /// breaks to the other block, which a `goto` would otherwise reach.
    fn continuing_exit(&self, info: &LoopInfo, tested: BlockId) -> Option<BlockId> {
        if !self.leaving[tested as usize] {
            return None;
        }
        self.loop_exit(info)
            .filter(|&exit| exit != tested && !self.leaving[exit as usize])
    }

    /// The block most edges leaving the loop go to.
    fn loop_exit(&self, info: &LoopInfo) -> Option<BlockId> {
        let mut targets: Vec<BlockId> = info
            .members
            .iter()
            .flat_map(|&member| self.function.blocks[member as usize].succs.iter().copied())
            .filter(|&target| !info.contains(target) && !self.tail[target as usize])
            .collect();
        targets.sort_unstable();
        let mut best: Option<(usize, BlockId)> = None;
        let mut index = 0;
        while index < targets.len() {
            let target = targets[index];
            let run = targets[index..]
                .iter()
                .take_while(|&&other| other == target)
                .count();
            if best.is_none_or(|(count, _)| run > count) {
                best = Some((run, target));
            }
            index += run;
        }
        best.map(|(_, target)| target)
    }

    fn after_loop(
        &mut self,
        header: BlockId,
        exit: Option<BlockId>,
        follow: Option<BlockId>,
        out: &mut Vec<Node>,
    ) -> Result<Flow, EmitError> {
        match exit {
            None => Ok(Flow::Done),
            Some(exit) => {
                let inline = self.graph.dom.dominates(header, exit);
                self.transfer(header, exit, follow, inline, out)
            }
        }
    }

    /// Lay out the natural loop headed by `header`.
    fn loop_(
        &mut self,
        header: BlockId,
        follow: Option<BlockId>,
        out: &mut Vec<Node>,
    ) -> Result<Flow, EmitError> {
        let function = self.function;
        let graph = self.graph;
        let Some(info) = graph.loops[header as usize].as_ref() else {
            return Err(EmitError::Internal("a loop header without a loop"));
        };
        self.emitted[header as usize] = true;
        self.stats.loops += 1;
        let mut head = vec![Node::Label(header)];
        self.block_statements(header, &mut head)?;

        // A single latch that ends in the loop's own test makes a
        // `do`/`while`.
        let tested_at_latch = match info.latches.as_slice() {
            &[latch] => matches!(
                &function.blocks[latch as usize].term,
                Terminator::Branch { then_, else_, .. }
                    if then_ != else_
                        && ((*then_ == header && !info.contains(*else_))
                            || (*else_ == header && !info.contains(*then_)))
            ),
            _ => false,
        };

        // A header that tests the loop condition before anything else. A
        // header with statements of its own is laid out this way only when
        // the loop is not tested at its latch.
        if let Terminator::Branch { cond, then_, else_ } = &function.blocks[header as usize].term
            && then_ != else_
            && info.contains(*then_) != info.contains(*else_)
            && (!tested_at_latch || !printable(&head))
        {
            let (inside, outside, exit_when_true) = if info.contains(*then_) {
                (*then_, *else_, false)
            } else {
                (*else_, *then_, true)
            };
            let mut reads = Reads::default();
            self.consume(*cond, &mut reads, &mut head)?;
            let inside_copies = self.edge_copies(header, inside)?;
            let outside_copies = self.edge_copies(header, outside)?;
            self.flush_all(&mut head);
            let meet = self.exits_meet(header, info);
            let exit = meet
                .or_else(|| self.continuing_exit(info, outside))
                .unwrap_or(outside);
            let pure = !printable(&head)
                && inside_copies.is_empty()
                && outside_copies.is_empty()
                && inside != header
                && exit == outside;
            self.loops.push(LoopCtx {
                header,
                exit: Some(exit),
                continue_ok: true,
                stubs: meet.is_some(),
            });
            self.reserve(exit);
            let inline = self.dominated_child(header, inside);
            if pure {
                let mut body = Vec::new();
                if let Flow::Inline(next) =
                    self.transfer(header, inside, Some(header), inline, &mut body)?
                {
                    self.nested(next, Some(header), &mut body)?;
                }
                out.push(Node::While {
                    header,
                    prelude: head,
                    cond: Cond {
                        value: *cond,
                        negate: exit_when_true,
                    },
                    body,
                });
            } else {
                let mut body = head;
                let mut leave = outside_copies;
                self.leave_loop(header, outside, exit, &mut leave)?;
                self.stats.ifs += 1;
                body.push(Node::If {
                    block: header,
                    cond: Cond {
                        value: *cond,
                        negate: !exit_when_true,
                    },
                    then_: leave,
                    else_: Vec::new(),
                });
                body.extend(inside_copies);
                if let Flow::Inline(next) =
                    self.transfer(header, inside, Some(header), inline, &mut body)?
                {
                    self.nested(next, Some(header), &mut body)?;
                }
                out.push(Node::Loop { header, body });
            }
            self.loops.pop();
            self.release(exit);
            return self.after_loop(header, Some(exit), follow, out);
        }

        // A single latch that tests the loop condition after everything
        // else.
        if let &[latch] = info.latches.as_slice()
            && let Terminator::Branch { cond, then_, else_ } = &function.blocks[latch as usize].term
            && then_ != else_
            && ((*then_ == header && !info.contains(*else_))
                || (*else_ == header && !info.contains(*then_)))
        {
            let (latch_exit, continue_when_true) = if *then_ == header {
                (*else_, true)
            } else {
                (*then_, false)
            };
            let meet = self.exits_meet(header, info);
            let exit = meet
                .or_else(|| self.continuing_exit(info, latch_exit))
                .unwrap_or(latch_exit);
            self.loops.push(LoopCtx {
                header,
                exit: Some(exit),
                continue_ok: false,
                stubs: meet.is_some(),
            });
            self.reserve(exit);
            let mut body = head;
            if latch != header {
                self.reserve(latch);
                if let Flow::Inline(next) = self.finish(header, Some(latch), &mut body)? {
                    self.nested(next, Some(latch), &mut body)?;
                }
                self.release(latch);
                if self.emitted[latch as usize] {
                    return Err(EmitError::Internal("a loop latch was laid out early"));
                }
                self.emitted[latch as usize] = true;
                body.push(Node::Label(latch));
                self.block_statements(latch, &mut body)?;
            }
            let mut reads = Reads::default();
            self.consume(*cond, &mut reads, &mut body)?;
            let back_copies = self.edge_copies(latch, header)?;
            let exit_copies = self.edge_copies(latch, latch_exit)?;
            self.flush_all(&mut body);
            if back_copies.is_empty() && exit_copies.is_empty() && latch_exit == exit {
                out.push(Node::DoWhile {
                    latch,
                    body,
                    cond: Cond {
                        value: *cond,
                        negate: !continue_when_true,
                    },
                });
            } else {
                let mut leave = exit_copies;
                self.leave_loop(latch, latch_exit, exit, &mut leave)?;
                self.stats.ifs += 1;
                body.push(Node::If {
                    block: latch,
                    cond: Cond {
                        value: *cond,
                        negate: continue_when_true,
                    },
                    then_: leave,
                    else_: Vec::new(),
                });
                body.extend(back_copies);
                out.push(Node::Loop { header, body });
            }
            self.loops.pop();
            self.release(exit);
            return self.after_loop(header, Some(exit), follow, out);
        }

        // Any other loop: the body runs until a `break`.
        let meet = self.exits_meet(header, info);
        let exit = meet.or_else(|| self.loop_exit(info));
        self.loops.push(LoopCtx {
            header,
            exit,
            continue_ok: true,
            stubs: meet.is_some(),
        });
        if let Some(exit) = exit {
            self.reserve(exit);
        }
        let mut body = head;
        if let Flow::Inline(next) = self.finish(header, Some(header), &mut body)? {
            self.nested(next, Some(header), &mut body)?;
        }
        out.push(Node::Loop { header, body });
        self.loops.pop();
        if let Some(exit) = exit {
            self.release(exit);
        }
        self.after_loop(header, exit, follow, out)
    }
}

/// Most statements a copied tail may print, its control lines included.
const MAX_TAIL_COST: u32 = 8;
/// Most lines a copied tail may print when it is not where the arms of a
/// branch meet and every block after it is a tail too: such a tail is
/// reached from places that share no `if`, so one copy at each of them is
/// the only alternative to a `goto`.
const MAX_SHARED_TAIL_COST: u32 = 40;
/// Most tree nodes the shared regions of two-test conditions may copy in
/// one function, nested copies included.
const MAX_COMPOUND_COPIED_NODES: u32 = 2_048;
/// Most lines a copied region may print along all of its paths. A region
/// is only copied where a `goto` would otherwise stand.
const MAX_REGION_COST: u32 = 64;
/// The same bound under the readability layer.
/// Measured on the gate's samples: 100 keeps most of the gotos 160 removes
/// for a quarter of the extra lines.
const READABLE_REGION_COST: u32 = 100;
#[cfg(test)]
thread_local! {
    /// Region copies on this thread that came back to a block they were
    /// already copying (`copy_region`).
    pub(crate) static COPY_CYCLES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Blocks the copies of one region may lay out along a single path
/// (`copy_region`). A copyable region prints at most `READABLE_REGION_COST`
/// lines, so a path this long only comes from a copy that does not end;
/// the bound also keeps the copy's recursion far from the stack's end.
const MAX_COPY_PATH: usize = 1024;

/// Whether a terminator ends the function: see `Builder::exits_at`.
fn ends_function(term: &Terminator, readable: bool) -> bool {
    match term {
        Terminator::Return { .. } | Terminator::TailCall { .. } | Terminator::NoReturn => true,
        Terminator::Unrecovered { targets, .. } => readable && targets.is_empty(),
        _ => false,
    }
}
/// Steps up the post-dominator chain when deciding where arms meet.
const MAX_POST_DOMINATOR_WALK: usize = 256;
/// Most statements a copied block that jumps on may print.
const MAX_PASSING_COST: u32 = 3;
/// Copied blocks laid out one after another in place of one `goto`.
const MAX_PASSING_COPIES: u32 = 4;
/// Blocks that print nothing followed to where they jump (`through_empty`).
const MAX_EMPTY_JUMPS: usize = 8;
/// Blocks of one error path followed to the call that does not return
/// (`stops_at_one`).
const MAX_STOP_BLOCKS: usize = 32;
/// Blocks walked to check that the arms of a branch in a copied region
/// meet again before the region ends (`region_join`).
const MAX_JOIN_WALK: usize = 256;

/// The successor of each block that ends in a jump, is not a loop header,
/// and prints at most `MAX_PASSING_COST` statements with the copies of
/// its edge.
fn passing_blocks(function: &Function, plan: &Plan, graph: &Graph) -> Vec<Option<BlockId>> {
    function
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| {
            let next = match block.term {
                Terminator::Jump(next) => next,
                Terminator::Branch { then_, else_, .. } if then_ == else_ => then_,
                _ => return None,
            };
            if index == 0 || next as usize == index || graph.loops[index].is_some() {
                return None;
            }
            let statements = block
                .body
                .iter()
                .filter(|&&id| matches!(plan.kind[id as usize], Kind::Var | Kind::Effect))
                .count()
                + function.blocks[next as usize]
                    .phis
                    .iter()
                    .filter(|&&phi| plan.kind[phi as usize] == Kind::Phi)
                    .count();
            (statements as u32 <= MAX_PASSING_COST).then_some(next)
        })
        .collect()
}

/// The blocks that start a short tail, and the blocks that only leave.
///
/// From a block that only leaves, every path leaves the function by a
/// return, a tail call or a trap without passing a block twice. A tail
/// only leaves and all of its paths together print at most
/// `MAX_TAIL_COST` lines: it is copied wherever it is reached from more
/// than one place. A block that only leaves but is longer counts as
/// leaving when it has one predecessor and dominates every block after it
/// that does not count as leaving: it is then nested where it is reached.
/// A longer one reached from several places is where those places meet,
/// and stays a join, and so does a tail where the two arms of one branch
/// meet (`joins` are the plain post-dominators), unless it is only the
/// return of a value the arms set. The entry is neither. A tail that no
/// branch's arms meet at, and all of whose successors are tails, may be
/// as long as `MAX_SHARED_TAIL_COST`: a chain of joins that ends in
/// returns stays a nest of `if`s around them.
fn tails(
    function: &Function,
    plan: &Plan,
    graph: &Graph,
    joins: &[u32],
    readable: bool,
    budget: &mut Budget,
) -> Result<(Vec<bool>, Vec<bool>), LimitHit> {
    const INFINITE: u32 = u32::MAX;
    let count = function.blocks.len();
    // A block where the arms of some branch meet: a longer tail there
    // stays where they meet, so that the branch is an `if` around it.
    let mut branch_join = vec![false; count];
    for (index, block) in function.blocks.iter().enumerate() {
        if let Terminator::Branch { then_, else_, .. } = block.term
            && then_ != else_
            && let Some(&join) = joins.get(index)
            && join != NONE
        {
            branch_join[join as usize] = true;
        }
    }
    // The most each block may cost and still be a tail: the longer bound
    // only for a block that is no such meeting point and whose successors
    // are tails themselves.
    let mut limit = vec![MAX_TAIL_COST; count];
    let max_tail = MAX_SHARED_TAIL_COST;
    let mut cost = vec![INFINITE; count];
    let mut done = vec![false; count];
    let mut leaving = vec![false; count];
    let mut lowest = vec![NONE; count];
    // Successors come before their predecessors in post order, except
    // across a back edge, whose target is not done yet.
    for &block in graph.dom.rpo.iter().rev() {
        let slot = block as usize;
        let source = &function.blocks[slot];
        done[slot] = true;
        let mut total: u32 = 1;
        for &id in &source.body {
            budget.spend(1)?;
            if matches!(plan.kind[id as usize], Kind::Var | Kind::Effect) {
                total += 1;
            }
        }
        let leaves = match &source.term {
            term if ends_function(term, readable) => true,
            Terminator::Jump(_) => false,
            Terminator::Branch { then_, else_, .. } => {
                if then_ != else_ {
                    total += 1;
                }
                false
            }
            _ => continue,
        };
        if leaves != source.succs.is_empty() {
            continue;
        }
        let mut finite = true;
        for &successor in &source.succs {
            let target = successor as usize;
            if !done[target] || cost[target] == INFINITE {
                finite = false;
            }
            if !finite {
                continue;
            }
            // The copies of the edge's joins.
            for &phi in &function.blocks[target].phis {
                if plan.kind[phi as usize] == Kind::Phi {
                    total = total.saturating_add(1);
                }
            }
            total = total.saturating_add(cost[target]);
        }
        // An "only leaves" cost: finite whether or not it is short.
        if finite {
            if !branch_join[slot]
                && source
                    .succs
                    .iter()
                    .all(|&next| cost[next as usize] <= limit[next as usize])
            {
                limit[slot] = max_tail;
            }
            cost[slot] = if total <= max_tail {
                total
            } else {
                max_tail + 1
            };
        }
        // The lowest block that dominates this one and every block after
        // it that does not count as leaving.
        let mut top = block;
        if finite {
            for &successor in &source.succs {
                if leaving[successor as usize] {
                    continue;
                }
                top = common_dominator(&graph.dom, top, lowest[successor as usize], budget)?;
            }
        }
        lowest[slot] = top;
        // A tail where the two arms of one branch meet is left where they
        // meet, unless it is no more than a return of a value the arms set.
        let head = graph.dom.idom[slot];
        let joined = source
            .phis
            .iter()
            .any(|&phi| plan.kind[phi as usize] == Kind::Phi);
        let diamond = source.preds.len() == 2
            && joins.get(head as usize) == Some(&block)
            && source
                .preds
                .iter()
                .all(|&pred| pred == head || graph.dom.idom[pred as usize] == head);
        leaving[slot] = block != 0
            && finite
            && if source.preds.len() == 1 {
                top == block
            } else {
                total <= limit[slot] && ((total <= 1 && joined) || !diamond)
            };
    }
    let tail: Vec<bool> = (0..count)
        .map(|block| block != 0 && cost[block] <= limit[block])
        .collect();
    Ok((tail, leaving))
}

/// The nearest common dominator of two reachable blocks.
fn common_dominator(
    dom: &DomTree,
    mut a: u32,
    mut b: u32,
    budget: &mut Budget,
) -> Result<u32, LimitHit> {
    while a != b {
        budget.spend(1)?;
        if dom.rpo_index[a as usize] > dom.rpo_index[b as usize] {
            a = dom.idom[a as usize];
        } else {
            b = dom.idom[b as usize];
        }
    }
    Ok(a)
}

/// Whether a node list does nothing: only block starts and memory joins,
/// with control falling through to whatever follows it.
fn passes_through(nodes: &[Node]) -> bool {
    nodes
        .iter()
        .all(|node| matches!(node, Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. })))
}

/// Whether control never runs past the end of a node list: its last node
/// leaves by a jump or an exit, or is an `if` neither of whose arms falls
/// through, or is a `while (true)` loop without a `break` of its own. A
/// trailing label may still be jumped to, so it falls through.
fn never_falls_through(nodes: &[Node]) -> bool {
    let last = nodes
        .iter()
        .rev()
        .find(|node| !matches!(node, Node::Stmt(Stmt::MemJoin { .. })));
    match last {
        Some(
            Node::Exit { .. } | Node::Break { .. } | Node::Continue { .. } | Node::Goto { .. },
        ) => true,
        Some(Node::If { then_, else_, .. }) => {
            never_falls_through(then_) && never_falls_through(else_)
        }
        Some(Node::Loop { body, .. }) => !breaks_out(body),
        _ => false,
    }
}

/// Whether a `while (true)` body holds a `break` of its own loop: one not
/// inside a loop nested in it.
fn breaks_out(nodes: &[Node]) -> bool {
    nodes.iter().any(|node| match node {
        Node::Break { .. } => true,
        Node::If { then_, else_, .. } => breaks_out(then_) || breaks_out(else_),
        _ => false,
    })
}

/// Whether a node list prints anything.
pub fn printable(nodes: &[Node]) -> bool {
    nodes.iter().any(|node| {
        !matches!(
            node,
            Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. } | Stmt::HiddenSave { .. })
        )
    })
}

/// Post-dominators within one iteration of each natural loop, for the
/// blocks whose innermost loop it is.
///
/// The graph of a loop holds its members only. An edge back to the loop's
/// header, an edge out of the loop and an edge into a block that only
/// leaves the function are left out, and a block all of whose edges are
/// left out leads to the virtual exit. A loop nested inside keeps its own
/// back edges, so it is one more cycle of the iteration. Where the
/// remaining paths of a branch meet is then where the branch's arms meet
/// inside the loop body: an arm that leaves by `break`, `continue` or a
/// return need not reach the meeting point, which only orders the layout.
///
/// A block whose paths all end the iteration before meeting keeps the
/// post-dominator it had: `NONE` here would only lose information.
fn loop_post_dominators(
    function: &Function,
    graph: &Graph,
    leaving: &[bool],
    innermost: &[u32],
    iteration: &mut [u32],
    budget: &mut Budget,
) -> Result<(), LimitHit> {
    for (header, info) in graph.loops.iter().enumerate() {
        let Some(info) = info else {
            continue;
        };
        let header = header as u32;
        // Only the blocks whose innermost loop this is take the result.
        if !info
            .members
            .iter()
            .any(|&member| innermost[member as usize] == header && member != header)
        {
            continue;
        }
        let count = info.members.len();
        let exit = count as u32;
        let local = |block: u32| info.members.binary_search(&block).ok().map(|i| i as u32);
        let mut reversed_succs: Vec<dom::Edges> = vec![dom::Edges::new(); count + 1];
        let mut reversed_preds: Vec<dom::Edges> = vec![dom::Edges::new(); count + 1];
        for (index, &member) in info.members.iter().enumerate() {
            let mut kept = 0;
            for &target in &function.blocks[member as usize].succs {
                budget.spend(1)?;
                if target == header || leaving.get(target as usize).copied().unwrap_or(false) {
                    continue;
                }
                if let Some(slot) = local(target) {
                    kept += 1;
                    reversed_succs[slot as usize].push(index as u32);
                    reversed_preds[index].push(slot);
                }
            }
            if kept == 0 {
                reversed_succs[count].push(index as u32);
                reversed_preds[index].push(exit);
            }
        }
        let post = dom::dominators_from(&reversed_succs, &reversed_preds, exit, budget)?;
        for (index, &member) in info.members.iter().enumerate() {
            if innermost[member as usize] != header {
                continue;
            }
            match post.idom[index] {
                parent if parent == exit || parent == NONE => {}
                parent => iteration[member as usize] = info.members[parent as usize],
            }
        }
    }
    Ok(())
}

/// Build the statement tree of a simplified function. `convention` is the
/// convention of the image, under which saves of preserved registers are
/// recognised; without one every store is printed.
pub fn build(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    switches: &Switches,
    budget: Budget,
) -> Result<Tree, EmitError> {
    build_for(function, calls, convention, switches, budget, false)
}

/// As `build`; `readable` is the readability layer of the profile
/// (`PassSet::READABLE`): blocks from which no path reaches the end of the
/// function without passing a block twice, other than the natural loops
/// `sealed` covers, are joined to the virtual exit before post-dominators
/// are taken, so that the arms of a branch in front of such a cycle still
/// meet where they do.
pub fn build_for(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    switches: &Switches,
    budget: Budget,
    readable: bool,
) -> Result<Tree, EmitError> {
    build_structured(
        function, calls, convention, switches, budget, readable, false,
    )
}

/// As `build_for`; `structured` is the readable-structure layer
/// (`PassSet::READABLE_STRUCTURE`, `structure_merge`), which only a
/// readable profile has: the arms of a copied tail meet again where they
/// do, and a tail several places would print again is printed once and
/// jumped to.
pub fn build_structured(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    switches: &Switches,
    budget: Budget,
    readable: bool,
    structured: bool,
) -> Result<Tree, EmitError> {
    build_declared(
        function, calls, convention, switches, budget, readable, structured, false, false,
    )
}

/// As `build_structured`; `declared` is the readable-declarations layer
/// (`PassSet::READABLE_DECLARATIONS`): a load read again at its readers
/// (`condense_loads`) may be read past plain stores that provably miss it.
/// `use_types` is the use-types layer (`PassSet::USE_TYPES`): over the
/// readable-structure layer, copies of one tail that end both ways out of
/// an `if` print once after it (`structure_merge::hoist_tails`), and
/// Microsoft x64 spills to the home space nothing printed reads are hidden
/// like saves (`hide_saves`).
#[allow(clippy::too_many_arguments)]
pub fn build_declared(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    switches: &Switches,
    budget: Budget,
    readable: bool,
    structured: bool,
    declared: bool,
    use_types: bool,
) -> Result<Tree, EmitError> {
    build_shaped(
        function, calls, convention, switches, budget, readable, structured, declared, use_types,
        false, false, false, false, None, false,
    )
}

/// As `build_declared`; `source` is the source-structure layer
/// (`PassSet::SOURCE_STRUCTURE`), which only a profile with the
/// readable-structure layer has: a rotated loop is a `while`
/// (`structure_loops`), a loop left through a block that only jumps on to
/// where the loop's exit goes is left by `break`, an arm every path of which
/// ends in one call that does not return is nested under its test while
/// the arm that returns goes on after it, and a short tail that only
/// returns a value each way into it sets is a `return` at each of them.
///
/// `source_returns` is the source-returns layer (`PassSet::SOURCE_RETURNS`)
/// for a frame with the evidence of unoptimized code
/// (`source_returns::unoptimized_frame`), which only a readable profile
/// applies: returns stand where the binary has them and no block with
/// statements is copied. It applies over the source-structure layer where
/// both are asked for; where the two choose different arms to nest, the
/// source-returns layer's choice stands. Should the builder reject that
/// layout, the tree is made as without the source-returns layer, and then
/// as without the source-structure layer.
///
/// `read_once` is the loads-read-once layer (`PassSet::LOADS_READ_ONCE`):
/// a load is not printed again at each reader when one of them is written
/// out to a temporary (`condense_loads::rematerialize`). It changes which
/// values are variables, not the layout, so every layout tried keeps it.
///
/// `frame_indexes` is semantic profile bit 90
/// (`PassSet::FRAME_INDEX_ALIASES`): a load or store through a frame
/// address plus an index may touch any byte of the frame
/// (`condense_alias`).
#[allow(clippy::too_many_arguments)]
pub fn build_shaped(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    switches: &Switches,
    budget: Budget,
    readable: bool,
    structured: bool,
    declared: bool,
    use_types: bool,
    source: bool,
    source_returns: bool,
    read_once: bool,
    lane_loads: bool,
    saves: Option<&FrameSaves>,
    frame_indexes: bool,
) -> Result<Tree, EmitError> {
    let structured = structured && readable;
    if !readable {
        return build_inner(
            function,
            calls,
            convention,
            switches,
            budget,
            false,
            false,
            false,
            declared,
            false,
            false,
            false,
            read_once,
            lane_loads,
            saves,
            frame_indexes,
        );
    }
    if source_returns {
        match build_inner(
            function,
            calls,
            convention,
            switches,
            budget.clone(),
            true,
            true,
            structured,
            declared,
            use_types,
            structured && source,
            true,
            read_once,
            lane_loads,
            saves,
            frame_indexes,
        ) {
            Err(EmitError::Internal(_)) => {}
            result => return result,
        }
    }
    if structured && source {
        // The layer's tree is checked like any other; should it meet a
        // layout the builder rejects, the tree is made as without it.
        match build_inner(
            function,
            calls,
            convention,
            switches,
            budget.clone(),
            true,
            true,
            true,
            declared,
            use_types,
            true,
            false,
            read_once,
            lane_loads,
            saves,
            frame_indexes,
        ) {
            Err(EmitError::Internal(_)) => {}
            result => return result,
        }
    }
    if structured {
        // The layer's tree is checked like any other; should it meet a
        // layout the builder rejects, the tree is made as before it.
        match build_inner(
            function,
            calls,
            convention,
            switches,
            budget.clone(),
            true,
            true,
            true,
            declared,
            use_types,
            false,
            false,
            read_once,
            lane_loads,
            saves,
            frame_indexes,
        ) {
            Err(EmitError::Internal(_)) => {}
            result => return result,
        }
    }
    // A cycle with two entries laid out as a loop can meet a layout the
    // builder rejects (an internal error, never wrong text); the layout is
    // then made again without such loops, and failing that without the
    // readability layer, before the flat listing would be printed.
    match build_inner(
        function,
        calls,
        convention,
        switches,
        budget.clone(),
        true,
        true,
        false,
        declared,
        false,
        false,
        false,
        read_once,
        lane_loads,
        saves,
        frame_indexes,
    ) {
        Err(EmitError::Internal(_)) => {}
        result => return result,
    }
    match build_inner(
        function,
        calls,
        convention,
        switches,
        budget.clone(),
        true,
        false,
        false,
        declared,
        false,
        false,
        false,
        read_once,
        lane_loads,
        saves,
        frame_indexes,
    ) {
        Err(EmitError::Internal(_)) => {}
        result => return result,
    }
    build_inner(
        function,
        calls,
        convention,
        switches,
        budget,
        false,
        false,
        false,
        declared,
        false,
        false,
        false,
        read_once,
        lane_loads,
        saves,
        frame_indexes,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_inner(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    switches: &Switches,
    budget: Budget,
    readable: bool,
    cycles: bool,
    structured: bool,
    declared: bool,
    use_types: bool,
    source: bool,
    source_returns: bool,
    read_once: bool,
    lane_loads: bool,
    saves: Option<&FrameSaves>,
    frame_indexes: bool,
) -> Result<Tree, EmitError> {
    let source = source && structured;
    let mut budget = budget;
    budget.enter(Stage::Emit);
    if function.blocks.is_empty() {
        return Err(EmitError::Internal("function has no blocks"));
    }
    let mut graph = Graph::new(function, &mut budget, cycles)?;
    let aliasing =
        super::condense_alias::Aliasing::for_profile(function, convention, frame_indexes);
    let plan = plan(
        function,
        calls,
        convention,
        &graph,
        switches,
        declared.then_some(&aliasing),
        use_types,
        read_once,
        lane_loads,
        saves,
        &mut budget,
    )?;
    let blocks = function.blocks.len();
    let order = readable.then_some(graph.dom.rpo.as_slice());
    let joins = post_dominators(function, None, &[], &[], order, &mut budget)?;
    // A block whose text is one return or trap statement: no statement of
    // its own, and at most a small expression without a load folded into
    // the returned value. Such an expression means the same wherever the
    // statement is printed after the block's own copies.
    let bare_exit: Vec<bool> = function
        .blocks
        .iter()
        .map(|block| {
            let mut folded = 0;
            matches!(block.term, Terminator::Return { .. } | Terminator::NoReturn)
                && block.body.iter().all(|&id| match plan.kind[id as usize] {
                    Kind::Skip | Kind::Mem | Kind::Trivial => true,
                    Kind::Fold => {
                        folded += 1;
                        folded <= MAX_REPEATED_RETURN_NODES
                            && function.memory_read(id, lane_loads).is_none()
                    }
                    _ => false,
                })
        })
        .collect();
    let (mut tail, mut leaving) = tails(function, &plan, &graph, &joins, readable, &mut budget)?;
    let mut passing = passing_blocks(function, &plan, &graph);
    let (fallback_tail, fallback_passing) = if source_returns && readable {
        (tail.clone(), passing.clone())
    } else {
        (Vec::new(), Vec::new())
    };
    // The source-returns layer: an unoptimized frame's returns where the
    // binary has them.
    let shape = if source_returns && readable {
        source_returns::reshape(
            function,
            &plan,
            &graph,
            &bare_exit,
            readable,
            &mut tail,
            &mut leaving,
            &mut passing,
            &mut budget,
        )?
    } else {
        None
    };
    let source_returns = shape.is_some();
    let fall = shape.map(|shape| shape.fall).unwrap_or_default();
    // The innermost loop of each block.
    let mut innermost = vec![NONE; blocks];
    let mut by_size: Vec<(usize, u32)> = graph
        .loops
        .iter()
        .enumerate()
        .filter_map(|(header, info)| {
            info.as_ref()
                .map(|info| (info.members.len(), header as u32))
        })
        .collect();
    by_size.sort_unstable_by(|a, b| b.cmp(a));
    for &(_, header) in &by_size {
        if let Some(info) = &graph.loops[header as usize] {
            for &member in &info.members {
                budget.spend(1)?;
                innermost[member as usize] = header;
            }
        }
    }
    // A loop whose every exit only leaves the function never reaches a
    // block after it: its header counts as leaving the function too.
    let mut sealed = vec![false; blocks];
    for &(_, header) in &by_size {
        if let Some(info) = &graph.loops[header as usize] {
            sealed[header as usize] = !info.members.iter().any(|&member| {
                function.blocks[member as usize]
                    .succs
                    .iter()
                    .any(|&next| !info.contains(next) && !leaving[next as usize])
            });
        }
    }
    let rpo = readable.then(|| graph.dom.rpo.clone());
    let order = rpo.as_deref();
    graph.ipdom = post_dominators(function, None, &leaving, &sealed, order, &mut budget)?;
    let mut iteration = if by_size.is_empty() {
        graph.ipdom.clone()
    } else {
        post_dominators(
            function,
            Some(&graph.dom),
            &leaving,
            &[],
            order,
            &mut budget,
        )?
    };
    loop_post_dominators(
        function,
        &graph,
        &leaving,
        &innermost,
        &mut iteration,
        &mut budget,
    )?;
    // A two-test condition lays its shared region out twice in the tree
    // and once in the text. Should a jump from elsewhere name a block of
    // that region, the text would hold its label twice: the tree is then
    // built again without such conditions.
    let mut compound_ok = true;
    // Half the statements the function prints once, and at least one
    // longer copy.
    let extra_copy_budget = if readable {
        let statements = function
            .blocks
            .iter()
            .map(|block| {
                1 + block
                    .body
                    .iter()
                    .filter(|&&id| matches!(plan.kind[id as usize], Kind::Var | Kind::Effect))
                    .count()
            })
            .sum::<usize>();
        u32::try_from(statements / 2)
            .unwrap_or(u32::MAX)
            .max(READABLE_REGION_COST)
    } else {
        0
    };
    let (builder, nodes) = loop {
        let mut builder = Builder {
            function,
            calls,
            graph: &graph,
            switches,
            plan: plan.clone(),
            emitted: vec![false; blocks],
            reserved: vec![0; blocks],
            label_used: vec![false; blocks],
            bare_exit: bare_exit.clone(),
            tail: tail.clone(),
            passing: passing.clone(),
            copied: vec![false; blocks],
            leaving: leaving.clone(),
            iteration: iteration.clone(),
            innermost: innermost.clone(),
            loops: Vec::new(),
            compound_ok,
            compound_copied: 0,
            compound_overflow: false,
            depth: 0,
            pending: Vec::new(),
            aliasing: &aliasing,
            stats: TreeStats::default(),
            budget: budget.clone(),
            scratch: Vec::new(),
            goto_causes: Vec::new(),
            readable,
            extra_copied: 0,
            extra_copy_budget,
            copy_path: Vec::new(),
            structured,
            joins: if structured {
                joins.clone()
            } else {
                Vec::new()
            },
            source,
            source_returns,
            lane_loads,
            fall: fall.clone(),
            fallback_tail: fallback_tail.clone(),
            fallback_passing: fallback_passing.clone(),
        };
        let nodes = builder.layout(&graph)?;
        if compound_ok && (builder.compound_overflow || labels_repeat(&nodes, &builder.label_used))
        {
            compound_ok = false;
            budget = builder.budget;
            continue;
        }
        break (builder, nodes);
    };
    let mut nodes = nodes;
    let mut label_used = builder.label_used;
    let mut stats = builder.stats;
    let mut goto_causes = builder.goto_causes;
    if structured {
        let merged = super::structure_merge::merge_tails(
            &mut nodes,
            &mut label_used,
            &builder.tail,
            &builder.copied,
        );
        goto_causes.extend(std::iter::repeat_n(GotoCause::SharedTail, merged as usize));
        // A label an indirect jump may reach stays named.
        let mut kept = vec![false; blocks];
        for block in &function.blocks {
            if !matches!(block.term, Terminator::Jump(_) | Terminator::Branch { .. }) {
                for &next in &block.succs {
                    kept[next as usize] = true;
                }
            }
        }
        let folded = super::structure_merge::fold_forward_jumps(&mut nodes, &mut label_used, &kept);
        stats.gotos = (stats.gotos + merged).saturating_sub(folded);
        stats.merged_tails += merged;
    }
    // An unoptimized frame keeps the order and the returns the binary has:
    // no guard clause is moved first and no return is hoisted out of the
    // arms that print it.
    if !source_returns {
        super::condense_layout::guard_clauses(function, &mut nodes, &label_used, source);
    }
    // What the merges left copied that ends both ways out of an `if`,
    // guard clauses included.
    if structured && use_types && !source_returns {
        super::structure_merge::hoist_tails(&mut nodes, &label_used);
    }
    // Rotated loops as the `while` a source wrote.
    if source {
        super::structure_loops::unrotate(function, &builder.plan.var_of, &mut nodes, &label_used);
    }
    stats.variables = builder.plan.vars.len() as u32;
    stats.join_variables = builder.plan.vars.iter().filter(|var| var.web).count() as u32;
    let mut image: Vec<(u64, u8)> = switches
        .values()
        .flat_map(|switch| switch.image.iter().copied())
        .collect();
    image.sort_unstable();
    image.dedup();
    Ok(Tree {
        image,
        nodes,
        goto_causes,
        var_of: builder.plan.var_of,
        kind: builder.plan.kind,
        vars: builder.plan.vars,
        label_used,
        hidden_saves: builder.plan.hidden_saves,
        hidden_pushes: builder.plan.hidden_pushes,
        stats,
        source_returns,
    })
}

/// How many nodes `nodes` holds, nested ones included, counting no
/// further than `limit`.
fn count_nodes_up_to(nodes: &[Node], limit: u32) -> u32 {
    fn walk(nodes: &[Node], limit: u32, count: &mut u32) {
        for node in nodes {
            if *count >= limit {
                return;
            }
            *count += 1;
            match node {
                Node::If { then_, else_, .. } => {
                    walk(then_, limit, count);
                    walk(else_, limit, count);
                }
                Node::While { prelude, body, .. } => {
                    walk(prelude, limit, count);
                    walk(body, limit, count);
                }
                Node::DoWhile { body, .. } | Node::Loop { body, .. } => walk(body, limit, count),
                Node::Switch { cases, default, .. } => {
                    for case in cases {
                        walk(&case.body, limit, count);
                    }
                    if let Some(body) = default {
                        walk(body, limit, count);
                    }
                }
                _ => {}
            }
        }
    }
    let mut count = 0;
    walk(nodes, limit, &mut count);
    count.min(limit)
}

/// Whether a label some jump names stands in the tree more than once.
fn labels_repeat(nodes: &[Node], label_used: &[bool]) -> bool {
    fn walk(nodes: &[Node], label_used: &[bool], seen: &mut [bool]) -> bool {
        nodes.iter().any(|node| match node {
            Node::Label(block) => {
                let slot = *block as usize;
                if !label_used.get(slot).copied().unwrap_or(false) {
                    return false;
                }
                std::mem::replace(&mut seen[slot], true)
            }
            Node::If { then_, else_, .. } => {
                walk(then_, label_used, seen) || walk(else_, label_used, seen)
            }
            Node::While { prelude, body, .. } => {
                walk(prelude, label_used, seen) || walk(body, label_used, seen)
            }
            Node::DoWhile { body, .. } | Node::Loop { body, .. } => walk(body, label_used, seen),
            Node::Switch { cases, default, .. } => {
                cases.iter().any(|case| walk(&case.body, label_used, seen))
                    || default
                        .as_ref()
                        .is_some_and(|body| walk(body, label_used, seen))
            }
            _ => false,
        })
    }
    let mut seen = vec![false; label_used.len()];
    walk(nodes, label_used, &mut seen)
}

impl Builder<'_> {
    /// Lay out the whole function: from the entry, then every block
    /// reached only by jumps.
    fn layout(&mut self, graph: &Graph) -> Result<Vec<Node>, EmitError> {
        let blocks = self.function.blocks.len();
        let builder = self;
        let mut nodes = Vec::new();
        builder.sequence(0, None, &mut nodes)?;
        // Blocks reached only by a `goto` or an indirect jump follow, lowest
        // first. A block not reachable from the entry is not in the HIR. A
        // bare return that every jump to it repeats needs no text of its own,
        // unless an indirect jump names it.
        loop {
            let mut progressed = false;
            for block in 0..blocks as u32 {
                let slot = block as usize;
                if !builder.emitted[slot]
                    && graph.dom.idom[slot] != NONE
                    && (!(builder.tail[slot] || builder.copied[slot]) || builder.label_used[slot])
                {
                    builder.label_used[slot] = true;
                    builder.sequence(block, None, &mut nodes)?;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        Ok(nodes)
    }
}

#[path = "source_returns.rs"]
pub(crate) mod source_returns;

#[cfg(test)]
#[path = "emit_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "structure_layout_tests.rs"]
mod layout_tests;

#[cfg(test)]
#[path = "structure_loops_tests.rs"]
mod source_structure_tests;

#[cfg(test)]
#[path = "source_returns_tests.rs"]
mod source_returns_tests;
