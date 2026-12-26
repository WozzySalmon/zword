//! Condensed forms of the printed text.
//!
//! The statement tree (`emit`) says what runs and in which order; the
//! printer may write two statements of it on one line, or leave a
//! statement out of the text, where C's own rules give the same order of
//! everything observable. This module decides those places once per
//! function, before printing, from the tree alone:
//!
//! - **A call folded into its reader.** `v = f(a); g(v);` prints as
//!   `g(f(a));` when `v` holds one call's result and nothing else assigns
//!   it, the statement right after the call is the only one that reads
//!   `v`, it reads it once, and nothing else that statement evaluates can
//!   observe the call: no load that does not depend on the result (C leaves
//!   the order of operands unspecified, and the call may write the memory
//!   the load reads), and no arm of a conditional operator (the call would
//!   run only on one arm). Variables are this function's own, which no
//!   callee can change, and entry values never change. The reader is a
//!   statement, the condition of an `if` (its first test, which C evaluates
//!   first), or a return or tail call. A call or tail call may read it as
//!   one of its arguments, `g(f(a), 1)`, but not as the pointer it calls
//!   through; the other arguments are scanned like any other operand.
//!   Between the two only statements that print nothing may stand, and no
//!   label a jump names.
//! - **Opaque effects as comments.** An opaque effect directly before an
//!   unrecovered continuation, or directly after the call or effect it
//!   shares an instruction with, runs without a line of its own: its
//!   reason is a comment on that line (`Plan::notes`).
//! - **Stack-cookie checks.** A call that `calls::keep_checked_results`
//!   takes to be MSVC's `__security_check_cookie`, and that binds no
//!   result, returns with no effect while the cookie is intact; the text
//!   already rests on that (the `// assumes:` line says so). It runs where
//!   it stands but is not printed. The store of the cookie into the frame
//!   is left out with it when nothing printed reads the slot: the only
//!   loads that overlap it feed left-out checks, and no address of the slot
//!   is used as a value. Both remain in the IR, the SSA and the tree.
//!
//! The tree evaluator runs every statement, printed or not, where it
//! stands, and the mechanised check of the text (`structure_check`) runs a
//! left-out or folded statement on the line that holds its place, in tree
//! order: a folded call runs before the line that reads it.

use super::calls::{CallTable, Frame, entry_stack_offset, stack_pointer};
use super::emit::{
    Kind, Node, Stmt, Tree, VarIx, printed_operands_with_r5900, r5900_upper_observed_map,
    terminator_operands,
};
use super::hir::{
    BlockId, Class, Function, IntrinsicDef, Op, RetLoc, Target, Terminator, ValueId, VarId,
};
use std::collections::HashMap;

use crate::ir::{BinaryOp, CallConvention};
use crate::ssa::Variable;

/// Deepest expression the scan of a reader follows; deeper ones are not
/// folded into.
const MAX_DEPTH: usize = 64;
/// Values after a store that the search for the store overwriting it looks
/// at: the search ends there, keeping the store printed.
const MAX_OVERWRITE_SCAN: usize = 64;
/// Distinct frame offsets of reloaded stack cookies whose stores may be
/// left out; with more, every cookie store stays printed.
const MAX_COOKIE_SLOTS: usize = 8;

#[cfg(test)]
thread_local! {
    /// Opaque-note entries examined on this thread: a work count for tests.
    pub(crate) static NOTE_PROBES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
fn probe() {
    #[cfg(test)]
    NOTE_PROBES.with(|count| count.set(count.get() + 1));
}

#[derive(Debug, Clone, Default)]
pub struct Plan {
    /// Effects, by value, whose single result is printed in place of its
    /// variable in the statement after them.
    pub fold: Vec<bool>,
    /// Statements, by value, that run but print nothing.
    pub quiet: Vec<bool>,
    /// Stack-cookie checks left out of the text.
    pub quiet_checks: usize,
    /// Stores of a stack cookie left out of the text.
    pub quiet_cookie_stores: usize,
    /// The sizes of the stack probes left out of the text.
    pub quiet_probes: Vec<u64>,
    /// Stores of the stack canary left out of the text.
    pub quiet_canary_stores: usize,
    /// Whether one of them copies Darwin's guard (`___stack_chk_guard`),
    /// not the one at `fs:0x28`.
    pub quiet_darwin_canary: bool,
    /// Stores of a call's stack argument left out of the text: the call
    /// shows the value.
    pub quiet_argument_stores: usize,
    /// Stores that a later store of the block overwrites before anything
    /// can read them, left out of the text.
    pub quiet_overwritten_stores: usize,
    /// Opaque effects that run without a line of their own: their reason
    /// is a comment on the line of the statement or exit they belong to.
    notes: Vec<(NoteHost, ValueId)>,
    /// `notes` by host, each list in the order of `notes`: what `notes_on`
    /// answers from, so a host costs its own notes and not all of them.
    hosted: HashMap<NoteHost, Vec<ValueId>>,
}

/// The line an opaque effect's reason is printed on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NoteHost {
    /// The statement of this effect, which the opaque effect follows and
    /// shares an instruction with: the effect's memory side.
    Effect(ValueId),
    /// The unrecovered continuation ending this block, which the opaque
    /// effect directly precedes: nothing in the function observes what it
    /// did to memory.
    Exit(BlockId),
}

impl Plan {
    /// The opaque effects whose reasons go on a host's line.
    pub fn notes_on(&self, host: NoteHost) -> impl Iterator<Item = ValueId> + '_ {
        self.hosted.get(&host).into_iter().flatten().map(|&value| {
            probe();
            value
        })
    }

    pub fn folds(&self, value: ValueId) -> bool {
        self.fold.get(value as usize).copied().unwrap_or(false)
    }

    pub fn is_quiet(&self, value: ValueId) -> bool {
        self.quiet.get(value as usize).copied().unwrap_or(false)
    }

    /// Whether a statement prints nothing.
    pub fn silent(&self, statement: &Stmt) -> bool {
        match statement {
            Stmt::MemJoin { .. } | Stmt::HiddenSave { .. } => true,
            Stmt::Effect { value, .. } => self.is_quiet(*value),
            _ => false,
        }
    }
}

struct Planner<'a> {
    function: &'a Function,
    calls: &'a CallTable,
    tree: &'a Tree,
    /// Printed reads of each variable in the whole text.
    reads: Vec<u32>,
    plan: Plan,
    scratch: Vec<Vec<ValueId>>,
    /// Calls folded into the condition of an `if` or into another call's
    /// arguments, in tree order.
    tested: Vec<ValueId>,
    /// Effects some place of the tree refuses to fold.
    twice: Vec<ValueId>,
    /// Opaque effects met so far by `opaque_notes`.
    noted: Vec<bool>,
    /// The host each opaque effect in `plan.notes` has, by value: the
    /// entry `opaque_notes` looks up instead of searching the list.
    note_at: Vec<Option<NoteHost>>,
    /// Whether `opaque_notes` took an entry back out of `plan.notes`.
    notes_dropped: bool,
    /// Places each effect statement stands in the tree.
    occurrences: Vec<u32>,
    /// The call whose fold into its reader is being decided.
    folding: Option<ValueId>,
    /// The call statement the last accepted reader was, if it was one.
    reader_call: Option<ValueId>,
    /// Calls, by value, that another call is folded into as an argument.
    into_call: Vec<bool>,
    /// The lane-loads layer (`PassSet::LANE_LOADS`): a vector lane load
    /// reads memory as a load does.
    lane_loads: bool,
    r5900_upper_observed: Vec<bool>,
}

/// The exclusive-ors of a frame address with another value that serve only
/// as a stack cookie, sorted: every live use stores one into the frame or
/// hands it to a call `is_check` takes for a cookie check. The value is a
/// number compared with the cookie again, not an address a callee could
/// follow, so it lets no callee reach the frame.
pub(crate) fn cookie_masks(
    function: &Function,
    calls: &CallTable,
    sp: VarId,
    is_check: &dyn Fn(ValueId) -> bool,
) -> Vec<ValueId> {
    Planner::cookie_masks_of(function, calls, sp, is_check)
}

/// Decide the condensed forms of one function's text.
pub fn plan(
    function: &Function,
    calls: &CallTable,
    tree: &Tree,
    convention: Option<CallConvention>,
    use_types: bool,
    lane_loads: bool,
) -> Plan {
    let count = function.values.len();
    let mut planner = Planner {
        function,
        calls,
        tree,
        lane_loads,
        reads: vec![0; tree.vars.len()],
        plan: Plan {
            fold: vec![false; count],
            quiet: vec![false; count],
            ..Plan::default()
        },
        scratch: Vec::new(),
        tested: Vec::new(),
        twice: Vec::new(),
        noted: vec![false; count],
        note_at: vec![None; count],
        notes_dropped: false,
        occurrences: vec![0; count],
        folding: None,
        reader_call: None,
        into_call: vec![false; count],
        r5900_upper_observed: r5900_upper_observed_map(function).1,
    };
    planner.quiet_checks(convention);
    planner.quiet_probes();
    planner.quiet_canary();
    planner.quiet_argument_stores(convention, use_types);
    planner.quiet_overwritten_stores(convention);
    planner.tally_nodes(&tree.nodes, 0);
    planner.folds(&tree.nodes, 0);
    for value in std::mem::take(&mut planner.twice) {
        planner.plan.fold[value as usize] = false;
    }
    planner.keep_one_named_call();
    // After the folds: none of them reads past a statement this leaves
    // out, since no fold has an opaque effect as its reader.
    planner.opaque_notes(&tree.nodes, 0);
    planner.plan
}

impl Planner<'_> {
    fn is_inline(&self, id: ValueId) -> bool {
        self.tree.var(id).is_none()
            && !matches!(self.tree.kind.get(id as usize), Some(Kind::Leaf) | None)
    }

    fn operands(&mut self, id: ValueId) -> Vec<ValueId> {
        let mut out = self.scratch.pop().unwrap_or_default();
        printed_operands_with_r5900(
            self.function,
            self.calls,
            &self.r5900_upper_observed,
            id,
            &mut out,
        );
        out
    }

    fn give_back(&mut self, mut operands: Vec<ValueId>) {
        operands.clear();
        self.scratch.push(operands);
    }

    /// Count the variable reads the printed expression of `id` makes.
    fn tally(&mut self, id: ValueId, depth: usize) {
        if let Some(var) = self.tree.var(id) {
            if let Some(slot) = self.reads.get_mut(var as usize) {
                *slot = slot.saturating_add(1);
            }
            return;
        }
        if !self.is_inline(id) || depth > MAX_DEPTH {
            return;
        }
        let operands = self.operands(id);
        for &operand in &operands {
            self.tally(operand, depth + 1);
        }
        self.give_back(operands);
    }

    fn tally_operands_of(&mut self, id: ValueId) {
        let operands = self.operands(id);
        for &operand in &operands {
            self.tally(operand, 1);
        }
        self.give_back(operands);
    }

    fn tally_nodes(&mut self, nodes: &[Node], depth: usize) {
        if depth > super::emit::MAX_NESTING * 2 {
            return;
        }
        for node in nodes {
            match node {
                Node::Stmt(statement) => match statement {
                    Stmt::Effect { value, .. } => {
                        if let Some(count) = self.occurrences.get_mut(*value as usize) {
                            *count = count.saturating_add(1);
                        }
                        self.tally_operands_of(*value)
                    }
                    Stmt::Assign { value, .. } | Stmt::HiddenSave { value } => {
                        self.tally_operands_of(*value)
                    }
                    Stmt::Copy { source, .. } => self.tally(*source, 0),
                    Stmt::Move { src, .. } => {
                        if let Some(slot) = self.reads.get_mut(*src as usize) {
                            *slot = slot.saturating_add(1);
                        }
                    }
                    Stmt::MemJoin { .. } => {}
                },
                Node::If {
                    cond, then_, else_, ..
                } => {
                    self.tally(cond.value, 0);
                    self.tally_nodes(then_, depth + 1);
                    self.tally_nodes(else_, depth + 1);
                }
                Node::While {
                    prelude,
                    cond,
                    body,
                    ..
                } => {
                    self.tally_nodes(prelude, depth + 1);
                    self.tally(cond.value, 0);
                    self.tally_nodes(body, depth + 1);
                }
                Node::DoWhile { body, cond, .. } => {
                    self.tally_nodes(body, depth + 1);
                    self.tally(cond.value, 0);
                }
                Node::Loop { body, .. } => self.tally_nodes(body, depth + 1),
                Node::Switch {
                    sel,
                    cases,
                    default,
                    ..
                } => {
                    self.tally(*sel, 0);
                    for case in cases {
                        self.tally_nodes(&case.body, depth + 1);
                    }
                    if let Some(default) = default {
                        self.tally_nodes(default, depth + 1);
                    }
                }
                Node::Exit { block } => {
                    let mut operands = self.scratch.pop().unwrap_or_default();
                    terminator_operands(self.function, self.calls, *block, &mut operands);
                    for &operand in &operands {
                        self.tally(operand, 0);
                    }
                    self.give_back(operands);
                    // A tail call also shows the register it carries.
                    if let Some(carried) = self.calls.of_block(*block).and_then(|call| call.carried)
                    {
                        self.tally(carried.value, 0);
                    }
                }
                Node::Label(_)
                | Node::Break { .. }
                | Node::Continue { .. }
                | Node::Goto { .. }
                | Node::Landing { .. } => {}
            }
        }
    }

    /// Reads of `var` in the printed expression of `id`, and whether the
    /// expression evaluates something the call may observe or that runs
    /// only conditionally: a load whose address does not read `var`, or an
    /// arm of a conditional operator that reads it.
    fn scan(&mut self, id: ValueId, var: VarIx, depth: usize) -> (u32, bool) {
        if let Some(own) = self.tree.var(id) {
            return (u32::from(own == var), false);
        }
        if !self.is_inline(id) {
            return (0, false);
        }
        self.scan_operation(id, var, depth)
    }

    /// As `scan`, for the operation of `id` whatever prints it.
    fn scan_operation(&mut self, id: ValueId, var: VarIx, depth: usize) -> (u32, bool) {
        if depth > MAX_DEPTH {
            return (0, true);
        }
        let operands = self.operands(id);
        let mut reads = 0u32;
        let mut unordered = false;
        let select = match self.function.value(id).op {
            Op::Select { c, .. } => Some(c),
            _ => None,
        };
        let infix = self.infix(id);
        for &operand in &operands {
            let (count, bad) = self.scan(operand, var, depth + 1);
            reads = reads.saturating_add(count);
            unordered |= bad;
            if count > 0 && (select.is_some_and(|c| c != operand) || !infix) {
                unordered = true;
            }
        }
        self.give_back(operands);
        if self.function.memory_read(id, self.lane_loads).is_some() && reads == 0 {
            unordered = true;
        }
        (reads, unordered)
    }

    /// Whether the operation prints its operands with C operators, casts
    /// or a dereference, never inside the brackets of a call-like name. A
    /// call printed inside another call's brackets reads as one call; it is
    /// folded only where it stays a call of its own on the line.
    fn infix(&self, id: ValueId) -> bool {
        let value = self.function.value(id);
        let standard = |bits: u16| matches!(bits, 8 | 16 | 32 | 64);
        match value.op {
            Op::Load { .. } => standard(value.bits) || value.bits == 128,
            Op::Store { v, .. } => {
                let bits = self.function.value(v).bits;
                standard(bits) || bits == 128
            }
            Op::Cmp { a, .. } => standard(self.function.value(a).bits),
            Op::Ext { v, .. } => {
                standard(value.bits) && {
                    let from = self.function.value(v).bits;
                    standard(from) || from == 1
                }
            }
            Op::Extract { lo: 0, v } => {
                standard(value.bits) && standard(self.function.value(v).bits)
            }
            Op::Bin(
                BinaryOp::Add
                | BinaryOp::Subtract
                | BinaryOp::And
                | BinaryOp::Or
                | BinaryOp::Xor
                | BinaryOp::Multiply,
                ..,
            ) => matches!(value.bits, 32 | 64),
            Op::Select { .. } => true,
            _ => false,
        }
    }

    /// Whether the arguments of a call read `var` exactly once, outside
    /// the call's pointer, with nothing beside it that the folded call may
    /// change: the call then prints inside the brackets of its reader and
    /// runs before it, as in the statement before.
    ///
    /// Only a result read as an argument the call is taken to take (not of
    /// low confidence: not a register shown only because a later one is an
    /// argument, nor a Go register the callee may not read) is printed
    /// there. The folded call is not another call to the same
    /// callee, and no call is folded into it in turn: `f(g())`, never
    /// `f(g(h()))`.
    fn scan_arguments(
        &mut self,
        reader: Option<&super::calls::RecoveredCall>,
        operands: &[ValueId],
        pointer: Option<ValueId>,
        var: VarIx,
    ) -> bool {
        let Some(reader) = reader.filter(|call| !call.hide_arguments) else {
            return false;
        };
        // Go's register convention passes and returns in the same
        // registers: without a prototype or summary, a register holding the
        // previous call's result is only guessed to be an argument.
        let go = matches!(
            reader.convention,
            Some(CallConvention::GoInternalAmd64 | CallConvention::GoInternalArm64)
        );
        if go
            && !matches!(
                reader.arity,
                super::calls::Source::Prototype | super::calls::Source::Summary
            )
        {
            return false;
        }
        if let Some(folded) = self.folding {
            if self.into_call.get(folded as usize).copied().unwrap_or(true) {
                return false;
            }
            let same = self.calls.of_value(folded).is_some_and(|call| {
                (call.name.is_some() && call.name == reader.name)
                    || (call.target.is_some() && call.target == reader.target)
            });
            // Its own arguments are names or constants: brackets nest one
            // level, `g(f(a, 1))`, never `g(f((uint32_t)a + 1))`.
            let simple = self
                .calls
                .of_value(folded)
                .is_some_and(|call| call.args.iter().all(|arg| !self.is_inline(arg.value)));
            if same || !simple {
                return false;
            }
        }
        let mut reads = 0u32;
        let mut unordered = false;
        for &operand in operands {
            let (count, bad) = self.scan(operand, var, 1);
            if count > 0 {
                let known = reader.args.iter().any(|arg| {
                    arg.value == operand && arg.confidence != super::confidence::Confidence::Low
                });
                if pointer == Some(operand) || !known {
                    return false;
                }
            }
            reads = reads.saturating_add(count);
            unordered |= bad;
        }
        reads == 1 && !unordered
    }

    /// Whether the node reads `var` exactly once, where it may stand for
    /// the call that defines `var`.
    fn reader(&mut self, node: &Node, var: VarIx) -> bool {
        let (reads, unordered) = match node {
            Node::Stmt(Stmt::Assign { value, .. }) => self.scan_operation(*value, var, 0),
            Node::Stmt(Stmt::Copy { source, .. }) => self.scan(*source, var, 0),
            // A store, or a call whose argument reads the result: `g(f())`.
            // C evaluates the arguments in no fixed order, so nothing else
            // in them may be something the folded call can change.
            Node::Stmt(Stmt::Effect { value, .. }) => {
                if self.plan.is_quiet(*value) {
                    return false;
                }
                match self.function.value(*value).op {
                    Op::Store { .. } => self.scan_operation(*value, var, 0),
                    Op::Call(ref site) => {
                        let pointer = match site.target {
                            Target::Indirect { value: pointer }
                                if self
                                    .calls
                                    .of_value(*value)
                                    .is_none_or(|call| call.name.is_none()) =>
                            {
                                Some(pointer)
                            }
                            _ => None,
                        };
                        let mut operands = self.scratch.pop().unwrap_or_default();
                        printed_operands_with_r5900(
                            self.function,
                            self.calls,
                            &self.r5900_upper_observed,
                            *value,
                            &mut operands,
                        );
                        let calls = self.calls;
                        let found =
                            self.scan_arguments(calls.of_value(*value), &operands, pointer, var);
                        self.give_back(operands);
                        if found {
                            self.reader_call = Some(*value);
                        }
                        return found;
                    }
                    _ => return false,
                }
            }
            Node::If { cond, .. } => self.scan(cond.value, var, 0),
            Node::Exit { block } => {
                let call = self.calls.of_block(*block);
                if call.is_some_and(|call| call.carried.is_some() || call.selector.is_some()) {
                    return false;
                }
                match &self.function.blocks[*block as usize].term {
                    Terminator::Return { .. } => {}
                    // `return g(f());`: the arguments of a tail call.
                    Terminator::TailCall { site, .. } => {
                        let pointer = match site.target {
                            Target::Indirect { value }
                                if call.is_none_or(|call| call.name.is_none()) =>
                            {
                                Some(value)
                            }
                            _ => None,
                        };
                        let mut operands = self.scratch.pop().unwrap_or_default();
                        terminator_operands(self.function, self.calls, *block, &mut operands);
                        let found = self.scan_arguments(call, &operands, pointer, var);
                        self.give_back(operands);
                        return found;
                    }
                    _ => return false,
                }
                let mut operands = self.scratch.pop().unwrap_or_default();
                terminator_operands(self.function, self.calls, *block, &mut operands);
                let mut reads = 0u32;
                let mut unordered = false;
                for &operand in &operands {
                    let (count, bad) = self.scan(operand, var, 0);
                    reads = reads.saturating_add(count);
                    unordered |= bad;
                }
                self.give_back(operands);
                if self
                    .calls
                    .of_block(*block)
                    .is_some_and(|call| call.carried.is_some() || call.selector.is_some())
                {
                    return false;
                }
                (reads, unordered)
            }
            _ => return false,
        };
        reads == 1 && !unordered
    }

    /// The variable of an effect's one read result, when that result is
    /// the effect's value. A further result (a register a call also
    /// writes, `RetLoc::Live`) is not: printing the call in its reader's
    /// place would read the wrong register.
    fn single_value_var(&self, binds: &[ValueId]) -> Option<VarIx> {
        let mut vars = binds
            .iter()
            .filter_map(|&bind| self.tree.var(bind).map(|var| (bind, var)));
        let (bind, var) = vars.next()?;
        if vars.next().is_some() {
            return None;
        }
        let further = matches!(
            self.function.value(bind).op,
            Op::CallResult {
                loc: RetLoc::Live(_),
                ..
            }
        );
        (!further).then_some(var)
    }

    /// The variable of a call's single result that the return right after
    /// it reads once. Whatever else assigns or reads the variable, nothing
    /// reads it after that return.
    fn returned_result(&mut self, value: ValueId, binds: &[ValueId], next: &Node) -> Option<VarIx> {
        let Node::Exit { block } = next else {
            return None;
        };
        if !matches!(
            self.function.blocks[*block as usize].term,
            Terminator::Return { .. }
        ) {
            return None;
        }
        if !matches!(self.function.value(value).op, Op::Call(_))
            || self.plan.is_quiet(value)
            || self
                .calls
                .of_value(value)
                .is_some_and(|call| call.keeps_result)
        {
            return None;
        }
        let var = self.single_value_var(binds)?;
        // The returned expression reads the result once, with nothing the
        // call could change beside it.
        self.reader(next, var).then_some(var)
    }

    /// The single variable an effect statement binds, if it may be folded.
    fn foldable(&self, value: ValueId, binds: &[ValueId]) -> Option<VarIx> {
        if self.plan.is_quiet(value) {
            return None;
        }
        let op = &self.function.value(value).op;
        let shape = match op {
            Op::Call(_) => self
                .calls
                .of_value(value)
                .is_none_or(|call| !call.keeps_result),
            Op::Intrinsic { name, .. } => matches!(
                self.function.intrinsics.get(*name as usize),
                Some(IntrinsicDef::Effect { .. })
            ),
            _ => false,
        };
        if !shape {
            return None;
        }
        let var = self.single_value_var(binds)?;
        let info = self.tree.vars.get(var as usize)?;
        // One read for each place the statement is printed (a copied tail
        // prints it, and its reader, more than once).
        let copies = self
            .occurrences
            .get(value as usize)
            .copied()
            .unwrap_or(1)
            .max(1);
        (!info.web && self.reads.get(var as usize) == Some(&copies)).then_some(var)
    }

    /// Whether the effect at `nodes[index]` folds into the statement after
    /// it, here; a fold decided here is recorded.
    fn fold_here(
        &mut self,
        nodes: &[Node],
        index: usize,
        value: ValueId,
        binds: &[ValueId],
    ) -> bool {
        let Some(next) = self.next_shown(nodes, index + 1) else {
            return false;
        };
        // `v = f(); return v;` is `return f();` whoever else assigns or
        // reads `v`: nothing reads it after the return.
        if self.returned_result(value, binds, &nodes[next]).is_some() {
            self.plan.fold[value as usize] = true;
            return true;
        }
        let Some(var) = self.foldable(value, binds) else {
            return false;
        };
        // `v = x; return v;` prints as `return x;` already.
        if matches!(
            nodes[next],
            Node::Stmt(Stmt::Copy { .. } | Stmt::Assign { .. })
        ) && self
            .next_shown(nodes, next + 1)
            .is_some_and(|after| matches!(nodes[after], Node::Exit { .. }))
        {
            return false;
        }
        self.folding = Some(value);
        self.reader_call = None;
        let reads = self.reader(&nodes[next], var);
        self.folding = None;
        if !reads {
            return false;
        }
        if let Some(call) = self.reader_call.take()
            && let Some(slot) = self.into_call.get_mut(call as usize)
        {
            *slot = true;
            // Inside another call's brackets it is as hidden from a reader
            // looking for the calls as inside a condition.
            self.tested.push(value);
        }
        self.plan.fold[value as usize] = true;
        if matches!(nodes[next], Node::If { .. }) {
            self.tested.push(value);
        }
        true
    }

    fn folds(&mut self, nodes: &[Node], depth: usize) {
        if depth > super::emit::MAX_NESTING * 2 {
            return;
        }
        for (index, node) in nodes.iter().enumerate() {
            match node {
                Node::Stmt(Stmt::Effect { value, binds }) => {
                    // A statement the tree prints in several places (a
                    // copied tail) is folded only if it is in each: every
                    // copy is decided, and one refusal refuses all.
                    let folds = self.fold_here(nodes, index, *value, binds);
                    if !folds {
                        self.twice.push(*value);
                    }
                }
                Node::If { then_, else_, .. } => {
                    self.folds(then_, depth + 1);
                    self.folds(else_, depth + 1);
                }
                Node::While { prelude, body, .. } => {
                    self.folds(prelude, depth + 1);
                    self.folds(body, depth + 1);
                }
                Node::DoWhile { body, .. } | Node::Loop { body, .. } => self.folds(body, depth + 1),
                Node::Switch { cases, default, .. } => {
                    for case in cases {
                        self.folds(&case.body, depth + 1);
                    }
                    if let Some(default) = default {
                        self.folds(default, depth + 1);
                    }
                }
                _ => {}
            }
        }
    }

    /// A function that calls a named callee keeps one such call on a line
    /// of its own, or as the value of an assignment, store or return: a
    /// reader scanning the text for what the function calls by name finds
    /// it outside the conditions. When every named call would be folded
    /// into a condition or into another call's arguments, the first stays
    /// a statement.
    fn keep_one_named_call(&mut self) {
        // The same for a call with arguments.
        let kinds: [fn(&super::calls::RecoveredCall) -> bool; 2] = [
            // A runtime helper (`__stack_chk_fail`) is not what the
            // function is about.
            |call| {
                matches!(
                    call.kind,
                    super::calls::CalleeKind::Import | super::calls::CalleeKind::Symbol
                ) && call
                    .name
                    .as_deref()
                    .is_some_and(|name| !name.starts_with("__"))
            },
            |call| !call.displayed_arguments().is_empty(),
        ];
        // Calls folded into the condition of an `if`, by value.
        let mut tested = vec![false; self.function.values.len()];
        for &id in &self.tested {
            if let Some(slot) = tested.get_mut(id as usize) {
                *slot = true;
            }
        }
        for kind in kinds {
            let Some(&first) = self
                .tested
                .iter()
                .find(|&&id| self.calls.of_value(id).is_some_and(kind))
            else {
                continue;
            };
            let function = self.function;
            let visible = function
                .blocks
                .iter()
                .flat_map(|block| &block.body)
                .any(|&id| {
                    matches!(function.value(id).op, Op::Call(_))
                        && self.tree.kind.get(id as usize) == Some(&Kind::Effect)
                        && !self.plan.is_quiet(id)
                        && !(tested.get(id as usize).copied().unwrap_or(false)
                            && self.plan.folds(id))
                        && self.calls.of_value(id).is_some_and(kind)
                });
            if !visible {
                self.plan.fold[first as usize] = false;
            }
        }
    }

    /// Leave out the opaque effects whose reason can stand on another
    /// line: one that directly precedes an unrecovered continuation (what
    /// it did is never observed by the function), or one that directly
    /// follows a call or effect it shares an instruction with (the memory
    /// side of a system call). Each still runs where it stands.
    fn opaque_notes(&mut self, nodes: &[Node], depth: usize) {
        if depth > super::emit::MAX_NESTING * 2 {
            return;
        }
        for (index, node) in nodes.iter().enumerate() {
            match node {
                Node::Stmt(Stmt::Effect { value, .. })
                    if matches!(self.function.value(*value).op, Op::OpaqueEffect { .. })
                        && !self.plan.is_quiet(*value) =>
                {
                    let host = self.note_host(nodes, index, *value);
                    probe();
                    let earlier = self.note_at[*value as usize];
                    let first = !std::mem::replace(&mut self.noted[*value as usize], true);
                    match (earlier, host) {
                        (None, Some(host)) if first => {
                            self.plan.notes.push((host, *value));
                            self.note_at[*value as usize] = Some(host);
                        }
                        // A copy of the statement decides as the first did,
                        // or none is left out. The entry leaves the list at
                        // the end of the walk, in one pass.
                        (Some(at), Some(host)) if at == host => {}
                        (Some(_), _) => {
                            self.note_at[*value as usize] = None;
                            self.notes_dropped = true;
                        }
                        _ => {}
                    }
                }
                Node::If { then_, else_, .. } => {
                    self.opaque_notes(then_, depth + 1);
                    self.opaque_notes(else_, depth + 1);
                }
                Node::While { prelude, body, .. } => {
                    self.opaque_notes(prelude, depth + 1);
                    self.opaque_notes(body, depth + 1);
                }
                Node::DoWhile { body, .. } | Node::Loop { body, .. } => {
                    self.opaque_notes(body, depth + 1)
                }
                Node::Switch { cases, default, .. } => {
                    for case in cases {
                        self.opaque_notes(&case.body, depth + 1);
                    }
                    if let Some(default) = default {
                        self.opaque_notes(default, depth + 1);
                    }
                }
                _ => {}
            }
        }
        if depth == 0 {
            if std::mem::take(&mut self.notes_dropped) {
                let note_at = &self.note_at;
                self.plan
                    .notes
                    .retain(|&(_, value)| note_at[value as usize].is_some());
            }
            for &(host, value) in &self.plan.notes {
                self.plan.quiet[value as usize] = true;
                self.plan.hosted.entry(host).or_default().push(value);
            }
        }
    }

    /// The line the reason of the opaque effect at `nodes[index]` can go
    /// on, if any.
    fn note_host(&self, nodes: &[Node], index: usize, value: ValueId) -> Option<NoteHost> {
        if let Some(next) = self.next_shown(nodes, index + 1)
            && let Node::Exit { block } = nodes[next]
            && matches!(
                self.function.blocks[block as usize].term,
                Terminator::Unrecovered { .. }
            )
        {
            return Some(NoteHost::Exit(block));
        }
        // The shown statement before it.
        let mut at = index;
        let previous = loop {
            at = at.checked_sub(1)?;
            match &nodes[at] {
                Node::Stmt(statement) if self.plan.silent(statement) => {}
                Node::Stmt(Stmt::Effect { value, .. }) => break *value,
                _ => return None,
            }
        };
        let function = self.function;
        let shares = function
            .origins
            .members(function.value(value).origin)
            .iter()
            .any(|insn| {
                function
                    .origins
                    .members(function.value(previous).origin)
                    .contains(insn)
            });
        let effect = match &function.value(previous).op {
            Op::Call(_) => true,
            Op::Intrinsic { name, .. } => matches!(
                function.intrinsics.get(*name as usize),
                Some(IntrinsicDef::Effect { .. })
            ),
            _ => false,
        };
        (shares && effect && !self.plan.folds(previous)).then_some(NoteHost::Effect(previous))
    }

    /// The next node at or after `from` that prints something, past
    /// statements that print nothing and labels no jump names.
    fn next_shown(&self, nodes: &[Node], from: usize) -> Option<usize> {
        let mut at = from;
        loop {
            match nodes.get(at)? {
                Node::Stmt(statement) if self.plan.silent(statement) => at += 1,
                Node::Label(block) if !self.tree.label_used[*block as usize] => at += 1,
                _ => return Some(at),
            }
        }
    }

    /// Mark the stores that a later store of the same block overwrites
    /// whole before anything can read them: between the two there is no
    /// load at all, no call and no other effect that reads or writes
    /// memory, and the later store writes at least the same bytes, at the
    /// same frame offset or through the same address value.
    fn quiet_overwritten_stores(&mut self, convention: Option<CallConvention>) {
        let function = self.function;
        let sp = convention.and_then(stack_pointer).and_then(|root| {
            function.vars.iter().position(
                |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
            )
        });
        let place = |addr: ValueId| -> (Option<i64>, ValueId) {
            (
                sp.and_then(|sp| entry_stack_offset(function, addr, sp as VarId)),
                addr,
            )
        };
        for block in &function.blocks {
            for (position, &id) in block.body.iter().enumerate() {
                let Op::Store { addr, v, .. } = function.value(id).op else {
                    continue;
                };
                if self.tree.kind.get(id as usize) != Some(&Kind::Effect) || self.plan.is_quiet(id)
                {
                    continue;
                }
                let bytes = i64::from(function.value(v).bits.div_ceil(8));
                let (frame, _) = place(addr);
                // A MIPS executable can perform device I/O through an
                // address outside its stack. A later write to that address
                // does not establish that the first write had no observer.
                if convention == Some(CallConvention::MipsO32) && frame.is_none() {
                    continue;
                }
                for &later in block.body[position + 1..].iter().take(MAX_OVERWRITE_SCAN) {
                    let value = function.value(later);
                    match value.op {
                        Op::Store {
                            addr: other,
                            v: stored,
                            ..
                        } => {
                            let width = i64::from(function.value(stored).bits.div_ceil(8));
                            let covers = match (frame, place(other).0) {
                                (Some(start), Some(at)) => {
                                    at <= start
                                        && start.saturating_add(bytes) <= at.saturating_add(width)
                                }
                                _ => other == addr && width >= bytes,
                            };
                            if covers {
                                self.plan.quiet[id as usize] = true;
                                self.plan.quiet_overwritten_stores += 1;
                                break;
                            }
                        }
                        Op::Load { .. } => break,
                        _ if function.memory_read(later, self.lane_loads).is_some() => break,
                        _ if writes_or_reads_memory(function, later) => break,
                        _ => {}
                    }
                }
            }
        }
    }

    /// Mark the stores that only pass a call its stack argument: a store
    /// into the frame of the very value the next call of the block shows
    /// as a stack-passed argument, into a slot nothing printed loads and no
    /// address at or below which is used as a value. The call prints the
    /// value; the store runs where it stands.
    ///
    /// The use-types layer (`use_types`): the stack cookie of a Microsoft
    /// x64 frame, the cookie exclusive-or the stack pointer, uses the frame
    /// address as data, not as an address (`cookie_masks`), so it lets no
    /// callee reach the frame.
    fn quiet_argument_stores(&mut self, convention: Option<CallConvention>, use_types: bool) {
        let function = self.function;
        let Some(sp) = convention.and_then(stack_pointer).and_then(|root| {
            function.vars.iter().position(
                |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
            )
        }) else {
            return;
        };
        let sp = sp as VarId;
        let masks = if use_types {
            Self::cookie_masks_of(function, self.calls, sp, &|id| self.plan.is_quiet(id))
        } else {
            Vec::new()
        };
        // Lowest frame offset whose address is used as a value, and the
        // printed loads from the frame.
        let mut lowest_escape = i64::MAX;
        let mut loaded: Vec<(i64, i64)> = Vec::new();
        let escape = |id: ValueId, lowest: &mut i64| {
            if !matches!(function.value(id).op, Op::LiveIn(_))
                && let Some(offset) = entry_stack_offset(function, id, sp)
            {
                *lowest = (*lowest).min(offset);
            }
        };
        for (id, value) in function.values.iter().enumerate() {
            // A printed vector lane load reads its slots as a load does;
            // its arguments are values as before.
            if matches!(value.op, Op::Intrinsic { .. })
                && let Some((addr, bytes)) = function.memory_read(id as ValueId, self.lane_loads)
                && self
                    .tree
                    .kind
                    .get(id)
                    .is_some_and(|kind| *kind != Kind::Skip)
                && let Some(offset) = entry_stack_offset(function, addr, sp)
            {
                loaded.push((offset, bytes));
            }
            match &value.op {
                Op::Load { addr, .. } => {
                    if self
                        .tree
                        .kind
                        .get(id)
                        .is_some_and(|kind| *kind != Kind::Skip)
                        && let Some(offset) = entry_stack_offset(function, *addr, sp)
                    {
                        loaded.push((offset, i64::from(value.bits.div_ceil(8))));
                    }
                }
                Op::Store { v, .. } => escape(*v, &mut lowest_escape),
                Op::Call(site) => {
                    for arg in &site.args {
                        let super::hir::ArgLoc::Register(var) = arg.loc;
                        if var != sp {
                            escape(arg.value, &mut lowest_escape);
                        }
                    }
                }
                Op::Bin(BinaryOp::Add | BinaryOp::Subtract, a, b)
                    if matches!(function.value(*b).op, Op::Const(_))
                        || matches!(function.value(*a).op, Op::Const(_)) => {}
                Op::Bin(BinaryOp::Xor, ..) if masks.binary_search(&(id as ValueId)).is_ok() => {}
                op => op.for_each_operand(|operand| escape(operand, &mut lowest_escape)),
            }
        }
        // The loaded bytes as sorted, disjoint `[start, end)` ranges, so that
        // each store is looked up once instead of against every load.
        let loaded = disjoint_ranges(loaded);
        let loads_overlap = |offset: i64, bytes: i64| {
            let end = offset.saturating_add(bytes);
            let at = loaded.partition_point(|&(_, range_end)| range_end <= offset);
            loaded
                .get(at)
                .is_some_and(|&(range_start, _)| range_start < end)
        };
        let mut next_call: Vec<Option<ValueId>> = Vec::new();
        for block in &function.blocks {
            // The first call at or after each position of the block.
            next_call.clear();
            next_call.resize(block.body.len() + 1, None);
            for (position, &id) in block.body.iter().enumerate().rev() {
                next_call[position] = if matches!(function.value(id).op, Op::Call(_)) {
                    Some(id)
                } else {
                    next_call[position + 1]
                };
            }
            for (position, &id) in block.body.iter().enumerate() {
                let Op::Store { addr, v, .. } = function.value(id).op else {
                    continue;
                };
                if self.tree.kind.get(id as usize) != Some(&Kind::Effect) || self.plan.is_quiet(id)
                {
                    continue;
                }
                let Some(offset) = entry_stack_offset(function, addr, sp) else {
                    continue;
                };
                let bytes = i64::from(function.value(v).bits.div_ceil(8));
                if offset.saturating_add(bytes) > lowest_escape || loads_overlap(offset, bytes) {
                    continue;
                }
                // The next call of the block shows the value as a stack
                // argument.
                let Some(call) = next_call[position + 1] else {
                    continue;
                };
                // The stack pointer at the call, as an entry-relative offset:
                // a stack argument's place is counted from there.
                let Op::Call(site) = &function.value(call).op else {
                    continue;
                };
                let Some(sp_at_call) = site
                    .args
                    .iter()
                    .find(|arg| arg.loc == super::hir::ArgLoc::Register(sp))
                    .and_then(|arg| entry_stack_offset(function, arg.value, sp))
                else {
                    continue;
                };
                // A big-endian PowerPC store writes the byte swap of the
                // value the call shows (`calls::arguments`).
                let stored = if super::emit::big_endian_memory(site.convention)
                    && super::emit::power_float_rules(function)
                {
                    super::emit::whole_byte_swap(function, v).unwrap_or(v)
                } else {
                    v
                };
                // The very slot the argument is read from, with the value
                // stored there: a store of the same value elsewhere in the
                // frame is not what the call shows.
                let shown = self.tree.kind.get(call as usize) == Some(&Kind::Effect)
                    && self.calls.of_value(call).is_some_and(|recovered| {
                        recovered
                            .displayed_arguments()
                            .iter()
                            .any(|arg| match arg.place {
                                super::calls::ArgPlace::Stack { offset: place } => {
                                    // 68000 family: the store writes the
                                    // swap of the argument the call shows.
                                    (arg.value == stored
                                        || (convention == Some(CallConvention::M68kGcc)
                                            && super::emit::whole_byte_swap(function, v)
                                                == Some(arg.value)))
                                        && sp_at_call.checked_add(i64::from(place)) == Some(offset)
                                }
                                super::calls::ArgPlace::Register(_) => false,
                            })
                    });
                if shown {
                    self.plan.quiet[id as usize] = true;
                    self.plan.quiet_argument_stores += 1;
                }
            }
        }
    }

    /// The exclusive-ors of a frame address with another value that serve
    /// only as a stack cookie: each of their uses stores them into the
    /// frame or hands them to a cookie check the text leaves out
    /// (`quiet_checks`, decided before). The result is a number compared
    /// with the cookie again, never an address a callee could follow.
    /// Sorted.
    fn cookie_masks_of(
        function: &Function,
        calls: &CallTable,
        sp: VarId,
        is_check: &dyn Fn(ValueId) -> bool,
    ) -> Vec<ValueId> {
        let frame_address = |id: ValueId| {
            !matches!(function.value(id).op, Op::LiveIn(_))
                && entry_stack_offset(function, id, sp).is_some()
        };
        let mut masks: Vec<ValueId> = function
            .values
            .iter()
            .enumerate()
            .filter(|(_, value)| {
                matches!(value.op, Op::Bin(BinaryOp::Xor, a, b)
                    if frame_address(a) != frame_address(b))
            })
            .map(|(id, _)| id as ValueId)
            .collect();
        if masks.is_empty() {
            return masks;
        }
        let mut bad = vec![false; masks.len()];
        let refuse = |operand: ValueId, bad: &mut Vec<bool>| {
            if let Ok(at) = masks.binary_search(&operand) {
                bad[at] = true;
            }
        };
        for (id, value) in function.values.iter().enumerate() {
            // A value nothing reads (the flags of the exclusive-or) uses
            // nothing.
            if value.uses == 0 && !function.is_root(id as ValueId) {
                continue;
            }
            match &value.op {
                Op::Store { addr, v, .. }
                    if *v != *addr && entry_stack_offset(function, *addr, sp).is_some() =>
                {
                    refuse(*addr, &mut bad);
                }
                Op::Call(site) if is_check(id as ValueId) => {
                    if let Target::Indirect { value: target } = site.target {
                        refuse(target, &mut bad);
                    }
                }
                // Any other call: what it passes under the convention (a
                // register no argument of it is in, such as rax under
                // Microsoft x64, is no argument of the text either).
                Op::Call(site) => match calls.of_value(id as ValueId) {
                    Some(call) => {
                        if let Target::Indirect { value: target } = site.target {
                            refuse(target, &mut bad);
                        }
                        for arg in &call.args {
                            refuse(arg.value, &mut bad);
                        }
                    }
                    None => value
                        .op
                        .for_each_operand(|operand| refuse(operand, &mut bad)),
                },
                op => op.for_each_operand(|operand| refuse(operand, &mut bad)),
            }
        }
        // What the text's terminators read: a return or tail call handing
        // the value on.
        let mut operands = Vec::new();
        for block in 0..function.blocks.len() {
            terminator_operands(function, calls, block as BlockId, &mut operands);
            for &operand in &operands {
                refuse(operand, &mut bad);
            }
        }
        let mut index = 0;
        masks.retain(|_| {
            index += 1;
            !bad[index - 1]
        });
        masks
    }

    /// Mark the stores of the stack canary (`condense_canary`) whose slot
    /// nothing printed reads: its checks were folded under the assumption
    /// that the canary is intact.
    fn quiet_canary(&mut self) {
        let function = self.function;
        // The use-types layer: Darwin's guard, read through an import
        // pointer slot the names layer found (`Constants::import_source`).
        let darwin = self.calls.constants.import_source();
        let slots = super::condense_canary::guard_slots_from(function, darwin);
        if slots.is_empty() {
            return;
        }
        let Some(sp) = function
            .vars
            .iter()
            .position(|var| matches!(&var.variable, Variable::Register { root } if root == "rsp"))
            .map(|sp| sp as VarId)
            .or_else(|| {
                darwin.and_then(|_| super::condense_canary::darwin_stack_pointer(function))
            })
        else {
            return;
        };
        for (store, offset) in slots {
            if self.tree.kind.get(store as usize) != Some(&Kind::Effect) {
                continue;
            }
            let lanes = self.lane_loads;
            let read = function.values.iter().enumerate().any(|(id, _)| {
                let Some((addr, bytes)) = function.memory_read(id as ValueId, lanes) else {
                    return false;
                };
                self.tree
                    .kind
                    .get(id)
                    .is_some_and(|kind| *kind != Kind::Skip)
                    && entry_stack_offset(function, addr, sp).is_some_and(|start| {
                        start < offset.saturating_add(8) && offset < start.saturating_add(bytes)
                    })
            });
            if !read {
                self.plan.quiet[store as usize] = true;
                self.plan.quiet_canary_stores += 1;
                if let Op::Store { v, .. } = function.value(store).op {
                    self.plan.quiet_darwin_canary |=
                        !super::condense_canary::is_guard_load(function, v);
                }
            }
        }
    }

    /// Mark the calls of the Microsoft x64 stack probe whose size is a
    /// constant (`RecoveredCall::stack_probe`, the use-types layer). The
    /// probe touches the pages of the frame the function is about to
    /// allocate, below its stack pointer, and returns with every register
    /// as it was: with the size a constant the allocation is the fixed
    /// frame the text already declares its locals in, and the call does
    /// nothing else the text could show. A probe of a size that is not a
    /// constant stays printed: it marks an allocation of run-time size.
    fn quiet_probes(&mut self) {
        let function = self.function;
        for &id in function.blocks.iter().flat_map(|block| &block.body) {
            if !matches!(function.value(id).op, Op::Call(_))
                || self.tree.kind.get(id as usize) != Some(&Kind::Effect)
            {
                continue;
            }
            let Some(call) = self.calls.of_value(id).filter(|call| call.stack_probe) else {
                continue;
            };
            // A result something reads keeps the call printed.
            if call
                .result
                .is_some_and(|result| self.tree.var(result).is_some())
            {
                continue;
            }
            let size = call
                .carried
                .as_ref()
                .and_then(|size| match function.value(size.value).op {
                    Op::Const(constant) => u64::try_from(constant.get()).ok(),
                    _ => None,
                });
            if let Some(size) = size {
                self.plan.quiet[id as usize] = true;
                self.plan.quiet_probes.push(size);
            }
        }
    }

    /// Mark the stack-cookie checks that bind nothing, and the stores of
    /// the cookie that only they read.
    fn quiet_checks(&mut self, convention: Option<CallConvention>) {
        let function = self.function;
        // Frame offsets the left-out checks reload the cookie from.
        let sp = convention.and_then(stack_pointer).and_then(|root| {
            function.vars.iter().position(
                |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
            )
        });
        let mut reloads: Vec<(ValueId, i64)> = Vec::new();
        let checks: Vec<ValueId> = function
            .blocks
            .iter()
            .flat_map(|block| &block.body)
            .copied()
            .filter(|&id| {
                matches!(function.value(id).op, Op::Call(_))
                    && self.tree.kind.get(id as usize) == Some(&Kind::Effect)
                    && self
                        .calls
                        .of_value(id)
                        .is_some_and(|call| call.keeps_result)
            })
            .collect();
        for id in checks {
            let Some(call) = self.calls.of_value(id) else {
                continue;
            };
            // A result something reads keeps the call printed.
            if call
                .result
                .is_some_and(|result| self.tree.var(result).is_some())
            {
                continue;
            }
            self.plan.quiet[id as usize] = true;
            self.plan.quiet_checks += 1;
            // The cookie the check is handed: a reload from the frame,
            // combined with the frame address, folded into the call.
            if let (Some(sp), Some(arg)) = (sp, call.args.first()) {
                let mut parts = vec![arg.value];
                if let Op::Bin(BinaryOp::Xor, a, b) = function.value(arg.value).op
                    && self.is_inline(arg.value)
                {
                    parts.extend([a, b]);
                }
                for part in parts {
                    if self.is_inline(part)
                        && let Op::Load { addr, .. } = function.value(part).op
                        && let Some(offset) = entry_stack_offset(function, addr, sp as VarId)
                    {
                        reloads.push((part, offset));
                    }
                }
            }
        }
        let Some(sp) = sp.map(|sp| sp as VarId) else {
            return;
        };
        if reloads.is_empty() {
            return;
        }
        // The slots, each decided once: whether every load overlapping it is
        // a left-out reload. A function with more slots than any compiler
        // makes keeps its cookie stores printed.
        let mut offsets: Vec<i64> = reloads.iter().map(|&(_, offset)| offset).collect();
        offsets.sort_unstable();
        offsets.dedup();
        if offsets.len() > MAX_COOKIE_SLOTS {
            return;
        }
        let mut is_reload = vec![false; function.values.len()];
        for &(reload, _) in &reloads {
            if let Some(slot) = is_reload.get_mut(reload as usize) {
                *slot = true;
            }
        }
        let frame = Frame::new(function, sp);
        let overlaps = |a: i64, a_bytes: i64, b: i64, b_bytes: i64| {
            a < b.saturating_add(b_bytes) && b < a.saturating_add(a_bytes)
        };
        let mut only_checks: Vec<Option<bool>> = vec![None; offsets.len()];
        for block in &function.blocks {
            for &id in &block.body {
                let value = function.value(id);
                let Op::Store { addr, v, .. } = value.op else {
                    continue;
                };
                let bytes = i64::from(function.value(v).bits.div_ceil(8));
                let Some(offset) = entry_stack_offset(function, addr, sp) else {
                    continue;
                };
                if function.value(v).bits != 64 || frame.escapes(offset) {
                    continue;
                }
                let Ok(slot) = offsets.binary_search(&offset) else {
                    continue;
                };
                // Every load overlapping the slot is a left-out reload.
                let only_checks = *only_checks[slot].get_or_insert_with(|| {
                    function.values.iter().enumerate().all(|(other, _)| {
                        let Some((at, width)) =
                            function.memory_read(other as ValueId, self.lane_loads)
                        else {
                            return true;
                        };
                        let Some(start) = entry_stack_offset(function, at, sp) else {
                            return true;
                        };
                        !overlaps(start, width, offset, bytes)
                            || is_reload[other]
                            || self
                                .tree
                                .kind
                                .get(other)
                                .is_none_or(|kind| *kind == Kind::Skip)
                    })
                });
                if only_checks && value.class == Class::Mem {
                    self.plan.quiet[id as usize] = true;
                    self.plan.quiet_cookie_stores += 1;
                }
            }
        }
    }
}

/// Byte ranges `(offset, bytes)` as sorted, disjoint `[start, end)` ranges.
fn disjoint_ranges(mut ranges: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    ranges.sort_unstable();
    let mut out: Vec<(i64, i64)> = Vec::with_capacity(ranges.len());
    for (start, bytes) in ranges {
        let end = start.saturating_add(bytes.max(0));
        match out.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// Whether a value other than a load or store may touch memory: a call, an
/// opaque effect, an effect intrinsic or a memory result.
fn writes_or_reads_memory(function: &Function, id: ValueId) -> bool {
    let value = function.value(id);
    match &value.op {
        Op::Call(_) | Op::OpaqueEffect { .. } => true,
        Op::Intrinsic { name, .. } => matches!(
            function.intrinsics.get(*name as usize),
            Some(IntrinsicDef::Effect { .. })
        ),
        Op::Store { .. } | Op::Load { .. } => false,
        _ => value.class == Class::Mem,
    }
}

#[cfg(test)]
#[path = "condense_tests.rs"]
mod tests;
