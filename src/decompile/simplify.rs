//! Simplification of HIR: copy and constant propagation, algebraic folds,
//! value numbering, branch-condition recovery and dead-code elimination.
//!
//! The driver runs a sparse worklist over the values in reverse postorder,
//! then sparse conditional constant propagation, and repeats while the
//! propagation finds something. A value taken from the worklist is offered
//! to the rules for its operation; when one fires, the value's users are
//! queued again. A value no rule changes is looked up in a table of the
//! operations seen so far, and is replaced by an equal value that is
//! computed on every path to it.
//!
//! Nothing here moves a value, reorders memory operations or changes what a
//! block computes on the paths that reach it, so a function stays valid
//! wherever the pass stops. Loads of different instructions are never
//! merged and a load is never replaced by a stored value: until memory is
//! partitioned, nothing shows that the memory is not written in between. A resource cap stops it early and records an
//! issue; the function is then partially simplified.
//!
//! Provenance. A value a rule rewrites keeps its own instructions and gains
//! those of every value the rule consumed, and records the rule. A value
//! merged with an equal one hands its instructions to the survivor. A value
//! that turns out to equal one of its own operands is dropped without
//! changing the operand; if nothing else cites its instruction, the
//! instruction is recorded as eliminated with the reason.

use std::collections::VecDeque;
use std::collections::hash_map::Entry;
use std::sync::OnceLock;

use crate::ir::{BinaryOp, FlagRule};
use crate::ssa::Variable;

use super::dce;
use super::hir::{
    Class, CondCode, Flag, FloatPred, Function, IntrinsicDef, IntrinsicId, Issue, IssueKind,
    MAX_ISSUES, Op, Pred, Status, Terminator, Value, ValueId, ValueOp, VarId,
};
use super::id_hash::{IdMap, IdSet, InputMap};
use super::limits::{
    Budget, LimitHit, MAX_FIXPOINT_ROUNDS, MAX_REWRITES_PER_VALUE, MAX_VALUES, Stage, WORK_BUDGET,
};
use super::origin::{Basis, EMPTY_ORIGIN, InsnIx, OriginId, RuleId};
use super::rules::{self, Kind, RULE_ID_LIMIT, RULES, Rule, low_mask};
use super::sccp;

const NONE: u32 = u32::MAX;
/// Distance between the order labels of neighbouring values of a block.
const LABEL_GAP: u64 = 1 << 32;
/// Equal values kept per operation: one per region that does not dominate
/// the others.
const MAX_CANDIDATES: usize = 4;
/// Values from which the arena's unused room is trimmed before the passes.
const LARGE_ARENA: usize = 16_384;

#[derive(Clone, Copy, Default)]
struct Candidates {
    values: [ValueId; MAX_CANDIDATES],
    len: u8,
}

impl Candidates {
    fn as_slice(&self) -> &[ValueId] {
        &self.values[..usize::from(self.len)]
    }

    fn as_mut_slice(&mut self) -> &mut [ValueId] {
        &mut self.values[..usize::from(self.len)]
    }

    fn push_if_room(&mut self, value: ValueId) {
        if let Some(slot) = self.values.get_mut(usize::from(self.len)) {
            *slot = value;
            self.len += 1;
        }
    }
}

/// The equal-expression table's entry for a key: most keys have one
/// candidate, kept inline; a longer list lives in `Cx::spilled`. Eight bytes
/// instead of the twenty of a `Candidates`, so a large function's table, and
/// the moment it grows, holds less (benchmarks/results/speed-batch11-floor).
#[derive(Clone, Copy)]
struct Slot {
    /// The only candidate, or `NONE` for an empty list; unused when spilled.
    first: ValueId,
    /// `NONE`, or the index of the list in `Cx::spilled`.
    spill: u32,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub work_budget: u64,
    /// Sparse conditional constant propagation and branch folding.
    pub constants: bool,
    /// Branch-condition recovery from flag rules.
    pub conditions: bool,
    /// Signed A64 comparisons recovered from addition with a known operand.
    pub aarch64_signed_add: bool,
    /// Recover addition hidden by mixed Boolean-arithmetic.
    pub mba_add: bool,
    /// Recover addition from XOR and a shifted carry.
    pub mba_carry_add: bool,
    /// Resolve integer selects from successive ARM32 predicated writes.
    pub arm_predicated_selects: bool,
    /// Resolve an ARM32 subtraction proven zero on an equality arm.
    pub arm_subtract_zero_selects: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            work_budget: WORK_BUDGET,
            constants: true,
            conditions: true,
            aarch64_signed_add: false,
            mba_add: false,
            mba_carry_add: false,
            arm_predicated_selects: false,
            arm_subtract_zero_selects: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stats {
    /// Values in the function before and after.
    pub values_before: usize,
    pub values_after: usize,
    /// Values listed in a block before and after.
    pub placed_before: usize,
    pub placed_after: usize,
    pub rounds: u32,
    /// Values a rule gave a new operation.
    pub rewrites: u64,
    /// Values dropped because they equal an operand or an existing value.
    pub forwards: u64,
    /// Values merged with an equal value computed earlier.
    pub merged: u64,
    pub constants: u64,
    pub folded_branches: u32,
    pub removed_blocks: u32,
    /// Values removed from the function: dead ones and replaced ones.
    pub dead_values: usize,
    pub eliminated_dead: u32,
    pub eliminated_forwarded: u32,
    pub eliminated_never_executed: u32,
    /// Times each rule fired, by rule identifier.
    pub fired: Vec<u64>,
    /// The stage that stopped at a resource cap.
    pub limit: Option<Stage>,
    pub work: u64,
}

impl Stats {
    pub fn fired(&self, rule: RuleId) -> u64 {
        self.fired.get(usize::from(rule)).copied().unwrap_or(0)
    }
}

/// What a rule decided about a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// It equals this existing value.
    Forward(ValueId),
    /// It is computed by this operation instead. Width and class stay.
    Rewrite(Op),
}

/// An operand in the key of an operation: the value, with equal constants
/// counted as one value.
type Operand = ValueId;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Shape {
    Bin(u8, Operand, Operand),
    Not(Operand),
    Neg(Operand),
    Ext(bool, Operand),
    Extract(u8, Operand),
    Insert(u8, Operand, Operand),
    Flags(u8, u8, Operand, Operand, Option<Operand>),
    FlagBit(Flag, Operand),
    Cond(CondCode, Operand),
    Cmp(Pred, Operand, Operand),
    FloatCmp(FloatPred, Operand),
    Select(Operand, Operand, Operand),
    /// A load, with the instruction that performs it: only the loads of
    /// one instruction are one read.
    Load(Operand, Operand, OriginId),
    Result(Operand, u8),
    /// The operand list is interned (`Cx::arg_lists`): equal lists have
    /// equal numbers, and the key stays small.
    Intrinsic(IntrinsicId, u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    shape: Shape,
    bits: u16,
    class: Class,
}

/// What the instructions of a function looked like before simplification,
/// and what happened to their values.
#[derive(Debug, Clone, Default)]
pub struct Records {
    /// Some value cited the instruction.
    pub cited: Vec<bool>,
    /// A value citing the instruction was dropped as equal to another.
    pub forwarded: Vec<bool>,
    /// The instruction ends a block whose terminator reads values.
    pub control: Vec<bool>,
}

/// The rewriting state a rule sees.
pub struct Cx<'a> {
    function: &'a mut Function,
    budget: Budget,
    limit: Option<Stage>,
    /// The value each value was replaced by; itself while it stands.
    forward: Vec<ValueId>,
    /// Circular lists of the values replaced by one value.
    ring: Vec<ValueId>,
    block_of: Vec<u32>,
    /// Order of the values of one block.
    label: Vec<u64>,
    previous: Vec<u32>,
    next: Vec<u32>,
    head: Vec<u32>,
    /// Dominator-tree interval of each block.
    dom_enter: Vec<u32>,
    dom_leave: Vec<u32>,
    user_offsets: Vec<u32>,
    users: Vec<u32>,
    /// Users gained since the user lists were built.
    /// Most values gain one or two: those stay inline.
    extra_users: IdMap<ValueId, smallvec::SmallVec<[ValueId; 4]>>,
    /// The users `requeue_users` gathers, kept between calls.
    found_users: Vec<ValueId>,
    queue: VecDeque<ValueId>,
    queued: Vec<bool>,
    rewrites: Vec<u8>,
    // Keys derive from untrusted input and use a randomly seeded keyed hasher; dense pipeline ids use `IdMap`.
    table: InputMap<Key, Slot>,
    /// Candidate lists of more than one value (`Slot::spill`).
    spilled: Vec<Candidates>,
    /// Operand lists of intrinsic keys, numbered in the order first seen.
    // Keys derive from untrusted input and use a randomly seeded keyed hasher; dense pipeline ids use `IdMap`.
    arg_lists: InputMap<Box<[Operand]>, u32>,
    constants: InputMap<(u128, u16), ValueId>,
    by_kind: &'static RuleBuckets,
    /// The value being rewritten, and what the rule in progress consumed
    /// and created.
    current: ValueId,
    consumed: Vec<ValueId>,
    created: Vec<ValueId>,
    records: &'a mut Records,
    stats: &'a mut Stats,
}

/// The candidate list `slot` stands for.
fn listed(spilled: &[Candidates], slot: Slot) -> Option<Candidates> {
    if slot.spill != NONE {
        return spilled.get(slot.spill as usize).copied();
    }
    let mut candidates = Candidates::default();
    if slot.first != NONE {
        candidates.push_if_room(slot.first);
    }
    Some(candidates)
}

/// The candidate list stored at `entry`, if its key was seen.
fn listed_at(spilled: &[Candidates], entry: &Entry<'_, Key, Slot>) -> Option<Candidates> {
    match entry {
        Entry::Occupied(entry) => listed(spilled, *entry.get()),
        Entry::Vacant(_) => None,
    }
}

/// Store `candidates` at `entry`, as `HashMap::insert` under its key would.
fn store_at(spilled: &mut Vec<Candidates>, entry: Entry<'_, Key, Slot>, candidates: Candidates) {
    let compact = |spilled: &mut Vec<Candidates>, spill: u32| -> Slot {
        if spill != NONE {
            spilled[spill as usize] = candidates;
            Slot { first: NONE, spill }
        } else if candidates.len <= 1 {
            Slot {
                first: candidates.as_slice().first().copied().unwrap_or(NONE),
                spill: NONE,
            }
        } else {
            spilled.push(candidates);
            Slot {
                first: NONE,
                spill: (spilled.len() - 1) as u32,
            }
        }
    };
    match entry {
        Entry::Occupied(mut entry) => {
            let slot = compact(spilled, entry.get().spill);
            *entry.get_mut() = slot;
        }
        Entry::Vacant(entry) => {
            entry.insert(compact(spilled, NONE));
        }
    }
}

fn find_in(forward: &mut [ValueId], mut id: ValueId) -> ValueId {
    // Path halving: every step shortens the chain for later lookups.
    while forward[id as usize] != id {
        let next = forward[id as usize];
        forward[id as usize] = forward[next as usize];
        id = forward[id as usize];
    }
    id
}

fn kind_index(kind: Kind) -> usize {
    kind as usize
}

type RuleBuckets = [Vec<&'static Rule>; rules::KIND_COUNT];

fn rule_buckets(options: &Options) -> &'static RuleBuckets {
    static BUCKETS: [OnceLock<RuleBuckets>; 48] = [const { OnceLock::new() }; 48];
    let conditions = options.conditions;
    let signed_add = conditions && options.aarch64_signed_add;
    let index = usize::from(conditions)
        + usize::from(signed_add)
        + 3 * usize::from(options.mba_add)
        + 6 * usize::from(options.mba_carry_add)
        + 12 * usize::from(options.arm_predicated_selects)
        + 24 * usize::from(options.arm_subtract_zero_selects);
    BUCKETS[index].get_or_init(|| {
        let mut buckets = std::array::from_fn(|_| Vec::new());
        for rule in RULES {
            if (!rule.condition || conditions)
                && (rule.id != rules::COND_AARCH64_SIGNED_ADD || signed_add)
                && (rule.id != rules::MBA_ADD || options.mba_add)
                && (rule.id != rules::MBA_CARRY_ADD || options.mba_carry_add)
                && (options.arm_predicated_selects
                    || !matches!(
                        rule.id,
                        rules::SELECT_REPEATED_INTEGER_COMPARE | rules::SELECT_EQUAL_ZERO
                    ))
                && (rule.id != rules::SELECT_EQUAL_SUBTRACT_ZERO
                    || options.arm_subtract_zero_selects)
            {
                buckets[kind_index(rule.kind)].push(rule);
                if rule.kind == Kind::Bin {
                    buckets[kind_index(Kind::Add)].push(rule);
                }
            }
        }
        buckets
    })
}

impl<'a> Cx<'a> {
    fn new(
        function: &'a mut Function,
        options: &'a Options,
        budget: Budget,
        records: &'a mut Records,
        stats: &'a mut Stats,
    ) -> Result<Self, (Budget, LimitHit)> {
        let mut budget = budget;
        budget.enter(Stage::Simplify);
        let count = function.values.len();
        let blocks = function.blocks.len();
        if let Err(limit) = budget.spend(2 * count as u64 + blocks as u64) {
            return Err((budget, limit));
        }
        let mut block_of = vec![NONE; count];
        let mut label = vec![0u64; count];
        let mut previous = vec![NONE; count];
        let mut next = vec![NONE; count];
        let mut head = vec![NONE; blocks];
        for (index, block) in function.blocks.iter().enumerate() {
            let mut last = NONE;
            for (position, &id) in block.phis.iter().chain(&block.body).enumerate() {
                block_of[id as usize] = index as u32;
                label[id as usize] = (position as u64 + 1) * LABEL_GAP;
                previous[id as usize] = last;
                if last == NONE {
                    head[index] = id;
                } else {
                    next[last as usize] = id;
                }
                last = id;
            }
        }
        // Dominator-tree intervals, by an explicit-stack walk.
        // Each block's children, in block order, in one list: `child_start`
        // has one more entry than blocks.
        let parent = |index: usize, block: &super::hir::Block| {
            (index > 0 && (block.idom as usize) < blocks && block.idom as usize != index)
                .then_some(block.idom as usize)
        };
        let mut child_start = vec![0u32; blocks + 1];
        for (index, block) in function.blocks.iter().enumerate() {
            if let Some(parent) = parent(index, block) {
                child_start[parent + 1] += 1;
            }
        }
        for index in 0..blocks {
            child_start[index + 1] += child_start[index];
        }
        let mut child_list = vec![0u32; child_start[blocks] as usize];
        let mut child_cursor = child_start.clone();
        for (index, block) in function.blocks.iter().enumerate() {
            if let Some(parent) = parent(index, block) {
                child_list[child_cursor[parent] as usize] = index as u32;
                child_cursor[parent] += 1;
            }
        }
        drop(child_cursor);
        let children = |block: usize| {
            &child_list[child_start[block] as usize..child_start[block + 1] as usize]
        };
        let mut dom_enter = vec![NONE; blocks];
        let mut dom_leave = vec![0u32; blocks];
        let mut clock = 0u32;
        let mut stack: Vec<(u32, usize)> = Vec::new();
        if blocks > 0 {
            dom_enter[0] = 0;
            stack.push((0, 0));
        }
        while let Some((block, child)) = stack.last_mut() {
            if let Some(&next) = children(*block as usize).get(*child) {
                *child += 1;
                clock += 1;
                dom_enter[next as usize] = clock;
                stack.push((next, 0));
            } else {
                dom_leave[*block as usize] = clock;
                stack.pop();
            }
        }
        let mut user_offsets = vec![0u32; count + 1];
        for value in &function.values {
            value
                .op
                .for_each_operand(|operand| user_offsets[operand as usize + 1] += 1);
        }
        for index in 0..count {
            user_offsets[index + 1] += user_offsets[index];
        }
        if let Err(limit) = budget.spend(u64::from(user_offsets[count])) {
            return Err((budget, limit));
        }
        let mut users = vec![0u32; user_offsets[count] as usize];
        let mut cursor = user_offsets.clone();
        for (index, value) in function.values.iter().enumerate() {
            value.op.for_each_operand(|operand| {
                users[cursor[operand as usize] as usize] = index as u32;
                cursor[operand as usize] += 1;
            });
        }
        Ok(Self {
            function,
            budget,
            limit: None,
            forward: (0..count as ValueId).collect(),
            ring: (0..count as ValueId).collect(),
            block_of,
            label,
            previous,
            next,
            head,
            dom_enter,
            dom_leave,
            user_offsets,
            users,
            extra_users: IdMap::default(),
            found_users: Vec::new(),
            queue: VecDeque::new(),
            queued: vec![false; count],
            rewrites: vec![0; count],
            // Numbering lists a key for about three values in ten, and
            // seldom for fewer than one in five: room for that many is
            // made at once, where growing to it would hash every key
            // again at each doubling. It is rarely more than the table
            // comes to hold.
            table: InputMap::with_capacity_and_hasher(count / 5, Default::default()),
            spilled: Vec::new(),
            arg_lists: InputMap::default(),
            constants: InputMap::default(),
            by_kind: rule_buckets(options),
            current: 0,
            consumed: Vec::new(),
            created: Vec::new(),
            records,
            stats,
        })
    }

    fn spend(&mut self, steps: u64) -> bool {
        if self.limit.is_some() {
            return false;
        }
        match self.budget.spend(steps) {
            Ok(()) => true,
            Err(limit) => {
                self.limit = Some(limit.stage);
                false
            }
        }
    }

    // What rules read.

    /// The value that stands for `id` now.
    pub fn find(&mut self, id: ValueId) -> ValueId {
        find_in(&mut self.forward, id)
    }

    pub fn bits(&mut self, id: ValueId) -> u16 {
        let id = self.find(id);
        self.function.values[id as usize].bits
    }

    pub fn class(&mut self, id: ValueId) -> Class {
        let id = self.find(id);
        self.function.values[id as usize].class
    }

    /// The operation of a value with its operands as they stand now. This
    /// is a shallow copy: a phi and an intrinsic come back without their
    /// operand lists, and a call as an opaque effect.
    pub fn op(&mut self, id: ValueId) -> Op {
        let id = self.find(id);
        let mut op = match &self.function.values[id as usize].op {
            Op::Phi { var, .. } => Op::Phi {
                var: *var,
                inputs: Box::new([]),
            },
            Op::Intrinsic { name, .. } => Op::Intrinsic {
                name: *name,
                args: Box::new([]),
            },
            Op::Call(_) => Op::OpaqueEffect {
                reason: 0,
                memory: true,
            },
            op => op.clone(),
        };
        let forward = &mut self.forward;
        op.map_operands(|operand| find_in(forward, operand));
        op
    }

    /// The arguments of an intrinsic, as they stand now.
    pub fn intrinsic_args(&mut self, id: ValueId) -> Option<Vec<ValueId>> {
        let id = self.find(id);
        let Op::Intrinsic { args, .. } = &self.function.values[id as usize].op else {
            return None;
        };
        let mut args = args.to_vec();
        for arg in &mut args {
            *arg = find_in(&mut self.forward, *arg);
        }
        Some(args)
    }

    /// The value of an integer constant, within its width.
    pub fn constant(&mut self, id: ValueId) -> Option<u128> {
        let id = self.find(id);
        let value = &self.function.values[id as usize];
        match value.op {
            Op::Const(constant) if value.class == Class::Int => {
                Some(constant & low_mask(value.bits))
            }
            _ => None,
        }
    }

    pub fn bin(&mut self, id: ValueId) -> Option<(BinaryOp, ValueId, ValueId)> {
        let id = self.find(id);
        let operation = &self.function.values[id as usize].op;
        let forward = &mut self.forward;
        match *operation {
            Op::Bin(op, a, b) => Some((op, find_in(forward, a), find_in(forward, b))),
            // The shallow copy returned by op() omits these operands.
            Op::Phi { .. } | Op::Intrinsic { .. } | Op::Call(_) => None,
            _ => {
                // Preserve the shallow lookup's path compression even when
                // a rule probes a value with another operation.
                operation.for_each_operand(|operand| {
                    find_in(forward, operand);
                });
                None
            }
        }
    }

    /// The phi's inputs, forwarded; a phi rarely has more than four.
    pub fn phi_inputs(&mut self, id: ValueId) -> Option<smallvec::SmallVec<[ValueId; 4]>> {
        let id = self.find(id);
        let Op::Phi { inputs, .. } = &self.function.values[id as usize].op else {
            return None;
        };
        let forward = &mut self.forward;
        Some(
            inputs
                .iter()
                .map(|&(_, input)| find_in(forward, input))
                .collect(),
        )
    }

    /// Whether two values are one value, or equal constants of one width.
    pub fn same(&mut self, a: ValueId, b: ValueId) -> bool {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return true;
        }
        match (self.constant(a), self.constant(b)) {
            (Some(left), Some(right)) => {
                left == right
                    && self.function.values[a as usize].bits
                        == self.function.values[b as usize].bits
            }
            _ => false,
        }
    }

    pub fn variable(&self, variable: &Variable) -> Option<VarId> {
        self.function
            .vars
            .iter()
            .position(|var| var.variable == *variable)
            .map(|index| index as VarId)
    }

    pub fn is_variable(&self, var: VarId, variable: &Variable) -> bool {
        self.function
            .vars
            .get(usize::from(var))
            .is_some_and(|var| var.variable == *variable)
    }

    pub fn intrinsic(&self, name: IntrinsicId) -> Option<&IntrinsicDef> {
        self.function.intrinsics.get(name as usize)
    }

    /// The first instruction a value cites.
    pub fn first_instruction(&mut self, id: ValueId) -> Option<InsnIx> {
        let id = self.find(id);
        let origin = self.function.values[id as usize].origin;
        self.function.origins.members(origin).first().copied()
    }

    // What rules do.

    /// Record that the rewrite in progress takes over what `id` computed:
    /// the rewritten value then cites its instructions too.
    pub fn consume(&mut self, id: ValueId) {
        let id = self.find(id);
        self.consumed.push(id);
    }

    fn push_value(&mut self, value: Value, block: u32) -> Option<ValueId> {
        if self.function.values.len() >= MAX_VALUES || !self.spend(1) {
            return None;
        }
        let id = self.function.values.len() as ValueId;
        self.function.values.push(value);
        // The per-value arrays are exactly as long as the function was when
        // the pass began, so the first value a rewrite adds would double
        // every one of them, and rewriting adds about a tenth to a large
        // function. They grow by a quarter instead.
        fn room<T>(values: &mut Vec<T>) {
            if values.len() == values.capacity() {
                values.reserve_exact((values.len() / 4).max(64));
            }
        }
        room(&mut self.forward);
        room(&mut self.ring);
        room(&mut self.block_of);
        room(&mut self.label);
        room(&mut self.previous);
        room(&mut self.next);
        room(&mut self.queued);
        room(&mut self.rewrites);
        self.forward.push(id);
        self.ring.push(id);
        self.block_of.push(block);
        self.label.push(0);
        self.previous.push(NONE);
        self.next.push(NONE);
        self.queued.push(false);
        self.rewrites.push(0);
        Some(id)
    }

    /// A constant for the rewrite in progress.
    pub fn make_const(&mut self, constant: u128, bits: u16) -> Option<ValueId> {
        let id = self.push_value(
            Value {
                op: Op::constant(constant & low_mask(bits)),
                bits,
                class: Class::Int,
                origin: EMPTY_ORIGIN,
                basis: Basis::Derived,
                uses: 0,
                tainted: false,
                rule: None,
            },
            NONE,
        )?;
        self.created.push(id);
        Some(id)
    }

    /// A value the rewrite in progress needs, computed just before the
    /// value being rewritten. An equal value already computed on every path
    /// to that point is returned instead of a new one.
    pub fn make(&mut self, mut op: Op, bits: u16, class: Class) -> Option<ValueId> {
        let forward = &mut self.forward;
        op.map_operands(|operand| find_in(forward, operand));
        let anchor = self.current;
        let key = self.key(&op, bits, class, EMPTY_ORIGIN);
        if let Some(key) = &key
            && let Some(candidates) = self.candidates(key)
        {
            for &candidate in candidates.as_slice() {
                if self.available(candidate, anchor) {
                    return Some(self.find(candidate));
                }
            }
        }
        let block = self.block_of[anchor as usize];
        if block == NONE {
            return None;
        }
        let id = self.push_value(
            Value {
                op,
                bits,
                class,
                origin: EMPTY_ORIGIN,
                basis: Basis::Derived,
                uses: 0,
                tainted: false,
                rule: None,
            },
            block,
        )?;
        self.insert_before(id, anchor);
        let extra_users = &mut self.extra_users;
        self.function.values[id as usize]
            .op
            .for_each_operand(|operand| extra_users.entry(operand).or_default().push(id));
        self.created.push(id);
        if let Some(key) = key {
            // One lookup finds the list and the place to store it.
            let entry = self.table.entry(key);
            let mut candidates = listed_at(&self.spilled, &entry).unwrap_or_default();
            candidates.push_if_room(id);
            store_at(&mut self.spilled, entry, candidates);
        }
        self.enqueue(id);
        Some(id)
    }

    // Order within a block.

    fn insert_before(&mut self, id: ValueId, anchor: ValueId) {
        let mut low = match self.previous[anchor as usize] {
            NONE => 0,
            before => self.label[before as usize],
        };
        if self.label[anchor as usize] - low < 2 {
            self.relabel(self.block_of[anchor as usize]);
            low = match self.previous[anchor as usize] {
                NONE => 0,
                before => self.label[before as usize],
            };
        }
        let high = self.label[anchor as usize];
        self.label[id as usize] = low + (high - low) / 2;
        let before = self.previous[anchor as usize];
        self.previous[id as usize] = before;
        self.next[id as usize] = anchor;
        self.previous[anchor as usize] = id;
        if before == NONE {
            self.head[self.block_of[anchor as usize] as usize] = id;
        } else {
            self.next[before as usize] = id;
        }
    }

    fn relabel(&mut self, block: u32) {
        let mut id = self.head[block as usize];
        let mut position = 1u64;
        while id != NONE {
            self.label[id as usize] = position * LABEL_GAP;
            position += 1;
            id = self.next[id as usize];
        }
        self.spend(position);
    }

    fn dominates(&self, a: u32, b: u32) -> bool {
        self.dom_enter[a as usize] != NONE
            && self.dom_enter[b as usize] != NONE
            && self.dom_enter[a as usize] <= self.dom_enter[b as usize]
            && self.dom_leave[b as usize] <= self.dom_leave[a as usize]
    }

    /// Whether `candidate` is computed on every path to `at`, before it.
    fn available(&mut self, candidate: ValueId, at: ValueId) -> bool {
        if candidate == at {
            return false;
        }
        let stands = self.find(candidate);
        if stands == self.find(at) {
            return false;
        }
        if self.function.values[stands as usize].op.is_leaf() {
            return true;
        }
        let (from, to) = (
            self.block_of[candidate as usize],
            self.block_of[at as usize],
        );
        if from == NONE || to == NONE {
            return false;
        }
        if from == to {
            self.label[candidate as usize] < self.label[at as usize]
        } else {
            self.dominates(from, to)
        }
    }

    // Value numbering.

    fn canonical(&mut self, id: ValueId) -> Operand {
        let id = self.find(id);
        match self.constant(id) {
            Some(constant) => {
                let bits = self.function.values[id as usize].bits;
                *self.constants.entry((constant, bits)).or_insert(id)
            }
            None => id,
        }
    }

    /// The key under which equal computations are found. `origin` is the
    /// origin of the value being keyed.
    fn key(&mut self, op: &Op, bits: u16, class: Class, origin: OriginId) -> Option<Key> {
        let shape = match op {
            Op::Bin(op, a, b) => {
                let (mut a, mut b) = (self.canonical(*a), self.canonical(*b));
                if rules::commutative(*op) && b < a {
                    std::mem::swap(&mut a, &mut b);
                }
                Shape::Bin(*op as u8, a, b)
            }
            Op::Not(v) => Shape::Not(self.canonical(*v)),
            Op::Neg(v) => Shape::Neg(self.canonical(*v)),
            Op::Ext { signed, v } => Shape::Ext(*signed, self.canonical(*v)),
            Op::Extract { lo, v } => Shape::Extract(*lo, self.canonical(*v)),
            Op::Insert { lo, into, v } => {
                Shape::Insert(*lo, self.canonical(*into), self.canonical(*v))
            }
            Op::Flags {
                rule,
                op,
                a,
                b,
                prev,
            } => {
                let prev = prev.map(|prev| self.canonical(prev));
                Shape::Flags(
                    flag_rule_index(*rule),
                    *op as u8,
                    self.canonical(*a),
                    self.canonical(*b),
                    prev,
                )
            }
            Op::FlagBit { which, flags } => Shape::FlagBit(*which, self.canonical(*flags)),
            Op::Cond { cc, flags } => Shape::Cond(*cc, self.canonical(*flags)),
            Op::Cmp { pred, a, b } => {
                let (mut a, mut b) = (self.canonical(*a), self.canonical(*b));
                if matches!(pred, Pred::Eq | Pred::Ne) && b < a {
                    std::mem::swap(&mut a, &mut b);
                }
                Shape::Cmp(*pred, a, b)
            }
            Op::FloatCmp { pred, compare } => Shape::FloatCmp(*pred, self.canonical(*compare)),
            Op::Select { c, t, f } => {
                Shape::Select(self.canonical(*c), self.canonical(*t), self.canonical(*f))
            }
            Op::Load { mem, addr } => {
                // Two loads are merged only when one instruction performs
                // both, as when it reads a memory operand for its result
                // and again for its flags. A later instruction that reads
                // the same address observes memory at another time.
                if self.function.origins.members(origin).len() != 1 {
                    return None;
                }
                Shape::Load(self.canonical(*mem), self.canonical(*addr), origin)
            }
            Op::Result { of, index } => Shape::Result(self.canonical(*of), *index),
            Op::Intrinsic { name, args } if self.numbered_intrinsic(*name) => {
                let args: Box<[Operand]> = args.iter().map(|&arg| self.canonical(arg)).collect();
                let next = self.arg_lists.len() as u32;
                Shape::Intrinsic(*name, *self.arg_lists.entry(args).or_insert(next))
            }
            _ => return None,
        };
        Some(Key { shape, bits, class })
    }

    /// The candidate list stored under `key`, if the key was seen.
    fn candidates(&self, key: &Key) -> Option<Candidates> {
        listed(&self.spilled, *self.table.get(key)?)
    }

    /// Replace `v` by an equal value computed earlier on every path to it,
    /// or remember it for the values that follow.
    fn number(&mut self, v: ValueId) {
        let value = &self.function.values[v as usize];
        let (bits, class, origin) = (value.bits, value.class, value.origin);
        let op = match &value.op {
            Op::Intrinsic { name, .. } if !self.numbered_intrinsic(*name) => return,
            Op::Intrinsic { .. } => value.op.clone(),
            _ => self.op(v),
        };
        let Some(key) = self.key(&op, bits, class, origin) else {
            return;
        };
        // One lookup finds the key's list and the place to store it again.
        // The table is set aside meanwhile: nothing below reads it.
        let aside = InputMap::with_hasher(self.table.hasher().clone());
        let mut table = std::mem::replace(&mut self.table, aside);
        let entry = table.entry(key);
        let mut candidates = listed_at(&self.spilled, &entry).unwrap_or_default();
        if !self.spend(u64::from(candidates.len) + 1) {
            store_at(&mut self.spilled, entry, candidates);
            self.table = table;
            return;
        }
        let mut replaced_by = None;
        let mut listed = false;
        for slot in candidates.as_mut_slice() {
            let candidate = *slot;
            let stands = self.find(candidate);
            if stands == v {
                listed = true;
                continue;
            }
            if self.available(candidate, v) {
                replaced_by = Some(stands);
                break;
            }
            // The other way round: an equal value this one comes before.
            if stands == candidate && !listed && self.available(v, candidate) {
                self.forward_to(candidate, v, rules::VALUE_NUMBERING, true);
                *slot = v;
                listed = true;
            }
        }
        if replaced_by.is_none() && !listed {
            candidates.push_if_room(v);
        }
        store_at(&mut self.spilled, entry, candidates);
        self.table = table;
        if let Some(target) = replaced_by {
            self.forward_to(v, target, rules::VALUE_NUMBERING, true);
        }
    }

    /// An effect can observe state outside its arguments, and a vector
    /// load observes memory at its own instruction.
    fn numbered_intrinsic(&self, name: IntrinsicId) -> bool {
        matches!(
            self.function.intrinsics.get(name as usize),
            Some(IntrinsicDef::Value { op }) if !matches!(op, ValueOp::LoadLanes { .. })
                && !matches!(op, ValueOp::PowerVector { op } if op.reads_memory())
        )
    }

    // The worklist.

    fn enqueue(&mut self, id: ValueId) {
        if !std::mem::replace(&mut self.queued[id as usize], true) {
            self.queue.push_back(id);
        }
    }

    /// Queue everything that reads `v` or a value `v` stands for.
    fn requeue_users(&mut self, v: ValueId) {
        let mut found = std::mem::take(&mut self.found_users);
        found.clear();
        let mut member = v;
        let mut members = 0u64;
        loop {
            members += 1;
            if (member as usize) + 1 < self.user_offsets.len() {
                let range = self.user_offsets[member as usize] as usize
                    ..self.user_offsets[member as usize + 1] as usize;
                found.extend_from_slice(&self.users[range]);
            }
            if let Some(extra) = self.extra_users.get(&member) {
                found.extend_from_slice(extra);
            }
            member = self.ring[member as usize];
            if member == v {
                break;
            }
        }
        if self.spend(found.len() as u64 + members) {
            for &user in &found {
                if self.forward[user as usize] == user && self.block_of[user as usize] != NONE {
                    self.enqueue(user);
                }
            }
        }
        self.found_users = found;
    }

    fn note_fired(&mut self, rule: RuleId) {
        if let Some(count) = self.stats.fired.get_mut(usize::from(rule)) {
            *count += 1;
        }
    }

    /// Replace `v` by `target` everywhere. With `merge`, the two are equal
    /// computations and `target` takes over the instructions `v` cites.
    fn forward_to(&mut self, v: ValueId, target: ValueId, rule: RuleId, merge: bool) -> bool {
        let target = self.find(target);
        if target == v || self.forward[v as usize] != v {
            return false;
        }
        self.requeue_users(v);
        self.forward[v as usize] = target;
        self.ring.swap(v as usize, target as usize);
        let origin = self.function.values[v as usize].origin;
        if merge {
            let basis = self.function.values[v as usize].basis;
            let kept = &mut self.function.values[target as usize];
            kept.origin = self.function.origins.union(kept.origin, origin);
            kept.basis = kept.basis.weakest(basis);
            self.stats.merged += 1;
        } else {
            // A phi cites an instruction only to have a position.
            if !matches!(self.function.values[v as usize].op, Op::Phi { .. }) {
                for &instruction in self.function.origins.members(origin) {
                    if let Some(forwarded) = self.records.forwarded.get_mut(instruction as usize) {
                        *forwarded = true;
                    }
                }
            }
            self.stats.forwards += 1;
        }
        self.note_fired(rule);
        true
    }

    /// Give `v` a new operation that consumed the recorded values.
    fn rewrite(&mut self, v: ValueId, mut op: Op, rule: RuleId) {
        let forward = &mut self.forward;
        op.map_operands(|operand| find_in(forward, operand));
        let value = &self.function.values[v as usize];
        let (mut origin, mut basis) = (value.origin, value.basis);
        for &consumed in &self.consumed {
            let consumed = &self.function.values[consumed as usize];
            origin = self.function.origins.union(origin, consumed.origin);
            basis = basis.weakest(consumed.basis);
        }
        if matches!(op, Op::Unknown { .. }) {
            basis = Basis::Unknown;
        }
        op.for_each_operand(|operand| self.extra_users.entry(operand).or_default().push(v));
        for &created in &self.created {
            let created = &mut self.function.values[created as usize];
            created.origin = origin;
            created.rule = Some(rule);
        }
        self.created.clear();
        let value = &mut self.function.values[v as usize];
        value.op = op;
        value.origin = origin;
        value.basis = basis;
        value.rule = Some(rule);
        self.rewrites[v as usize] += 1;
        self.stats.rewrites += 1;
        self.note_fired(rule);
        self.requeue_users(v);
    }

    /// Values a rule made before it gave up, or before it forwarded, stay
    /// where they were placed and cite the value they were made for.
    fn adopt_created(&mut self, v: ValueId, rule: RuleId) {
        if self.created.is_empty() {
            return;
        }
        let origin = self.function.values[v as usize].origin;
        for &created in &self.created {
            let created = &mut self.function.values[created as usize];
            created.origin = origin;
            created.rule = Some(rule);
        }
        self.created.clear();
    }

    fn resolve_operands(&mut self, v: ValueId) {
        let forward = &mut self.forward;
        self.function.values[v as usize]
            .op
            .map_operands(|operand| find_in(forward, operand));
    }

    fn process(&mut self, v: ValueId) {
        loop {
            if self.forward[v as usize] != v || self.limit.is_some() {
                return;
            }
            self.resolve_operands(v);
            let op = &self.function.values[v as usize].op;
            if op.is_leaf() {
                return;
            }
            let Some(kind) = rules::kind_of(op) else {
                break;
            };
            if self.rewrites[v as usize] >= MAX_REWRITES_PER_VALUE {
                break;
            }
            let mut fired = false;
            for index in 0..self.by_kind[kind_index(kind)].len() {
                let rule = self.by_kind[kind_index(kind)][index];
                if !self.spend(1) {
                    return;
                }
                self.current = v;
                self.consumed.clear();
                self.created.clear();
                match (rule.apply)(self, v) {
                    None => self.adopt_created(v, rule.id),
                    Some(Action::Forward(target)) => {
                        self.adopt_created(v, rule.id);
                        if self.forward_to(v, target, rule.id, false) {
                            return;
                        }
                    }
                    Some(Action::Rewrite(op)) => {
                        self.rewrite(v, op, rule.id);
                        fired = true;
                        break;
                    }
                }
            }
            if !fired {
                break;
            }
        }
        if self.limit.is_none() {
            self.number(v);
        }
    }

    /// Phis that only hand one outside value around among themselves equal
    /// that value. Tarjan's algorithm over the phis finds the groups, each
    /// after the groups it reads from.
    fn collapse_phi_cycles(&mut self) {
        let count = self.function.values.len();
        let mut index = vec![NONE; count];
        let mut low = vec![0u32; count];
        let mut on_stack = vec![false; count];
        let mut stack: Vec<ValueId> = Vec::new();
        let mut clock = 0u32;
        let phis: Vec<ValueId> = self
            .function
            .blocks
            .iter()
            .flat_map(|block| block.phis.iter().copied())
            .collect();
        // Empty again after each root: one list serves them all.
        let mut frames: Vec<(ValueId, smallvec::SmallVec<[ValueId; 4]>, usize)> = Vec::new();
        let mut members: smallvec::SmallVec<[ValueId; 4]> = smallvec::SmallVec::new();
        for root in phis {
            if index[root as usize] != NONE {
                continue;
            }
            let Some(inputs) = self.phi_inputs(root) else {
                continue;
            };
            index[root as usize] = clock;
            low[root as usize] = clock;
            clock += 1;
            stack.push(root);
            on_stack[root as usize] = true;
            frames.push((root, inputs, 0));
            while let Some((node, inputs, position)) = frames.last_mut() {
                let node = *node;
                if !self.spend(1) {
                    return;
                }
                if let Some(&input) = inputs.get(*position) {
                    *position += 1;
                    let is_phi = self.forward[input as usize] == input
                        && matches!(self.function.values[input as usize].op, Op::Phi { .. });
                    if !is_phi {
                        continue;
                    }
                    if index[input as usize] == NONE {
                        let Some(inputs) = self.phi_inputs(input) else {
                            continue;
                        };
                        index[input as usize] = clock;
                        low[input as usize] = clock;
                        clock += 1;
                        stack.push(input);
                        on_stack[input as usize] = true;
                        frames.push((input, inputs, 0));
                    } else if on_stack[input as usize] {
                        low[node as usize] = low[node as usize].min(index[input as usize]);
                    }
                    continue;
                }
                frames.pop();
                if let Some((parent, _, _)) = frames.last() {
                    low[*parent as usize] = low[*parent as usize].min(low[node as usize]);
                }
                if low[node as usize] != index[node as usize] {
                    continue;
                }
                members.clear();
                while let Some(member) = stack.pop() {
                    on_stack[member as usize] = false;
                    members.push(member);
                    if member == node {
                        break;
                    }
                }
                self.collapse_group(&members);
            }
        }
    }

    fn collapse_group(&mut self, members: &[ValueId]) {
        let mut outside = None;
        // Most groups are one phi: a set only for the larger ones.
        let group: IdSet<ValueId> = if members.len() > 8 {
            members.iter().copied().collect()
        } else {
            IdSet::default()
        };
        let in_group = |input: &ValueId| {
            if members.len() > 8 {
                group.contains(input)
            } else {
                members.contains(input)
            }
        };
        for &member in members {
            let Some(inputs) = self.phi_inputs(member) else {
                return;
            };
            for input in inputs {
                if in_group(&input) {
                    continue;
                }
                match outside {
                    None => outside = Some(input),
                    Some(known) if self.same(known, input) => {}
                    Some(_) => return,
                }
            }
            if !self.spend(4) {
                return;
            }
        }
        let Some(outside) = outside else {
            return;
        };
        let rule = if members.len() == 1 {
            rules::PHI_TRIVIAL
        } else {
            rules::PHI_CYCLE
        };
        for &member in members {
            self.forward_to(member, outside, rule, false);
        }
    }

    fn run(&mut self) {
        self.collapse_phi_cycles();
        let order: Vec<ValueId> = self
            .function
            .blocks
            .iter()
            .flat_map(|block| block.phis.iter().chain(&block.body).copied())
            .collect();
        for id in order {
            self.enqueue(id);
        }
        while let Some(id) = self.queue.pop_front() {
            self.queued[id as usize] = false;
            if !self.spend(1) {
                break;
            }
            self.process(id);
            if self.limit.is_some() {
                break;
            }
        }
    }

    /// Write the replacements into every operand and rebuild the block
    /// lists from the order the pass maintained. This runs whether or not
    /// the worklist finished: every replacement made so far is an equality.
    fn finish(mut self) -> (Budget, Option<Stage>) {
        let count = self.function.values.len();
        for id in 0..count {
            self.resolve_operands(id as ValueId);
        }
        for block in 0..self.function.blocks.len() {
            let forward = &mut self.forward;
            self.function.blocks[block]
                .term
                .map_operands(|operand| find_in(forward, operand));
            // Counted first, so each list is made once at its size.
            let (mut phi_count, mut body_count) = (0, 0);
            let mut id = self.head[block];
            while id != NONE {
                let op = &self.function.values[id as usize].op;
                if self.forward[id as usize] == id && !op.is_leaf() {
                    if matches!(op, Op::Phi { .. }) {
                        phi_count += 1;
                    } else {
                        body_count += 1;
                    }
                }
                id = self.next[id as usize];
            }
            let mut phis = Vec::with_capacity(phi_count);
            let mut body = Vec::with_capacity(body_count);
            let mut id = self.head[block];
            while id != NONE {
                let op = &self.function.values[id as usize].op;
                if self.forward[id as usize] == id && !op.is_leaf() {
                    if matches!(op, Op::Phi { .. }) {
                        phis.push(id);
                    } else {
                        body.push(id);
                    }
                }
                id = self.next[id as usize];
            }
            self.function.blocks[block].phis = phis;
            self.function.blocks[block].body = body;
        }
        (self.budget, self.limit)
    }
}

fn flag_rule_index(rule: FlagRule) -> u8 {
    rule as u8
}

fn placed(function: &Function) -> usize {
    function
        .blocks
        .iter()
        .map(|block| block.phis.len() + block.body.len())
        .sum()
}

fn records_of(function: &Function) -> Records {
    let count = function.insns.len();
    let mut records = Records {
        cited: vec![false; count],
        forwarded: vec![false; count],
        control: vec![false; count],
    };
    for value in &function.values {
        // A phi cites an instruction only to have a position.
        if matches!(value.op, Op::Phi { .. }) {
            continue;
        }
        for &instruction in function.origins.members(value.origin) {
            if let Some(cited) = records.cited.get_mut(instruction as usize) {
                *cited = true;
            }
        }
    }
    for block in &function.blocks {
        let reads_values = matches!(
            block.term,
            Terminator::Branch { .. }
                | Terminator::Switch { .. }
                | Terminator::Return { .. }
                | Terminator::TailCall { .. }
                | Terminator::IndirectJump { .. }
        );
        if reads_values && block.insn_count > 0 {
            let last = (block.first_insn + block.insn_count - 1) as usize;
            if let Some(control) = records.control.get_mut(last) {
                *control = true;
            }
        }
    }
    records
}

/// Simplify a function in place.
pub fn run(function: &mut Function, options: &Options) -> Stats {
    let mut stats = Stats {
        values_before: function.values.len(),
        placed_before: placed(function),
        fired: vec![0; RULE_ID_LIMIT],
        ..Stats::default()
    };
    // Construction grows the arena by doubling, so a large one can enter
    // the passes with nearly as much unused room as it has values. The
    // passes add about a tenth: room for a quarter is kept and the rest is
    // given back here, where nothing has to move.
    let count = function.values.len();
    if count >= LARGE_ARENA {
        function.values.shrink_to(count + count / 4);
    }
    let mut records = records_of(function);
    let mut budget = Budget::new(options.work_budget);
    let mut limit = None;
    for _ in 0..MAX_FIXPOINT_ROUNDS {
        stats.rounds += 1;
        match Cx::new(function, options, budget, &mut records, &mut stats) {
            Ok(mut cx) => {
                cx.run();
                let (rest, stopped) = cx.finish();
                budget = rest;
                if stopped.is_some() {
                    limit = stopped;
                    break;
                }
            }
            Err((rest, LimitHit { stage })) => {
                budget = rest;
                limit = Some(stage);
                break;
            }
        }
        if !options.constants {
            break;
        }
        // The rules run first: constant propagation reads comparisons, and
        // most conditions are comparisons only once the rules have turned
        // them into one. Another round is worth it only when propagation
        // changed something for the rules to work on.
        match sccp::run(function, &mut budget) {
            Ok(outcome) => {
                stats.constants += outcome.constants;
                stats.folded_branches += outcome.folded_branches;
                stats.removed_blocks += outcome.removed_blocks;
                if let Some(count) = stats.fired.get_mut(usize::from(rules::SCCP_CONSTANT)) {
                    *count += outcome.constants;
                }
                if !outcome.changed() {
                    break;
                }
            }
            Err(LimitHit { stage }) => {
                limit = Some(stage);
                break;
            }
        }
    }
    // Dead-code elimination also removes the values the passes above
    // replaced, so it always runs; it is linear and needs no budget.
    let swept = dce::run(function, &records);
    stats.dead_values = swept.removed_values;
    stats.eliminated_dead = swept.eliminated_dead;
    stats.eliminated_forwarded = swept.eliminated_forwarded;
    stats.eliminated_never_executed = swept.never_executed;
    if let Some(stage) = limit {
        if function.issues.len() < MAX_ISSUES {
            function.issues.push(Issue {
                kind: IssueKind::SimplifyLimit,
                address: None,
            });
            function
                .issues
                .sort_by_key(|issue| (issue.kind, issue.address));
        } else {
            function.omitted_issues += 1;
        }
        stats.limit = Some(stage);
    }
    function.recount();
    let partial = !function.issues.is_empty()
        || function.unknown_count() > 0
        || function.blocks.iter().any(|block| {
            matches!(
                block.term,
                Terminator::Unrecovered { .. } | Terminator::IndirectJump { .. }
            )
        });
    if matches!(function.status, Status::Complete | Status::Partial) {
        function.status = if partial {
            Status::Partial
        } else {
            Status::Complete
        };
    }
    stats.values_after = function.values.len();
    stats.placed_after = placed(function);
    stats.work = options.work_budget - budget.remaining();
    stats
}

#[cfg(test)]
#[path = "simplify_tests.rs"]
mod tests;

#[cfg(test)]
#[test]
fn binary_probe_matches_shallow_alias_compression() {
    use crate::decompile::rules::tests::Sketch;

    let mut sketch = Sketch::new();
    let first = sketch.int(64);
    let second = sketch.int(64);
    let third = sketch.int(64);
    let representative = sketch.int(64);
    let add = sketch.bin(BinaryOp::Add, first, second, 64);
    let unary = sketch.op(Op::Not(first), 64);
    let alias = sketch.int(64);
    sketch.returns(0, &[add, unary]);
    let mut function = sketch.finish();
    let mut stats = Stats::default();
    let mut records = Records::default();
    let options = Options::default();
    let mut cx = Cx::new(
        &mut function,
        &options,
        Budget::new(WORK_BUDGET),
        &mut records,
        &mut stats,
    )
    .unwrap();
    cx.forward[first as usize] = second;
    cx.forward[second as usize] = third;
    cx.forward[third as usize] = representative;
    cx.forward[alias as usize] = add;
    let original_links = cx.forward.clone();
    for probe in [alias, unary] {
        cx.forward.clone_from(&original_links);
        let expected = match cx.op(probe) {
            Op::Bin(op, a, b) => Some((op, a, b)),
            _ => None,
        };
        let expected_links = cx.forward.clone();
        cx.forward.clone_from(&original_links);
        assert_eq!(cx.bin(probe), expected);
        assert_eq!(cx.forward, expected_links);
    }
}

#[cfg(test)]
mod table_size_tests {
    use super::*;

    /// The tables keyed by what the analysed binary shapes (expressions,
    /// operand lists, constants) use a randomly seeded keyed hasher: a
    /// crafted function cannot aim their keys at one bucket.
    #[test]
    fn input_shaped_tables_keep_a_randomly_seeded_hasher() {
        use super::super::id_hash::randomly_keyed_map as randomly_keyed;
        fn check(cx: &Cx<'_>) {
            randomly_keyed(&cx.table);
            randomly_keyed(&cx.arg_lists);
            randomly_keyed(&cx.constants);
        }
        let _: fn(&Cx<'_>) = check;
    }

    #[test]
    fn equal_expression_entries_stay_small() {
        // 56 bytes before the operand lists were interned and the candidate
        // lists moved out of line; the table of a large function is
        // tens of thousands of these.
        let entry = std::mem::size_of::<(Key, Slot)>();
        assert!(
            entry <= 36,
            "an equal-expression entry grew to {entry} bytes"
        );
    }
}
