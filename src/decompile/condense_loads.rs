//! Loads printed at each reader instead of through a variable.
//!
//! `uint32_t v1 = *(uint32_t*)(rcx + 8); if (v1 == 0x5c || v1 == 0x2f)`
//! prints as `if (*(uint32_t*)(rcx + 8) == 0x5c || *(uint32_t*)(rcx + 8) ==
//! 0x2f)` when reading the memory again at each reader gives the value the
//! load gave: on every path from the load to each reader nothing writes
//! memory, and the address is computed from values that cannot change in
//! between. The text then evaluates the load more than once; a load has no
//! effect but its value (the IR models no faulting or device memory), so
//! the result is the same. A load with a single reader in another block is
//! printed at that reader under the same conditions: it is then read once,
//! later than the variable would have been assigned.
//!
//! What may stand between is decided on the HIR, where every store, call
//! and effect that may write memory is a value of its block. The memory
//! state is followed through blocks with one predecessor; a block with
//! several predecessors and no memory join starts a state of its own, so a
//! load is reread there only when it is in that block itself. A reader is
//! where the text evaluates the read: the statement that reads the load,
//! the terminator of the block for a branch, return or switch, the end of
//! the predecessor for a join's input. A folded tree that reads the load is
//! written out before the next memory write (`emit`), so it reads where it
//! is defined or earlier.
//!
//! The address is a constant, an entry value, a variable assigned once
//! that dominates the load, or a small expression of those: a variable
//! assigned on several paths is not reread. A value printed at each reader
//! already (a width conversion, `inline_conversions`) is not stacked on top
//! of a reread load: its readers are not the load's. A load is not printed
//! inside the address of another load (`*(uint64_t*)(*(uint64_t*)v + 8)`)
//! unless its own address is a constant, where it reads like a global
//! variable's name.
//!
//! The read half of one instruction that reads and writes the same memory
//! (`lock cmpxchg [m]`, CAS, `lock add [m]`, XCHG with memory) is not
//! reread: its load and a store to the same address cite one instruction.
//! The single-thread lowering already gives that instruction one read;
//! printing two would present one access of a word that other threads may
//! write as two independent reads, which ordinary memory alone permits.
//!
//! `eval::run_tree` evaluates a reread load where the text reads it and
//! fails the run if the memory it reads is not the memory the load read.
//!
//! Under the readable-declarations layer (`aliasing` given) a plain store
//! between the load and a reader no longer stops it when the store provably
//! writes none of the bytes the load reads (`condense_alias`): both
//! addresses one base plus constants whose ranges do not overlap, or one
//! of them in the function's own unescaped frame and the other not relative
//! to the stack pointer. A call, any other memory effect and either half of
//! a read-modify-write instruction still stop it.
//!
//! Under the loads-read-once layer (`read_once`, issue #46) a load with
//! more than one reader is not read again at each of them when one reader
//! is a folded tree that `emit` writes out to a temporary: its own reader
//! comes after a memory write that may write the loaded bytes, so the tree
//! is assigned before that write. The text would then hold the load's
//! value in a variable and still read memory again at the other readers
//! (`uint64_t v1 = r8->field_4; rdx[1] = r8->field_4; return v1;` for one
//! `mov eax, [r8+4]`). The load keeps its variable and every reader reads
//! it (`uint32_t v1 = r8->field_4; rdx[1] = v1; return v1;`).

use super::id_hash::{InputMap, InputSet};

use super::calls::CallTable;
use super::condense_alias::Aliasing;
use super::emit::{
    Kind, VarInfo, printed_operands_with_r5900, r5900_upper_observed_map, terminator_operands,
    writes_memory,
};
use super::hir::{Class, Function, Op, Target, Terminator, ValueId};
use super::limits::{Budget, LimitHit};
use super::switch::Switches;
use crate::ir::BinaryOp;

/// Readers a reread load may have.
const MAX_READERS: usize = 3;
/// Nodes of the address expression printed at each reader.
const MAX_ADDRESS_NODES: u32 = 4;
/// Candidate loads considered in one function.
const MAX_CANDIDATES: usize = 4_096;

const NONE: u32 = u32::MAX;

/// Mark loads to be printed at each reader. A load becomes `Kind::Trivial`
/// with no variable; parts of its address that were folded become
/// `Kind::Trivial` too.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rematerialize(
    function: &Function,
    calls: &CallTable,
    switches: &Switches,
    kind: &mut [Kind],
    var_of: &mut [u32],
    vars: &[VarInfo],
    aliasing: Option<&Aliasing>,
    read_once: bool,
    budget: &mut Budget,
) -> Result<(), LimitHit> {
    let count = function.values.len();
    // Each store's address with each instruction it cites: a load that
    // shares both is the read half of a read-modify-write instruction.
    // Pairs the input chooses: a randomly seeded keyed hasher (`id_hash`).
    let mut stored: InputSet<(ValueId, u32)> = InputSet::default();
    for block in &function.blocks {
        budget.spend(1 + block.body.len() as u64)?;
        for &id in &block.body {
            let value = function.value(id);
            if let Op::Store { addr, .. } = value.op {
                for &insn in function.origins.members(value.origin) {
                    stored.insert((addr, insn));
                }
            }
        }
    }
    // Values used as the address of a load or store.
    let mut address = vec![false; count];
    for block in &function.blocks {
        for &id in &block.body {
            if let Op::Load { addr, .. } | Op::Store { addr, .. } = function.value(id).op {
                address[addr as usize] = true;
            }
        }
    }
    // Candidates: loads with a variable of their own, assigned only there.
    let mut number = vec![NONE; count];
    let mut candidates: Vec<ValueId> = Vec::new();
    for block in &function.blocks {
        for &id in &block.body {
            let slot = id as usize;
            let value = function.value(id);
            let Op::Load { addr, .. } = value.op else {
                continue;
            };
            if kind[slot] != Kind::Var
                || !matches!(value.bits, 8 | 16 | 32 | 64)
                || value.class != Class::Int
                || function
                    .origins
                    .members(value.origin)
                    .iter()
                    .any(|&insn| stored.contains(&(addr, insn)))
            {
                continue;
            }
            let var = var_of[slot];
            if var == NONE || vars.get(var as usize).is_none_or(|info| info.web) {
                continue;
            }
            if candidates.len() >= MAX_CANDIDATES {
                break;
            }
            number[slot] = candidates.len() as u32;
            candidates.push(id);
        }
    }
    if candidates.is_empty() {
        return Ok(());
    }

    // The memory state before each body value and at each block's end.
    let blocks = function.blocks.len();
    let mut state_in = vec![0u64; blocks];
    let mut state_out = vec![0u64; blocks];
    let mut state_at = vec![0u64; count];
    // The writer that made each state from the one before it (states a
    // block with several predecessors starts have none).
    let mut made_by: InputMap<u64, (ValueId, u64)> = InputMap::default();
    let mut fresh = 1u64;
    for (index, block) in function.blocks.iter().enumerate() {
        budget.spend(1 + block.body.len() as u64)?;
        let joined = block
            .phis
            .iter()
            .find(|&&phi| function.value(phi).class == Class::Mem);
        let mut state = match (joined, block.preds.as_slice()) {
            (None, [pred]) if (*pred as usize) < index => state_out[*pred as usize],
            _ => {
                fresh += 1;
                fresh
            }
        };
        state_in[index] = state;
        for &id in &block.body {
            state_at[id as usize] = state;
            if writes_memory(function, id) || function.value(id).class == Class::Mem {
                fresh += 1;
                if aliasing.is_some() || read_once {
                    made_by.insert(fresh, (id, state));
                }
                state = fresh;
            }
        }
        state_out[index] = state;
    }

    // Each candidate's readers, as memory states; `None` once a reader
    // disqualifies it. A load read inside the brackets of a call is reread
    // only when its address is a name or a name plus a constant, so that
    // the call stays easy to read; one read as the target of a call
    // through a pointer, or by a value that is itself printed at each of
    // its readers, is not reread.
    let mut readers: Vec<Option<Vec<u64>>> = vec![Some(Vec::new()); candidates.len()];
    let mut flat_only = vec![false; candidates.len()];
    let mut once = read_once.then(|| ReadOnce::new(count, candidates.len()));
    // The loads-read-once layer's name for the end of a block, where its
    // terminator and the copies into the joins after it read their values:
    // above every value's id.
    let end_of = |block: u32| NONE - 1 - block;
    let mut operands = Vec::new();
    let note = |operand: ValueId,
                state: u64,
                access: Access,
                readers: &mut [Option<Vec<u64>>],
                flat_only: &mut [bool]| {
        let candidate = number.get(operand as usize).copied().unwrap_or(NONE);
        if candidate == NONE {
            return;
        }
        let entry = &mut readers[candidate as usize];
        match access {
            Access::Denied => *entry = None,
            Access::Flat => flat_only[candidate as usize] = true,
            Access::Any => {}
        }
        if let Some(list) = entry {
            list.push(state);
            if list.len() > MAX_READERS {
                *entry = None;
            }
        }
    };
    let (_, upper_observed) = r5900_upper_observed_map(function);
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in block.phis.iter().chain(&block.body) {
            budget.spend(1)?;
            let reader_kind = kind[id as usize];
            match reader_kind {
                Kind::Skip | Kind::Leaf | Kind::Mem => continue,
                Kind::Phi => {
                    if let Op::Phi { inputs, .. } = &function.value(id).op {
                        for &(pred, input) in inputs.iter() {
                            let state = state_out.get(pred as usize).copied().unwrap_or(0);
                            note(input, state, Access::Any, &mut readers, &mut flat_only);
                            if let Some(once) = &mut once {
                                // Copied into the join at the end of `pred`.
                                once.read(&number, kind, input, id, end_of(pred));
                            }
                        }
                    }
                    continue;
                }
                _ => {}
            }
            printed_operands_with_r5900(function, calls, &upper_observed, id, &mut operands);
            let state = state_at[id as usize];
            let (pointer, hides_arguments) = match &function.value(id).op {
                Op::Call(site) => (
                    match site.target {
                        Target::Indirect { value } => Some(value),
                        Target::Direct { .. } => None,
                    },
                    calls.of_value(id).is_some_and(|call| call.hide_arguments),
                ),
                _ => (None, false),
            };
            for &operand in &operands {
                // A load of a constant address reads like a global
                // variable's name, `*(uint64_t*)0x6b098`.
                let global = matches!(
                    function.value(operand).op,
                    Op::Load { addr, .. } if matches!(function.value(addr).op, Op::Const(_))
                );
                let access = if hides_arguments
                    || reader_kind == Kind::Trivial
                    || pointer == Some(operand)
                {
                    Access::Denied
                } else if reader_kind == Kind::Fold
                    && !global
                    && match function.value(id).op {
                        Op::Load { .. } => true,
                        Op::Bin(BinaryOp::Add | BinaryOp::Subtract, ..) => address[id as usize],
                        _ => false,
                    }
                {
                    // An address computed from the load, printed where its
                    // own load is: `*(uint64_t*)(*(uint64_t*)v + 8)` nests
                    // brackets wherever it lands, a call's included.
                    Access::Denied
                } else if matches!(function.value(id).op, Op::Call(_) | Op::Intrinsic { .. }) {
                    Access::Flat
                } else {
                    Access::Any
                };
                note(operand, state, access, &mut readers, &mut flat_only);
                if let Some(once) = &mut once {
                    once.read(&number, kind, operand, id, id);
                }
            }
        }
        match switches.get(&(index as u32)) {
            Some(switch) => {
                operands.clear();
                operands.push(switch.sel);
            }
            None => terminator_operands(function, calls, index as u32, &mut operands),
        }
        let (pointer, hides_arguments) = match &block.term {
            Terminator::TailCall { site, .. } => (
                match site.target {
                    Target::Indirect { value } => Some(value),
                    Target::Direct { .. } => None,
                },
                calls
                    .of_block(index as u32)
                    .is_some_and(|call| call.hide_arguments),
            ),
            _ => (None, false),
        };
        for &operand in &operands {
            let access = match block.term {
                Terminator::IndirectJump { .. } => Access::Denied,
                Terminator::TailCall { .. } if hides_arguments || pointer == Some(operand) => {
                    Access::Denied
                }
                Terminator::TailCall { .. } => Access::Flat,
                _ => Access::Any,
            };
            note(
                operand,
                state_out[index],
                access,
                &mut readers,
                &mut flat_only,
            );
            if let Some(once) = &mut once {
                let end = end_of(index as u32);
                once.read(&number, kind, operand, end, end);
            }
        }
    }

    for (candidate, &id) in candidates.iter().enumerate() {
        let Some(list) = &readers[candidate] else {
            continue;
        };
        let own = state_at[id as usize];
        // One reader in another block reads it there once: the variable
        // only carried it across the block boundary. Under the
        // readable-declarations layer the memory a reader sees may differ
        // by stores that miss the load.
        let unchanged = |state: u64| {
            if state == own {
                return true;
            }
            let Some(aliasing) = aliasing else {
                return false;
            };
            let mut at = state;
            while at != own {
                let Some(&(writer, before)) = made_by.get(&at) else {
                    return false;
                };
                if before >= at || !aliasing.store_misses_load_declared(function, writer, id) {
                    return false;
                }
                at = before;
            }
            true
        };
        if list.is_empty() || !list.iter().all(|&state| unchanged(state)) {
            continue;
        }
        let Op::Load { addr, .. } = function.value(id).op else {
            continue;
        };
        if flat_only[candidate] && !flat(function, kind, var_of, vars, addr) {
            continue;
        }
        let mut parts = Vec::new();
        if !fixed(function, kind, var_of, vars, addr, &mut parts, 0)
            .is_some_and(|size| size <= MAX_ADDRESS_NODES)
        {
            continue;
        }
        // The loads-read-once layer: a reader written out to a temporary
        // would hold the value while the other readers read memory again.
        if let Some(once) = &once
            && once.readers[candidate].1 > 1
            && once.folded[candidate].iter().any(|&reader| {
                once.written_out(
                    function, kind, &state_at, &state_out, &made_by, aliasing, reader, id,
                )
            })
        {
            continue;
        }
        for part in parts {
            kind[part as usize] = Kind::Trivial;
            var_of[part as usize] = NONE;
        }
        kind[id as usize] = Kind::Trivial;
        var_of[id as usize] = NONE;
    }
    Ok(())
}

/// Folded trees nested in one another that `ReadOnce::written_out`
/// follows to the statement that prints them.
const MAX_FOLD_CHAIN: usize = 64;

/// What the loads-read-once layer needs of the readers: where each folded
/// tree is read, and each candidate's readers.
struct ReadOnce {
    /// Where each folded value is read: the value whose statement or tree
    /// reads it, or the end of a block (`NONE - 1 - block`) for a
    /// terminator or a copy into a join; `NONE` where nothing reads it.
    read_by: Vec<u32>,
    /// Each candidate's last reader and how many distinct readers it has.
    readers: Vec<(u32, u32)>,
    /// Each candidate's readers that are folded trees.
    folded: Vec<Vec<ValueId>>,
}

impl ReadOnce {
    fn new(values: usize, candidates: usize) -> Self {
        Self {
            read_by: vec![NONE; values],
            readers: vec![(NONE, 0); candidates],
            folded: vec![Vec::new(); candidates],
        }
    }

    /// `reader` (a value, or the end of a block) reads `operand` at
    /// `place`: the reader itself, or for a copy into a join the end of
    /// the block it is copied at.
    fn read(&mut self, number: &[u32], kind: &[Kind], operand: ValueId, reader: u32, place: u32) {
        if kind.get(operand as usize) == Some(&Kind::Fold) {
            self.read_by[operand as usize] = place;
        }
        let candidate = number.get(operand as usize).copied().unwrap_or(NONE);
        if candidate == NONE {
            return;
        }
        let entry = &mut self.readers[candidate as usize];
        if entry.0 == reader {
            return;
        }
        *entry = (reader, entry.1 + 1);
        if kind.get(reader as usize) == Some(&Kind::Fold) {
            self.folded[candidate as usize].push(reader);
        }
    }

    /// Whether `emit` writes the folded tree `reader` of `load` out to a
    /// temporary: a memory write that may write the loaded bytes comes
    /// between the tree and the statement that prints it, and `emit`
    /// assigns every pending tree that reads those bytes before such a
    /// write (`emit::clobbered`). Where the statement is not found the
    /// tree is taken to be written out.
    #[allow(clippy::too_many_arguments)]
    fn written_out(
        &self,
        function: &Function,
        kind: &[Kind],
        state_at: &[u64],
        state_out: &[u64],
        made_by: &InputMap<u64, (ValueId, u64)>,
        aliasing: Option<&Aliasing>,
        reader: ValueId,
        load: ValueId,
    ) -> bool {
        // The memory state where the statement that prints the tree runs.
        let mut at = reader;
        let mut printed = None;
        for _ in 0..MAX_FOLD_CHAIN {
            let by = self.read_by[at as usize];
            if by == NONE {
                break;
            }
            if by as usize >= kind.len() {
                printed = state_out.get((NONE - 1 - by) as usize).copied();
                break;
            }
            if kind[by as usize] != Kind::Fold {
                printed = Some(state_at[by as usize]);
                break;
            }
            at = by;
        }
        let Some(mut state) = printed else {
            return true;
        };
        let start = state_at[reader as usize];
        while state != start {
            let Some(&(writer, before)) = made_by.get(&state) else {
                return true;
            };
            if before >= state {
                return true;
            }
            let misses = || {
                aliasing.is_some_and(|aliasing| aliasing.store_misses_load(function, writer, load))
            };
            let clobbers = match kind[writer as usize] {
                Kind::HiddenSave => !misses(),
                Kind::Effect if writes_memory(function, writer) => {
                    !matches!(function.value(writer).op, Op::Store { .. }) || !misses()
                }
                _ => false,
            };
            if clobbers {
                return true;
            }
            state = before;
        }
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    Any,
    /// Inside a call's brackets.
    Flat,
    Denied,
}

/// Whether an address prints as a name, or a name plus or minus a constant.
fn flat(
    function: &Function,
    kind: &[Kind],
    var_of: &[u32],
    vars: &[VarInfo],
    addr: ValueId,
) -> bool {
    let name = |id: ValueId| match kind.get(id as usize) {
        Some(Kind::Leaf) => true,
        Some(Kind::Var | Kind::Bound) => var_of.get(id as usize).is_some_and(|&var| {
            var != NONE && vars.get(var as usize).is_some_and(|info| !info.web)
        }),
        _ => false,
    };
    if name(addr) {
        return true;
    }
    match function.value(addr).op {
        Op::Bin(BinaryOp::Add | BinaryOp::Subtract, a, b) => {
            let constant = |id: ValueId| matches!(function.value(id).op, Op::Const(_));
            (name(a) && constant(b)) || (constant(a) && name(b))
        }
        _ => false,
    }
}

/// Nodes of an address expression whose value is the same wherever its
/// load is read, with the folded parts that must print in place.
fn fixed(
    function: &Function,
    kind: &[Kind],
    var_of: &[u32],
    vars: &[VarInfo],
    id: ValueId,
    parts: &mut Vec<ValueId>,
    depth: u32,
) -> Option<u32> {
    if depth > MAX_ADDRESS_NODES {
        return None;
    }
    let slot = id as usize;
    match kind.get(slot)? {
        Kind::Leaf => Some(1),
        Kind::Var | Kind::Bound => {
            let var = *var_of.get(slot)?;
            (var != NONE && vars.get(var as usize).is_some_and(|info| !info.web)).then_some(1)
        }
        Kind::Trivial | Kind::Fold => {
            // A pure operation of fixed operands.
            let mut total = 1u32;
            let mut visit = |operand: ValueId| -> Option<()> {
                total += fixed(function, kind, var_of, vars, operand, parts, depth + 1)?;
                Some(())
            };
            match function.value(id).op {
                Op::Bin(_, a, b) => {
                    visit(a)?;
                    visit(b)?;
                }
                Op::Ext { v, .. } | Op::Extract { v, .. } | Op::Not(v) | Op::Neg(v) => visit(v)?,
                _ => return None,
            }
            if kind[slot] == Kind::Fold {
                parts.push(id);
            }
            Some(total)
        }
        _ => None,
    }
}
