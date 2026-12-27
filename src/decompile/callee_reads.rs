//! Which argument registers a function of the image reads before it writes
//! them: what call recovery may show at a call whose caller hands the
//! callee registers it never set itself (a wrapper that forwards its own
//! arguments, a tail jump).
//!
//! The answer is read from the callee's own instructions. The function at
//! the address is traversed and lifted as any other, and its pruned SSA
//! built without simplification. An argument register counts as read when
//! its entry value is an operand of something the body computes, stores,
//! compares or jumps through; a join of it counts when the join does. A
//! register the body only hands on to another function of the image (as
//! the same argument register of a call under the same convention, or
//! still in place at a direct tail jump) counts when that function reads
//! it, followed a bounded number of steps. Nothing else counts: a register
//! merely observed at a return, a register handed to an import, or a
//! register the body never mentions.
//!
//! All of it is a lower bound. A traversal or a build stopped by a limit
//! reports what it saw; a callee that cannot be analysed has no answer. A
//! register reported read is read on some path of the callee's own code,
//! so an argument shown from it is never one the callee ignores. Partial
//! register writes (`Insert`) carry the old value only when something
//! reads the merged value.

use std::collections::HashMap;
use std::fmt;
use std::mem::Discriminant;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use crate::analysis::Limits;
use crate::image::{Image, OwnedSnapshot};
use crate::ir::{BinaryOp, CallConvention, Effect};
use crate::ssa::Variable;

use super::calls::argument_registers;
use super::hir::{ArgLoc, Function, IssueKind, Op, Target, Terminator, ValueId};
use super::library_types::{BodyReturn, BodySignature};
use super::pair_results::{A64Callers, A64Taken, SecondResult};
use super::profile::ProfileId;
use super::return_uses::{CallerIndex, UnreadResult};
use super::ssa_build::{self, BuildOptions};

/// Bounds of one callee's traversal: wrappers and argument checks are
/// short, and a lower bound is all that is promised.
const LIMITS: Limits = Limits {
    max_instructions: 512,
    max_blocks: 64,
};
/// Construction work for one callee.
const WORK_BUDGET: u64 = 500_000;
/// Functions a chain of forwarding wrappers is followed through.
pub const MAX_DEPTH: usize = 3;
/// Function bodies one answer looks at, the queried one included: each
/// body may forward to many functions, so the depth alone does not bound
/// the work of one query.
pub const MAX_BODIES: usize = 64;
/// Answers one process keeps per image.
const MAX_CACHED: usize = 1 << 18;
/// Exported addresses one image's tables are read for
/// (`StoredReads::exported_entry`).
const MAX_EXPORTS: usize = 1 << 20;

/// What one function's body does with its argument registers, as masks
/// over [`argument_registers`] of the convention (bit `i` for the `i`th
/// register).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BodyReads {
    /// Registers whose entry value the body itself reads.
    pub direct: u32,
    /// Registers handed unchanged to another function of the image, by its
    /// address: the same register of a direct call under the convention,
    /// or the register still in place at a direct jump out of the body.
    pub forwarded: Vec<(u64, u32)>,
    /// The answer is exact, not only a lower bound: the traversal and the
    /// lift of the body were complete, no instruction is opaque, and no
    /// argument register's entry value reaches anything the reads do not
    /// follow (an indirect call, a call under another convention, another
    /// register of a call, or an exit the graph does not recover). Set by
    /// [`analyze`] only.
    pub exact: bool,
    /// The incoming stack parameter slots the body reads and never stores
    /// to, bit `i` for slot `i` (`stack_arguments::body_slots`), and those
    /// a direct tail jump made at the entry stack pointer hands on, by its
    /// destination. Only the call-boundaries layer reads them.
    pub stack: u32,
    pub stack_forwarded: Vec<(u64, u32)>,
    /// Slots covered only by the interior of a wide store. Bit 75
    /// excludes them from both the direct and forwarded masks.
    pub stack_store_interiors: u32,
    /// The maximum byte extent observed per incoming slot. Exactness
    /// depends on traversal and forwarding, decided when queried.
    pub stack_widths: super::stack_arguments::StackWidths,
    /// Under System V AMD64, the XMM argument registers (bit `i` for XMM
    /// `i`) whose entry value the body itself reads, a register only a
    /// scalar conversion's lane-preserving destination reads aside
    /// (`summary::only_lane_preserved`). Only the floats-and-saves layer
    /// reads them.
    pub floats: u8,
    /// The reads of the same body lifted under the Thumb coprocessor layer
    /// (semantic profile bit 85), when they differ: the lift before the
    /// layer reads a Thumb word of the coprocessor space as a
    /// shifted-register operation, so the fields above may name a register
    /// read or write the word does not make. They stay as they are for the
    /// callers of earlier profiles; a caller under the layer is answered
    /// from here ([`thumb_coprocessor_reads`]). Set by [`analyze`] only.
    pub thumb_coprocessors: Option<Box<BodyReads>>,
    /// Console conventions (32-bit PowerPC SysV, R5900 EABI64): a register
    /// handed unchanged to a direct call under the convention as another
    /// argument register (`mr r4, r3; bl f`): the callee's address, the
    /// register's bit here and the bit of the register it arrives in.
    pub moved: Vec<(u64, u32, u32)>,
    /// Whether the body was read whole: its graph was not cut by a limit
    /// and every instruction lifted exactly.
    pub whole: bool,
}

/// The answer of [`StoredReads::argument_reads`] for a 32-bit PowerPC
/// function read whole that neither reads nor hands on any argument
/// register: it takes no register argument at all, which a plain `0` (no
/// read seen, a lower bound) does not say.
pub const NO_ARGUMENTS: u32 = 1 << 31;

/// Console conventions: in the masks of [`BodyReads`], the bit of the first
/// floating-point argument register (`f1`, `$f12`). The integer registers
/// take the bits below.
const CONSOLE_FLOATS: u32 = 16;
/// The bit of the first vector argument register (Xbox 360).
pub(crate) const CONSOLE_VECTORS: u32 = 24;
const FLOAT_READS: u32 = 0xff << CONSOLE_FLOATS;
const INTEGER_READS: u32 = (1 << CONSOLE_FLOATS) - 1;

impl BodyReads {
    /// Keep the pre-bit-75 masks intact in the shared cache. A caller
    /// excludes the interior slots only when its own profile asks.
    pub(crate) fn stack_masks(
        &self,
        cover_stores: bool,
    ) -> (u32, impl Iterator<Item = (u64, u32)> + '_) {
        let incoming = if cover_stores {
            !self.stack_store_interiors
        } else {
            u32::MAX
        };
        (
            self.stack & incoming,
            self.stack_forwarded
                .iter()
                .map(move |&(destination, handed)| (destination, handed & incoming)),
        )
    }

    /// The registers the body reads, with each forwarded register counted
    /// when `reads` says its destination reads it.
    pub fn resolve(&self, mut reads: impl FnMut(u64) -> Option<u32>) -> u32 {
        let mut mask = self.direct;
        // Each destination is asked once.
        let mut answers: Vec<(u64, Option<u32>)> = Vec::new();
        let mut ask = |destination: u64| {
            if let Some(&(_, known)) = answers.iter().find(|(at, _)| *at == destination) {
                return known;
            }
            let answer = reads(destination);
            answers.push((destination, answer));
            answer
        };
        for &(destination, handed) in &self.forwarded {
            if handed & !mask == 0 {
                continue;
            }
            if let Some(read) = ask(destination) {
                mask |= handed & read;
            }
        }
        for &(destination, from, to) in &self.moved {
            if from & !mask == 0 {
                continue;
            }
            if ask(destination).is_some_and(|read| read & to != 0) {
                mask |= from;
            }
        }
        mask
    }
}

/// The argument registers of `convention` that a built (unsimplified)
/// function reads, and those it hands on. See the module documentation.
///
/// `tail_jumps` are the addresses of the jumps the graph names as jumps to
/// another function's start (`GraphSideInfo::tail_jumps`): only through
/// those is a register handed on. Any other exit of the blocks (an edge a
/// traversal limit cut) leads into the same function.
pub fn body_reads(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
) -> BodyReads {
    body_reads_keeping(function, convention, tail_jumps, &[])
}

/// [`body_reads`] of a function whose IR says that the registers `kept`
/// outlive some call (`callee_effects::keep_across_calls`).
fn body_reads_keeping(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
    kept: &[&str],
) -> BodyReads {
    let registers = argument_registers(convention);
    let var_of = |root: &str| {
        function.vars.iter().position(
            |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
        )
    };
    // Bit of each variable that is an argument register.
    let mut bit_of: HashMap<usize, u32> = HashMap::new();
    // Argument registers the body never names: they reach every exit as
    // they came.
    let mut unnamed = 0u32;
    for (index, root) in registers.iter().enumerate().take(32) {
        match var_of(root) {
            Some(var) => {
                bit_of.insert(var, 1 << index);
            }
            None => unnamed |= 1 << index,
        }
    }
    let console = matches!(
        convention,
        CallConvention::Ppc32Sysv | CallConvention::Xbox360 | CallConvention::R5900Eabi64
    );
    if console {
        let floats = ssa_build::console_float_arguments(convention, function.source_schema_version);
        let vectors = ssa_build::console_vector_arguments(convention);
        let floats = (CONSOLE_FLOATS..).zip(floats);
        for (bit, root) in floats.chain((CONSOLE_VECTORS..).zip(vectors)) {
            let bit = 1 << bit;
            match var_of(root) {
                Some(var) => {
                    bit_of.insert(var, bit);
                }
                None => unnamed |= bit,
            }
        }
    }
    let mut result = BodyReads::default();
    let count = function.values.len();
    // The 64-bit halves of each value something reads (`HALVES`, below):
    // all of them for a value an instruction reads. Only R5900 bodies
    // follow halves through slices; elsewhere any read reads all.
    let r5900 = convention == CallConvention::R5900Eabi64;
    let mut used = vec![0u8; count];
    let mut work: Vec<ValueId> = Vec::new();
    let mark_halves = |id: ValueId, halves: u8, used: &mut Vec<u8>, work: &mut Vec<ValueId>| {
        if let Some(slot) = used.get_mut(id as usize)
            && *slot | halves != *slot
        {
            *slot |= halves;
            work.push(id);
        }
    };
    let mark = |id: ValueId, used: &mut Vec<u8>, work: &mut Vec<ValueId>| {
        mark_halves(id, HALVES, used, work);
    };
    // The entry value of an argument register, when `id` is one.
    let entry_bit = |id: ValueId| -> u32 {
        match function.values.get(id as usize).map(|value| &value.op) {
            Some(Op::LiveIn(var)) => bit_of.get(&usize::from(*var)).copied().unwrap_or(0),
            _ => 0,
        }
    };
    let mut forwarded: Vec<(u64, u32)> = Vec::new();
    let forward = |destination: u64, bit: u32, forwarded: &mut Vec<(u64, u32)>| {
        if bit == 0 {
            return;
        }
        match forwarded
            .iter_mut()
            .find(|(known, _)| *known == destination)
        {
            Some((_, mask)) => *mask |= bit,
            None => forwarded.push((destination, bit)),
        }
    };
    // The argument a call or jump hands on in register `var`, when it is
    // that register's own entry value.
    let handed_bit = |var: usize, value: ValueId| -> u32 {
        let bit = bit_of.get(&var).copied().unwrap_or(0);
        if bit != 0 && entry_bit(value) == bit {
            bit
        } else {
            0
        }
    };
    let mut moved: Vec<(u64, u32, u32)> = Vec::new();
    // What a variadic PowerPC prologue stores is no evidence of a parameter.
    let power_area = if convention == CallConvention::Ppc32Sysv {
        power_variadic_area(function, var_of("ppc32_r1"), &entry_bit)
    } else if convention == CallConvention::Xbox360 {
        xbox_variadic_area(function, var_of("ppc_r1"), &entry_bit)
    } else {
        Default::default()
    };
    let mut operands: Vec<ValueId> = Vec::new();
    // Values the body only stores, decided below.
    let mut stored: Vec<ValueId> = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        for (at, &id) in block.body.iter().enumerate() {
            let Some(value) = function.values.get(id as usize) else {
                continue;
            };
            if power_area.contains(&id) {
                continue;
            }
            operands.clear();
            match &value.op {
                Op::Call(site) => {
                    if let Target::Indirect { value } = site.target {
                        operands.push(value);
                    }
                    // Xbox 360: a value moved into an argument register for a
                    // call is used, also where the callee is not known or
                    // takes it as one of `...`.
                    if convention == CallConvention::Xbox360 {
                        operands.extend(
                            site.args
                                .iter()
                                .filter(|arg| arg.written && entry_bit(arg.value) != 0)
                                // One a callee left alone was not moved.
                                .filter(|arg| {
                                    let ArgLoc::Register(var) = arg.loc;
                                    !kept.iter().any(|root| function.var_is(var, root))
                                })
                                .map(|arg| arg.value),
                        );
                    }
                    if let (Target::Direct { address }, Some(same)) = (site.target, site.convention)
                        && same == convention
                    {
                        // The builder lists no floating-point argument
                        // register the body never names.
                        if unnamed >> CONSOLE_FLOATS != 0
                            && console
                            && !super::calls::unnamed_changes_before(function, index, Some(at))
                        {
                            forward(address, unnamed & !INTEGER_READS, &mut forwarded);
                        }
                        for arg in &site.args {
                            let ArgLoc::Register(var) = arg.loc;
                            forward(
                                address,
                                handed_bit(usize::from(var), arg.value),
                                &mut forwarded,
                            );
                            let (from, to) = (
                                entry_bit(arg.value),
                                bit_of.get(&usize::from(var)).copied().unwrap_or(0),
                            );
                            if console && from != 0 && to != 0 && from != to {
                                moved.push((address, from, to));
                            }
                        }
                    }
                }
                // The old value of a partial write is read only when the
                // merged value is.
                Op::Insert { v, .. } => operands.push(*v),
                // An R5900 register is 128 bits, and a 64-bit write keeps
                // the upper half of its old value: a read of the bits the
                // write set reads only those, not the register's entry. A
                // slice is read only when something reads it (below).
                Op::Extract { .. } if convention == CallConvention::R5900Eabi64 => {}
                // A join is read only when something reads it.
                Op::Phi { .. } => {}
                // `xor r, r` and `sub r, r` zero a register whatever it
                // held: the idiom reads nothing.
                Op::Bin(BinaryOp::Xor | BinaryOp::Subtract, a, b)
                    if same_bits(function, *a, *b) => {}
                Op::Flags {
                    op: BinaryOp::Xor | BinaryOp::Subtract,
                    a,
                    b,
                    prev,
                    ..
                } if same_bits(function, *a, *b) => operands.extend(*prev),
                Op::Store { mem_in, addr, v } => {
                    operands.push(*mem_in);
                    operands.push(*addr);
                    stored.push(*v);
                }
                op => op.for_each_operand(|operand| operands.push(operand)),
            }
            for &operand in &operands {
                mark(operand, &mut used, &mut work);
            }
        }
        operands.clear();
        match &block.term {
            Terminator::Branch { cond, .. } => operands.push(*cond),
            Terminator::Switch { sel, .. } => operands.push(*sel),
            Terminator::IndirectJump { target, .. } => operands.push(*target),
            Terminator::Unrecovered {
                target: Some(destination),
                targets,
                values,
            } if targets.is_empty()
                && block
                    .insn_count
                    .checked_sub(1)
                    .and_then(|last| function.insns.get((block.first_insn + last) as usize))
                    .is_some_and(|insn| tail_jumps.contains(&insn.address)) =>
            {
                // A register the body never names still holds its entry
                // value at the jump unless a call or an unmodeled
                // instruction on the way may have changed it.
                if !super::calls::unnamed_may_change(function, index) {
                    forward(*destination, unnamed, &mut forwarded);
                }
                for &(loc, value) in values {
                    forward(
                        *destination,
                        handed_bit(usize::from(loc.var()), value),
                        &mut forwarded,
                    );
                }
            }
            // A return's observed state and the return address are not
            // reads of an argument.
            _ => {}
        }
        for &operand in &operands {
            mark(operand, &mut used, &mut work);
        }
    }
    // A System V function that reads AL at entry is variadic: AL holds the
    // number of vector registers its caller used, and the prologue stores
    // every argument register into its register save area for `va_arg`,
    // whether or not the call passed one. Those stores are no evidence of
    // a parameter; every other use still is. Elsewhere a store of a
    // register (MSVC's home-space spill of a parameter) is a read.
    let variadic = convention == CallConvention::SysvAmd64
        && var_of("rax").is_some_and(|rax| {
            function.values.iter().enumerate().any(|(id, value)| {
                matches!(value.op, Op::LiveIn(var) if usize::from(var) == rax) && used[id] != 0
            })
        });
    // An R5900 EABI64 variadic function stores the argument registers past
    // its fixed ones, through the last (`t3`), into its own frame for
    // `va_arg`: those stores are no evidence of a parameter either.
    let saved_area = if convention == CallConvention::R5900Eabi64 {
        r5900_variadic_area(function, &stored, var_of("r5900_r29"), &entry_bit)
    } else {
        0
    };
    if !variadic {
        for &value in &stored {
            let bits = function.value(value).bits;
            if power_area.contains(&value) {
                continue;
            }
            if saved_area & entry_bit(extracted_source(function, 0, bits, value)) != 0 {
                continue;
            }
            mark(value, &mut used, &mut work);
        }
    }
    while let Some(id) = work.pop() {
        let halves = used[id as usize];
        match &function.value(id).op {
            Op::Phi { inputs, .. } => {
                for &(_, input) in inputs.iter() {
                    mark_halves(input, halves, &mut used, &mut work);
                }
            }
            // The old value is read in the halves the write left.
            Op::Insert { lo, into, v } if r5900 => {
                let set = covered_halves(*lo, function.value(*v).bits);
                if halves & !set != 0 {
                    mark_halves(*into, halves & !set, &mut used, &mut work);
                }
            }
            Op::Insert { into, .. } => mark(*into, &mut used, &mut work),
            Op::Extract { lo, v } if r5900 => {
                let read = touched_halves(*lo, function.value(id).bits);
                mark_halves(*v, read, &mut used, &mut work);
            }
            _ => {}
        }
    }
    for (id, used) in used.iter().enumerate() {
        if *used != 0 {
            result.direct |= entry_bit(id as ValueId);
        }
    }
    if convention == CallConvention::SysvAmd64 {
        // The XMM argument registers by variable, then one pass over the
        // entry values the body uses.
        let vector: Vec<(usize, usize, &str)> = super::calls::SYSV_VECTOR_ARGUMENTS
            .iter()
            .enumerate()
            .filter_map(|(index, root)| Some((var_of(root)?, index, *root)))
            .collect();
        if !vector.is_empty() {
            for (id, value) in function.values.iter().enumerate() {
                let Op::LiveIn(var) = value.op else {
                    continue;
                };
                if used[id] == 0 {
                    continue;
                }
                if let Some(&(_, index, root)) = vector
                    .iter()
                    .find(|&&(known, ..)| known == usize::from(var))
                    && result.floats & (1 << index) == 0
                    && !super::summary::only_lane_preserved(function, id as ValueId, root)
                {
                    result.floats |= 1 << index;
                }
            }
        }
    }
    forwarded.sort_unstable();
    result.forwarded = forwarded;
    moved.sort_unstable();
    moved.dedup();
    result.moved = moved;
    (
        result.stack,
        result.stack_forwarded,
        result.stack_store_interiors,
    ) = super::stack_arguments::body_slots(
        function,
        convention,
        tail_jumps,
        &mut result.stack_widths,
    );
    result
}

/// Whether the entry value of an argument register of `convention` may
/// reach something [`body_reads`] does not follow (see [`escapes`]).
pub fn reads_may_escape(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
) -> bool {
    let mut bit_of: HashMap<usize, u32> = HashMap::new();
    let mut unnamed = 0u32;
    for (index, root) in argument_registers(convention).iter().enumerate().take(32) {
        match function.vars.iter().position(
            |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
        ) {
            Some(var) => {
                bit_of.insert(var, 1 << index);
            }
            None => unnamed |= 1 << index,
        }
    }
    escapes(function, convention, &bit_of, unnamed, tail_jumps)
}

/// Whether the entry value of an argument register may reach something
/// [`body_reads`] does not follow, or an instruction the build left
/// opaque: then an empty answer is no proof that the body reads nothing.
fn escapes(
    function: &Function,
    convention: CallConvention,
    bit_of: &HashMap<usize, u32>,
    unnamed: u32,
    tail_jumps: &[u64],
) -> bool {
    let entry_argument = |id: ValueId| {
        matches!(function.values.get(id as usize).map(|value| &value.op),
            Some(Op::LiveIn(var)) if bit_of.contains_key(&usize::from(*var)))
    };
    for block in &function.blocks {
        for &id in &block.body {
            match function.values.get(id as usize).map(|value| &value.op) {
                Some(Op::OpaqueEffect { .. }) => return true,
                Some(Op::Call(site)) => {
                    let followed = matches!(site.target, Target::Direct { .. })
                        && site.convention == Some(convention);
                    for arg in &site.args {
                        let ArgLoc::Register(var) = arg.loc;
                        // A followed call hands a register on only as itself.
                        let own = bit_of.get(&usize::from(var)).is_some_and(|&bit| {
                            matches!(function.value(arg.value).op,
                                Op::LiveIn(entry) if bit_of.get(&usize::from(entry)) == Some(&bit))
                        });
                        if entry_argument(arg.value) && !(followed && own) {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
        let values = match &block.term {
            Terminator::Unrecovered { values, .. } => {
                let tail = block
                    .insn_count
                    .checked_sub(1)
                    .and_then(|last| function.insns.get((block.first_insn + last) as usize))
                    .is_some_and(|insn| tail_jumps.contains(&insn.address));
                if !tail && unnamed != 0 {
                    return true;
                }
                values.as_slice()
            }
            Terminator::IndirectJump { values, .. } => {
                if unnamed != 0 {
                    return true;
                }
                values.as_slice()
            }
            _ => continue,
        };
        if values.iter().any(|&(_, value)| entry_argument(value)) {
            return true;
        }
    }
    false
}

/// Both 64-bit halves of a value, as [`body_reads`] tracks which of them a
/// read reads (the low half bit 0, the high bit 1).
const HALVES: u8 = 0b11;

/// The halves bits `lo .. lo + bits` touch.
fn touched_halves(lo: u8, bits: u16) -> u8 {
    let (low, high) = (u32::from(lo), u32::from(lo) + u32::from(bits));
    u8::from(low < 64 && high > 0) | u8::from(high > 64) << 1
}

/// The halves bits `lo .. lo + bits` cover whole.
fn covered_halves(lo: u8, bits: u16) -> u8 {
    let (low, high) = (u32::from(lo), u32::from(lo) + u32::from(bits));
    u8::from(low == 0 && high >= 64) | u8::from(low <= 64 && high >= 128) << 1
}

/// The argument registers an R5900 body stores into its frame as they
/// arrived, when they run through the last one (`t3`) from at most the
/// fifth (`t0`): the register save area of a variadic function. `0`
/// otherwise.
fn r5900_variadic_area(
    function: &Function,
    stored: &[ValueId],
    sp: Option<usize>,
    entry_bit: &dyn Fn(ValueId) -> u32,
) -> u32 {
    let Some(sp) = sp else {
        return 0;
    };
    let mut spilled = 0u32;
    for block in &function.blocks {
        for &id in &block.body {
            let Op::Store { addr, v, .. } = &function.value(id).op else {
                continue;
            };
            if !stored.contains(v) || !frame_based(function, *addr, sp) {
                continue;
            }
            spilled |= entry_bit(extracted_source(function, 0, function.value(*v).bits, *v));
        }
    }
    let registers = argument_registers(CallConvention::R5900Eabi64)
        .len()
        .min(31) as u32;
    let last = 1u32 << (registers - 1);
    if spilled & last == 0 {
        return 0;
    }
    // The run of spilled registers that ends at the last one.
    let mut area = 0u32;
    let mut bit = last;
    while bit != 0 && spilled & bit != 0 {
        area |= bit;
        bit >>= 1;
    }
    if area.count_ones() >= 4 { area } else { 0 }
}

/// The values a variadic 32-bit PowerPC function stores into its register
/// save area: the argument registers as they arrived, `f1` to `f8` every one
/// and the integer ones past the fixed parameters, through `r10`. (The
/// big-endian lift stores the byte swap of a register: both values are
/// listed.) Empty for any other function.
fn power_variadic_area(
    function: &Function,
    sp: Option<usize>,
    entry_bit: &dyn Fn(ValueId) -> u32,
) -> std::collections::HashSet<ValueId> {
    let mut area = std::collections::HashSet::new();
    let Some(sp) = sp else {
        return area;
    };
    let mut saves: Vec<(u32, ValueId)> = Vec::new();
    for block in &function.blocks {
        for &id in &block.body {
            if let Op::Store { addr, v, .. } = &function.value(id).op
                && frame_based(function, *addr, sp)
            {
                let source = super::emit::whole_byte_swap(function, *v).unwrap_or(*v);
                let bit = entry_bit(source);
                if bit != 0 {
                    saves.push((bit, *v));
                }
            }
        }
    }
    let saved = saves.iter().fold(0, |mask, &(bit, _)| mask | bit);
    if saved >> CONSOLE_FLOATS != 0xff {
        return area;
    }
    // The run of integer registers that ends at r10.
    let integers = ((saved & 0xff) as u8).leading_ones();
    let mask = 0xffu32 << CONSOLE_FLOATS | (0xffu32 << (8 - integers)) & 0xff;
    area.extend(
        saves
            .iter()
            .filter(|(bit, _)| bit & mask != 0)
            .map(|&(_, value)| value),
    );
    area
}

/// As [`power_variadic_area`] for the Xbox 360: a variadic function stores
/// its unnamed integer registers through `r10` into their home slots, above
/// the caller's stack pointer.
fn xbox_variadic_area(
    function: &Function,
    sp: Option<usize>,
    entry_bit: &dyn Fn(ValueId) -> u32,
) -> std::collections::HashSet<ValueId> {
    let mut area = std::collections::HashSet::new();
    let Some(sp) = sp.and_then(|sp| super::hir::VarId::try_from(sp).ok()) else {
        return area;
    };
    let mut homes: [Option<ValueId>; 8] = [None; 8];
    for block in &function.blocks {
        for &id in &block.body {
            let Op::Store { addr, v, .. } = &function.value(id).op else {
                continue;
            };
            let source = super::emit::whole_byte_swap(function, *v).unwrap_or(*v);
            let bit = entry_bit(source) & 0xff;
            if bit != 0
                && super::calls::sp_entry_offset(function, *addr, sp)
                    == Some(16 + 8 * i64::from(bit.trailing_zeros()))
            {
                homes[bit.trailing_zeros() as usize] = Some(*v);
            }
        }
    }
    let run = homes.iter().rev().take_while(|home| home.is_some()).count();
    if run >= 3 {
        area.extend(homes[8 - run..].iter().flatten());
    }
    area
}

/// Whether `address` is the stack pointer's entry value plus or minus
/// constants.
fn frame_based(function: &Function, mut address: ValueId, sp: usize) -> bool {
    for _ in 0..8 {
        match &function.value(address).op {
            Op::LiveIn(var) => return usize::from(*var) == sp,
            Op::Bin(BinaryOp::Add | BinaryOp::Subtract, a, b) => {
                let constant = |id: ValueId| matches!(function.value(id).op, Op::Const(_));
                if constant(*b) {
                    address = *a;
                } else if constant(*a) {
                    address = *b;
                } else {
                    return false;
                }
            }
            Op::Ext { v, .. } => address = *v,
            Op::Extract { lo, v } => {
                address = extracted_source(function, *lo, function.value(address).bits, *v);
            }
            _ => return false,
        }
    }
    false
}

/// The value whose bits `lo .. lo + bits` of `v` are: through each
/// [`Op::Insert`] that set all of them (its inserted value) or none of them
/// (its old value), and through nested extracts. `v` itself when an insert
/// set only some of them, or after a few steps.
fn extracted_source(function: &Function, mut lo: u8, bits: u16, mut v: ValueId) -> ValueId {
    let start = v;
    for _ in 0..8 {
        let Some(value) = function.values.get(v as usize) else {
            return start;
        };
        match &value.op {
            Op::Insert {
                lo: at,
                into,
                v: inserted,
            } => {
                let width = function
                    .values
                    .get(*inserted as usize)
                    .map_or(0, |inserted| inserted.bits);
                let (low, high) = (u32::from(lo), u32::from(lo) + u32::from(bits));
                let (set_low, set_high) = (u32::from(*at), u32::from(*at) + u32::from(width));
                if low >= set_low && high <= set_high {
                    return *inserted;
                }
                if high <= set_low || low >= set_high {
                    v = *into;
                    continue;
                }
                return start;
            }
            Op::Extract { lo: inner, v: of } => {
                let Some(sum) = lo.checked_add(*inner) else {
                    return start;
                };
                lo = sum;
                v = *of;
            }
            _ => return v,
        }
    }
    start
}

/// Whether two values are the same bits of one value: the same value, or
/// the same low-aligned slice of it (`xor ecx, ecx` reads ECX twice).
fn same_bits(function: &Function, a: ValueId, b: ValueId) -> bool {
    let slice = |mut id: ValueId| {
        let mut lo = 0u32;
        for _ in 0..8 {
            match function.values.get(id as usize).map(|value| &value.op) {
                Some(Op::Extract { lo: low, v }) => {
                    lo += u32::from(*low);
                    id = *v;
                }
                _ => break,
            }
        }
        (id, lo)
    };
    let bits = |id: ValueId| function.values.get(id as usize).map(|value| value.bits);
    a == b || (bits(a) == bits(b) && slice(a) == slice(b))
}

/// The analyzer a callee's graph is read with. Callee answers are recorded
/// in the artifacts of every sweep profile: a PE ARM64 image keeps the
/// graphs of the analyzer before sweep v121 (no literal loads), except an
/// ARM64X image, whose x64 ranges need the code map. PE i386 keeps v120's
/// callee stack evidence, including for signature reads before the layer
/// that follows the plan's analyzer. Other images keep the analyzer of
/// sweeps v112 to v123, which reads PE x64 unwind
/// records only from read-only data (`PrePeUnwindInCode` is `Current`
/// without reading them from code). A linked ARM32 ELF is read as one-function
/// commands read it (`Current`, which takes the Thumb-only core the file
/// declares as mode evidence): only AAPCS32 callers, from IR schema 61 (row
/// 85 and sweep v134), ask for an ARM32 callee's answers.
pub(crate) fn pinned_analysis_profile(image: &Image) -> crate::analysis::AnalysisProfile {
    if image.info.format == "pe"
        && image.info.architecture == "aarch64"
        && image.pe_hybrid().is_none()
    {
        crate::analysis::AnalysisProfile::PreXbeKernelImports
    } else if image.info.format == "pe" && image.info.architecture == "i386" {
        crate::analysis::AnalysisProfile::I386Abi
    } else if image.info.format == "elf" && image.info.architecture == "arm" {
        // `Current` as it was before the APCS analyzer: the answers of the
        // plans made before it stay as they were recorded.
        crate::analysis::AnalysisProfile::PreArm32ApcsFrames
    } else {
        crate::analysis::AnalysisProfile::PrePeUnwindInCode
    }
}

std::thread_local! {
    /// The analysis profile of the sweep plan whose candidate this thread
    /// is decompiling ([`plan_analysis`]); `None` outside a sweep.
    static PLAN_ANALYSIS: std::cell::Cell<Option<crate::analysis::AnalysisProfile>> =
        const { std::cell::Cell::new(None) };
}

/// While the returned guard lives, the callee-types layer's reads under the
/// current-signature-reads layer on this thread analyze callees under
/// `analysis`, the analysis profile of the sweep plan being run, instead of
/// `Current` ([`signature_analysis_profile`]). A plan's graphs keep the
/// analyzer it was made with, so its reads must too: `Current` moves with
/// later releases, and a plan prepared by one build and resumed by another
/// would otherwise record other callee answers. The guard restores the
/// previous value when dropped.
pub(crate) fn plan_analysis(analysis: crate::analysis::AnalysisProfile) -> PlanAnalysis {
    PlanAnalysis(PLAN_ANALYSIS.with(|plan| plan.replace(Some(analysis))))
}

/// The guard of [`plan_analysis`].
pub(crate) struct PlanAnalysis(Option<crate::analysis::AnalysisProfile>);

impl Drop for PlanAnalysis {
    fn drop(&mut self) {
        PLAN_ANALYSIS.with(|plan| plan.set(self.0));
    }
}

thread_local! {
    /// Whether the function this thread is decompiling has the Thumb
    /// coprocessor layer ([`thumb_coprocessor_reads`]).
    static THUMB_COPROCESSORS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PE_ZEROED_ARGUMENTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Scope the closed reads of nested signature queries to their own
/// profile. An old plan may share a worker and a reader with a new one.
pub(crate) fn pe_zeroed_arguments(enabled: bool) -> PeZeroedArguments {
    PeZeroedArguments(PE_ZEROED_ARGUMENTS.with(|layer| layer.replace(enabled)))
}

pub(crate) struct PeZeroedArguments(bool);

impl Drop for PeZeroedArguments {
    fn drop(&mut self) {
        PE_ZEROED_ARGUMENTS.with(|layer| layer.set(self.0));
    }
}

/// While the returned guard lives, a callee body's reads on this thread
/// are those of its lift under the Thumb coprocessor layer (semantic
/// profile bit 85) when `enabled`, the profile of the function being
/// decompiled having the layer: [`BodyReads::thumb_coprocessors`] in place
/// of the reads of the earlier lift, and no closed body where the two
/// differ. The shared cache keeps both, so the callers of earlier profiles
/// are answered as before. The guard restores the previous value when
/// dropped.
pub(crate) fn thumb_coprocessor_reads(enabled: bool) -> ThumbCoprocessorReads {
    ThumbCoprocessorReads(THUMB_COPROCESSORS.with(|layer| layer.replace(enabled)))
}

/// The guard of [`thumb_coprocessor_reads`].
pub(crate) struct ThumbCoprocessorReads(bool);

impl Drop for ThumbCoprocessorReads {
    fn drop(&mut self) {
        THUMB_COPROCESSORS.with(|layer| layer.set(self.0));
    }
}

/// `reads` as the caller this thread decompiles sees them
/// ([`thumb_coprocessor_reads`]).
fn for_caller(reads: Option<BodyReads>) -> Option<BodyReads> {
    match reads {
        Some(BodyReads {
            thumb_coprocessors: Some(layered),
            ..
        }) if THUMB_COPROCESSORS.with(std::cell::Cell::get) => Some(*layered),
        reads => reads,
    }
}

/// The analysis profile a read under `profile` uses in place of `Current`:
/// that of the sweep plan this thread runs, for a profile with the
/// current-signature-reads layer; `None` (one-function commands, and every
/// profile before the layer) otherwise.
fn plan_read_analysis(
    profile: &super::profile::SemanticProfile,
) -> Option<crate::analysis::AnalysisProfile> {
    if profile.has_current_signature_reads() {
        PLAN_ANALYSIS.with(std::cell::Cell::get)
    } else {
        None
    }
}

/// The partition of [`StoredReads::signatures`] the reads under `profile`
/// are kept in: answers read under different analyzers are kept apart.
/// A plan that analyzes under `Current` shares one-function commands'.
fn signature_partition(profile: ProfileId) -> SignaturePartition {
    // Only a plan that analyzes under another analyzer than `Current` keeps
    // a partition of its own: no profile is looked up otherwise.
    PLAN_ANALYSIS
        .with(std::cell::Cell::get)
        .filter(|analysis| !matches!(analysis, crate::analysis::AnalysisProfile::Current))?;
    super::profile::profile(profile).and_then(partition_of)
}

/// [`signature_partition`] of a profile at hand.
fn partition_of(profile: &super::profile::SemanticProfile) -> SignaturePartition {
    plan_read_analysis(profile)
        .filter(|analysis| !matches!(analysis, crate::analysis::AnalysisProfile::Current))
        .map(|analysis| std::mem::discriminant(&analysis))
}

/// The analyzer the callee-types layer reads a callee's graph with when the
/// caller asks under `profile` (its own profile without that layer): under
/// the current-signature-reads layer the analysis profile of the sweep plan
/// being run ([`plan_analysis`]), so that a swept callee's own graph is the
/// one a read makes and a plan's answers do not move with later builds, and
/// `Current` for one-function commands; before the layer, the pinned
/// analyzer ([`pinned_analysis_profile`]). The other callee answers
/// (argument reads, closed bodies) keep the pinned analyzer.
pub(crate) fn signature_analysis_profile(
    image: &Image,
    profile: &super::profile::SemanticProfile,
) -> crate::analysis::AnalysisProfile {
    if profile.has_current_signature_reads() {
        plan_read_analysis(profile).unwrap_or(crate::analysis::AnalysisProfile::Current)
    } else {
        pinned_analysis_profile(image)
    }
}

/// Bounds of the graph of a callee whose own signature the callee-types
/// layer reads: larger than a wrapper's, so most callees are read whole;
/// a callee past them has no signature.
pub(crate) const SIGNATURE_LIMITS: Limits = Limits {
    max_instructions: 4096,
    max_blocks: 512,
};

/// The signature the text of the function at `entry` gives itself when it
/// is decompiled on its own under `profile` (the callee-types layer, see
/// `library_types::BodySignature`), from the graph the analyzer of
/// [`signature_analysis_profile`] makes. Only a whole graph whose text is
/// complete answers (or, from row 83, partial only because a floating-point
/// value is not shown; see [`signature_of_output`]): a text with a part
/// left out may type what it shows otherwise than the whole function
/// would. `None` when there is no answer or it says nothing.
pub fn body_signature(
    image: &Image,
    entry: u64,
    profile: &'static super::profile::SemanticProfile,
    callees: &dyn super::calls::CalleeSource,
) -> Option<BodySignature> {
    let graph = crate::analysis::analyze_function_with_profile(
        image,
        entry,
        SIGNATURE_LIMITS,
        signature_analysis_profile(image, profile),
        None,
    )
    .ok()?;
    if graph.status != crate::analysis::AnalysisStatus::Complete {
        return None;
    }
    super::pipeline::read_signature(graph, profile, callees)
}

/// What the complete text `output` of the function at `entry` (or, from row
/// 83, one partial only for a floating-point value not shown) says of its
/// own signature (see [`body_signature`]).
pub(crate) fn signature_of_output(
    output: &super::pipeline::Output,
    entry: u64,
    format: &str,
    architecture: &str,
) -> Option<BodySignature> {
    // The unwind-parts layer says what the text does not show of the
    // paths an exception takes and of the frame a part runs in; the
    // parameters and the result the body's text gives are those it gave
    // before the layer, so the signature is read from the text as the layer
    // found it (the status and the unknowns it had then), as the signature
    // fork, which answers before the layer, reads it.
    let before;
    let decompilation = match output.before_unwind_parts {
        Some((status, unknowns, omitted_unknowns)) => {
            let text = &output.decompilation;
            before = crate::decompile::Decompilation {
                schema_version: text.schema_version,
                ir_schema_version: text.ir_schema_version,
                ssa_schema_version: text.ssa_schema_version,
                entry: text.entry,
                status,
                boundary_confidence: text.boundary_confidence,
                coverage: text.coverage.clone(),
                lines: Vec::new(),
                unknowns: text.unknowns[..unknowns.min(text.unknowns.len())].to_vec(),
                omitted_unknowns,
                confidence: text.confidence.clone(),
                library_types: text.library_types.clone(),
            };
            &before
        }
        None => &output.decompilation,
    };
    signature_of_text(
        decompilation,
        output.profile,
        output.emitted.as_deref(),
        output.ssa.hir(),
        entry,
        format,
        architecture,
    )
}

/// [`signature_of_output`], from the parts of an output it reads: the
/// text's decompilation, the profile it was made under, what the emitter
/// made beside it and the simplified function.
pub(crate) fn signature_of_text(
    decompilation: &crate::decompile::Decompilation,
    profile: &super::profile::SemanticProfile,
    emitted: Option<&super::pipeline::Emitted>,
    function: Option<&Function>,
    entry: u64,
    format: &str,
    architecture: &str,
) -> Option<BodySignature> {
    // From row 83 a text that is partial only because a floating-point
    // value is not shown (`xmm_results`) still answers for its integer
    // parameters: that reason names an XMM0/V0 value the text leaves out at
    // a call or a return, and says nothing of what the body does with its
    // integer argument registers. Its result is not answered when the value
    // left out may be the result.
    //
    // Under the pair-results layer a text partial only because a value the
    // function wrote is left in the second integer return register
    // (`pair_results`) answers the same way: that reason names what a
    // return leaves in RDX or X1, nothing of the parameters, and its result
    // is not answered, since it may be half of a pair.
    let float_reason = |unknown: &crate::decompile::Unknown, kind| {
        unknown.reason == super::listing::issue_reason(kind)
    };
    let row_83 =
        super::profile::base_profile_id(profile.id) >= super::profile::SYSTEM_FLOAT_VALUES_PROFILE;
    let pairs = profile.has_pair_results();
    let second_reason = |unknown: &crate::decompile::Unknown| {
        pairs
            && (float_reason(unknown, IssueKind::SecondResultInX1)
                || float_reason(unknown, IssueKind::SecondResultInRdx))
    };
    let unknowns = &decompilation.unknowns;
    let float_only = decompilation.status == crate::decompile::DecompilationStatus::Partial
        && decompilation.omitted_unknowns == 0
        && (row_83 || unknowns.iter().any(second_reason))
        && unknowns.iter().all(|unknown| {
            (row_83
                && (float_reason(unknown, IssueKind::FloatReturnNotRendered)
                    || float_reason(unknown, IssueKind::FloatCallArgumentNotRendered)))
                || second_reason(unknown)
        });
    if decompilation.status != crate::decompile::DecompilationStatus::Complete && !float_only {
        return None;
    }
    let float_result = float_only
        && unknowns.iter().any(|unknown| {
            float_reason(unknown, IssueKind::FloatReturnNotRendered) || second_reason(unknown)
        });
    let emitted = emitted?;
    let typing = emitted.types.as_ref()?;
    let function = function?;
    let convention = super::calls::convention_for_image(format, architecture)?;
    let (params, typed) = typing.body_types(function, convention);
    let void = matches!(emitted.summary.returns, super::summary::Returns::Nothing)
        || decompilation
            .library_types
            .as_ref()
            .and_then(|types| types.returns.as_ref())
            .is_some_and(|returns| returns.ty == "void");
    let typed = typed.filter(|_| !float_result);
    let void = void && !float_result;
    signature_of_types(&emitted.summary, params, typed, void, entry)
}

/// The signature of a body whose whole text prints: its typed parameters,
/// its typed result and whether it declares `void`.
fn signature_of_types(
    summary: &super::summary::FunctionSummary,
    params: Vec<Option<super::library_types::SharedType>>,
    typed: Option<super::library_types::SharedType>,
    void: bool,
    entry: u64,
) -> Option<BodySignature> {
    let returns = match typed {
        Some(ty) if !void => BodyReturn::Typed(ty),
        None if void => BodyReturn::Void,
        _ => BodyReturn::Unknown,
    };
    let name = summary
        .name
        .clone()
        .unwrap_or_else(|| format!("sub_{entry:x}"));
    let signature = BodySignature {
        name,
        params,
        returns,
    };
    (!signature.is_empty()).then_some(signature)
}

/// Values and blocks of the largest function whose text is known to print
/// within the emitter's limits.
const WHOLE_VALUES: usize = 4096;
const WHOLE_BLOCKS: usize = 512;

/// The slot-types layer: the answer of [`signature_of_text`] without the
/// text, where nothing that makes a text partial is in the function. Every
/// such cause is one of these (`emit_text::emit_with`): an issue of the
/// function, a block that ends in a computed jump or leaves the recovered
/// code, an unknown value something printed reads, and a limit, which a
/// function this small does not reach. The outer `None`: the text decides.
pub(super) fn signature_without_text(
    function: &Function,
    table: &super::calls::CallTable,
    summary: &super::summary::FunctionSummary,
    typing: &super::library_types::Typing,
    convention: CallConvention,
    void: bool,
) -> Option<Option<BodySignature>> {
    let plain_issues = function
        .issues
        .iter()
        .all(|issue| issue.kind == IssueKind::InferredCallAbi);
    if !plain_issues
        || function.omitted_issues > 0
        || function.values.len() > WHOLE_VALUES
        || function.blocks.len() > WHOLE_BLOCKS
    {
        return None;
    }
    let unknown = |id: &ValueId| matches!(function.value(*id).op, Op::Unknown { .. });
    let mut operands = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        if !matches!(
            block.term,
            Terminator::Jump(_)
                | Terminator::Branch { .. }
                | Terminator::Return { .. }
                | Terminator::TailCall { .. }
                | Terminator::NoReturn
        ) {
            return None;
        }
        for &id in &block.phis {
            if let Op::Phi { inputs, .. } = &function.value(id).op
                && inputs.iter().any(|(_, input)| unknown(input))
            {
                return None;
            }
        }
        for &id in &block.body {
            super::emit::printed_operands(function, table, id, &mut operands);
            if operands.iter().any(unknown) {
                return None;
            }
        }
        super::emit::terminator_operands(function, table, index as u32, &mut operands);
        if operands.iter().any(unknown) {
            return None;
        }
    }
    let (params, typed) = typing.body_types(function, convention);
    Some(signature_of_types(
        summary,
        params,
        typed,
        void,
        function.entry,
    ))
}

/// The argument reads of the function at `entry` of `image`, under
/// `convention`, without following what it forwards. `None` when the
/// function cannot be traversed, lifted or built.
pub fn analyze(image: &Image, entry: u64, convention: CallConvention) -> Option<BodyReads> {
    let profile = super::profile::profile(super::profile::NATIVE_HIR_PROFILE)?;
    let graph = crate::analysis::analyze_function_with_profile(
        image,
        entry,
        LIMITS,
        pinned_analysis_profile(image),
        None,
    )
    .ok()?;
    let complete = graph.status == crate::analysis::AnalysisStatus::Complete;
    let mut ir = crate::ir::lift_function_for_schema_x1(
        &graph,
        read_schema(image, convention, profile.ir_schema),
        image.uses_arm64e_x1_decoder(),
    );
    // The registers a callee leaves alone still hold what the caller of this
    // function put there.
    if convention == CallConvention::Xbox360 {
        let kept: Vec<(u64, Vec<String>)> = graph
            .warnings
            .iter()
            .flat_map(|warning| {
                crate::callee_effects::parse_warning(
                    crate::callee_effects::CALLEE_PRESERVES_WARNING_PREFIX,
                    warning,
                )
            })
            .collect();
        crate::callee_effects::keep_across_calls(&mut ir, &kept);
    }
    let layered = thumb_coprocessor_ir(&graph, profile.ir_schema);
    let tail_jumps = super::pipeline::GraphSideInfo::from_graph(&graph).tail_jumps;
    drop(graph);
    let options = BuildOptions {
        work_budget: WORK_BUDGET,
        call_results: true,
        ..BuildOptions::default()
    };
    let mut reads = plain_reads(&ir, complete, convention, &tail_jumps, &options, None)?;
    reads.thumb_coprocessors = layered
        .map(|ir| {
            plain_reads(&ir, complete, convention, &tail_jumps, &options, None).unwrap_or_default()
        })
        .filter(|layered| *layered != reads)
        .map(Box::new);
    Some(reads)
}

/// The IR schema a callee's body is lifted with to read its arguments:
/// `base`, but for the console code whose sweeps lift with a schema of its
/// own. Under the base schema most PowerPC instructions and the EE's own
/// instructions are opaque, and no argument register looks read.
fn read_schema(image: &Image, convention: CallConvention, base: u32) -> u32 {
    if crate::power::Variant::for_architecture(&image.info.architecture).is_some() {
        crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION
    } else if convention == CallConvention::R5900Eabi64 {
        crate::ir::R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION
    } else {
        base
    }
}

/// The lift of a Thumb graph that holds a word of the coprocessor space
/// under the Thumb coprocessor layer, for [`BodyReads::thumb_coprocessors`];
/// `None` for every other graph, whose lift the layer does not change.
fn thumb_coprocessor_ir(
    graph: &crate::analysis::FunctionGraph,
    schema: u32,
) -> Option<crate::ir::FunctionIr> {
    crate::ir::has_thumb_coprocessor_words(graph)
        .then(|| crate::ir::lift_function_for_schema_thumb_coprocessors(graph, schema))
}

/// Registers whose only uses are the low 32 bits read twice for a
/// self-zeroing XOR or SUB, including its corresponding flag computation.
/// The ordinary summary skips the binary operation but counts each
/// extract as a read. Construction counts all operands and terminators,
/// including duplicate operands. Require every use of the incoming value
/// to be one of these extracts and every use of an extract to be one of
/// these pairs. A store, another slice, a join or a forwarded register
/// therefore keeps the original answer.
fn zeroed_pe_arguments(function: &Function, reads: &BodyReads) -> u32 {
    use crate::ir::FlagRule;

    #[derive(Default, Copy, Clone)]
    struct Uses {
        incoming: u64,
        extracts: u64,
        low: u64,
        paired: u64,
        zeroed: bool,
    }
    let mut uses = [Uses::default(); 4];
    let index = |id| {
        let Op::LiveIn(var) = function.value(id).op else {
            return None;
        };
        let Variable::Register { root } = &function.vars[usize::from(var)].variable else {
            return None;
        };
        argument_registers(CallConvention::MicrosoftX64)
            .iter()
            .position(|reg| *reg == root)
    };
    let low = |id| match function.value(id).op {
        Op::Extract { lo: 0, v } if function.value(id).bits == 32 => Some(v),
        _ => None,
    };
    for (id, value) in function.values.iter().enumerate() {
        let (a, b, zeroed) = match value.op {
            Op::LiveIn(_) => {
                if let Some(i) = index(id as ValueId) {
                    uses[i].incoming += u64::from(value.uses);
                }
                continue;
            }
            Op::Extract { lo: 0, v } if value.bits == 32 => {
                if let Some(i) = index(v) {
                    uses[i].extracts += 1;
                    // An unused extraction might be a standalone read.
                    uses[i].low += u64::from(value.uses.max(1));
                }
                continue;
            }
            Op::Bin(BinaryOp::Xor | BinaryOp::Subtract, a, b) => (a, b, true),
            Op::Flags {
                rule: FlagRule::X86Logic,
                op: BinaryOp::Xor,
                a,
                b,
                prev: None,
            }
            | Op::Flags {
                rule: FlagRule::X86Subtract,
                op: BinaryOp::Subtract,
                a,
                b,
                prev: None,
            } => (a, b, false),
            _ => continue,
        };
        if let Some(input) = low(a)
            && low(b) == Some(input)
            && let Some(i) = index(input)
        {
            uses[i].paired += 2;
            uses[i].zeroed |= zeroed;
        }
    }
    let mut mask = 0;
    for (i, counts) in uses.iter().enumerate() {
        // Removing a high position can hide lower positions too. A
        // whole-register return alias, for example, is absent from
        // body_reads but is still counted by the SSA return terminator.
        if counts.incoming != 0 && reads.direct & (1 << i) == 0 {
            return 0;
        }
        if counts.zeroed && counts.incoming == counts.extracts && counts.low == counts.paired {
            mask |= 1 << i;
        }
    }
    mask
}

/// Shortening a forwarded call could also hide a lower argument of a
/// wrapper. Follow just one direct Microsoft x64 call, with no alternate
/// exits or unknown uses. Each register the wrapper does not already
/// count must be unused or passed exactly once, unchanged as itself.
fn transparent_pe_wrapper(function: &Function, reads: &BodyReads) -> bool {
    let [(destination, _)] = reads.forwarded.as_slice() else {
        return false;
    };
    let mut calls = function.values.iter().filter_map(|value| match &value.op {
        Op::Call(site) => Some(site),
        _ => None,
    });
    let Some(site) = calls.next() else {
        return false;
    };
    if calls.next().is_some()
        || site.convention != Some(CallConvention::MicrosoftX64)
        || site.target
            != (Target::Direct {
                address: *destination,
            })
    {
        return false;
    }
    let registers = argument_registers(CallConvention::MicrosoftX64);
    for (id, value) in function.values.iter().enumerate() {
        let Op::LiveIn(var) = value.op else { continue };
        if value.uses == 0 {
            continue;
        }
        let Some(i) = registers.iter().position(|root| function.var_is(var, root)) else {
            continue;
        };
        if reads.direct & (1 << i) == 0
            && (value.uses != 1
                || !site
                    .args
                    .iter()
                    .any(|arg| arg.loc == ArgLoc::Register(var) && arg.value == id as ValueId))
        {
            return false;
        }
    }
    true
}

/// An integer mask cannot establish the last position when floating
/// registers or incoming stack slots participate. The stack summary is
/// a lower bound. Keep the old count for accesses in a stack-using
/// function even beyond its tracked range or through an unresolved alias.
fn pe_register_arguments_only(function: &Function, reads: &BodyReads) -> bool {
    if reads.stack != 0
        || !reads.stack_forwarded.is_empty()
        || reads.stack_widths.bytes.iter().any(|&width| width != 0)
    {
        return false;
    }
    let mut stack = false;
    for var in &function.vars {
        if let Variable::Register { root } = &var.variable {
            if ssa_build::MICROSOFT_X64_FLOAT_ARGUMENTS.contains(&root.as_str()) {
                return false;
            }
            stack |= root == "rsp";
        }
    }
    !stack
        || !function.values.iter().any(|value| {
            matches!(
                value.op,
                Op::Load { .. } | Op::Store { .. } | Op::Intrinsic { .. }
            )
        })
}

#[derive(Default)]
struct PeProof {
    zeroed: u32,
    transparent: bool,
}

/// The reads of one lift of a body and their exactness ([`analyze`]);
/// `None` when the function cannot be built.
fn plain_reads(
    ir: &crate::ir::FunctionIr,
    complete: bool,
    convention: CallConvention,
    tail_jumps: &[u64],
    options: &BuildOptions,
    proof: Option<&mut PeProof>,
) -> Option<BodyReads> {
    let lifted = ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .all(|instruction| instruction.status == crate::ir::LiftStatus::Exact);
    let build = ssa_build::build(ir, options).ok()?;
    let kept: Vec<&str> = if convention == CallConvention::Xbox360 {
        ir.blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|instruction| crate::callee_effects::kept_call(&instruction.effects).is_some())
            .flat_map(|instruction| crate::callee_effects::kept_registers(&instruction.effects))
            .collect()
    } else {
        Vec::new()
    };
    let mut reads = body_reads_keeping(&build.function, convention, tail_jumps, &kept);
    // Floating-point arguments are not among the registers read here: a
    // console body that names one is not known to take nothing.
    let floats = ssa_build::console_float_arguments(convention, ir.source_schema_version);
    reads.whole = complete
        && ir.opaque_count == 0
        && (ir.partial_count == 0
            || (convention == CallConvention::R5900Eabi64 && r5900_read_whole(ir)))
        && !build.function.vars.iter().any(|var| {
            matches!(&var.variable, Variable::Register { root }
                if floats.contains(&root.as_str())
                    || ssa_build::console_vector_arguments(convention).contains(&root.as_str()))
        });
    reads.exact = complete && lifted && !reads_may_escape(&build.function, convention, tail_jumps);
    if let Some(proof) = proof
        && convention == CallConvention::MicrosoftX64
        && pe_register_arguments_only(&build.function, &reads)
        && build.function.unknown_count() == 0
        && build.function.blocks.iter().all(|block| {
            matches!(
                block.term,
                Terminator::Jump(_) | Terminator::Branch { .. } | Terminator::Return { .. }
            )
        })
    {
        if reads.exact
            && reads.direct != 0
            && reads.forwarded.is_empty()
            && build.function.issues.is_empty()
        {
            proof.zeroed = zeroed_pe_arguments(&build.function, &reads);
        } else if !reads.forwarded.is_empty()
            && build.function.issues.iter().all(|issue| {
                matches!(
                    issue.kind,
                    IssueKind::SourcePartial | IssueKind::InferredCallAbi
                )
            })
            && ir
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .all(|insn| {
                    insn.status == crate::ir::LiftStatus::Exact
                        || matches!(
                            insn.effects.as_slice(),
                            [Effect::AbiCall {
                                convention: CallConvention::MicrosoftX64,
                                target: crate::ir::ControlTarget::Direct { .. },
                                go_evidence: None,
                                ..
                            }]
                        )
                })
        {
            proof.transparent = transparent_pe_wrapper(&build.function, &reads);
        }
    }
    Some(reads)
}

/// The argument reads of the function at `entry`, as [`analyze`] finds
/// them, when its body is closed: its traversal visited every reachable
/// edge within the bounds (`AnalysisStatus::Complete`) and every one of its
/// instructions is modeled, the x87 register-clearing runs (`x87`)
/// included. `None` otherwise: an unmodeled instruction may read any
/// argument register, and a traversal cut short may miss a read. Asked
/// only by the valid-C layer (`closed_argument_reads`).
pub fn analyze_closed(image: &Image, entry: u64, convention: CallConvention) -> Option<ClosedBody> {
    analyze_pair(image, entry, convention, false)
        .1
        .map(CachedBody::original)
}

/// A closed body ([`analyze_closed`]): the reads of a body of the image's
/// own code, or an import thunk, whose reads are its import's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClosedBody {
    Body(BodyReads),
    Thunk,
}

/// The PE proof distinguishes a wrapper from a terminal answer. The
/// public, unlayered summary is identical for both kinds of body.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CachedBody {
    Body(BodyReads),
    Wrapper(BodyReads),
    Thunk,
}

impl CachedBody {
    fn original(self) -> ClosedBody {
        match self {
            Self::Body(reads) | Self::Wrapper(reads) => ClosedBody::Body(reads),
            Self::Thunk => ClosedBody::Thunk,
        }
    }
}

/// [`analyze`] and [`analyze_closed`] of one function from one traversal
/// and lift: the closed answer is the plain one when nothing needed
/// modeling, and is built again only over a modeled x87 clearing run.
fn analyze_pair(
    image: &Image,
    entry: u64,
    convention: CallConvention,
    pe_zeroed: bool,
) -> (Option<BodyReads>, Option<CachedBody>) {
    let Some(profile) = super::profile::profile(super::profile::NATIVE_HIR_PROFILE) else {
        return (None, None);
    };
    let Ok(graph) = crate::analysis::analyze_function_with_profile(
        image,
        entry,
        LIMITS,
        pinned_analysis_profile(image),
        None,
    ) else {
        return (None, None);
    };
    let complete = graph.status == crate::analysis::AnalysisStatus::Complete;
    // An import thunk reads what its import reads, which is not this
    // image's code (its traversal stops at its jump): the walk asks the
    // import's prototype (`resolve_closed`).
    let thunk = !complete && is_import_thunk(&graph);
    let ir = crate::ir::lift_function_for_schema_x1(
        &graph,
        read_schema(image, convention, profile.ir_schema),
        image.uses_arm64e_x1_decoder(),
    );
    let layered = thumb_coprocessor_ir(&graph, profile.ir_schema);
    let tail_jumps = super::pipeline::GraphSideInfo::from_graph(&graph).tail_jumps;
    let x86 = super::x87::is_x86(&graph.architecture);
    drop(graph);
    let options = BuildOptions {
        work_budget: WORK_BUDGET,
        call_results: true,
        ..BuildOptions::default()
    };
    let read = |ir: &crate::ir::FunctionIr| {
        ssa_build::build(ir, &options)
            .ok()
            .map(|build| body_reads(&build.function, convention, &tail_jumps))
    };
    // The plain answer is the one `analyze` gives, its exactness included:
    // `StoredReads::closed_body` keeps it for `StoredReads::body`, so an
    // AAPCS32 caller's question (`argument_reads`) gets the same answer
    // whichever question about the callee came first.
    let mut proof = PeProof::default();
    let plain = plain_reads(
        &ir,
        complete,
        convention,
        &tail_jumps,
        &options,
        (complete
            && pe_zeroed
            && image.info.format == "pe"
            && image.info.architecture == "x86_64"
            && matches!(image.pe_hybrid_status(), Ok(None)))
        .then_some(&mut proof),
    )
    .map(|mut reads| {
        reads.thumb_coprocessors = layered
            .map(|ir| {
                plain_reads(&ir, complete, convention, &tail_jumps, &options, None)
                    .unwrap_or_default()
            })
            .filter(|layered| *layered != reads)
            .map(Box::new);
        reads
    });
    if thunk {
        return (plain, Some(CachedBody::Thunk));
    }
    if !complete {
        return (plain, None);
    }
    let unmodeled = |ir: &crate::ir::FunctionIr| {
        ir.blocks.iter().any(|block| {
            block.instructions.iter().any(|insn| {
                insn.effects.iter().any(|effect| {
                    matches!(effect, Effect::Opaque { .. } | Effect::BoundedOpaque { .. })
                })
            })
        })
    };
    if !unmodeled(&ir) {
        // Keep the lower bound and all older profiles unchanged.
        let closed = plain.clone().map(|mut reads| {
            reads.direct &= !proof.zeroed;
            if proof.transparent {
                CachedBody::Wrapper(reads)
            } else {
                CachedBody::Body(reads)
            }
        });
        return (plain, closed);
    }
    if !x86 {
        return (plain, None);
    }
    let mut modeled = ir;
    if super::x87::model_clearing(&mut modeled) == 0 || unmodeled(&modeled) {
        return (plain, None);
    }
    let closed = read(&modeled).map(CachedBody::Body);
    (plain, closed)
}

/// Whether a graph is an import thunk: one block of at most a branch
/// target marker and padding before a jump through a memory slot (a PLT
/// entry, a PE import thunk).
fn is_import_thunk(graph: &crate::analysis::FunctionGraph) -> bool {
    let [block] = graph.blocks.as_slice() else {
        return false;
    };
    let Some((jump, before)) = block.instructions.split_last() else {
        return false;
    };
    let text = jump.text.strip_prefix("bnd ").unwrap_or(&jump.text);
    text.starts_with("jmp ")
        && text.contains('[')
        && before
            .iter()
            .all(|insn| matches!(insn.text.as_str(), "endbr64" | "endbr32" | "nop"))
}

/// Whether every partial instruction of an R5900 body is one whose
/// register effects are all known: a load, store or division partial only
/// in what it does outside its defined domain (`FunctionIr::status`), or a
/// direct call, whose arguments [`body_reads`] follows. An indirect call
/// may read an argument register the body hands on unchanged.
fn r5900_read_whole(ir: &crate::ir::FunctionIr) -> bool {
    ir.status == crate::analysis::AnalysisStatus::Complete
        && ir.blocks.iter().all(|block| {
            block.instructions.iter().all(|instruction| {
                !instruction.effects.iter().any(|effect| {
                    matches!(
                        effect,
                        crate::ir::Effect::AbiCall {
                            target: crate::ir::ControlTarget::Indirect { .. },
                            ..
                        }
                    )
                })
            })
        })
}

/// The argument registers the functions of one stored binary read, opened
/// lazily from the store and remembered for the process.
pub struct StoredReads {
    root: PathBuf,
    binary_id: String,
    snapshot: Option<OwnedSnapshot>,
    image: OnceLock<Option<Box<Image>>>,
    bodies: Mutex<HashMap<(u64, Discriminant<CallConvention>), Option<BodyReads>>>,
    /// Callee signatures (the callee-types layer), by entry and profile,
    /// apart for each analyzer they were read under
    /// ([`signature_partition`]).
    signatures: Mutex<Partitions>,
    /// The image's caller index (the return-types layer), built on first
    /// use; `Some(None)` when the image has none.
    callers: Mutex<Option<Option<Arc<CallerIndex>>>>,
    /// Unread-result answers (the return-types layer), by entry.
    unread: Mutex<HashMap<u64, Option<Arc<UnreadResult>>>>,
    /// The image's AArch64 call index (the pair-results layer), built on
    /// first use; `Some(None)` when the image has none.
    a64_callers: Mutex<Option<Option<Arc<A64Callers>>>>,
    /// The code addresses the AArch64 Mach-O image hands out other than by
    /// a direct call (`pair_results::A64Taken`), built on first use;
    /// `Some(None)` when the image has none.
    a64_taken: Mutex<Option<Option<Arc<A64Taken>>>>,
    /// Second-result answers (the pair-results layer), by entry.
    second: Mutex<HashMap<u64, Option<Arc<SecondResult>>>>,
    /// Closed bodies (the valid-C layer, `analyze_closed`), by entry and
    /// convention and the PE x64 zeroing rule used by the querying plan.
    closed: Mutex<HashMap<(u64, Discriminant<CallConvention>, bool), Option<CachedBody>>>,
    /// The same answers where a caller may hand the result on (the
    /// source-structure layer), by entry.
    unread_handed_on: Mutex<HashMap<u64, Option<Arc<UnreadResult>>>>,
    /// The profiles signatures were asked under, in the order first asked.
    asked: Mutex<Vec<ProfileId>>,
    /// The image's ARM32 direct-call index (the called-starts layer),
    /// built on first use; `Some(None)` when the image has none.
    arm32_calls: Mutex<Option<Option<Arc<super::arm32_calls::Arm32Calls>>>>,
    /// What the direct callers of the image's Thumb functions put in their
    /// argument registers (the caller-widths layer), built on first use.
    arm32_caller_widths: Mutex<Option<Option<Arc<super::arm32_caller_widths::CallerWidths>>>>,
    /// Starts inferred by the ARM32 ELF discovery from direct tail jumps,
    /// sorted by address. The query is used only by the tail-entry layer.
    arm32_tail_entries: Mutex<Option<Vec<(u64, crate::arm32::ArmMode)>>>,
    /// The image's unwind rows (the unwind-parts layer), read on first
    /// use; `Some(None)` when the image has none this layer reads.
    unwind: Mutex<Option<Option<Arc<super::unwind_parts::UnwindIndex>>>>,
    /// The addresses the image exports (the call-boundaries layer,
    /// `Image::exported_entries`), read on first use; `Some(None)` when
    /// the tables could not be read whole.
    exports: Mutex<Option<Option<Arc<Vec<u64>>>>>,
}

/// Profiles whose answers a reader keeps as bits (see [`Signatures`]).
const PROFILE_BITS: usize = 64;

/// The callee signatures one reader holds, by entry and profile. A function
/// whose own sweep run answers the read publishes its answer under every
/// profile a caller asks it under (`pipeline::SignatureFork`), and those
/// are mostly one answer: each function keeps each answer once, with the
/// set of profiles it answers for, as bits over the reader's asked
/// profiles (`StoredReads::asked`, which only grows). A profile past the
/// first [`PROFILE_BITS`] asked keeps its answers by id.
/// A partition of [`StoredReads::signatures`] ([`signature_partition`]).
type SignaturePartition = Option<Discriminant<crate::analysis::AnalysisProfile>>;

/// The partitions of [`StoredReads::signatures`]: nearly always one (a
/// sweep's plan analyzer, or `Current`), so a list, not a map.
#[derive(Default)]
struct Partitions(Vec<(SignaturePartition, Signatures)>);

impl Partitions {
    fn get(&self, partition: SignaturePartition) -> Option<&Signatures> {
        self.0
            .iter()
            .find(|(held, _)| *held == partition)
            .map(|(_, signatures)| signatures)
    }

    fn entry(&mut self, partition: SignaturePartition) -> &mut Signatures {
        let at = match self.0.iter().position(|(held, _)| *held == partition) {
            Some(at) => at,
            None => {
                self.0.push((partition, Signatures::default()));
                self.0.len() - 1
            }
        };
        &mut self.0[at].1
    }

    /// Functions and profiles past the bits with answers, in all of them.
    fn len(&self) -> usize {
        self.0.iter().map(|(_, signatures)| signatures.len()).sum()
    }
}

#[derive(Default)]
struct Signatures {
    by_entry: HashMap<u64, smallvec::SmallVec<[(u64, Option<Arc<BodySignature>>); 1]>>,
    by_id: HashMap<(u64, ProfileId), Option<Arc<BodySignature>>>,
}

impl Signatures {
    /// The answer for the function at `entry` under the profile with the
    /// id `profile`, whose bit is `bit` (none past [`PROFILE_BITS`]).
    fn get(
        &self,
        entry: u64,
        profile: ProfileId,
        bit: Option<u64>,
    ) -> Option<&Option<Arc<BodySignature>>> {
        match bit {
            Some(bit) => self
                .by_entry
                .get(&entry)?
                .iter()
                .find(|(profiles, _)| profiles & bit != 0)
                .map(|(_, answer)| answer),
            None => self.by_id.get(&(entry, profile)),
        }
    }

    /// Functions and profiles past the bits with answers.
    fn len(&self) -> usize {
        self.by_entry.len() + self.by_id.len()
    }

    /// Keep `answer` for the function at `entry` under each of `profiles`
    /// (id and bit) that has no answer yet.
    fn insert(
        &mut self,
        entry: u64,
        profiles: &[(ProfileId, Option<u64>)],
        answer: &Option<Arc<BodySignature>>,
    ) {
        let mut bits = 0u64;
        for &(profile, bit) in profiles {
            match bit {
                Some(bit) => bits |= bit,
                None => {
                    self.by_id
                        .entry((entry, profile))
                        .or_insert_with(|| answer.clone());
                }
            }
        }
        if bits == 0 {
            return;
        }
        let answers = self.by_entry.entry(entry).or_default();
        for (profiles, _) in answers.iter() {
            bits &= !*profiles;
        }
        if bits == 0 {
            return;
        }
        let same = |held: &Option<Arc<BodySignature>>| match (held, answer) {
            (Some(held), Some(answer)) => Arc::ptr_eq(held, answer),
            (None, None) => true,
            _ => false,
        };
        match answers.iter_mut().find(|(_, held)| same(held)) {
            Some((profiles, _)) => *profiles |= bits,
            None => answers.push((bits, answer.clone())),
        }
    }
}

impl fmt::Debug for StoredReads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredReads")
            .field("binary_id", &self.binary_id)
            .finish_non_exhaustive()
    }
}

impl StoredReads {
    pub fn new(root: PathBuf, binary_id: String) -> Self {
        Self {
            root,
            binary_id,
            snapshot: None,
            image: OnceLock::new(),
            bodies: Mutex::new(HashMap::new()),
            signatures: Mutex::new(Partitions::default()),
            callers: Mutex::new(None),
            unread: Mutex::new(HashMap::new()),
            a64_callers: Mutex::new(None),
            a64_taken: Mutex::new(None),
            second: Mutex::new(HashMap::new()),
            closed: Mutex::new(HashMap::new()),
            unread_handed_on: Mutex::new(HashMap::new()),
            asked: Mutex::new(Vec::new()),
            arm32_calls: Mutex::new(None),
            arm32_caller_widths: Mutex::new(None),
            arm32_tail_entries: Mutex::new(None),
            unwind: Mutex::new(None),
            exports: Mutex::new(None),
        }
    }

    /// Set the input before publishing this private reader to sweep workers.
    pub(super) fn use_owned_snapshot(&mut self, snapshot: OwnedSnapshot) {
        self.snapshot = Some(snapshot);
    }

    pub(super) fn image(&self) -> Option<&Image> {
        self.image
            .get_or_init(|| {
                if let Some(snapshot) = &self.snapshot {
                    return snapshot.open().ok().map(Box::new);
                }
                match crate::lookup::open_image_in_store(&self.root, &self.binary_id) {
                    Ok(crate::lookup::OpenedImage::Image(image)) => Some(image),
                    _ => None,
                }
            })
            .as_deref()
    }

    fn body(&self, entry: u64, convention: CallConvention) -> Option<BodyReads> {
        for_caller(self.cached_body(entry, convention))
    }

    /// The reads of the body at `entry` as [`analyze`] gives them, read
    /// once per process: both lifts of a Thumb body that holds a word of
    /// the coprocessor space ([`BodyReads::thumb_coprocessors`]).
    fn cached_body(&self, entry: u64, convention: CallConvention) -> Option<BodyReads> {
        let key = (entry, std::mem::discriminant(&convention));
        if let Some(known) = self
            .bodies
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&key)
        {
            return known.clone();
        }
        let image = self.image()?;
        let found = analyze(image, entry, convention);
        if image.capture_failure().is_some() {
            // `found` may be "no answer" only because a read of the verified
            // capture failed. It is not remembered, and the sweep records
            // nothing computed after that read.
            return found;
        }
        let mut bodies = self
            .bodies
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if bodies.len() < MAX_CACHED {
            bodies.insert(key, found.clone());
        }
        found
    }

    /// The signature the text of the function at `entry` gives itself under
    /// `profile` (see [`body_signature`]), read once per process. `callees`
    /// are the names this reader belongs to.
    pub fn body_signature(
        &self,
        entry: u64,
        profile: &'static super::profile::SemanticProfile,
        callees: &dyn super::calls::CalleeSource,
    ) -> Option<Arc<BodySignature>> {
        let bit = self.profile_bit(profile.id);
        let partition = partition_of(profile);
        if let Some(known) = self
            .signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(partition)
            .and_then(|signatures| signatures.get(entry, profile.id, bit))
        {
            return known.clone();
        }
        self.note_profile(profile.id);
        let image = self.image()?;
        // Not held while the callee is decompiled: that may ask this
        // reader again.
        let found = body_signature(image, entry, profile, callees).map(Arc::new);
        if image.capture_failure().is_some() || super::cancel::requested() {
            // An answer cut short by a failed read of the verified capture
            // or by cancellation is not remembered; the output it went
            // into is not kept either.
            return found;
        }
        let profiles = [(profile.id, self.profile_bit(profile.id))];
        let mut signatures = self
            .signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if signatures.len() < MAX_CACHED {
            signatures.entry(partition).insert(entry, &profiles, &found);
        }
        found
    }

    /// The bit of `profile` among the profiles signatures were asked under
    /// (see [`Signatures`]): none when it was not asked, or was asked after
    /// the first [`PROFILE_BITS`].
    fn profile_bit(&self, profile: ProfileId) -> Option<u64> {
        self.asked
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .iter()
            .position(|&asked| asked == profile)
            .filter(|&position| position < PROFILE_BITS)
            .map(|position| 1 << position)
    }

    /// Note `profile` as one signatures are or may be asked under: a
    /// sweep notes the one each candidate's own run would ask under.
    pub fn note_profile(&self, profile: ProfileId) {
        let mut asked = self.asked.lock().unwrap_or_else(|error| error.into_inner());
        if !asked.contains(&profile) {
            asked.push(profile);
        }
    }

    /// The profiles signatures were asked under so far, or may be (see
    /// [`StoredReads::note_profile`]): callers decompiled under different
    /// profiles ask under different ones.
    pub fn asked_profiles(&self) -> Vec<ProfileId> {
        self.asked
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    /// Forget the signatures of the functions for which `settled` holds,
    /// under every profile, once the reader holds more than `kept`
    /// functions and profiles: answers no caller still to be analyzed asks
    /// for. A later read of one works it out again, to the same answer.
    pub(crate) fn forget_signatures(&self, kept: usize, mut settled: impl FnMut(u64) -> bool) {
        let mut partitions = self
            .signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if partitions.len() <= kept {
            return;
        }
        for (_, signatures) in &mut partitions.0 {
            signatures.by_entry.retain(|&entry, _| !settled(entry));
            signatures.by_id.retain(|&(entry, _), _| !settled(entry));
        }
    }

    /// Whether the signature of the function at `entry` under the profile
    /// `profile` is already known to this reader.
    pub fn knows_signature(&self, entry: u64, profile: ProfileId) -> bool {
        let bit = self.profile_bit(profile);
        self.signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(signature_partition(profile))
            .and_then(|signatures| signatures.get(entry, profile, bit))
            .is_some()
    }

    /// Remember `signature` as the answer of [`StoredReads::body_signature`]
    /// for the function at `entry` under each of the profiles `profiles`:
    /// what the sweep's own decompilation of that function found it to be,
    /// from the same graph and the same recovered function a read would make
    /// (see `pipeline::SignatureFork`). The answer a read already holds is
    /// kept; both are the same answer. The answer is kept once for all of
    /// them (see [`Signatures`]).
    pub fn publish_signature(
        &self,
        entry: u64,
        profiles: &[ProfileId],
        signature: Option<Arc<BodySignature>>,
    ) {
        let mut partitions: Vec<(SignaturePartition, Vec<(ProfileId, Option<u64>)>)> = Vec::new();
        for &profile in profiles {
            let partition = signature_partition(profile);
            let keyed = (profile, self.profile_bit(profile));
            match partitions.iter_mut().find(|(held, _)| *held == partition) {
                Some((_, profiles)) => profiles.push(keyed),
                None => partitions.push((partition, vec![keyed])),
            }
        }
        let mut signatures = self
            .signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if signatures.len() < MAX_CACHED {
            for (partition, profiles) in partitions {
                signatures
                    .entry(partition)
                    .insert(entry, &profiles, &signature);
            }
        }
    }

    /// Whether some direct call or jump of the image may reach `entry`, as
    /// the image's caller index (the return-types layer) reads its bytes;
    /// `None` when the image has no index.
    pub fn may_be_called(&self, entry: u64) -> Option<bool> {
        Some(self.caller_index()?.is_direct_target(entry))
    }

    /// Whether a direct call of the ARM32 image enters `address` in `mode`
    /// (the called-starts layer, see `arm32_calls`), from the image's
    /// direct-call index, built once; `false` when the image has none.
    pub fn called_start(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.image()
            .is_some_and(|image| image.info.architecture == "arm")
            && self
                .arm_calls(&[])
                .is_some_and(|index| index.called(address, mode))
    }

    /// The direct-call index of the ARM32 or AArch64 image, when it has one.
    /// `starts` are the functions the image lists, if it does; every call for
    /// one image gives the same.
    pub(super) fn arm_calls(&self, starts: &[u64]) -> Option<Arc<super::arm32_calls::Arm32Calls>> {
        use super::arm32_calls::Arm32Calls;
        let mut calls = self
            .arm32_calls
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(known) = &*calls {
            return known.clone();
        }
        let image = self.image()?;
        let a64 = crate::aarch64::is_aarch64(&image.info.architecture);
        let built = if a64 {
            if starts.is_empty() {
                Arm32Calls::of_aarch64(image)
            } else if starts.len() <= Arm32Calls::MAX_ARGUMENT_STARTS {
                Some(Arm32Calls::of_aarch64_starts(starts))
            } else {
                None
            }
        } else {
            Arm32Calls::build(image)
        }
        .map(Arc::new);
        if image.capture_failure().is_some() || a64 && super::cancel::requested() {
            // Never publish a cancelled scan or a failed capture read.
            return None;
        }
        *calls = Some(built.clone());
        built
    }

    /// A reader of `image` alone (tests).
    #[cfg(test)]
    pub(crate) fn of_image(image: Image) -> Self {
        let reads = Self::new(PathBuf::new(), String::new());
        assert!(reads.image.set(Some(Box::new(image))).is_ok());
        reads
    }

    /// The caller-widths index of an ARM32 ELF executable, built once.
    pub(super) fn arm32_caller_widths(
        &self,
    ) -> Option<Arc<super::arm32_caller_widths::CallerWidths>> {
        let calls = self.arm_calls(&[])?;
        let mut widths = self
            .arm32_caller_widths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(known) = &*widths {
            return known.clone();
        }
        let image = self.image()?;
        let built = super::arm32_caller_widths::CallerWidths::build(image, &calls).map(Arc::new);
        if image.capture_failure().is_some() || super::cancel::requested() {
            // Never publish a cancelled scan or a failed capture read.
            return None;
        }
        *widths = Some(built.clone());
        built
    }

    pub fn discovered_arm32_tail_entry(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        if super::cancel::requested() {
            return false;
        }
        let mut entries = self
            .arm32_tail_entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if entries.is_none() {
            *entries = self.read_arm32_tail_entries();
        }
        entries.as_ref().is_some_and(|entries| {
            entries
                .binary_search_by_key(&address, |&(address, _)| address)
                .is_ok_and(|slot| entries[slot].1 == mode)
        })
    }

    fn read_arm32_tail_entries(&self) -> Option<Vec<(u64, crate::arm32::ArmMode)>> {
        use crate::discovery::{CandidateEvidence, DiscoveryPolicy, discover_with_policy};
        use crate::function_index::{self, DISCOVERY_LIMITS, Stored, evidence};

        let image = self.image()?;
        if image.info.format != "elf" || image.info.architecture != "arm" {
            return Some(Vec::new());
        }
        if image.capture_failure().is_some() {
            return None;
        }
        let mut entries = if let Ok(Stored::Ready(index)) =
            function_index::load(&self.root, &self.binary_id)
            && index.is_arm32_tail_evidence_index()
        {
            (0..index.len())
                .filter_map(|ordinal| {
                    let function = index.function(ordinal);
                    function
                        .has_evidence(evidence::TAIL_JUMP)
                        .then_some((function.address, function.arm_mode()?))
                })
                .collect()
        } else {
            // Recompute the same v134 ARM evidence. User-defined entries
            // and new discovery options do not enter this policy.
            let result = discover_with_policy(image, DISCOVERY_LIMITS, DiscoveryPolicy::CURRENT);
            let mut entries: Vec<_> = result
                .candidates
                .into_iter()
                .filter_map(|function| {
                    function
                        .evidence
                        .iter()
                        .any(|evidence| matches!(evidence, CandidateEvidence::TailJump { .. }))
                        .then_some((function.address, function.arm_mode?))
                })
                .collect();
            entries.sort_unstable_by_key(|&(address, _)| address);
            entries
        };
        if let Some(reset) = crate::discovery::arm32_direct_reset_target(image) {
            // Discovery names the reset path separately so it can be inspected.
            // The reset vector's jump does not pass it an AAPCS32 frame.
            entries.retain(|&(address, _)| address != reset);
        }
        (image.capture_failure().is_none() && !super::cancel::requested()).then_some(entries)
    }

    /// The image's unwind rows (the unwind-parts layer, see
    /// `unwind_parts`), read once; `None` when the image has none.
    fn unwind_index(&self) -> Option<(&Image, Arc<super::unwind_parts::UnwindIndex>)> {
        let image = self.image()?;
        let mut index = self
            .unwind
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let index = match &*index {
            Some(known) => known.clone(),
            None => {
                let built = super::unwind_parts::UnwindIndex::build(image).map(Arc::new);
                if super::cancel::requested() || image.capture_failure().is_some() {
                    // Rows cut short by cancellation or a failed read of the verified
                    // capture are not kept.
                    return None;
                }
                *index = Some(built.clone());
                built
            }
        }?;
        Some((image, index))
    }

    /// What the unwind tables say about the function start `entry` (the
    /// unwind-parts layer), see `CalleeSource::unwind_entry`.
    pub fn unwind_entry(&self, entry: u64) -> Option<Arc<super::unwind_parts::UnwindEntry>> {
        self.unwind_entry_for(entry, true)
    }

    pub(crate) fn unwind_entry_for(
        &self,
        entry: u64,
        x64_evidence: bool,
    ) -> Option<Arc<super::unwind_parts::UnwindEntry>> {
        self.unwind_entry_with(entry, x64_evidence, false)
    }

    /// See `CalleeSource::unwind_entry_with`.
    pub(crate) fn unwind_entry_with(
        &self,
        entry: u64,
        x64_evidence: bool,
        branch_owner: bool,
    ) -> Option<Arc<super::unwind_parts::UnwindEntry>> {
        let (image, index) = self.unwind_index()?;
        let found = index
            .entry_with(image, entry, x64_evidence, branch_owner)
            .map(Arc::new);
        (image.capture_failure().is_none())
            .then_some(found)
            .flatten()
    }

    /// The XMM registers the unwind codes of the PE32+ function at `entry`
    /// save (the floats-and-saves layer), see
    /// `CalleeSource::saved_vector_registers`.
    pub fn saved_vector_registers(&self, entry: u64) -> Option<u16> {
        let (image, index) = self.unwind_index()?;
        let found = index.saved_vector_registers(image, entry);
        (image.capture_failure().is_none())
            .then_some(found)
            .flatten()
    }

    /// The XMM argument registers the function at `entry` reads (the
    /// floats-and-saves layer), see `CalleeSource::float_argument_reads`.
    /// A PLT stub of one of the image's own exports is read as the image's
    /// definition of the symbol.
    /// Under a console convention, the floating-point argument registers
    /// (bit 0 for `f1` or `$f12`) the function and those it hands them on
    /// to read, when it reads any.
    pub fn float_argument_reads(&self, entry: u64, convention: CallConvention) -> Option<u8> {
        if matches!(
            convention,
            CallConvention::Ppc32Sysv | CallConvention::Xbox360 | CallConvention::R5900Eabi64
        ) {
            let mask = resolve_reads_with(
                entry,
                convention == CallConvention::R5900Eabi64,
                |address| self.body(address, convention),
            )?;
            return Some((mask >> CONSOLE_FLOATS) as u8).filter(|&floats| floats != 0);
        }
        if convention != CallConvention::SysvAmd64 {
            return None;
        }
        let image = self.image()?;
        let entry = crate::analysis::plt_export_definition(image, entry).unwrap_or(entry);
        if !image.is_executable_address(entry) {
            return None;
        }
        let reads = self.body(entry, convention)?;
        (image.capture_failure().is_none()).then_some(reads.floats)
    }

    /// The code at the landing pad `pad` decoded as a routine of its own
    /// (the unwind-parts layer), see `CalleeSource::landing_pad_graph`:
    /// the graph analysis from `pad`, under the bounds of
    /// `unwind_parts::PAD_LIMITS`. Not kept.
    pub fn landing_pad_graph(&self, pad: u64) -> Option<Arc<crate::analysis::FunctionGraph>> {
        let image = self.image()?;
        let graph =
            crate::analysis::analyze_function(image, pad, super::unwind_parts::PAD_LIMITS).ok()?;
        image.capture_failure().is_none().then(|| Arc::new(graph))
    }

    /// The unwind row that covers `address` and is no part of another
    /// function (the unwind-parts layer), see `CalleeSource::unwind_owner`.
    pub fn unwind_owner(&self, address: u64) -> Option<super::unwind_parts::OwnerRow> {
        let (image, index) = self.unwind_index()?;
        let found = index.owner(image, address);
        (image.capture_failure().is_none())
            .then_some(found)
            .flatten()
    }

    /// Whether a table the loader reads exports the function at `entry` to
    /// other modules (the call-boundaries layer), see
    /// `CalleeSource::exported_entry`. An image whose export tables could
    /// not be read whole within the bound exports every function.
    pub fn exported_entry(&self, entry: u64) -> bool {
        let Some(image) = self.image() else {
            return false;
        };
        let exports = {
            let mut exports = self
                .exports
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            match &*exports {
                Some(known) => known.clone(),
                None => {
                    let read = image.exported_entries(MAX_EXPORTS).map(Arc::new);
                    if image.capture_failure().is_some() {
                        // Tables cut short by a failed read of the verified
                        // capture are not kept.
                        return true;
                    }
                    *exports = Some(read.clone());
                    read
                }
            }
        };
        exports.is_none_or(|exports| exports.binary_search(&entry).is_ok())
    }

    /// The argument registers and incoming stack slots the function at
    /// `entry` reads (the call-boundaries layer), see
    /// `CalleeSource::stack_argument_reads`. A PLT stub of one of the
    /// image's own exports, at `entry` or where a body's tail jump goes, is
    /// read as the image's definition of the symbol.
    pub fn stack_argument_reads(
        &self,
        entry: u64,
        convention: CallConvention,
    ) -> Option<super::stack_arguments::StackReads> {
        self.stack_argument_reads_for(entry, convention, false)
    }

    pub(crate) fn stack_argument_reads_for(
        &self,
        entry: u64,
        convention: CallConvention,
        cover_stores: bool,
    ) -> Option<super::stack_arguments::StackReads> {
        if !super::stack_arguments::takes_stack_arguments(convention) {
            return None;
        }
        let image = self.image()?;
        // A PLT stub, or the import slot a body jumps through, of a symbol
        // the image defines: that definition.
        let definition = |address: u64| {
            crate::analysis::plt_export_definition(image, address)
                .or_else(|| {
                    image
                        .elf_slot_definitions()
                        .get(&address)
                        .map(|definition| definition.address)
                })
                .unwrap_or(address)
        };
        let entry = definition(entry);
        let slots = super::stack_arguments::resolve_slots(entry, |address| {
            let address = definition(address);
            if !image.is_executable_address(address) {
                return None;
            }
            let reads = self.body(address, convention)?;
            let (direct, handed) = reads.stack_masks(cover_stores);
            Some((
                direct,
                handed
                    .map(|(destination, mask)| (definition(destination), mask))
                    .collect(),
            ))
        })?;
        let registers = self.argument_reads(entry, convention).unwrap_or(0);
        (image.capture_failure().is_none())
            .then_some(super::stack_arguments::StackReads { registers, slots })
    }

    /// Reuse the cached direct body. A jump handing its stack on may hide
    /// a wider load, as may an incomplete body.
    pub(crate) fn stack_argument_widths(
        &self,
        entry: u64,
        convention: CallConvention,
    ) -> Option<super::stack_arguments::StackWidths> {
        let image = self.image()?;
        let entry = crate::analysis::plt_export_definition(image, entry).unwrap_or(entry);
        if !image.is_executable_address(entry) {
            return None;
        }
        let reads = self.body(entry, convention)?;
        let mut widths = reads.stack_widths;
        widths.exact &= reads.exact && reads.stack_forwarded.is_empty();
        (widths.bytes.iter().any(|&width| width != 0) && image.capture_failure().is_none())
            .then_some(widths)
    }

    /// Whether every caller in the image ignores the result of the function
    /// at `entry` (the return-types layer, see `return_uses`), read once per
    /// process from the image's caller index, itself built once.
    pub fn unread_result(&self, entry: u64) -> Option<Arc<UnreadResult>> {
        if let Some(known) = self
            .unread
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&entry)
        {
            return known.clone();
        }
        let index = self.caller_index()?;
        let found = index.unread_result_without_float_calls(entry).map(Arc::new);
        if self.capture_failed() {
            // The index read its code from the capture, and a read failed:
            // the answer is not remembered (see `Image::capture_failure`).
            return found;
        }
        let mut unread = self
            .unread
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if unread.len() < MAX_CACHED {
            unread.insert(entry, found.clone());
        }
        found
    }

    /// As `unread_result` with the calls a floating-point result register
    /// reaches (`ReachedCalls::float`, `float_read`, `float_callees`), which
    /// a profile from semantic bit 91 on asks for a function that leaves a
    /// floating-point value at a return. Not remembered: few functions do,
    /// and each is asked once.
    pub fn unread_result_with_float_calls(&self, entry: u64) -> Option<Arc<UnreadResult>> {
        self.caller_index()?.unread_result(entry).map(Arc::new)
    }

    /// As `unread_result_handed_on` with those calls.
    pub fn unread_result_handed_on_with_float_calls(
        &self,
        entry: u64,
    ) -> Option<Arc<UnreadResult>> {
        self.caller_index()?
            .unread_result_handed_on(entry)
            .map(Arc::new)
    }

    /// What the callers in the image do with the second integer return
    /// register after a call of the function at `entry` (the pair-results
    /// layer, see `pair_results`): from the x86-64 caller index, or the
    /// AArch64 call index, each built once; read once per process.
    pub fn second_result(&self, entry: u64) -> Option<Arc<SecondResult>> {
        if let Some(known) = self
            .second
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&entry)
        {
            return known.clone();
        }
        let image = self.image()?;
        let found = match image.info.architecture.as_str() {
            // With the calls RDX reaches, which only a profile from
            // semantic bit 92 on is shown
            // (`pair_results::visible_second_result`).
            "x86_64" => self.caller_index()?.second_result_with_calls(entry),
            "aarch64" => self
                .a64_callers()?
                .second_result(entry)
                .filter(|answer| match answer {
                    // Every caller overwrites X1 only if every caller is a
                    // direct call the index saw.
                    SecondResult::Overwritten { .. } => !self.handed_out(image, entry),
                    _ => true,
                }),
            _ => None,
        }
        .map(Arc::new);
        if self.capture_failed() {
            // The index read its code from the capture, and a read failed:
            // the answer is not remembered (see `Image::capture_failure`).
            return found;
        }
        let mut second = self
            .second
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if second.len() < MAX_CACHED {
            second.insert(entry, found.clone());
        }
        found
    }

    /// As `unread_result`, where a caller that hands the result on to
    /// callers that ignore it does not read it (the source-structure layer,
    /// `CallerIndex::unread_result_handed_on`), read once per process.
    pub fn unread_result_handed_on(&self, entry: u64) -> Option<Arc<UnreadResult>> {
        if let Some(known) = self
            .unread_handed_on
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&entry)
        {
            return known.clone();
        }
        let index = self.caller_index()?;
        let found = index
            .unread_result_handed_on_without_float_calls(entry)
            .map(Arc::new);
        if self.capture_failed() {
            // The index read its code from the capture, and a read failed:
            // the answer is not remembered (see `Image::capture_failure`).
            return found;
        }
        let mut unread = self
            .unread_handed_on
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if unread.len() < MAX_CACHED {
            unread.insert(entry, found.clone());
        }
        found
    }

    /// Whether the AArch64 Mach-O image may hand out `entry` other than by
    /// a direct call: an address its data or loader metadata forms
    /// (`A64Taken`, or no answer), or an external symbol of its symbol
    /// table.
    fn handed_out(&self, image: &Image, entry: u64) -> bool {
        let taken = {
            let mut taken = self
                .a64_taken
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            if taken.is_none() {
                let built = A64Taken::build(image).map(Arc::new);
                if image.capture_failure().is_some() {
                    return true;
                }
                *taken = Some(built);
            }
            taken.clone().flatten()
        };
        if taken.is_none_or(|taken| taken.contains(entry)) {
            return true;
        }
        match image.macho_entry_metadata(entry) {
            Ok(Some(metadata)) => {
                metadata.symbols.truncated
                    || metadata
                        .symbols
                        .entries
                        .get(&entry)
                        .is_some_and(|symbol| symbol.dynamic)
            }
            _ => true,
        }
    }

    fn a64_callers(&self) -> Option<Arc<A64Callers>> {
        let mut callers = self
            .a64_callers
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(known) = &*callers {
            return known.clone();
        }
        let image = self.image()?;
        let built = A64Callers::build(image).map(Arc::new);
        if image.capture_failure().is_some() {
            // An index cut short by a failed read of the verified capture
            // is not kept, and the sweep keeps nothing computed after it.
            return None;
        }
        *callers = Some(built.clone());
        built
    }

    /// Whether a read of the image's verified capture failed.
    fn capture_failed(&self) -> bool {
        self.image()
            .is_some_and(|image| image.capture_failure().is_some())
    }

    /// The image's caller index (the return-types layer), built once.
    pub(crate) fn caller_index(&self) -> Option<Arc<CallerIndex>> {
        let mut callers = self
            .callers
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(known) = &*callers {
            return known.clone();
        }
        let image = self.image()?;
        let built = CallerIndex::build(image).map(Arc::new);
        if image.capture_failure().is_some() {
            // An index cut short by a failed read of the verified capture
            // is not kept, and the sweep keeps nothing computed after it.
            return None;
        }
        *callers = Some(built.clone());
        built
    }

    /// The argument registers of `convention` that the function at `entry`
    /// reads, as a mask over [`argument_registers`]; see
    /// [`resolve_reads`]. Under AAPCS32 (IR schema 61) an empty answer is
    /// given only when it is exact ([`BodyReads::exact`], nothing handed
    /// on): the caller then passes no argument at all.
    ///
    /// For the Xbox 360 the answer has the arguments the function takes but
    /// does not read as well (`return_uses_arguments`).
    pub fn argument_reads(&self, entry: u64, convention: CallConvention) -> Option<u32> {
        let mask = self.own_argument_reads(entry, convention)?;
        if convention != CallConvention::Xbox360 {
            return Some(mask);
        }
        let reads = if mask == NO_ARGUMENTS { 0 } else { mask };
        // A floating-point argument leaves an integer register out.
        if self.float_argument_reads(entry, convention).is_some() {
            return Some(mask);
        }
        let unread = self
            .caller_index()
            .map_or(0, |index| index.unread_arguments(entry, reads as u8));
        Some(if unread == 0 {
            mask
        } else {
            reads | u32::from(unread)
        })
    }

    fn own_argument_reads(&self, entry: u64, convention: CallConvention) -> Option<u32> {
        let takes_nothing = match convention {
            CallConvention::Ppc32Sysv | CallConvention::Xbox360 => {
                self.body(entry, convention).is_some_and(|reads| {
                    reads.whole
                        && reads.direct == 0
                        && reads.forwarded.is_empty()
                        && reads.moved.is_empty()
                })
            }
            CallConvention::R5900Eabi64 => {
                reads_nothing(entry, |address| self.body(address, convention))
            }
            _ => false,
        };
        if takes_nothing {
            return Some(NO_ARGUMENTS);
        }
        let mask = resolve_reads_with(
            entry,
            convention == CallConvention::R5900Eabi64,
            |address| self.body(address, convention),
        )?;
        if mask == 0 && convention == CallConvention::Aapcs32 {
            return (resolve_exact_reads(entry, |address| self.body(address, convention))
                == Some(0))
            .then_some(0);
        }
        if matches!(
            convention,
            CallConvention::Ppc32Sysv | CallConvention::Xbox360 | CallConvention::R5900Eabi64
        ) {
            // The vector registers an Xbox 360 function reads keep their bits.
            return Some(mask & !FLOAT_READS);
        }
        Some(mask)
    }

    fn closed_body(
        &self,
        entry: u64,
        convention: CallConvention,
        pe_zeroed: bool,
    ) -> Option<CachedBody> {
        // A body the Thumb coprocessor layer reads differently is not
        // closed for a caller under the layer: the earlier lift modeled a
        // word of the coprocessor space as an operation it is not.
        if THUMB_COPROCESSORS.with(std::cell::Cell::get)
            && self
                .cached_body(entry, convention)
                .is_some_and(|reads| reads.thumb_coprocessors.is_some())
        {
            return None;
        }
        let key = (entry, std::mem::discriminant(&convention), pe_zeroed);
        if let Some(known) = self
            .closed
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&key)
        {
            return known.clone();
        }
        let image = self.image()?;
        let (plain, found) = analyze_pair(image, entry, convention, pe_zeroed);
        if image.capture_failure().is_some() {
            // As for `body`: an answer a failed read cut short is not kept.
            return found;
        }
        // The plain answer of the same traversal, for `body`.
        {
            let mut bodies = self
                .bodies
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            if bodies.len() < MAX_CACHED {
                bodies.entry((key.0, key.1)).or_insert(plain);
            }
        }
        let mut closed = self
            .closed
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if closed.len() < MAX_CACHED {
            closed.insert(key, found.clone());
        }
        found
    }

    /// The argument registers of `convention` that the function at `entry`
    /// reads, when its body and every body it forwards a register to are
    /// closed ([`analyze_closed`], [`resolve_closed`]); the valid-C layer.
    /// `import_reads` gives the argument registers an import thunk's import
    /// reads (from its prototype).
    pub fn closed_argument_reads(
        &self,
        entry: u64,
        convention: CallConvention,
        import_reads: impl FnMut(u64) -> Option<u32>,
    ) -> Option<u32> {
        // Console code: a closed body does not say which registers it hands
        // on as another argument (`BodyReads::moved`), and `argument_reads`
        // has its own answer for a function that takes none.
        if matches!(
            convention,
            CallConvention::Ppc32Sysv | CallConvention::Xbox360 | CallConvention::R5900Eabi64
        ) {
            return None;
        }
        let mut eligible = convention == CallConvention::MicrosoftX64
            && PE_ZEROED_ARGUMENTS.with(std::cell::Cell::get);
        resolve_closed(
            entry,
            |address| {
                let body = self.closed_body(address, convention, eligible)?;
                // A wrapper has one destination. At the first other body,
                // every remaining path uses the original summaries.
                eligible &= matches!(body, CachedBody::Wrapper(_));
                Some(body.original())
            },
            import_reads,
        )
    }
}

/// The argument registers the function at `entry` reads, as
/// [`resolve_reads`] follows them, when every body the walk looks at has
/// an answer: a forwarded register whose destination has none leaves the
/// whole answer `None`. A register handed to an import thunk is read when
/// the import's prototype has a parameter in it (`import_reads`, `None`
/// without a prototype, which leaves the answer `None`); a thunk at `entry`
/// itself has no answer, its count being its prototype's. As for
/// [`resolve_reads`], a function already on the chain (recursion), one past
/// the depth ([`MAX_DEPTH`]) and one past the body budget ([`MAX_BODIES`])
/// read nothing more, and a register handed through a pointer is not read.
pub fn resolve_closed(
    entry: u64,
    mut body: impl FnMut(u64) -> Option<ClosedBody>,
    mut import_reads: impl FnMut(u64) -> Option<u32>,
) -> Option<u32> {
    fn visit(
        reads: BodyReads,
        chain: &mut Vec<u64>,
        budget: &mut usize,
        body: &mut dyn FnMut(u64) -> Option<ClosedBody>,
        import_reads: &mut dyn FnMut(u64) -> Option<u32>,
    ) -> Option<u32> {
        let mut mask = reads.direct;
        if chain.len() > MAX_DEPTH {
            return Some(mask);
        }
        for &(destination, handed) in &reads.forwarded {
            if handed & !mask == 0 || chain.contains(&destination) {
                continue;
            }
            let Some(left) = budget.checked_sub(1) else {
                break;
            };
            *budget = left;
            let read = match body(destination)? {
                ClosedBody::Thunk => import_reads(destination)?,
                ClosedBody::Body(inner) => {
                    chain.push(destination);
                    let read = visit(inner, chain, budget, body, import_reads);
                    chain.pop();
                    read?
                }
            };
            mask |= handed & read;
        }
        Some(mask)
    }
    let ClosedBody::Body(reads) = body(entry)? else {
        return None;
    };
    let mut budget = MAX_BODIES - 1;
    visit(
        reads,
        &mut vec![entry],
        &mut budget,
        &mut body,
        &mut import_reads,
    )
}

/// Whether the function at `entry` takes no register argument: no
/// argument register reaches a read in it or in the functions it hands
/// registers on to (within [`MAX_DEPTH`] functions and [`MAX_BODIES`]
/// bodies). Unlike [`resolve_reads`], which answers what is surely read,
/// this needs every body on the way read whole: the registers a body read
/// otherwise hands on all count as read. A function already on the chain
/// reads nothing more.
pub fn reads_nothing(entry: u64, mut body: impl FnMut(u64) -> Option<BodyReads>) -> bool {
    let mut budget = MAX_BODIES;
    let mut limited = |address: u64| {
        budget = budget.checked_sub(1)?;
        body(address)
    };
    // The argument registers the function may read; `None` when any may be.
    fn visit(
        entry: u64,
        chain: &mut Vec<u64>,
        body: &mut dyn FnMut(u64) -> Option<BodyReads>,
    ) -> Option<u32> {
        let reads = body(entry)?;
        if !reads.whole {
            return None;
        }
        let mut mask = reads.direct;
        let handed = reads
            .forwarded
            .iter()
            .any(|&(destination, _)| !chain.contains(&destination))
            || reads
                .moved
                .iter()
                .any(|&(destination, _, _)| !chain.contains(&destination));
        if handed && chain.len() + 1 >= MAX_DEPTH {
            return None;
        }
        chain.push(entry);
        let mut answers: HashMap<u64, Option<u32>> = HashMap::new();
        let mut ask = |destination: u64, chain: &mut Vec<u64>| -> Option<u32> {
            if chain.contains(&destination) {
                return Some(0);
            }
            if let Some(known) = answers.get(&destination) {
                return *known;
            }
            let answer = visit(destination, chain, body);
            answers.insert(destination, answer);
            answer
        };
        for &(destination, handed) in &reads.forwarded {
            mask |= handed & ask(destination, chain).unwrap_or(u32::MAX);
        }
        for &(destination, from, to) in &reads.moved {
            if ask(destination, chain).is_none_or(|read| read & to != 0) {
                mask |= from;
            }
        }
        chain.pop();
        Some(mask)
    }
    visit(entry, &mut Vec::new(), &mut limited) == Some(0)
}

/// The argument registers the function at `entry` reads, following what
/// each body forwards through at most [`MAX_DEPTH`] functions and
/// [`MAX_BODIES`] bodies in all. A function already on the chain
/// (recursion), one past the depth and one past the body budget read
/// nothing more. `None` when the function at `entry` itself has no answer.
pub fn resolve_reads(entry: u64, body: impl FnMut(u64) -> Option<BodyReads>) -> Option<u32> {
    resolve_reads_with(entry, false, body)
}

/// [`resolve_reads`]; with `adjacent`, a register a body hands on counts
/// only when the registers it reads or hands on to a read run unbroken
/// from the first argument register up to it. R5900 code leaves garbage
/// in the argument registers past those a call sets, and a callee that
/// reads one of those (`t1` when its caller set `a0` to `a3`) does not make
/// the caller's own `t1` an argument.
pub fn resolve_reads_with(
    entry: u64,
    adjacent: bool,
    mut body: impl FnMut(u64) -> Option<BodyReads>,
) -> Option<u32> {
    let mut budget = MAX_BODIES;
    let mut limited = |address: u64| {
        budget = budget.checked_sub(1)?;
        body(address)
    };
    fn visit(
        entry: u64,
        adjacent: bool,
        chain: &mut Vec<u64>,
        body: &mut dyn FnMut(u64) -> Option<BodyReads>,
    ) -> Option<u32> {
        let reads = body(entry)?;
        if chain.len() >= MAX_DEPTH {
            return Some(reads.direct);
        }
        chain.push(entry);
        let mut mask = reads.resolve(|destination| {
            if chain.contains(&destination) {
                None
            } else {
                visit(destination, adjacent, chain, body)
            }
        });
        chain.pop();
        if adjacent {
            let unbroken = |mask: u32| {
                let run = mask.trailing_ones();
                mask & 1u32.checked_shl(run).map_or(u32::MAX, |bit| bit - 1)
            };
            mask = reads.direct
                | unbroken(mask & INTEGER_READS)
                | unbroken((mask & FLOAT_READS) >> CONSOLE_FLOATS) << CONSOLE_FLOATS
                | unbroken(mask >> CONSOLE_VECTORS) << CONSOLE_VECTORS;
        }
        Some(mask)
    }
    visit(entry, adjacent, &mut Vec::new(), &mut limited)
}

/// As [`resolve_reads`], but only from exact answers
/// ([`BodyReads::exact`]): `None` unless the body at `entry` and every
/// body a handed register reaches is exact, within the same bounds. A
/// register handed back to a function already on the chain (recursion)
/// is not read by that path.
pub fn resolve_exact_reads(
    entry: u64,
    mut body: impl FnMut(u64) -> Option<BodyReads>,
) -> Option<u32> {
    let mut budget = MAX_BODIES;
    fn visit(
        entry: u64,
        chain: &mut Vec<u64>,
        budget: &mut usize,
        body: &mut dyn FnMut(u64) -> Option<BodyReads>,
    ) -> Option<u32> {
        *budget = budget.checked_sub(1)?;
        let reads = body(entry).filter(|reads| reads.exact)?;
        let mut mask = reads.direct;
        if reads
            .forwarded
            .iter()
            .all(|&(_, handed)| handed & !mask == 0)
        {
            return Some(mask);
        }
        if chain.len() >= MAX_DEPTH {
            return None;
        }
        chain.push(entry);
        for &(destination, handed) in &reads.forwarded {
            if handed & !mask == 0 || chain.contains(&destination) {
                continue;
            }
            let Some(read) = visit(destination, chain, budget, body) else {
                chain.pop();
                return None;
            };
            mask |= handed & read;
        }
        chain.pop();
        Some(mask)
    }
    visit(entry, &mut Vec::new(), &mut budget, &mut body)
}

#[cfg(test)]
#[path = "callee_reads_tests.rs"]
mod tests;
