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
use crate::ir::{BinaryOp, CallConvention, lift_function_for_schema};
use crate::ssa::Variable;

use super::calls::argument_registers;
use super::hir::{ArgLoc, Function, IssueKind, Op, Target, Terminator, ValueId};
use super::library_types::{BodyReturn, BodySignature};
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

impl BodyReads {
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
    let console = matches!(
        convention,
        CallConvention::Ppc32Sysv | CallConvention::R5900Eabi64
    );
    let mut operands: Vec<ValueId> = Vec::new();
    // Values the body only stores, decided below.
    let mut stored: Vec<ValueId> = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            let Some(value) = function.values.get(id as usize) else {
                continue;
            };
            operands.clear();
            match &value.op {
                Op::Call(site) => {
                    if let Target::Indirect { value } = site.target {
                        operands.push(value);
                    }
                    if let (Target::Direct { address }, Some(same)) = (site.target, site.convention)
                        && same == convention
                    {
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
    forwarded.sort_unstable();
    result.forwarded = forwarded;
    moved.sort_unstable();
    moved.dedup();
    result.moved = moved;
    result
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
/// ARM64X image, whose x64 ranges need the code map. Every other image
/// keeps the analyzer of sweeps v112 to v123, which reads PE x64 unwind
/// records only from read-only data (`PrePeUnwindInCode` is `Current`
/// without reading them from code).
fn pinned_analysis_profile(image: &Image) -> crate::analysis::AnalysisProfile {
    if image.info.format == "pe"
        && image.info.architecture == "aarch64"
        && image.pe_hybrid().is_none()
    {
        crate::analysis::AnalysisProfile::PreXbeKernelImports
    } else {
        crate::analysis::AnalysisProfile::PrePeUnwindInCode
    }
}

/// Bounds of the graph of a callee whose own signature the callee-types
/// layer reads: larger than a wrapper's, so most callees are read whole;
/// a callee past them has no signature.
const SIGNATURE_LIMITS: Limits = Limits {
    max_instructions: 4096,
    max_blocks: 512,
};

/// The signature the text of the function at `entry` gives itself when it
/// is decompiled on its own under `profile` (the callee-types layer, see
/// `library_types::BodySignature`). Only a whole graph whose text is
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
        pinned_analysis_profile(image),
        None,
    )
    .ok()?;
    if graph.status != crate::analysis::AnalysisStatus::Complete {
        return None;
    }
    let format = graph.format.clone();
    let architecture = graph.architecture.clone();
    let output = super::pipeline::run_owned_with(
        graph,
        &super::pipeline::Context::for_profile(profile),
        callees,
    );
    signature_of_output(&output, entry, &format, &architecture)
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
    // From row 83 a text that is partial only because a floating-point
    // value is not shown (`xmm_results`) still answers for its integer
    // parameters: that reason names an XMM0/V0 value the text leaves out at
    // a call or a return, and says nothing of what the body does with its
    // integer argument registers. Its result is not answered when the value
    // left out may be the result.
    let float_reason = |unknown: &crate::decompile::Unknown, kind| {
        unknown.reason == super::listing::issue_reason(kind)
    };
    let float_only = output.decompilation.status == crate::decompile::DecompilationStatus::Partial
        && super::profile::base_profile_id(output.profile.id)
            >= super::profile::SYSTEM_FLOAT_VALUES_PROFILE
        && output.decompilation.omitted_unknowns == 0
        && output.decompilation.unknowns.iter().all(|unknown| {
            float_reason(unknown, IssueKind::FloatReturnNotRendered)
                || float_reason(unknown, IssueKind::FloatCallArgumentNotRendered)
        });
    if output.decompilation.status != crate::decompile::DecompilationStatus::Complete && !float_only
    {
        return None;
    }
    let float_result = float_only
        && output
            .decompilation
            .unknowns
            .iter()
            .any(|unknown| float_reason(unknown, IssueKind::FloatReturnNotRendered));
    let emitted = output.emitted.as_ref()?;
    let typing = emitted.types.as_ref()?;
    let function = output.ssa.hir()?;
    let convention = super::calls::convention_for_image(format, architecture)?;
    let (params, typed) = typing.body_types(function, convention);
    let void = matches!(emitted.summary.returns, super::summary::Returns::Nothing)
        || output
            .decompilation
            .library_types
            .as_ref()
            .and_then(|types| types.returns.as_ref())
            .is_some_and(|returns| returns.ty == "void");
    let returns = match typed {
        _ if float_result => BodyReturn::Unknown,
        Some(ty) if !void => BodyReturn::Typed(ty),
        None if void => BodyReturn::Void,
        _ => BodyReturn::Unknown,
    };
    let name = emitted
        .summary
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
    // PowerPC code is read at the schema its sweeps lift it with: under the
    // base profile's schema most PowerPC instructions are opaque and no
    // argument register looks read.
    let schema = if crate::power::Variant::for_architecture(&image.info.architecture).is_some() {
        crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION
    } else if convention == CallConvention::R5900Eabi64 {
        // R5900 code likewise: the base schema leaves the EE's own
        // instructions opaque.
        crate::ir::R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION
    } else {
        profile.ir_schema
    };
    let ir = lift_function_for_schema(&graph, schema);
    let tail_jumps = super::pipeline::GraphSideInfo::from_graph(&graph).tail_jumps;
    let whole = graph.status == crate::analysis::AnalysisStatus::Complete
        && ir.opaque_count == 0
        && (ir.partial_count == 0
            || (convention == CallConvention::R5900Eabi64 && r5900_read_whole(&ir)));
    drop(graph);
    let options = BuildOptions {
        work_budget: WORK_BUDGET,
        call_results: true,
        ..BuildOptions::default()
    };
    let build = ssa_build::build(&ir, &options).ok()?;
    let mut reads = body_reads(&build.function, convention, &tail_jumps);
    // Floating-point arguments are not among the registers read here: a
    // body that names one is not known to take nothing.
    let floats = super::ssa_build::console_float_arguments(convention, ir.source_schema_version);
    reads.whole = whole
        && !build.function.vars.iter().any(|var| {
            matches!(&var.variable, Variable::Register { root } if floats.contains(&root.as_str()))
        });
    Some(reads)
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
    /// Callee signatures (the callee-types layer), by entry and profile.
    signatures: Mutex<HashMap<(u64, ProfileId), Option<Arc<BodySignature>>>>,
    /// The image's caller index (the return-types layer), built on first
    /// use; `Some(None)` when the image has none.
    callers: Mutex<Option<Option<Arc<CallerIndex>>>>,
    /// Unread-result answers (the return-types layer), by entry.
    unread: Mutex<HashMap<u64, Option<Arc<UnreadResult>>>>,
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
            signatures: Mutex::new(HashMap::new()),
            callers: Mutex::new(None),
            unread: Mutex::new(HashMap::new()),
        }
    }

    /// Set the input before publishing this private reader to sweep workers.
    pub(super) fn use_owned_snapshot(&mut self, snapshot: OwnedSnapshot) {
        self.snapshot = Some(snapshot);
    }

    fn image(&self) -> Option<&Image> {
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
        let key = (entry, profile.id);
        if let Some(known) = self
            .signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&key)
        {
            return known.clone();
        }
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
        let mut signatures = self
            .signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if signatures.len() < MAX_CACHED {
            signatures.insert(key, found.clone());
        }
        found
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
        let found = index.unread_result(entry).map(Arc::new);
        let mut unread = self
            .unread
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if unread.len() < MAX_CACHED {
            unread.insert(entry, found.clone());
        }
        found
    }

    fn caller_index(&self) -> Option<Arc<CallerIndex>> {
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
    /// [`resolve_reads`].
    pub fn argument_reads(&self, entry: u64, convention: CallConvention) -> Option<u32> {
        let takes_nothing = match convention {
            CallConvention::Ppc32Sysv => self.body(entry, convention).is_some_and(|reads| {
                reads.whole
                    && reads.direct == 0
                    && reads.forwarded.is_empty()
                    && reads.moved.is_empty()
            }),
            CallConvention::R5900Eabi64 => {
                reads_nothing(entry, |address| self.body(address, convention))
            }
            _ => false,
        };
        if takes_nothing {
            return Some(NO_ARGUMENTS);
        }
        resolve_reads_with(
            entry,
            convention == CallConvention::R5900Eabi64,
            |address| self.body(address, convention),
        )
    }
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
            let run = mask.trailing_ones();
            let below = 1u32.checked_shl(run).map_or(u32::MAX, |bit| bit - 1);
            mask = reads.direct | (mask & below);
        }
        Some(mask)
    }
    visit(entry, adjacent, &mut Vec::new(), &mut limited)
}

#[cfg(test)]
#[path = "callee_reads_tests.rs"]
mod tests;
