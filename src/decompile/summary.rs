//! Local function summary: what one function's own body says about its
//! interface, with no knowledge of its callers or callees.
//!
//! A parameter is an argument location of the image's convention whose
//! entry value the function really uses. Without a convention,
//! `elf_i386_words` can list inferred incoming words alone. The return
//! value is what reaches the return register at each return. A register is
//! preserved when the value at every return is the entry value itself;
//! only registers the body mentions are listed.
//! All of it is inference from one body: a parameter the function never
//! reads is not seen, and a register saved to the stack and restored is
//! not proven preserved until stack slots are tracked.

use serde::{Deserialize, Serialize};

use crate::ir::CallConvention;
use crate::ssa::Variable;

use super::calls::{
    CallTable, argument_registers, entry_stack_offset, incoming_stack_base, stack_pointer,
};
use super::confidence::Confidence;
use super::emit::{printed_operands_with_r5900, r5900_upper_observed_map, terminator_operands};
use super::hir::{Function, IntrinsicDef, Op, RetLoc, Terminator, ValueId, VarId};

pub const SUMMARY_SCHEMA_VERSION: u32 = 1;
/// Most stack parameters one summary lists.
pub const MAX_STACK_PARAMETERS: usize = 12;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ParamPlace {
    Register(VarId),
    /// Bytes above the stack pointer at function entry.
    Stack {
        offset: u32,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Param {
    pub place: ParamPlace,
    /// The register's name, or `stack_<offset>`.
    pub name: String,
    /// `Medium` for a known argument location the body uses. `Low` for
    /// gaps and for incoming stack words with no established convention.
    pub confidence: Confidence,
}

/// Whether returns leave a value of the function's own making in the
/// return register.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Returns {
    /// Every return does.
    Value,
    /// Some returns do; the others leave the entry value or an unknown.
    Sometimes,
    /// No return does.
    Nothing,
    /// The function has no return.
    NoReturn,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FunctionSummary {
    pub schema: u32,
    pub entry: u64,
    /// The function's own name, when a table of the image names its entry.
    /// Set by the caller that has the name source; `summarize` sees only
    /// the body.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The convention the parameters and the return value assume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convention: Option<CallConvention>,
    pub params: Vec<Param>,
    pub returns: Returns,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_register: Option<String>,
    /// Registers whose value at every return is their entry value.
    pub preserved: Vec<String>,
    /// Bytes the returns pop beyond the return address, when all agree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_pop_bytes: Option<u16>,
    pub return_count: u32,
    pub call_count: u32,
    pub tail_call_count: u32,
    /// The floats-and-saves layer: the XMM registers the function's x64
    /// unwind codes save (`CalleeSource::saved_vector_registers`), asked
    /// only for a Microsoft x64 function that stores the entry value of one
    /// of XMM6-XMM15.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saved_vectors: Option<u16>,
    /// Xbox 360: the parameters the body does not read, listed on the
    /// evidence of the rest of the image (`return_uses_arguments`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unread_params: Vec<String>,
}

impl FunctionSummary {
    /// Whether the listed parameters include both a general-purpose
    /// register and a floating-point register of the System V AMD64 or
    /// AAPCS64 conventions. The body shows each class in its own order but
    /// not how the two orders interleave, so a flat parameter list states
    /// an order between them the body does not establish.
    pub(crate) fn mixed_parameter_classes(&self) -> bool {
        let Some(float) = self
            .convention
            .and_then(super::xmm_results::FloatConvention::of)
            .filter(|float| {
                !matches!(
                    float,
                    super::xmm_results::FloatConvention::MicrosoftX64
                        | super::xmm_results::FloatConvention::R5900Eabi64
                        | super::xmm_results::FloatConvention::Ppc32Sysv
                        | super::xmm_results::FloatConvention::Ppc64
                )
            })
        else {
            return false;
        };
        let mut integer = false;
        let mut floating = false;
        for param in &self.params {
            if matches!(param.place, ParamPlace::Stack { .. }) {
                continue;
            }
            if float.argument_registers().contains(&param.name.as_str()) {
                floating = true;
            } else {
                integer = true;
            }
        }
        integer && floating
    }
}

fn register(function: &Function, root: &str) -> Option<VarId> {
    function
        .vars
        .iter()
        .position(|var| matches!(&var.variable, Variable::Register { root: name } if name == root))
        .map(|index| index as VarId)
}

/// The register root a value reads from, when it reads a whole register.
fn read_register_root(value: &crate::ir::Value) -> Option<&str> {
    let crate::ir::Value::Read { location } = value else {
        return None;
    };
    match location.as_ref() {
        crate::ir::Location::Register { slice } => Some(slice.root.as_str()),
        _ => None,
    }
}

/// Whether `op` reads the entry value `reading` only as the lane-preserving
/// destination of a scalar conversion of `root`: the conversion writes the
/// register and the old value fills only lanes its result does not use.
/// Such a read does not make the register an argument; the old value of an
/// argument register a function never takes an argument from is its
/// caller's scratch.
fn lane_preserving_use(function: &Function, reading: ValueId, op: &Op, root: &str) -> bool {
    let Op::Intrinsic { name, args } = op else {
        return false;
    };
    let Some(IntrinsicDef::Effect { effect, reads, .. }) = function.intrinsics.get(*name as usize)
    else {
        return false;
    };
    let Some(position) = args.iter().position(|&arg| arg == reading) else {
        return false;
    };
    let Some(var) = reads
        .get(position)
        .and_then(|&var| function.vars.get(usize::from(var)))
    else {
        return false;
    };
    if !matches!(&var.variable, Variable::Register { root: name } if name == root) {
        return false;
    }
    match effect.as_ref() {
        crate::ir::Effect::X86Float {
            op,
            register: slice,
            source,
            ..
        } => {
            // A conversion whose source is the same register reads its
            // value: `cvtss2sd xmm0, xmm0` takes the low lane of xmm0.
            slice.root == root
                && read_register_root(source) != Some(root)
                && matches!(
                    op,
                    crate::ir::X86FloatOp::FromSigned
                        | crate::ir::X86FloatOp::Widen
                        | crate::ir::X86FloatOp::Narrow
                        | crate::ir::X86FloatOp::SquareRoot
                )
        }
        crate::ir::Effect::Aarch64Float {
            op,
            operands,
            destination,
            merge_from,
            ..
        } => {
            destination.as_ref().is_some_and(|slice| slice.root == root)
                && merge_from.as_ref().is_some_and(|slice| slice.root == root)
                && !operands
                    .iter()
                    .any(|value| read_register_root(value) == Some(root))
                && matches!(
                    op,
                    crate::ir::Aarch64FloatOp::Abs
                        | crate::ir::Aarch64FloatOp::Negate
                        | crate::ir::Aarch64FloatOp::SquareRoot
                        | crate::ir::Aarch64FloatOp::Convert
                )
        }
        _ => false,
    }
}

/// Whether every use of `live` is a lane-preserving conversion of `root`
/// and none is a terminator's value. [`live`] is the value of the
/// register's entry.
pub(crate) fn only_lane_preserved(function: &Function, live: ValueId, root: &str) -> bool {
    let mut seen = false;
    let mut lane = true;
    for block in &function.blocks {
        if block.body.contains(&live) {
            return false;
        }
        block.term.for_each_operand(|operand| {
            if operand == live {
                lane = false;
            }
        });
    }
    for value in &function.values {
        value.op.for_each_operand(|operand| {
            if operand == live {
                seen = true;
                if !lane_preserving_use(function, live, &value.op, root) {
                    lane = false;
                }
            }
        });
    }
    seen && lane
}

/// Mark every value the function really reads: everything reached from
/// its stores, calls and other effects and from what its exits show.
///
/// A candidate argument list or an exit's observation only says a value
/// could be read; a recovered argument, an operand, a condition or a
/// returned value does read it. A join is read only when something reads
/// the join: a loop that merges an argument register's entry value with
/// what a call left in it, for the sake of a later call that shows no such
/// argument, does not read the register.
///
/// `call_boundaries` (the call-boundaries layer): a call's `Low` argument
/// that is the function's own untouched entry value of the same register
/// (a position the callee does not read, shown before a stack argument) is
/// no read of that register by the function.
pub(super) fn real_uses(
    function: &Function,
    calls: &CallTable,
    call_boundaries: bool,
) -> Vec<bool> {
    let mut used = vec![false; function.values.len()];
    let mut work: Vec<ValueId> = Vec::new();
    let mark = |id: ValueId, used: &mut Vec<bool>, work: &mut Vec<ValueId>| {
        if let Some(slot) = used.get_mut(id as usize)
            && !std::mem::replace(slot, true)
        {
            work.push(id);
        }
    };
    let mut operands = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            if function.is_root(id) {
                mark(id, &mut used, &mut work);
            }
        }
        terminator_operands(function, calls, index as u32, &mut operands);
        for &operand in &operands {
            mark(operand, &mut used, &mut work);
        }
        if let Terminator::Return {
            target: Some(target),
            ..
        } = &block.term
        {
            mark(*target, &mut used, &mut work);
        }
    }
    let (_, upper_observed) = r5900_upper_observed_map(function);
    while let Some(id) = work.pop() {
        match &function.value(id).op {
            Op::Phi { inputs, .. } => {
                for &(_, input) in inputs.iter() {
                    mark(input, &mut used, &mut work);
                }
            }
            Op::Result { of, .. } | Op::CallResult { call: of, .. } => {
                mark(*of, &mut used, &mut work);
            }
            _ => {
                printed_operands_with_r5900(function, calls, &upper_observed, id, &mut operands);
                if call_boundaries && let Some(call) = calls.of_value(id) {
                    let passed = |arg: &super::calls::RecoveredArg| {
                        arg.confidence == Confidence::Low
                            && matches!((arg.place, &function.value(arg.value).op),
                                (super::calls::ArgPlace::Register(var), Op::LiveIn(entry))
                                    if var == *entry)
                    };
                    operands.retain(|&operand| {
                        call.args
                            .iter()
                            .filter(|arg| arg.value == operand)
                            .all(|arg| !passed(arg))
                    });
                }
                for &operand in &operands {
                    mark(operand, &mut used, &mut work);
                }
            }
        }
    }
    used
}

/// Semantic bit 114: the stack arguments of a 32-bit x86 (PE) or AAPCS32
/// function, beyond what [`summarize`] lists. [`summarize`] takes a slot
/// for an argument only when the body never stores to it, so an argument
/// the body also changes (`while (n--)`) was read but not declared.
///
/// - A slot is an argument when some path from the entry reads it before a
///   store covers it: the value read is then the caller's.
/// - A 32-bit x86 function that returns with `ret N` removes N bytes of
///   arguments: N / 4 slots, read or not.
/// - The slots before the last one are arguments too.
///
/// Each slot is one word. Nothing in the lifted code of either target reads
/// two stack words as one value, so an argument of 64 bits is not told from
/// two of 32.
pub(crate) fn argument_slots(
    summary: &mut FunctionSummary,
    function: &Function,
    calls: &CallTable,
    call_boundaries: bool,
) {
    let Some(convention) = summary.convention else {
        return;
    };
    let popped = match convention {
        CallConvention::I386(call) if call.callee_pops % 4 == 0 => {
            usize::from(call.callee_pops / 4)
        }
        CallConvention::I386(_) | CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => 0,
        _ => return,
    };
    let Some(base) = incoming_stack_base(convention) else {
        return;
    };
    let word = super::calls::stack_argument_slot_bytes(convention);
    let listed = summary
        .params
        .iter()
        .filter(|param| matches!(param.place, ParamPlace::Stack { .. }))
        .count();
    // A count past the slots listed here would be cut short: such a
    // function keeps the slots its body reads.
    let mut count = listed.max(if popped <= MAX_STACK_PARAMETERS {
        popped
    } else {
        0
    });
    let sp = stack_pointer(convention).and_then(|root| register(function, root));
    if let Some(sp) = sp {
        let slots = |address: ValueId, bits: u16| {
            let start = entry_stack_offset(function, address, sp)?.checked_sub(base)?;
            let end = start.checked_add(i64::from(bits.div_ceil(8)))?;
            (start >= 0 && end > start && end <= word * MAX_STACK_PARAMETERS as i64)
                .then_some((start, end))
        };
        // Which accesses reach an argument slot, in block order: the bytes,
        // and whether the access stores.
        let mut accesses: Vec<Vec<(i64, i64, bool)>> = vec![Vec::new(); function.blocks.len()];
        let mut any = false;
        let mut used: Option<Vec<bool>> = None;
        for (block, found) in function.blocks.iter().zip(&mut accesses) {
            for &id in &block.body {
                let value = function.value(id);
                let (access, store) = match value.op {
                    Op::Load { addr, .. } => (slots(addr, value.bits), false),
                    Op::Store { addr, v, .. } => (slots(addr, function.value(v).bits), true),
                    _ => continue,
                };
                let Some((start, end)) = access else {
                    continue;
                };
                // A load nothing printed reads, such as a restore, reads no
                // argument.
                if !store
                    && !used.get_or_insert_with(|| real_uses(function, calls, call_boundaries))
                        [id as usize]
                {
                    continue;
                }
                any = true;
                found.push((start, end, store));
            }
        }
        if any {
            let whole = (1u32 << MAX_STACK_PARAMETERS) - 1;
            // The slots some path reaches each block with that nothing has
            // stored to: the caller's values.
            let mut entering = vec![0u32; function.blocks.len()];
            if let Some(first) = entering.first_mut() {
                *first = whole;
            }
            let mut read = 0u32;
            let mut changed = true;
            let mut rounds = 0;
            while changed && rounds <= function.blocks.len() + 1 {
                changed = false;
                rounds += 1;
                for (index, block) in function.blocks.iter().enumerate() {
                    let mut live = entering[index];
                    for &pred in &block.preds {
                        live |= entering.get(pred as usize).copied().map_or(0, |state| {
                            state & !stored_slots(&accesses[pred as usize], word)
                        });
                    }
                    if live != entering[index] {
                        entering[index] = live;
                        changed = true;
                    }
                }
            }
            for (index, found) in accesses.iter().enumerate() {
                let mut live = entering[index];
                for &(start, end, store) in found {
                    if store {
                        live &= !stored_slots(&[(start, end, true)], word);
                    } else {
                        for slot in start / word..=(end - 1) / word {
                            read |= live & (1 << slot);
                        }
                    }
                }
            }
            count = count.max((u32::BITS - read.leading_zeros()) as usize);
        }
    }
    if count == listed {
        return;
    }
    summary
        .params
        .retain(|param| !matches!(param.place, ParamPlace::Stack { .. }));
    // The register positions come before the first stack argument.
    for root in argument_registers(convention) {
        if !summary.params.iter().any(|param| param.name == *root) {
            summary.params.push(Param {
                place: ParamPlace::Register(register(function, root).unwrap_or(VarId::MAX)),
                name: (*root).to_owned(),
                confidence: Confidence::Low,
            });
        }
    }
    for slot in 0..count {
        let offset = (base + word * slot as i64) as u32;
        summary.params.push(Param {
            place: ParamPlace::Stack { offset },
            name: format!("stack_{offset:x}"),
            confidence: Confidence::Low,
        });
    }
}

/// The argument slots (bit `i` for slot `i`) that stores among `accesses`
/// write whole.
fn stored_slots(accesses: &[(i64, i64, bool)], word: i64) -> u32 {
    let mut stored = 0;
    for &(start, end, store) in accesses {
        if store {
            let (first, last) = ((start + word - 1) / word, end / word);
            for slot in first..last {
                stored |= 1 << slot;
            }
        }
    }
    stored
}

/// Xbox 360: list the integer parameters of `taken` (`r3` as bit 0) that the
/// summary of the body lacks. With a floating-point parameter the integer
/// registers do not count positions, and the list stays.
pub fn add_unread_parameters(summary: &mut FunctionSummary, function: &Function, taken: u32) {
    let registers = argument_registers(CallConvention::Xbox360);
    let listed = |params: &[Param], root: &str| params.iter().any(|param| param.name == root);
    if summary
        .params
        .iter()
        .any(|param| param.name.starts_with("ppc_f"))
    {
        return;
    }
    let count = (32 - (taken & 0xff).leading_zeros()) as usize;
    for (index, root) in registers.iter().enumerate().take(count) {
        if listed(&summary.params, root) {
            continue;
        }
        let at = index.min(summary.params.len());
        summary.params.insert(
            at,
            Param {
                place: ParamPlace::Register(register(function, root).unwrap_or(VarId::MAX)),
                name: (*root).to_owned(),
                confidence: Confidence::Low,
            },
        );
        summary.unread_params.push((*root).to_owned());
    }
}

/// Summarise a simplified function under the convention of its image.
///
/// With `float_parameters` (semantic rows 74 and 83) the parameters the
/// body reads from floating-point argument registers are listed too. Row
/// 74's convention passes the argument of a position in one of two
/// registers, but the System V AMD64 and AAPCS64 conventions of row 83
/// number their floating-point registers by value class, not by argument
/// position: for them the integer and floating-point registers the body
/// reads are listed as two ordered classes, and no C parameter order is
/// claimed between them. A floating-point position listed before a later
/// one the body reads is its floating-point register with `Low`
/// confidence, never the integer register of the same position.
pub fn summarize(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    float_parameters: bool,
    printed_stack_reads: bool,
    call_boundaries: bool,
) -> FunctionSummary {
    let used = real_uses(function, calls, call_boundaries);
    let live_in = |var: VarId| {
        function
            .values
            .iter()
            .position(|value| matches!(value.op, Op::LiveIn(same) if same == var))
    };
    let mut params = Vec::new();
    if let Some(convention) = convention {
        let registers = argument_registers(convention);
        let read: Vec<Option<(VarId, bool)>> = registers
            .iter()
            .map(|root| {
                let var = register(function, root)?;
                Some((var, live_in(var).is_some_and(|value| used[value])))
            })
            .collect();
        let integer_count = read
            .iter()
            .rposition(|entry| entry.is_some_and(|(_, used)| used))
            .map_or(0, |last| last + 1);
        let push_integer = |params: &mut Vec<Param>, index: usize| {
            let (var, confidence) = match read[index] {
                Some((var, true)) => (Some(var), Confidence::Medium),
                Some((var, false)) => (Some(var), Confidence::Low),
                None => (None, Confidence::Low),
            };
            params.push(Param {
                // A register the body never mentions has no variable; the
                // gap is still a parameter position.
                place: ParamPlace::Register(var.unwrap_or(VarId::MAX)),
                name: registers[index].to_owned(),
                confidence,
            });
        };
        let float = float_parameters
            .then(|| super::xmm_results::FloatConvention::of(convention))
            .flatten();
        let float_var = |root: &str, skip_lane_only: bool| {
            let var = register(function, root)?;
            let live = live_in(var)?;
            if !used[live]
                || (skip_lane_only && only_lane_preserved(function, live as ValueId, root))
            {
                return None;
            }
            Some(var)
        };
        // Register positions already listed, by class: the Microsoft x64
        // branch lists one position at a time (its floating-point
        // parameters replace the integer ones), the class branch lists the
        // integer class first.
        let integer_listed;
        if float == Some(super::xmm_results::FloatConvention::MicrosoftX64) {
            // Microsoft x64 passes the argument at position N in the Nth
            // integer register or in the Nth XMM register: one register per
            // position, so the floating-point value replaces the integer
            // one at its own position.
            let float = float.expect("the Microsoft x64 branch");
            let floats: Vec<Option<VarId>> = float
                .argument_registers()
                .iter()
                .enumerate()
                .map(|(index, root)| {
                    let integer = read
                        .get(index)
                        .copied()
                        .flatten()
                        .is_some_and(|(_, used)| used);
                    (!integer).then(|| float_var(root, false)).flatten()
                })
                .collect();
            let float_count = floats
                .iter()
                .rposition(Option::is_some)
                .map_or(0, |last| last + 1);
            let count = integer_count.max(float_count);
            for index in 0..count {
                if let Some(var) = floats.get(index).copied().flatten() {
                    params.push(Param {
                        place: ParamPlace::Register(var),
                        name: function.var_name(var),
                        confidence: Confidence::Medium,
                    });
                    continue;
                }
                push_integer(&mut params, index);
            }
            integer_listed = count;
        } else {
            for index in 0..integer_count {
                push_integer(&mut params, index);
            }
            integer_listed = integer_count;
            if let Some(float) = float {
                // System V AMD64 and AAPCS64 number their floating-point
                // argument registers by value class: the integer and
                // floating-point registers the body reads are two ordered
                // classes, and the merge of the orders (the C parameter
                // order) is not recoverable. Every read floating-point
                // position is listed, up to the last one; a gap before it is
                // its floating-point register, never the integer register of
                // the same position, which the body gives no reason to
                // prefer. A register whose entry value only a scalar
                // conversion's lane-preserving destination read uses is no
                // floating-point input (`only_lane_preserved`).
                let floats: Vec<Option<VarId>> = float
                    .argument_registers()
                    .iter()
                    .map(|root| float_var(root, true))
                    .collect();
                let float_count = floats
                    .iter()
                    .rposition(Option::is_some)
                    .map_or(0, |last| last + 1);
                for (index, root) in float
                    .argument_registers()
                    .iter()
                    .enumerate()
                    .take(float_count)
                {
                    match floats[index] {
                        Some(var) => params.push(Param {
                            place: ParamPlace::Register(var),
                            name: function.var_name(var),
                            confidence: Confidence::Medium,
                        }),
                        None => params.push(Param {
                            place: ParamPlace::Register(
                                register(function, root).unwrap_or(VarId::MAX),
                            ),
                            name: (*root).to_owned(),
                            confidence: Confidence::Low,
                        }),
                    }
                }
            }
        }
        // The Xbox 360's vector parameters, up to the last one the body reads.
        let vectors = super::ssa_build::console_vector_arguments(convention);
        let taken: Vec<Option<VarId>> = vectors.iter().map(|root| float_var(root, false)).collect();
        let last = taken.iter().rposition(Option::is_some);
        for (root, var) in vectors
            .iter()
            .zip(taken)
            .take(last.map_or(0, |last| last + 1))
        {
            params.push(Param {
                place: ParamPlace::Register(
                    var.or_else(|| register(function, root))
                        .unwrap_or(VarId::MAX),
                ),
                name: (*root).to_owned(),
                confidence: if var.is_some() {
                    Confidence::Medium
                } else {
                    Confidence::Low
                },
            });
        }
        // Stack parameters: slots above the incoming base that the body
        // loads and never stores. They follow a full set of register
        // parameters, which the heuristic adds at low confidence.
        if let (Some(base), Some(sp)) = (
            incoming_stack_base(convention),
            stack_pointer(convention).and_then(|root| register(function, root)),
        ) {
            let mut loaded = vec![false; MAX_STACK_PARAMETERS];
            let mut stored = vec![false; MAX_STACK_PARAMETERS];
            let word = super::calls::stack_argument_slot_bytes(convention);
            let slot = |address: ValueId| {
                let relative = entry_stack_offset(function, address, sp)?.checked_sub(base)?;
                (relative >= 0
                    && relative % word == 0
                    && (relative / word) < MAX_STACK_PARAMETERS as i64)
                    .then_some((relative / word) as usize)
            };
            for (id, value) in function.values.iter().enumerate() {
                match &value.op {
                    Op::Load { addr, .. } => {
                        // The use-types layer (`printed_stack_reads`): a
                        // load whose value nothing printed reads, such as
                        // an epilogue's restore of a register its caller
                        // saved, reads no argument.
                        if let Some(index) = slot(*addr)
                            && (!printed_stack_reads || used[id])
                        {
                            loaded[index] = true;
                        }
                    }
                    Op::Store { addr, .. } => {
                        if let Some(index) = slot(*addr) {
                            stored[index] = true;
                        }
                    }
                    _ => {}
                }
            }
            let stack = (0..MAX_STACK_PARAMETERS)
                .rposition(|index| loaded[index] && !stored[index])
                .map_or(0, |last| last + 1);
            if stack > 0 {
                for (index, root) in registers.iter().enumerate().skip(integer_listed) {
                    params.push(Param {
                        place: ParamPlace::Register(read[index].map_or(VarId::MAX, |(var, _)| var)),
                        name: (*root).to_owned(),
                        confidence: Confidence::Low,
                    });
                }
                for index in 0..stack {
                    let offset = (base + word * index as i64) as u32;
                    params.push(Param {
                        place: ParamPlace::Stack { offset },
                        name: format!("stack_{offset:x}"),
                        confidence: Confidence::Low,
                    });
                }
            }
        }
    }

    let mut return_count = 0u32;
    let mut tail_call_count = 0u32;
    let mut with_value = 0u32;
    let mut return_register = None;
    let mut pops: Option<Option<u16>> = None;
    let mut preserved: Option<Vec<VarId>> = None;
    for block in &function.blocks {
        let values = match &block.term {
            Terminator::Return {
                values,
                stack_pop_bytes,
                ..
            } => {
                return_count += 1;
                pops = Some(match pops {
                    None => Some(*stack_pop_bytes),
                    Some(Some(known)) if known == *stack_pop_bytes => Some(known),
                    Some(_) => None,
                });
                if let Some((RetLoc::Vector(var), _)) = super::emit::returned_at(function, values) {
                    // The return shows XMM0's value.
                    return_register = Some(function.var_name(var));
                    with_value += 1;
                } else if let Some(&(RetLoc::Integer(var), value)) = values
                    .iter()
                    .find(|(loc, _)| matches!(loc, RetLoc::Integer(_)))
                {
                    return_register = Some(function.var_name(var));
                    // A pair (the pair-results layer) is a value whatever
                    // its low half is.
                    if returned_value(function, var, value)
                        || super::emit::pair_returned(function, values).is_some()
                    {
                        with_value += 1;
                    }
                }
                values
            }
            Terminator::TailCall { values, .. } => {
                tail_call_count += 1;
                values
            }
            _ => continue,
        };
        let here: Vec<VarId> = values
            .iter()
            .filter_map(|&(loc, value)| match loc {
                RetLoc::Preserved(var)
                    if matches!(function.value(value).op, Op::LiveIn(same) if same == var) =>
                {
                    Some(var)
                }
                _ => None,
            })
            .collect();
        preserved = Some(match preserved {
            None => here,
            Some(known) => known.into_iter().filter(|var| here.contains(var)).collect(),
        });
    }
    let returns = if return_count == 0 {
        Returns::NoReturn
    } else if with_value == return_count {
        Returns::Value
    } else if with_value == 0 {
        Returns::Nothing
    } else {
        Returns::Sometimes
    };
    let call_count = calls.calls.iter().filter(|call| !call.tail).count() as u32;
    // A tail-called function's result is this function's result, so a
    // function whose only exits are tail calls returns what they return.
    let returns = match (returns, tail_call_count) {
        (Returns::NoReturn, 1..) => Returns::Sometimes,
        (returns, _) => returns,
    };
    FunctionSummary {
        schema: SUMMARY_SCHEMA_VERSION,
        entry: function.entry,
        name: None,
        convention,
        params,
        returns,
        return_register,
        preserved: preserved
            .unwrap_or_default()
            .into_iter()
            .map(|var| function.var_name(var))
            .collect(),
        stack_pop_bytes: pops.flatten(),
        return_count,
        call_count,
        tail_call_count,
        saved_vectors: None,
        unread_params: Vec::new(),
    }
}

/// Whether the value reaching the return register at a return is one the
/// function produced on every path: not the register's own entry value,
/// not an unbound result, and not a join that some path reaches with either. A
/// function that leaves the register alone on one path does not return a
/// value a caller could use.
pub fn returned_value(function: &Function, var: VarId, value: ValueId) -> bool {
    // Only an unknown, an entry value and a join need the walk below; any
    // other value is one the function produced.
    if !matches!(
        function.value(value).op,
        Op::Unknown { .. } | Op::LiveIn(_) | Op::Phi { .. }
    ) {
        return true;
    }
    // Most walks meet a few joins: the lists stay on the stack.
    let mut seen: smallvec::SmallVec<[ValueId; 16]> = smallvec::SmallVec::new();
    let mut work: smallvec::SmallVec<[(ValueId, u8); 16]> = smallvec::smallvec![(value, 0u8)];
    while let Some((id, depth)) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        match &function.value(id).op {
            // An explicit DIT read after a clobber still produces a return
            // value. Its operand is unknown rather than an untouched result
            // register, so the printer keeps it visible.
            Op::Unknown { var: source, .. }
                if matches!(
                    &function.vars[usize::from(*source)].variable,
                    Variable::Register { root } if root == "dit"
                ) => {}
            Op::Unknown { .. } => return false,
            Op::LiveIn(same) if *same == var && !function.returns_first_argument => return false,
            Op::Phi { inputs, .. } if depth < 8 && seen.len() < 64 => {
                work.extend(inputs.iter().map(|&(_, input)| (input, depth + 1)));
            }
            _ => {}
        }
    }
    true
}
