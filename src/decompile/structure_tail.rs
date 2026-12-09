//! Indirect jumps that leave the function as tail calls.
//!
//! `calls::prepare` turns a jump through an observed import slot into a tail
//! call. This pass does the same for the other shapes a tail jump has in
//! compiled code, when nothing names a destination inside the function:
//!
//! * a jump through a fixed slot that is not an import (a GOT entry, a
//!   stub's pointer, a control-flow-guard dispatch pointer), and
//! * a jump through a pointer read or computed without indexing a table
//!   (a method slot, a pointer argument).
//!
//! Both are taken as tail calls only where the stack pointer at the jump is
//! the one the function was entered with: the jump then hands the caller's
//! frame, return address included, to its target, which is what a tail call
//! is. The convention of the target is an assumption, recorded as for any
//! other call under the image's convention, and the jump's state is
//! observed as at a return to the caller. A jump into the function's own
//! blocks, or one with inferred destinations, is left as it is.

use crate::ir::{BinaryOp, CallConvention};
use crate::ssa::Variable;

use super::calls::{convention_for_image, stack_pointer};
use super::hir::{
    Arg, ArgLoc, Assumption, AssumptionKind, CallSite, Function, Issue, IssueKind, Op, RetLoc,
    Target, Terminator, ValueId, VarId,
};
use super::origin::AssumptionId;
use super::pipeline::GraphSideInfo;

/// Operations followed when folding an address or a stack offset.
const MAX_FOLD_DEPTH: u32 = 32;

fn register(function: &Function, root: &str) -> Option<VarId> {
    function
        .vars
        .iter()
        .position(|var| matches!(&var.variable, Variable::Register { root: name } if name == root))
        .map(|index| index as VarId)
}

/// The register a call leaves the return address in, where it is one: the
/// AAPCS64 link register X30 (Arm ARM, `BL`/`BLR`: "X30 is set to the
/// address of the next instruction"). x86-64 calls push it on the stack.
fn link_register(convention: CallConvention) -> Option<&'static str> {
    match convention {
        CallConvention::Aapcs64 | CallConvention::GoInternalArm64 => Some("x30"),
        CallConvention::R5900Eabi64 => Some("r5900_r31"),
        _ => None,
    }
}

fn assumption(function: &mut Function, convention: CallConvention) -> AssumptionId {
    let kind = AssumptionKind::CallAbi { convention };
    if let Some(known) = function.assumptions.iter().find(|known| known.kind == kind) {
        return known.id;
    }
    let id = function.assumptions.len() as AssumptionId;
    function.assumptions.push(Assumption { id, kind });
    id
}

/// The value as a constant, folding additions, subtractions and ORs of
/// constants at the value's width.
pub(crate) fn constant(function: &Function, id: ValueId, depth: u32) -> Option<u128> {
    if depth > MAX_FOLD_DEPTH {
        return None;
    }
    let value = function.values.get(id as usize)?;
    let mask = if value.bits >= 128 {
        u128::MAX
    } else {
        (1u128 << value.bits) - 1
    };
    let result = match &value.op {
        Op::Const(constant) => constant.get(),
        Op::Bin(op, a, b) => {
            let (a, b) = (
                constant(function, *a, depth + 1)?,
                constant(function, *b, depth + 1)?,
            );
            match op {
                BinaryOp::Add => a.wrapping_add(b),
                BinaryOp::Subtract => a.wrapping_sub(b),
                BinaryOp::Or => a | b,
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(result & mask)
}

/// The value as the entry value of `sp` plus a constant offset.
fn entry_offset(function: &Function, id: ValueId, sp: VarId, depth: u32) -> Option<i128> {
    if depth > MAX_FOLD_DEPTH {
        return None;
    }
    let value = function.values.get(id as usize)?;
    if value.bits != 64 {
        return None;
    }
    let signed = |constant: u128| constant as u64 as i64 as i128;
    match &value.op {
        Op::LiveIn(var) if *var == sp => Some(0),
        Op::Bin(BinaryOp::Add, a, b) => {
            match (
                entry_offset(function, *a, sp, depth + 1),
                constant(function, *b, depth + 1),
            ) {
                (Some(offset), Some(constant)) => Some(offset + signed(constant)),
                _ => Some(
                    entry_offset(function, *b, sp, depth + 1)?
                        + signed(constant(function, *a, depth + 1)?),
                ),
            }
        }
        Op::Bin(BinaryOp::Subtract, a, b) => Some(
            entry_offset(function, *a, sp, depth + 1)? - signed(constant(function, *b, depth + 1)?),
        ),
        _ => None,
    }
}

/// Whether the computation of a value scales a variable index, as the
/// address of a table entry does: a product or left shift of a variable by
/// a constant. A computation too large to walk counts as one.
fn scales_an_index(function: &Function, id: ValueId, budget: &mut u32) -> bool {
    if *budget == 0 {
        return true;
    }
    *budget -= 1;
    let Some(value) = function.values.get(id as usize) else {
        return true;
    };
    // The memory state a load reads through is no index.
    if value.class == super::hir::Class::Mem {
        return false;
    }
    let is_constant = |id: ValueId| matches!(function.value(id).op, Op::Const(_));
    match &value.op {
        Op::Bin(BinaryOp::Multiply | BinaryOp::ShiftLeft, a, b)
            if is_constant(*a) != is_constant(*b) =>
        {
            true
        }
        // A join of pointers each read from memory (a slot reloaded after
        // its initialisation) is no index; any other join may be a loop's.
        Op::Phi { inputs, .. } => inputs.iter().any(|&(_, input)| {
            !matches!(function.value(input).op, Op::Load { .. })
                || scales_an_index(function, input, budget)
        }),
        op => {
            let mut scaled = false;
            op.for_each_operand(|operand| {
                if !scaled && scales_an_index(function, operand, budget) {
                    scaled = true;
                }
            });
            scaled
        }
    }
}

/// Whether the target of a jump has a tail jump's shape: a load from a
/// fixed address, or a pointer read or computed without indexing a table.
/// A jump through a table entry may be a switch whose table was not
/// recovered; it stays as it is. So does a jump to what a call returned:
/// a resolver thunk's (a delay-load helper's), which forwards arguments it
/// reloads from its own spills, and is printed as the jump it is.
fn tail_target(function: &Function, mut target: ValueId) -> bool {
    #[cfg(test)]
    let _probe = crate::recursion_probe::enter("structure_tail::tail_target");
    // A loop, not a call per authentication: a block of `autia x16, x17`
    // repeated tens of thousands of times before `br x16` is a few hundred
    // kilobytes of code, and one stack frame for each overflows the stack.
    for _ in 0..=MAX_AUTHENTICATIONS {
        match function.values.get(target as usize).map(|value| &value.op) {
            Some(Op::Load { addr, .. }) if constant(function, *addr, 0).is_some() => return true,
            // An arm64e jump through an authenticated pointer (`braa`,
            // `braaz`): the target is the pointer the authentication
            // checked, judged as the jump through the pointer itself would
            // be.
            Some(Op::Result { of, index: 0 }) => match authenticated_pointer(function, *of) {
                Some(pointer) => target = pointer,
                None => return false,
            },
            Some(Op::Const(_) | Op::CallResult { .. } | Op::Result { .. }) | None => return false,
            Some(_) => return !scales_an_index(function, target, &mut 32),
        }
    }
    // More authentications than the limit: not judged. The jump stays the
    // indirect jump it is, printed as one, with its unresolved-continuation
    // issue.
    false
}

/// Most pointer authentications followed from a jump's target to the pointer
/// they check. Compilers authenticate a pointer once before jumping through
/// it (`braa` is one authentication); sixteen leaves room for hand-written
/// re-signing sequences.
const MAX_AUTHENTICATIONS: usize = 16;

/// The pointer an AArch64 pointer authentication intrinsic `of` checks, when
/// `of` is one that authenticates a register into itself.
fn authenticated_pointer(function: &Function, of: ValueId) -> Option<ValueId> {
    use crate::ir::{Aarch64PacOp, Effect, Location, Value};
    let Op::Intrinsic { name, args } = &function.values.get(of as usize)?.op else {
        return None;
    };
    let super::hir::IntrinsicDef::Effect { effect, reads, .. } =
        function.intrinsics.get(*name as usize)?
    else {
        return None;
    };
    let Effect::Aarch64PointerAuth {
        op: Aarch64PacOp::Authenticate,
        pointer: Value::Read { location },
        destination: Some(destination),
        ..
    } = effect.as_ref()
    else {
        return None;
    };
    let Location::Register { slice } = location.as_ref() else {
        return None;
    };
    if slice.root != destination.root {
        return None;
    }
    let position = reads.iter().position(|&var| {
        matches!(function.vars.get(usize::from(var)).map(|var| &var.variable),
            Some(Variable::Register { root }) if *root == slice.root)
    })?;
    args.get(position).copied()
}

/// Whether a jump with `values` reaching it hands its target the caller's
/// return address where that is a register (AAPCS64's X30, not the stack
/// slot a frame check covers): the register was not set to an address of
/// the function's own or left by a call. A link register set to a constant
/// (`adr x30, label; br x16`, or the link a `bl` wrote) makes the jump a
/// call that returns into the function, and one a call left behind
/// returns nowhere the caller knows: neither is a tail call. Its entry
/// value, or one reloaded from a frame record (authenticated or not), is
/// the caller's. Direct jumps to other functions' starts are judged by the
/// same rule (`calls::in_tail_position`).
pub(crate) fn link_is_the_callers(
    function: &Function,
    values: &[(RetLoc, ValueId)],
    convention: CallConvention,
) -> bool {
    let Some(link) = link_register(convention).and_then(|root| register(function, root)) else {
        return true;
    };
    match values.iter().find(|(loc, _)| loc.var() == link) {
        Some(&(_, value)) => {
            constant(function, value, 0).is_none()
                && !matches!(function.value(value).op, Op::CallResult { .. })
        }
        None => true,
    }
}

/// Most memory states followed back from a reload to the spill it reads.
const MAX_SPILL_WALK: usize = 64;
/// The Microsoft x64 home space: the 32 bytes the caller reserves above
/// the return address for the callee (entry offsets 8 to 0x28).
const HOME_SPACE: std::ops::Range<i128> = 8..0x28;

/// Whether a call's argument candidates hold no address of the stack: each
/// is a constant or a register's entry value (other than the stack
/// pointer's), or a computation of those without a load.
fn given_no_frame_address(function: &Function, site: &CallSite, sp: VarId) -> bool {
    fn plain(function: &Function, id: ValueId, sp: VarId, budget: &mut u32) -> bool {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        match &function.value(id).op {
            Op::Const(_) => true,
            Op::LiveIn(var) => *var != sp,
            Op::Bin(_, a, b) => plain(function, *a, sp, budget) && plain(function, *b, sp, budget),
            Op::Not(v) | Op::Neg(v) | Op::Ext { v, .. } | Op::Extract { v, .. } => {
                plain(function, *v, sp, budget)
            }
            _ => false,
        }
    }
    site.args.iter().all(|arg| {
        matches!(arg.loc, ArgLoc::Register(var) if var == sp)
            || plain(function, arg.value, sp, &mut 16)
    })
}

/// The entry value of `var` that `value`, the register's value at a jump,
/// holds again: the entry value itself, or a reload of the slot the entry
/// value was spilled to, at the reload's full width, when nothing between
/// the spill and the reload writes the slot. Between them only stores to
/// other bytes at known entry offsets and calls given no address of the
/// stack may stand.
///
/// The slot is the function's own: its Microsoft x64 home space (entry
/// offsets 8 to 0x28, which the convention gives the callee), or, for a
/// whole vector register, its frame below the entry stack pointer and, at
/// every call between, at or above the 32 bytes of home space that call
/// gives its callee (the call's stack pointer plus 0x20), so that neither
/// the return address the call pushes nor the callee's own home space
/// covers it. No pointer the function was given reaches those bytes, and a
/// callee given no frame address leaves them as they were: the assumption
/// `condense_alias` and the stack-save rules rest on. Above the callee's
/// home space lie its stack arguments, of which the call's inferred
/// arguments (an assumption the header prints) hold none.
fn spilled_entry_value(
    function: &Function,
    value: ValueId,
    var: VarId,
    sp: VarId,
) -> Option<ValueId> {
    let reload = function.values.get(value as usize)?;
    let (mut memory, addr) = match reload.op {
        Op::LiveIn(same) if same == var => return Some(value),
        Op::Load { mem, addr } if reload.bits % 8 == 0 => (mem, addr),
        _ => return None,
    };
    let width = i128::from(reload.bits / 8);
    let slot = entry_offset(function, addr, sp, 0)?;
    let home = HOME_SPACE.contains(&slot) && slot + width <= HOME_SPACE.end;
    if !home && (width != 16 || slot + width > 0) {
        return None;
    }
    for _ in 0..MAX_SPILL_WALK {
        match &function.value(memory).op {
            Op::Store { mem_in, addr, v } => {
                let bytes = i128::from(function.value(*v).bits.div_ceil(8));
                let offset = entry_offset(function, *addr, sp, 0)?;
                if offset == slot && bytes == width {
                    return matches!(function.value(*v).op, Op::LiveIn(same) if same == var)
                        .then_some(*v);
                }
                if offset < slot + width && slot < offset + bytes {
                    return None;
                }
                memory = *mem_in;
            }
            Op::CallResult {
                call,
                loc: RetLoc::Memory(_),
            } => {
                let Op::Call(site) = &function.value(*call).op else {
                    return None;
                };
                if !given_no_frame_address(function, site, sp) {
                    return None;
                }
                if !home {
                    let stack = site.args.iter().find_map(|arg| match arg.loc {
                        ArgLoc::Register(at) if at == sp => Some(arg.value),
                        ArgLoc::Register(_) => None,
                    })?;
                    if slot < entry_offset(function, stack, sp, 0)? + 0x20 {
                        return None;
                    }
                }
                memory = site.mem;
            }
            _ => return None,
        }
    }
    None
}

/// The arguments a Microsoft x64 resolver thunk forwards when it jumps to
/// what its call returned (the use-types layer): the delay-load helper's
/// thunk spills the argument registers to its home space and the vector
/// argument registers to its frame, calls the resolver, reloads them and
/// jumps to the address the resolver returned. Each argument register
/// reaching the jump, and each floating-point register the jump shows,
/// must hold its entry value again (`spilled_entry_value`); the arguments
/// are then those entry values, written by nothing.
fn resolver_arguments(
    function: &Function,
    values: &[(RetLoc, ValueId)],
    inputs: &[VarId],
    float: &[(VarId, bool)],
    sp: VarId,
) -> Option<Vec<Arg>> {
    let mut args = Vec::new();
    for (var, spare) in inputs
        .iter()
        .map(|&var| (var, false))
        .chain(float.iter().copied())
    {
        let Some(&(_, value)) = values.iter().find(|(loc, _)| loc.var() == var) else {
            continue;
        };
        let value = if var == sp {
            value
        } else {
            spilled_entry_value(function, value, var, sp)?
        };
        args.push(Arg {
            loc: ArgLoc::Register(var),
            value,
            written: false,
            spare,
        });
    }
    Some(args)
}

/// Turn every indirect jump of one of the two shapes into a tail call
/// under the image's convention. Returns how many were converted.
/// `resolvers` is the use-types layer: a Microsoft x64 jump to what a call
/// returned that forwards its entry arguments (`resolver_arguments`) is a
/// tail call too.
pub fn indirect_tail_calls(
    function: &mut Function,
    side: Option<&GraphSideInfo>,
    resolvers: bool,
) -> u32 {
    let Some(convention) =
        side.and_then(|side| convention_for_image(&side.format, &side.architecture))
    else {
        return 0;
    };
    let Some(sp_root) = stack_pointer(convention) else {
        return 0;
    };
    // A function that never names the stack pointer leaves it as it was.
    let sp = register(function, sp_root);
    let inputs: Vec<VarId> = convention
        .input_registers()
        .iter()
        .filter_map(|root| register(function, root))
        .collect();
    let mut converted = 0;
    for index in 0..function.blocks.len() {
        let block = &function.blocks[index];
        let Terminator::IndirectJump {
            target,
            targets,
            values,
        } = &block.term
        else {
            continue;
        };
        if !targets.is_empty() || block.insn_count == 0 {
            continue;
        }
        let resolver = resolvers
            && convention == CallConvention::MicrosoftX64
            && sp.is_some()
            && matches!(function.value(*target).op, Op::CallResult { .. });
        if !resolver && !tail_target(function, *target) {
            continue;
        }
        let last = block.first_insn + block.insn_count - 1;
        let Some(insn) = function.insns.get(last as usize) else {
            continue;
        };
        let address = insn.address;
        let Some(&(_, mem)) = values
            .iter()
            .find(|(loc, _)| matches!(loc, RetLoc::Memory(_)))
        else {
            continue;
        };
        // The frame is the caller's again.
        if let Some(sp) = sp {
            let Some(&(_, stack)) = values.iter().find(|(loc, _)| loc.var() == sp) else {
                continue;
            };
            if entry_offset(function, stack, sp, 0) != Some(0) {
                continue;
            }
        }
        if !link_is_the_callers(function, values, convention) {
            continue;
        }
        // The XMM registers that reach the jump with a floating-point
        // value nothing else shows (semantic row 74, `xmm_results`), and
        // those of them an instruction read after writing.
        let mut float: Vec<(VarId, bool)> = Vec::new();
        if convention == CallConvention::MicrosoftX64
            && let Some(sites) = side.map(|side| &side.float_sites)
        {
            let mask = sites.shown(address);
            let read = sites.spare.get(&address).copied().unwrap_or(0);
            for (position, root) in super::ssa_build::MICROSOFT_X64_FLOAT_ARGUMENTS
                .iter()
                .enumerate()
            {
                if mask & (1 << position) != 0
                    && let Some(var) = register(function, root)
                {
                    float.push((var, read & (1 << position) != 0));
                }
            }
        }
        let args: Vec<Arg> = if resolver {
            let Some(sp) = sp else {
                continue;
            };
            match resolver_arguments(function, values, &inputs, &float, sp) {
                Some(args) => args,
                None => continue,
            }
        } else {
            inputs
                .iter()
                .map(|&var| (var, false))
                .chain(float)
                .filter_map(|(var, spare)| {
                    let &(_, value) = values.iter().find(|(loc, _)| loc.var() == var)?;
                    let written =
                        !matches!(function.value(value).op, Op::LiveIn(same) if same == var);
                    Some(Arg {
                        loc: ArgLoc::Register(var),
                        value,
                        written,
                        spare,
                    })
                })
                .collect()
        };
        let kept: Vec<(RetLoc, ValueId)> = values
            .iter()
            .filter_map(|&(loc, value)| match loc {
                RetLoc::Memory(_) => Some((loc, value)),
                _ => {
                    let var = loc.var();
                    let preserved = matches!(
                        function.vars.get(usize::from(var)).map(|var| &var.variable),
                        Some(Variable::Register { root }) if convention.preserves_register(root)
                    );
                    preserved.then_some((RetLoc::Preserved(var), value))
                }
            })
            .collect();
        let target = *target;
        let assumption = assumption(function, convention);
        function.blocks[index].term = Terminator::TailCall {
            site: Box::new(CallSite {
                target: Target::Indirect { value: target },
                convention: Some(convention),
                args,
                mem,
                link_address: None,
                assumption: Some(assumption),
            }),
            values: kept,
        };
        function.issues.retain(|issue| {
            !(issue.kind == IssueKind::UnresolvedContinuation && issue.address == Some(address))
        });
        if !function.has_issue(IssueKind::InferredCallAbi) {
            function.issues.push(Issue {
                kind: IssueKind::InferredCallAbi,
                address: None,
            });
            function
                .issues
                .sort_by_key(|issue| (issue.kind, issue.address));
        }
        converted += 1;
    }
    if converted > 0 {
        function.recount();
    }
    converted
}

/// Record the exits of a compiler-split part by which it continues in the
/// function it belongs to (`GraphSideInfo::fragment_exits`): each is an
/// `Unrecovered` jump to its known target, and its continuation is that
/// function's code at the target, in that function's frame. Such an exit is
/// no gap: the part's own instructions are all it is. The issue of each
/// exit is removed, and the function-wide note that an edge leaves the
/// recovered blocks goes when no other edge does. Returns how many exits
/// were recorded.
pub fn fragment_exits(function: &mut Function, side: Option<&GraphSideInfo>) -> u32 {
    let Some(exits) = side
        .map(|side| &side.fragment_exits)
        .filter(|exits| !exits.is_empty())
    else {
        return 0;
    };
    let mut recorded = 0;
    for block in &function.blocks {
        let Terminator::Unrecovered {
            target: Some(_),
            targets,
            ..
        } = &block.term
        else {
            continue;
        };
        if block.insn_count == 0 || !targets.is_empty() {
            continue;
        }
        let last = block.first_insn + block.insn_count - 1;
        let Some(insn) = function.insns.get(last as usize) else {
            continue;
        };
        if exits.contains(&insn.address) && !function.fragment_exits.contains(&insn.address) {
            function.fragment_exits.push(insn.address);
            recorded += 1;
        }
    }
    if recorded == 0 {
        return 0;
    }
    function.fragment_exits.sort_unstable();
    let exits = function.fragment_exits.clone();
    function.issues.retain(|issue| {
        !(matches!(
            issue.kind,
            IssueKind::MissingSuccessor | IssueKind::UnresolvedContinuation
        ) && issue
            .address
            .is_some_and(|address| exits.contains(&address)))
    });
    let other_edges = function.blocks.iter().any(|block| {
        let last = (block.first_insn + block.insn_count)
            .checked_sub(1)
            .and_then(|last| function.insns.get(last as usize))
            .map(|insn| insn.address);
        block.kind == super::hir::BlockKind::Leave
            || match &block.term {
                Terminator::Unrecovered {
                    target: Some(_),
                    targets,
                    ..
                } if targets.is_empty() => !last.is_some_and(|address| exits.contains(&address)),
                Terminator::Unrecovered { .. } => true,
                Terminator::IndirectJump { targets, .. } => !targets.is_empty(),
                _ => false,
            }
    });
    if !other_edges {
        function.issues.retain(|issue| {
            !(issue.kind == IssueKind::MissingSuccessor && issue.address.is_none())
        });
    }
    recorded
}

#[cfg(test)]
#[path = "structure_tail_tests.rs"]
mod tests;
