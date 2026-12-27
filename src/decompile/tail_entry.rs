//! What a function must hand on at a tail jump (semantic profile bits 100
//! and 101): the return address and the registers its convention
//! preserves, each as the function received it.
//!
//! A jump to another function is a tail call only if that function
//! returns to this function's caller with the state a return of this
//! function would leave. The stack pointer is judged where the jump is
//! (`calls::in_tail_position`, `structure_tail::indirect_tail_calls`).
//! This module judges the rest for the variables the builder named: a
//! register no instruction names holds its entry value everywhere.
//!
//! A register holds its entry value at a jump when its value there is
//!
//! - the entry value itself;
//! - a load, at the saved width, of the slot of the function's own frame
//!   (below the entry stack pointer) that the entry value was stored to,
//!   when the store reaches the load on every path ([`EntryState::save`]);
//! - for the link register, the authentication of such a reload of the
//!   signed entry value, with the key and modifiers of the signing
//!   (PACIASP and AUTIASP, PACIBSP and AUTIBSP), or of the signed value
//!   itself;
//! - a join of paths each of which brings one of these.
//!
//! A register a call or an unmodeled instruction left unknown has no
//! observed value at the jump and does not hold its entry value.
//!
//! What the proof of a reload rests on. Proven: the slot and width of the
//! load and of the store; that every memory state between them is a store
//! to other bytes at a known entry offset, a store at an address that is
//! not an entry offset, a join, or a call whose stack pointer (plus the
//! home space Microsoft x64 gives the callee) lies at or below the slot;
//! that no address inside the slot is used as a value anywhere in the
//! function ([`escaped`]: stored, passed in a register, joined with
//! another value, or computed with beyond adding a constant); and that
//! no instruction the IR does not model runs before the load (one in
//! another block that ends the function's paths, such as an ARM32 `bx r3`,
//! never does: [`EntryState::unmodeled_before`]). Assumed, as the
//! hidden register saves and the stack-save rules assume: a store through
//! a pointer that is not an address of the frame, and a callee given
//! another address of the frame, do not write the slot.

use std::cell::OnceCell;
use std::collections::BTreeSet;

use crate::ir::{Aarch64PacKey, Aarch64PacOp, BinaryOp, CallConvention, Effect};
use crate::ssa::Variable;

use super::calls::{sp_entry_offset, stack_pointer};
use super::hir::{ArgLoc, BlockId, Function, IntrinsicDef, Op, RetLoc, ValueId, VarId};
use super::structure_tail::{entry_offset, link_register, register};

/// `value` as an offset from the entry value of the stack pointer `sp`:
/// [`entry_offset`] reads 64-bit values and folds their constants, and
/// `calls::sp_entry_offset` also reads the 32-bit stack pointers (ARM32,
/// i386).
fn offset(function: &Function, value: ValueId, sp: VarId) -> Option<i128> {
    entry_offset(function, value, sp, 0)
        .or_else(|| sp_entry_offset(function, value, sp).map(i128::from))
}

/// Most values, memory states and joins one judgement follows.
const MAX_STEPS: u32 = 4_096;

/// How a saved register is stored and reloaded.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    /// The whole register.
    Whole,
    /// The low 64 bits of a vector register (D8 to D15 under AAPCS64).
    Low64,
}

/// The judgement of one function as the builder left it.
pub(crate) struct EntryState<'a> {
    function: &'a Function,
    /// The function's own convention.
    convention: CallConvention,
    /// The number of variables the builder named.
    built: usize,
    /// The stack pointer, where an instruction names it.
    sp: Option<VarId>,
    /// The entry offsets whose address is used as a value.
    escaped: OnceCell<BTreeSet<i128>>,
    /// The blocks with an instruction the IR does not model.
    unmodeled: OnceCell<Vec<BlockId>>,
}

impl<'a> EntryState<'a> {
    pub(crate) fn new(function: &'a Function, convention: CallConvention, built: usize) -> Self {
        let sp = stack_pointer(convention)
            .and_then(|root| register(function, root))
            .filter(|&sp| usize::from(sp) < built);
        Self {
            function,
            convention,
            built,
            sp,
            escaped: OnceCell::new(),
            unmodeled: OnceCell::new(),
        }
    }

    /// Whether the function has no frame: no instruction names the stack
    /// pointer.
    pub(crate) fn frameless(&self) -> bool {
        self.sp.is_none()
    }

    /// Whether the return address a jump with `values` hands its target is
    /// the caller's, where it is a register (X30, LR): the register holds
    /// its entry value.
    pub(crate) fn link_kept(&self, values: &[(RetLoc, ValueId)]) -> bool {
        // An R5900 register is 128 bits and `ld $ra` reloads its low 64: the
        // walk below follows whole registers only.
        // So does the Xbox 360's `lwz` of a return address, 32 bits of 64.
        if matches!(
            self.convention,
            CallConvention::R5900Eabi64 | CallConvention::Xbox360
        ) {
            return super::structure_tail::link_is_the_callers(
                self.function,
                values,
                self.convention,
            );
        }
        let Some(link) =
            link_register(self.convention).and_then(|root| register(self.function, root))
        else {
            return true;
        };
        self.kept(values, link, Form::Whole, true)
    }

    /// Whether `value`, the stack pointer at a jump, is the entry stack
    /// pointer reloaded from the function's own frame (semantic profile
    /// bit 97): the frame restore of the ARM Procedure Call Standard before
    /// a tail call, `ldm sp, {fp, sp, lr}`, loads the stack pointer from
    /// the slot the prologue stored it to (`mov ip, sp; push {fp, ip, lr,
    /// pc}`). The reload is proven as a preserved register's is
    /// ([`EntryState::save`]).
    pub(crate) fn stack_reloaded(&self, value: ValueId) -> bool {
        let Some(sp) = self.sp else {
            return false;
        };
        let mut steps = MAX_STEPS;
        matches!(
            self.function.values.get(value as usize).map(|v| &v.op),
            Some(Op::Load { .. })
        ) && self
            .save(value, &mut steps)
            .is_some_and(|saved| sp_entry_offset(self.function, saved, sp) == Some(0))
    }

    /// Whether every register `preserves` keeps across a call holds its
    /// entry value at a jump with `values`. The stack pointer is the
    /// caller's to judge. Under AAPCS64 the low halves of V8 to V15 are
    /// preserved too (D8 to D15, AAPCS64 §6.1.2).
    pub(crate) fn preserved_kept(
        &self,
        values: &[(RetLoc, ValueId)],
        preserves: CallConvention,
    ) -> bool {
        let vectors = matches!(preserves, CallConvention::Aapcs64);
        (0..self.built.min(self.function.vars.len())).all(|index| {
            let var = index as VarId;
            if Some(var) == self.sp {
                return true;
            }
            let Variable::Register { root } = &self.function.vars[index].variable else {
                return true;
            };
            if stack_pointer(preserves) == Some(root.as_ref()) {
                return true;
            }
            if preserves.preserves_register(root) {
                self.kept(values, var, Form::Whole, false)
            } else if vectors
                && matches!(
                    root.as_ref(),
                    "v8" | "v9" | "v10" | "v11" | "v12" | "v13" | "v14" | "v15"
                )
            {
                self.kept(values, var, Form::Low64, false)
            } else {
                true
            }
        })
    }

    /// Whether `var`, a variable the builder may have named, holds its
    /// entry value at a jump with `values`.
    fn kept(&self, values: &[(RetLoc, ValueId)], var: VarId, form: Form, link: bool) -> bool {
        if usize::from(var) >= self.built {
            // Named after the build, with its entry value: no instruction
            // names it.
            return true;
        }
        let observed = values
            .iter()
            .find(|(loc, _)| !matches!(loc, RetLoc::Memory(_)) && loc.var() == var);
        let Some(&(_, value)) = observed else {
            // Left unknown by a call or an unmodeled instruction.
            return false;
        };
        let mut steps = MAX_STEPS;
        self.entry(value, var, form, link, &mut Vec::new(), &mut steps)
    }

    fn entry(
        &self,
        value: ValueId,
        var: VarId,
        form: Form,
        link: bool,
        joins: &mut Vec<ValueId>,
        steps: &mut u32,
    ) -> bool {
        if *steps == 0 {
            return false;
        }
        *steps -= 1;
        let Some(current) = self.function.values.get(value as usize) else {
            return false;
        };
        match &current.op {
            Op::LiveIn(same) => *same == var,
            // A console image has one value of its small-data base
            // register, which the builder puts in place of the entry value
            // (`BuildOptions::mips_gp`, `BuildOptions::power_small_data`).
            Op::Const(_) => matches!(
                self.function.var_name(var).as_str(),
                "r5900_r28" | "ppc32_r13" | "ppc32_r2"
            ),
            Op::Phi { inputs, .. } => {
                // A join met again is as good as its other inputs.
                if joins.contains(&value) {
                    return true;
                }
                joins.push(value);
                inputs
                    .iter()
                    .all(|&(_, input)| self.entry(input, var, form, link, joins, steps))
            }
            Op::Load { .. } => match form {
                Form::Whole => self
                    .save(value, steps)
                    .is_some_and(|saved| self.is_entry(saved, var)),
                Form::Low64 => false,
            },
            // `ldp d8, d9`: the low half reloaded, the rest cleared.
            Op::Ext { signed: false, v } if form == Form::Low64 => {
                self.function.value(*v).bits == 64
                    && self.save(*v, steps).is_some_and(|saved| {
                        match self.function.value(saved).op {
                            Op::Extract { lo: 0, v } => self.is_entry(v, var),
                            _ => false,
                        }
                    })
            }
            Op::Result { .. } if link => self.authenticated(value, var, steps),
            _ => false,
        }
    }

    fn is_entry(&self, value: ValueId, var: VarId) -> bool {
        matches!(self.function.value(value).op, Op::LiveIn(same) if same == var)
    }

    /// The value the function stored to the slot `load` reads, when the
    /// load reads a slot of the function's own frame at the stored width
    /// and one store of the whole slot reaches it on every path (see the
    /// module text for what is proven and what is assumed).
    fn save(&self, load: ValueId, steps: &mut u32) -> Option<ValueId> {
        let sp = self.sp?;
        let function = self.function;
        let reload = function.values.get(load as usize)?;
        let Op::Load { mem, addr } = reload.op else {
            return None;
        };
        if reload.bits == 0 || reload.bits % 8 != 0 {
            return None;
        }
        let width = i128::from(reload.bits / 8);
        let slot = offset(function, addr, sp)?;
        if slot + width > 0 {
            return None;
        }
        if self.unmodeled_before(load) {
            return None;
        }
        let escaped = self.escaped.get_or_init(|| escaped(function, sp));
        if escaped.range(slot..slot + width).next().is_some() {
            return None;
        }
        let saved = self
            .reaching(mem, slot, width, &mut Vec::new(), steps)
            .ok()??;
        (function.value(saved).bits == reload.bits).then_some(saved)
    }

    /// Whether an instruction the IR does not model may run before `load`
    /// does: it may write the slot, or take its address. A block without a
    /// successor ends the path it is on, so such an instruction there runs
    /// before no load of another block.
    fn unmodeled_before(&self, load: ValueId) -> bool {
        let function = self.function;
        self.unmodeled
            .get_or_init(|| {
                (0..)
                    .zip(&function.blocks)
                    .filter(|(_, block)| {
                        block.body.iter().any(|&value| {
                            matches!(function.value(value).op, Op::OpaqueEffect { .. })
                        })
                    })
                    .map(|(index, _)| index)
                    .collect()
            })
            .iter()
            .any(|&block| {
                let block = &function.blocks[block as usize];
                !block.succs.is_empty() || block.body.contains(&load)
            })
    }

    /// The value of the store of the whole slot that reaches the memory
    /// state `memory` on every path: `Ok(None)` for a join met again,
    /// `Err` where some path has no such store or one that may write part
    /// of the slot.
    fn reaching(
        &self,
        mut memory: ValueId,
        slot: i128,
        width: i128,
        joins: &mut Vec<ValueId>,
        steps: &mut u32,
    ) -> Result<Option<ValueId>, ()> {
        let function = self.function;
        let sp = self.sp.ok_or(())?;
        // The bytes above a call's stack pointer that belong to its callee.
        let callee_home = if self.convention == CallConvention::MicrosoftX64 {
            0x20
        } else {
            0
        };
        loop {
            if *steps == 0 {
                return Err(());
            }
            *steps -= 1;
            match &function.values.get(memory as usize).ok_or(())?.op {
                Op::Store { mem_in, addr, v } => {
                    let bytes = i128::from(function.value(*v).bits.div_ceil(8));
                    if let Some(offset) = offset(function, *addr, sp) {
                        if offset == slot && bytes == width {
                            return Ok(Some(*v));
                        }
                        if offset < slot + width && slot < offset + bytes {
                            return Err(());
                        }
                    }
                    memory = *mem_in;
                }
                Op::CallResult {
                    call,
                    loc: RetLoc::Memory(_),
                } => {
                    let Op::Call(site) = &function.value(*call).op else {
                        return Err(());
                    };
                    let stack = site.args.iter().find_map(|arg| match arg.loc {
                        ArgLoc::Register(at) if at == sp => Some(arg.value),
                        ArgLoc::Register(_) => None,
                    });
                    let at_call = stack
                        .and_then(|stack| offset(function, stack, sp))
                        .ok_or(())?;
                    if slot < at_call + callee_home {
                        return Err(());
                    }
                    memory = site.mem;
                }
                Op::Phi { inputs, .. } => {
                    if joins.contains(&memory) {
                        return Ok(None);
                    }
                    joins.push(memory);
                    let mut found = None;
                    for &(_, input) in inputs.iter() {
                        match self.reaching(input, slot, width, joins, steps)? {
                            None => {}
                            Some(saved) if found.is_none_or(|known| known == saved) => {
                                found = Some(saved);
                            }
                            Some(_) => return Err(()),
                        }
                    }
                    return Ok(found);
                }
                _ => return Err(()),
            }
        }
    }

    /// The pointer authentication of X30 that `result` is the new X30 of:
    /// its operation, key, whether its modifier is the stack pointer as at
    /// entry (`None` where the modifier is not proven), its second
    /// modifier where that is a constant or absent, and the X30 it read.
    #[allow(clippy::type_complexity)]
    fn pointer_auth(
        &self,
        result: ValueId,
        link: VarId,
    ) -> Option<(Aarch64PacOp, Aarch64PacKey, bool, Option<u64>, ValueId)> {
        let function = self.function;
        let Op::Result { of, index } = function.values.get(result as usize)?.op else {
            return None;
        };
        let Op::Intrinsic { name, args } = &function.value(of).op else {
            return None;
        };
        let IntrinsicDef::Effect {
            effect,
            reads,
            writes,
            ..
        } = function.intrinsics.get(*name as usize)?
        else {
            return None;
        };
        let Effect::Aarch64PointerAuth {
            op,
            key,
            pointer,
            modifier,
            modifier2,
            destination,
        } = effect.as_ref()
        else {
            return None;
        };
        if !matches!(key, Aarch64PacKey::Ia | Aarch64PacKey::Ib)
            || !super::pac::is_x30(pointer)
            || destination.as_ref().is_none_or(|slice| slice.root != "x30")
            || reads.len() != args.len()
            || writes.get(usize::from(index)) != Some(&link)
        {
            return None;
        }
        let arg = |var: VarId| {
            reads
                .iter()
                .position(|&read| read == var)
                .map(|index| args[index])
        };
        let entry_sp = match modifier {
            None => false,
            Some(modifier) if super::pac::is_sp(modifier) => {
                let sp = self.sp.or_else(|| {
                    stack_pointer(self.convention).and_then(|root| register(function, root))
                })?;
                if offset(function, arg(sp)?, sp)? != 0 {
                    return None;
                }
                true
            }
            Some(_) => return None,
        };
        let second = super::pac::known_second_modifier(modifier2.as_deref())?;
        Some((*op, *key, entry_sp, second, arg(link)?))
    }

    /// Whether `value` is the authentication of the signed entry value of
    /// the link register: signed from the entry value, kept unchanged (as
    /// it is, or saved to and reloaded from the function's frame), and
    /// authenticated with the same key and modifiers. A successful
    /// authentication gives the entry value again; a failed one traps or
    /// leaves an address no return can use.
    fn authenticated(&self, value: ValueId, link: VarId, steps: &mut u32) -> bool {
        let Some((Aarch64PacOp::Authenticate, key, entry_sp, second, pointer)) =
            self.pointer_auth(value, link)
        else {
            return false;
        };
        let signed = match self.function.value(pointer).op {
            Op::Load { .. } => match self.save(pointer, steps) {
                Some(saved) => saved,
                None => return false,
            },
            _ => pointer,
        };
        matches!(
            self.pointer_auth(signed, link),
            Some((Aarch64PacOp::Sign, same_key, same_sp, same_second, from))
                if same_key == key
                    && same_sp == entry_sp
                    && same_second == second
                    && self.is_entry(from, link)
        )
    }
}

/// The entry offsets of the stack whose address the function uses as a
/// value: one it stores, passes to a call in a register other than the
/// stack pointer, joins with another value or computes with. The address
/// of a load or a store, a constant step from one stack address to
/// another, and the flags and comparisons of a stack address (`sub rsp,
/// 0x10` sets flags from the old stack pointer) put no address anywhere.
fn escaped(function: &Function, sp: VarId) -> BTreeSet<i128> {
    let mut found = BTreeSet::new();
    let mut escape = |id: ValueId| {
        if !matches!(function.value(id).op, Op::LiveIn(_))
            && let Some(offset) = offset(function, id, sp)
        {
            found.insert(offset);
        }
    };
    for value in &function.values {
        match &value.op {
            Op::Load { .. } | Op::Flags { .. } | Op::Cmp { .. } => {}
            Op::Store { v, .. } => escape(*v),
            Op::Call(site) => {
                for arg in &site.args {
                    let ArgLoc::Register(var) = arg.loc;
                    if var != sp {
                        escape(arg.value);
                    }
                }
            }
            Op::Bin(BinaryOp::Add | BinaryOp::Subtract, a, b)
                if matches!(function.value(*b).op, Op::Const(_))
                    || matches!(function.value(*a).op, Op::Const(_)) => {}
            op => op.for_each_operand(&mut escape),
        }
    }
    found
}
