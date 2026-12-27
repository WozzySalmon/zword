//! Results of a call in registers after the first.
//!
//! The builder names what a call leaves in its convention's integer return
//! register as the call's result, and leaves every other register the
//! convention does not preserve unknown. Some conventions return a result
//! in more than one register:
//!
//! - System V AMD64: an integer result of two eightbytes in RAX and RDX
//!   (System V AMD64 psABI, "Returning of Values": the next available
//!   register of the sequence %rax, %rdx).
//! - AAPCS64: a result is returned in the registers that would pass it as
//!   the first argument (AAPCS64, "Result Return"), so a composite of up to
//!   16 bytes in X0 and X1; Swift's convention (swiftcc) returns up to four
//!   words in X0 to X3.
//! - Go's register ABI (`ABIInternal`, Go 1.17 and later): results are
//!   assigned to the integer argument registers in order (X0 to X15 on
//!   arm64; RAX, RBX, RCX, RDI, RSI, R8 to R11 on amd64).
//!
//! The Microsoft x64 convention returns integers in RAX alone.
//!
//! A register of that list that the function reads after the call, before
//! anything else writes it, holds what the callee returned there: the
//! convention defines it as a result exactly as it defines the first one.
//! Such a read is named as a result of the call, printed after the call as
//! `__result_<register>()`, with the same assumption about the callee that
//! the call's convention already is.
//!
//! A direct callee that calls nothing and whose code the analysis read
//! completely (see `crate::callee_effects`) defines every register it
//! writes on its way to a return; the graph lists those. A read of one of
//! them after a call to it is the callee's output and is named the same
//! way. Any other register the call leaves unknown stays unknown.

use std::collections::BTreeMap;

use super::calls::ObjcArcRegister;
use super::hir::{Function, Op, RetLoc, Target, Terminator, ValueId, VarId};
use super::id_hash::IdMap;
use super::origin::{Basis, InsnIx};
use super::pipeline::GraphSideInfo;
use crate::ir::CallConvention;

/// The integer registers after the first in which `convention` returns
/// results, in order.
///
/// The floating-point and vector return registers count too: a result of
/// class SSE is returned in XMM0 and XMM1 (System V psABI, "Returning of
/// Values"), a floating-point one in XMM0 (Microsoft x64, "Return
/// values"), a floating-point or HFA/HVA result in V0 to V3 (AAPCS64,
/// "Result Return"), and Go's register ABI assigns floating-point results
/// to X0-X14 on amd64 and F0-F15 on arm64.
pub fn extra_result_registers(convention: CallConvention) -> &'static [&'static str] {
    match convention {
        CallConvention::SysvAmd64 => &["rdx", "xmm0", "xmm1"],
        CallConvention::MicrosoftX64 => &["xmm0"],
        // i386: a 64-bit result in EDX:EAX.
        CallConvention::I386(_) => &["edx"],
        CallConvention::Aapcs64 => &["x1", "x2", "x3", "v0", "v1", "v2", "v3"],
        // RISC-V psABI: a 2xXLEN scalar returns in a0 and a1, a
        // floating-point one in fa0 (and fa1 for a pair).
        CallConvention::RiscvLp64 => &["a1", "fa0", "fa1"],
        // PowerPC: a two-register integer result in r3 and r4, a
        // floating-point one in f1 (and f2 for a pair on 64-bit).
        CallConvention::Ppc64ElfV2 | CallConvention::Ppc64ElfV1 => &["ppc_r4", "ppc_f1", "ppc_f2"],
        CallConvention::Xbox360 => &["ppc_r4", "ppc_f1", "ppc_v1"],
        CallConvention::Ppc32Sysv => &["ppc32_r4", "ppc_f1"],
        // SPARC: a two-word integer result in %o0 and %o1 (V8); V9 returns
        // small aggregates in %o0-%o3.
        CallConvention::Sparc32 => &["sparc32_o1"],
        CallConvention::Sparc64 => &["sparc_o1"],
        // 68000 family, GCC: a 64-bit result in D0:D1, a pointer in A0.
        CallConvention::M68kGcc => &["m68k_d1", "m68k_a0"],
        // avr-gcc: a 32-bit result in r22-r25.
        CallConvention::AvrGcc => &["avr_w22"],
        // AAPCS32: a 64-bit integer result in r0 and r1.
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => &["arm_r1"],
        // Xtensa: a two-word result in the next register.
        CallConvention::XtensaCall0 | CallConvention::XtensaWindowed => &["xt_a3"],
        CallConvention::XtensaCall4 => &["xt_a7"],
        CallConvention::XtensaCall8 => &["xt_a11"],
        CallConvention::XtensaCall12 => &["xt_a15"],
        // MIPS: a two-register integer result in $v0 and $v1, a
        // floating-point one in $f0 (and $f2 for a pair on N32/N64).
        CallConvention::Mips32O32 | CallConvention::Mips32O32Be => &["mips32_r3", "mips32_f0"],
        CallConvention::MipsN32
        | CallConvention::MipsN32Be
        | CallConvention::MipsN64
        | CallConvention::MipsN64Be => &["mips64_r3", "mips64_f0", "mips64_f2"],
        CallConvention::R5900Eabi64 => &["r5900_r3", "r5900_f0"],
        CallConvention::GoInternalArm64 => &[
            "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
            "x14", "x15", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
            "v12", "v13", "v14", "v15",
        ],
        CallConvention::GoInternalAmd64 => &[
            "rbx", "rcx", "rdi", "rsi", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3",
            "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
            "xmm14",
        ],
        _ => &[],
    }
}

/// Name every read of a further result register after a call as that
/// call's result. Returns how many unknowns became results.
pub fn name_extra_results(function: &mut Function, side: Option<&GraphSideInfo>) -> u32 {
    name_extra_results_with_objc_arc(function, side, &BTreeMap::new())
}

pub(super) fn name_extra_results_with_objc_arc(
    function: &mut Function,
    side: Option<&GraphSideInfo>,
    objc_arc_calls: &BTreeMap<u64, ObjcArcRegister>,
) -> u32 {
    let outputs: &[(u64, Vec<String>)] = side.map_or(&[], |side| &side.callee_outputs);
    // By call instruction: the call, its block and the registers it
    // returns results in after the first.
    let mut calls: IdMap<InsnIx, (ValueId, usize, Vec<&str>)> = IdMap::default();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            let value = function.value(id);
            let Op::Call(site) = &value.op else {
                continue;
            };
            let Some(convention) = site.convention else {
                continue;
            };
            let [instruction] = function.origins.members(value.origin) else {
                continue;
            };
            if site.darwin_stack_check(function).is_some()
                || function
                    .insns
                    .get(*instruction as usize)
                    .is_some_and(|insn| objc_arc_calls.contains_key(&insn.address))
            {
                continue;
            }
            let mut registers: Vec<&str> = extra_result_registers(convention).to_vec();
            if let Target::Direct { address } = site.target
                && let Some((_, written)) = outputs.iter().find(|(callee, _)| *callee == address)
            {
                registers.extend(written.iter().map(String::as_str));
            }
            if registers.is_empty() {
                continue;
            }
            calls.insert(*instruction, (id, index, registers));
        }
    }
    if calls.is_empty() {
        return 0;
    }
    let read = really_read(function);
    let mut named = Vec::new();
    for (id, value) in function.values.iter().enumerate() {
        let Op::Unknown { var, cause } = value.op else {
            continue;
        };
        // An unknown that stands for several causes is not one call's. One
        // that only a later call's candidate argument list holds is not
        // read by the function's code: the list ends at it.
        if !read[id] || function.origins.members(value.origin) != [cause] {
            continue;
        }
        let Some((call, block, registers)) = calls.get(&cause) else {
            continue;
        };
        let whole = function
            .vars
            .get(usize::from(var))
            .is_some_and(|info| info.bits == value.bits && info.class == value.class);
        let result = registers
            .iter()
            .any(|register| function.var_is(var, register));
        if whole && result {
            named.push((id as ValueId, *call, *block, var));
        }
    }
    let mut count = 0;
    for (id, call, block, var) in named {
        count += u32::from(make_result(function, block, call, id, var));
    }
    if count > 0 {
        function.recount();
    }
    count
}

/// Which values something other than a call's candidate argument list
/// reads, directly or through phis.
fn really_read(function: &Function) -> Vec<bool> {
    let count = function.values.len();
    let mut read = vec![false; count];
    // Phi inputs, propagated below.
    let mut phi_inputs: Vec<(ValueId, ValueId)> = Vec::new();
    let mark = |operand: ValueId, read: &mut Vec<bool>| {
        if let Some(slot) = read.get_mut(operand as usize) {
            *slot = true;
        }
    };
    for (id, value) in function.values.iter().enumerate() {
        match &value.op {
            Op::Phi { inputs, .. } => {
                phi_inputs.extend(inputs.iter().map(|&(_, input)| (id as ValueId, input)));
            }
            Op::Call(site) => {
                if let Target::Indirect { value } = site.target {
                    mark(value, &mut read);
                }
                mark(site.mem, &mut read);
            }
            op => op.for_each_operand(|operand| mark(operand, &mut read)),
        }
    }
    for block in &function.blocks {
        match &block.term {
            Terminator::TailCall { site, values } => {
                if let Target::Indirect { value } = site.target {
                    mark(value, &mut read);
                }
                for &(_, value) in values {
                    mark(value, &mut read);
                }
            }
            // The pair-results layer observes the second integer return
            // register at a return without reading it for the text: what
            // a call left there is not made that call's further result
            // for it (`pair_results::settle` shows no such value).
            term @ Terminator::Return { values, .. } => {
                let mut second: Vec<ValueId> = values
                    .iter()
                    .filter(|(loc, _)| matches!(loc, RetLoc::Second(_)))
                    .map(|&(_, value)| value)
                    .collect();
                term.for_each_operand(|operand| {
                    match second.iter().position(|&value| value == operand) {
                        Some(at) => {
                            second.swap_remove(at);
                        }
                        None => mark(operand, &mut read),
                    }
                });
            }
            term => term.for_each_operand(|operand| mark(operand, &mut read)),
        }
    }
    // A phi something reads reads its inputs.
    let mut changed = true;
    while changed {
        changed = false;
        for &(phi, input) in &phi_inputs {
            if read[phi as usize] && !read[input as usize] {
                read[input as usize] = true;
                changed = true;
            }
        }
    }
    read
}

/// Turn the unknown `id` of register `var` into a result of `call` in
/// `block`, placed after the call and its other results.
fn make_result(
    function: &mut Function,
    block: usize,
    call: ValueId,
    id: ValueId,
    var: VarId,
) -> bool {
    let body = &mut function.blocks[block].body;
    let Some(mut at) = body.iter().position(|&value| value == call) else {
        return false;
    };
    at += 1;
    while at < body.len()
        && matches!(&function.values[body[at] as usize].op,
            Op::CallResult { call: of, .. } | Op::Result { of, .. } if *of == call)
    {
        at += 1;
    }
    body.insert(at, id);
    let value = &mut function.values[id as usize];
    value.op = Op::CallResult {
        call,
        // A result after the first: the call's own value is the result
        // in its convention's return register.
        loc: RetLoc::Live(var),
    };
    value.basis = Basis::Assumed;
    true
}

#[cfg(test)]
#[path = "call_results_tests.rs"]
mod tests;
