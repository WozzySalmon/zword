//! Tests of the call-boundaries layer: the stack slots a callee body reads
//! and hands on, the stack arguments a call shows, incoming stack
//! parameters read by name, and exported results.

use super::*;
use crate::decompile::calls::{ArgPlace, Callee, CalleeSource, Prototype, RecoveredCall};
use crate::decompile::emit::tests::side;
use crate::decompile::pipeline;
use crate::decompile::profile;
use crate::decompile::return_uses::UnreadResult;
use crate::decompile::ssa_build::tests::{
    add, based, call, constant, instruction, load, memory, read, store, straight_line, write,
};
use crate::decompile::ssa_build::{self, BuildOptions};
use crate::ir::{BinaryOp, Effect, FunctionIr, LiftStatus, Value};

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

fn sub(left: Value, right: Value) -> Value {
    Value::Binary {
        op: BinaryOp::Subtract,
        left: Box::new(left),
        right: Box::new(right),
        bits: 64,
    }
}

fn load32(address: crate::ir::EffectiveAddress) -> Value {
    Value::Read {
        location: Box::new(memory(address, 32)),
    }
}

fn program(effects: Vec<Effect>) -> FunctionIr {
    straight_line(
        effects
            .into_iter()
            .enumerate()
            .map(|(index, effect)| {
                let status = match effect {
                    Effect::AbiCall { .. } => LiftStatus::Partial,
                    _ => LiftStatus::Exact,
                };
                instruction(index as u64, status, vec![effect])
            })
            .collect(),
    )
}

/// The slots a body reads and hands on, built as `callee_reads` builds it.
fn slots(
    ir: &FunctionIr,
    convention: CallConvention,
    tail_jumps: &[u64],
) -> (u32, Vec<(u64, u32)>) {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let build = ssa_build::build(ir, &options).expect("builds");
    let (read, forwarded, _) = body_slots(
        &build.function,
        convention,
        tail_jumps,
        &mut StackWidths::default(),
    );
    (read, forwarded)
}

#[test]
fn out_of_range_stack_offsets_never_shift_or_wrap_into_a_slot() {
    for (convention, base) in [
        (CallConvention::SysvAmd64, 8),
        (CallConvention::MicrosoftX64, 40),
    ] {
        let ir = program(vec![
            write("rax", load(based("rsp", base + 31 * 8))),
            write("rcx", load(based("rsp", base + 32 * 8))),
            store(based("rsp", base + 32 * 8), constant(0)),
            store(based("rsp", i64::MAX), constant(1)),
            store(based("rsp", i64::MIN), constant(2)),
            ret(),
        ]);
        let (read, _) = slots(&ir, convention, &[]);
        assert_eq!(read, 1 << 31);
    }
}

#[test]
fn a_wide_store_covers_interior_slots_for_direct_reads_and_tail_jumps() {
    for (convention, base) in [
        (CallConvention::SysvAmd64, 8),
        (CallConvention::MicrosoftX64, 40),
    ] {
        let ir = program(vec![
            Effect::Write {
                destination: memory(based("rsp", base + 4), 128),
                value: crate::decompile::ssa_build::tests::read_bits("xmm0", 128),
                zero_extend_upper: false,
            },
            write("rax", load(based("rsp", base + 8))),
            write("rcx", load(based("rsp", base + 24))),
            Effect::Branch {
                target: crate::ir::ControlTarget::Direct { address: 0x5000 },
                condition: None,
            },
        ]);
        let build = ssa_build::build(&ir, &BuildOptions::default()).expect("builds");
        let reads = crate::decompile::callee_reads::body_reads(&build.function, convention, &[3]);
        assert_eq!(reads.stack, 0b1010);
        assert_eq!(reads.stack_forwarded, vec![(0x5000, !0b101)]);
        assert_eq!(reads.stack_store_interiors, 0b10);
        // Alternate the same cache record between both profiles.
        for (covered, direct, forwarded) in [
            (false, 0b1010, !0b101),
            (true, 0b1000, !0b111),
            (false, 0b1010, !0b101),
        ] {
            let (mask, jumps) = reads.stack_masks(covered);
            assert_eq!(mask, direct);
            assert_eq!(jumps.collect::<Vec<_>>(), vec![(0x5000, forwarded)]);
        }
    }
}

#[test]
fn a_body_reads_the_slots_it_loads_and_never_stores() {
    // Microsoft x64: the first stack parameter is at entry rsp + 0x28, the
    // third at + 0x38. The second is stored before it is read: the body's
    // own.
    let ir = program(vec![
        write("rax", load(based("rsp", 0x28))),
        store(based("rsp", 0x30), constant(1)),
        write("rdx", load(based("rsp", 0x30))),
        write("rcx", load(based("rsp", 0x38))),
        ret(),
    ]);
    let (reads, forwarded) = slots(&ir, CallConvention::MicrosoftX64, &[]);
    assert_eq!(reads, 0b101);
    assert!(forwarded.is_empty());
    // Below the incoming base is the return address and the home space.
    let ir = program(vec![write("rax", load(based("rsp", 0x20))), ret()]);
    assert_eq!(slots(&ir, CallConvention::MicrosoftX64, &[]).0, 0);
    // Any other convention is not asked.
    let ir = program(vec![write("rax", load(based("rsp", 0x28))), ret()]);
    assert_eq!(slots(&ir, CallConvention::Aapcs64, &[]).0, 0);
}

#[test]
fn a_slot_is_found_through_a_moved_stack_pointer() {
    // System V: `push rax` moves rsp by 8, so entry rsp + 8 (the first
    // stack parameter) is read at rsp + 0x10.
    let ir = program(vec![
        write("rsp", sub(read("rsp"), constant(8))),
        store(based("rsp", 0), read("rax")),
        write("rax", add(read("rdi"), load(based("rsp", 0x10)))),
        write("rsp", add(read("rsp"), constant(8))),
        ret(),
    ]);
    let (reads, _) = slots(&ir, CallConvention::SysvAmd64, &[]);
    assert_eq!(reads, 0b1);
}

#[test]
fn a_tail_jump_at_the_entry_stack_pointer_hands_its_slots_on() {
    // `inc ecx; jmp 0x5000`: every slot reaches the jump as it came.
    let ir = program(vec![
        write("rcx", add(read("rcx"), constant(1))),
        Effect::Branch {
            target: crate::ir::ControlTarget::Direct { address: 0x5000 },
            condition: None,
        },
    ]);
    let (reads, forwarded) = slots(&ir, CallConvention::MicrosoftX64, &[1]);
    assert_eq!(reads, 0);
    assert_eq!(forwarded, vec![(0x5000, u32::MAX)]);
    // A slot the body overwrote before the jump is its own.
    let ir = program(vec![
        store(based("rsp", 0x28), constant(9)),
        Effect::Branch {
            target: crate::ir::ControlTarget::Direct { address: 0x5000 },
            condition: None,
        },
    ]);
    let (_, forwarded) = slots(&ir, CallConvention::MicrosoftX64, &[1]);
    assert_eq!(forwarded, vec![(0x5000, u32::MAX & !1)]);
    // A jump made with the stack pointer moved hands nothing on: the slots
    // are elsewhere.
    let ir = program(vec![
        write("rsp", sub(read("rsp"), constant(0x28))),
        Effect::Branch {
            target: crate::ir::ControlTarget::Direct { address: 0x5000 },
            condition: None,
        },
    ]);
    let (_, forwarded) = slots(&ir, CallConvention::MicrosoftX64, &[1]);
    assert!(forwarded.is_empty());
    // A jump that is not a tail jump hands nothing on.
    let ir = program(vec![
        write("rcx", add(read("rcx"), constant(1))),
        Effect::Branch {
            target: crate::ir::ControlTarget::Direct { address: 0x5000 },
            condition: None,
        },
    ]);
    assert!(slots(&ir, CallConvention::MicrosoftX64, &[]).1.is_empty());
}

#[test]
fn slots_are_followed_through_bounded_chains() {
    // A hands every slot to B, which reads slot 1 and hands slot 0 back to
    // A: slot 1 is read.
    let table = |address: u64| match address {
        0xa => Some((0, vec![(0xb, u32::MAX)])),
        0xb => Some((0b10, vec![(0xa, 0b1)])),
        _ => None,
    };
    assert_eq!(resolve_slots(0xa, table), Some(0b10));
    assert_eq!(resolve_slots(0xc, table), None);
    // A destination without an answer reads nothing more.
    let table = |address: u64| match address {
        0xa => Some((0b100, vec![(0xb, u32::MAX)])),
        _ => None,
    };
    assert_eq!(resolve_slots(0xa, table), Some(0b100));
    // F0 -> F1 -> F2 -> F3 -> F4: only three steps are followed.
    let chain = |reader: u64| {
        move |address: u64| {
            (address <= 4).then(|| {
                if address == reader {
                    (1, Vec::new())
                } else {
                    (0, vec![(address + 1, 1)])
                }
            })
        }
    };
    assert_eq!(resolve_slots(0, chain(3)), Some(1));
    assert_eq!(resolve_slots(0, chain(4)), Some(0));
}

/// A source that answers for the callee at 0x9000 and the function at 0.
#[derive(Default)]
struct Answers {
    stack: Option<StackReads>,
    widths: Option<StackWidths>,
    registers: Option<u32>,
    prototype: Option<Prototype>,
    exported: bool,
    unread: bool,
}

impl CalleeSource for Answers {
    fn argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u32> {
        (address == 0x9000).then_some(self.registers).flatten()
    }

    fn stack_argument_reads(
        &self,
        address: u64,
        _convention: CallConvention,
    ) -> Option<StackReads> {
        (address == 0x9000).then_some(self.stack).flatten()
    }

    fn stack_argument_widths(&self, address: u64, _: CallConvention) -> Option<StackWidths> {
        (address == 0x9000).then_some(self.widths).flatten()
    }

    fn exported_entry(&self, entry: u64) -> bool {
        entry == 0 && self.exported
    }

    fn unread_result(&self, address: u64) -> Option<std::sync::Arc<UnreadResult>> {
        (address == 0 && self.unread).then(|| {
            std::sync::Arc::new(UnreadResult {
                calls: vec![0x4000],
                jumps: Vec::new(),
                float_handed_on: false,
                reached_calls: Default::default(),
                vector: None,
                handed_on: Vec::new(),
                leftover: None,
            })
        })
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        matches!(callee, Callee::Address(0x9000))
            .then_some(self.prototype)
            .flatten()
    }
}

fn text(
    ir: &FunctionIr,
    format: &str,
    profile: &'static profile::SemanticProfile,
    callees: &dyn CalleeSource,
) -> String {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    pipeline::native(
        ir.clone(),
        Some(side(format, "x86_64")),
        profile,
        &options,
        callees,
    )
    .decompilation
    .text()
}

/// `calls_tailwrap` of the review's args3.exe: `sub rsp, 0x28; mov dword
/// [rsp + 0x20], 0x4d; call tailwrap; inc eax; add rsp, 0x28; ret`, where
/// the compiler set no other argument register because the callee reads
/// none but RCX.
fn win64_caller() -> FunctionIr {
    program(vec![
        write("rsp", sub(read("rsp"), constant(0x28))),
        store(based("rsp", 0x20), constant(0x4d)),
        call(CallConvention::MicrosoftX64, Some(3)),
        write("rax", add(read("rax"), constant(1))),
        write("rsp", add(read("rsp"), constant(0x28))),
        ret(),
    ])
}

fn reads_fifth() -> Answers {
    Answers {
        stack: Some(StackReads {
            registers: 1,
            slots: 1,
        }),
        registers: Some(1),
        ..Default::default()
    }
}

fn win64_with(setup: Vec<Effect>) -> FunctionIr {
    let mut effects = vec![write("rsp", sub(read("rsp"), constant(0x28)))];
    effects.extend(setup);
    effects.push(call(
        CallConvention::MicrosoftX64,
        Some(effects.len() as u64 + 1),
    ));
    effects.extend([write("rsp", add(read("rsp"), constant(0x28))), ret()]);
    program(effects)
}

fn stack_store(offset: i64, bits: u16, value: u64) -> Effect {
    Effect::Write {
        destination: memory(based("rsp", offset), bits),
        value: Value::Constant { value, bits },
        zero_extend_upper: false,
    }
}

fn win64_call(ir: FunctionIr, answers: &Answers, tail: bool) -> RecoveredCall {
    win64_call_under(ir, answers, tail, profile::current())
}

fn win64_call_under(
    ir: FunctionIr,
    answers: &Answers,
    tail: bool,
    profile: &'static profile::SemanticProfile,
) -> RecoveredCall {
    let mut info = side("pe", "x86_64");
    if tail {
        info.tail_jumps
            .push(ir.blocks[0].instructions.last().unwrap().address);
    }
    let options = BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let output = pipeline::native(ir, Some(info), profile, &options, answers);
    let call = output
        .emitted
        .unwrap()
        .calls
        .calls
        .into_iter()
        .filter(|call| call.target == Some(0x9000))
        .max_by_key(|call| call.instruction)
        .unwrap();
    assert_eq!(call.tail, tail);
    call
}

fn has_stack(call: &RecoveredCall) -> bool {
    call.args
        .iter()
        .any(|arg| matches!(arg.place, ArgPlace::Stack { .. }))
}

#[test]
fn stack_width_unknown_before_a_dword_store_keeps_the_uncertain_fifth_argument() {
    for exhausted in [false, true] {
        let mut setup = if exhausted {
            (1..=256).map(|i| stack_store(-(i * 8), 64, 2)).collect()
        } else {
            vec![store(based("rdi", 0), constant(2))]
        };
        setup.push(stack_store(0x20, 32, 5));
        let ir = win64_with(setup);
        let before = text(
            &ir,
            "pe",
            profile::before_x64_call_evidence(),
            &reads_fifth(),
        );
        assert!(before.contains("sub_9000(rcx)"), "{before}");
        let now = text(&ir, "pe", profile::current(), &reads_fifth());
        assert!(now.contains("r9, /*?*/ 5)"), "{now}");
        assert!(!now.contains("more arguments unknown"), "{now}");
    }
}

/// A nonzero offset into a slot contributes to the byte extent too.
fn stack_extent(loads: &[i64]) -> StackWidths {
    let mut effects: Vec<_> = loads
        .iter()
        .map(|&offset| write("rax", load32(based("rsp", offset))))
        .collect();
    effects.push(ret());
    let build = ssa_build::build(&program(effects), &BuildOptions::default()).expect("builds");
    let reads = crate::decompile::callee_reads::body_reads(
        &build.function,
        CallConvention::MicrosoftX64,
        &[],
    );
    reads.stack_widths
}

#[test]
fn stack_width_tracks_the_last_byte_a_body_reads_and_rejects_insufficient_stores() {
    let dword = stack_extent(&[0x28]);
    let both = stack_extent(&[0x2c, 0x28]);
    assert!(dword.exact && both.exact);
    assert_eq!(dword.bytes[0], 4);
    assert_eq!(both.bytes[0], 8);
    assert_eq!(&stack_extent(&[0x2e]).bytes[..2], &[8, 2]);
    for setup in [
        vec![
            store(based("rdi", 0), constant(2)),
            stack_store(0x20, 32, 5),
        ],
        vec![stack_store(0x20, 64, 8), stack_store(0x20, 32, 5)],
        vec![stack_store(0x20, 32, 5), stack_store(0x24, 32, 9)],
    ] {
        let ir = win64_with(setup);
        let enough = Answers {
            widths: Some(dword),
            ..reads_fifth()
        };
        let wider = Answers {
            widths: Some(both),
            ..reads_fifth()
        };
        let shown = text(&ir, "pe", profile::current(), &enough);
        assert!(shown.contains("r9, 5)"), "{shown}");
        let missing = win64_call(ir, &wider, false);
        assert!(
            missing.incomplete_arguments && !has_stack(&missing),
            "{missing:?}"
        );
    }
    let callee = program(vec![
        write("rax", load32(based("rsp", 0x28))),
        write("rdx", load(based("rdi", 0))),
        ret(),
    ]);
    let build = ssa_build::build(&callee, &BuildOptions::default()).expect("builds");
    let reads = crate::decompile::callee_reads::body_reads(
        &build.function,
        CallConvention::MicrosoftX64,
        &[],
    );
    assert!(!reads.stack_widths.exact);
    assert_eq!(reads.stack_widths.bytes[0], 4);
    let uncertain = Answers {
        widths: Some(reads.stack_widths),
        ..reads_fifth()
    };
    let ir = win64_with(vec![stack_store(0x20, 32, 5)]);
    let shown = text(&ir, "pe", profile::current(), &uncertain);
    assert!(shown.contains("r9, /*?*/ 5)"), "{shown}");
}

#[test]
fn stack_width_crossing_load_requires_a_second_slot_and_marks_missing_bytes() {
    let answers = Answers {
        widths: Some(stack_extent(&[0x2e])),
        ..reads_fifth()
    };
    for full_registers in [false, true] {
        for second in [false, true] {
            let mut setup = vec![
                write("rsp", sub(read("rsp"), constant(0x38))),
                stack_store(0x20, 64, 5),
            ];
            if full_registers {
                setup.push(write("r9", constant(4)));
            }
            if second {
                setup.push(stack_store(0x28, 16, 6));
            }
            setup.push(call(
                CallConvention::MicrosoftX64,
                Some(setup.len() as u64 + 1),
            ));
            setup.extend([write("rsp", add(read("rsp"), constant(0x38))), ret()]);
            let ir = program(setup);
            let before = win64_call_under(
                ir.clone(),
                &answers,
                false,
                profile::before_x64_call_evidence(),
            );
            assert!(!before.incomplete_arguments);
            let now = win64_call(ir, &answers, false);
            assert_eq!(now.incomplete_arguments, !second, "{now:?}");
            assert_eq!(now.args.len(), if second { 6 } else { 5 });
            if second {
                assert_eq!(
                    now.args[5].confidence,
                    crate::decompile::confidence::Confidence::Low
                );
            }
        }
    }
}

#[test]
fn stack_width_is_a_lower_bound_when_an_argument_address_can_escape() {
    let address = add(read("rsp"), constant(0x28));
    for escape in [
        vec![
            write("rcx", address.clone()),
            call(CallConvention::MicrosoftX64, Some(3)),
        ],
        vec![store(based("rdi", 0), address)],
    ] {
        let mut effects = vec![write("rax", load32(based("rsp", 0x28)))];
        effects.extend(escape);
        effects.push(ret());
        let options = BuildOptions {
            call_results: true,
            ..Default::default()
        };
        let build = ssa_build::build(&program(effects), &options).expect("builds");
        let reads = crate::decompile::callee_reads::body_reads(
            &build.function,
            CallConvention::MicrosoftX64,
            &[],
        );
        assert_eq!(reads.stack_widths.bytes[0], 4);
        assert!(!reads.stack_widths.exact);
        let answers = Answers {
            widths: Some(reads.stack_widths),
            ..reads_fifth()
        };
        let ir = win64_with(vec![stack_store(0x20, 64, 8), stack_store(0x20, 32, 5)]);
        let call = win64_call(ir, &answers, false);
        assert!(call.incomplete_arguments && !has_stack(&call), "{call:?}");
    }
}

#[test]
fn stack_width_accepts_win64_float_slots_and_stops_at_a_multislot_sysv_parameter() {
    use crate::decompile::abi::{self, CallShape, ParamKind};
    use crate::decompile::{callees, calls, protos};
    let row = protos::lookup_exact(protos::Family::Windows, "AngleArc").unwrap();
    let prototype = callees::convert(row, "pe", "x86_64").unwrap();
    assert_eq!(prototype.parameters, 6);
    assert_eq!(
        &row.param_kinds(abi::DataModel::Llp64)[4..],
        &[ParamKind::Float { bytes: 4 }; 2]
    );
    let answers = Answers {
        prototype: Some(prototype),
        ..Default::default()
    };
    for bits in [16, 32] {
        let ir = program(vec![
            write("rsp", sub(read("rsp"), constant(0x38))),
            stack_store(0x28, 32, 1),
            stack_store(0x20, bits, 5),
            call(CallConvention::MicrosoftX64, Some(4)),
            write("rsp", add(read("rsp"), constant(0x38))),
            ret(),
        ]);
        let call = win64_call(ir, &answers, false);
        assert_eq!(call.incomplete_arguments, bits == 16, "{call:?}");
        if bits == 32 {
            assert_eq!(call.args.len(), 6);
            assert!(
                call.args[4..]
                    .iter()
                    .all(|arg| arg.confidence == crate::decompile::confidence::Confidence::Medium)
            );
        } else {
            assert!(!has_stack(&call));
        }
    }
    let mut params = [ParamKind::Integer { bytes: 4 }; 9];
    params[7] = ParamKind::LongDouble;
    let assignment = abi::assign(&abi::SYSV_AMD64, &CallShape::fixed(&params, &[]));
    assert_eq!(calls::sysv_stack_prefix(&assignment.params[6..]), 1);
    assert_eq!(
        assignment.params[8].place.stack().unwrap().call_sp_offset,
        32
    );
}

#[test]
fn stack_width_distinguishes_saved_registers_from_stack_addresses() {
    for (source, destination, exact) in [
        ("rbx", "rsp", true),
        ("rsp", "rsp", false),
        ("rbx", "rdi", false),
    ] {
        let ir = program(vec![
            store(based(destination, -8), read(source)),
            write("rax", load32(based("rsp", 0x28))),
            write("rbx", load(based("rsp", -8))),
            ret(),
        ]);
        let build = ssa_build::build(&ir, &BuildOptions::default()).expect("builds");
        let reads = crate::decompile::callee_reads::body_reads(
            &build.function,
            CallConvention::MicrosoftX64,
            &[],
        );
        assert_eq!(reads.stack_widths.exact, exact, "{source} -> {destination}");
        assert_eq!(reads.stack_widths.bytes[0], 4);
    }
}

#[test]
fn stack_width_from_a_prototype_preserves_narrow_arguments_after_an_unknown_store() {
    use crate::decompile::{callees, protos};
    let row = protos::lookup_exact(protos::Family::Windows, "MoveWindow").unwrap();
    let answers = Answers {
        prototype: Some(callees::convert(row, "pe", "x86_64").unwrap()),
        ..Default::default()
    };
    let ir = program(vec![
        write("rsp", sub(read("rsp"), constant(0x38))),
        store(based("rdi", 0), constant(2)),
        stack_store(0x28, 32, 1),
        stack_store(0x20, 32, 5),
        call(CallConvention::MicrosoftX64, Some(5)),
        write("rsp", add(read("rsp"), constant(0x38))),
        ret(),
    ]);
    let now = text(&ir, "pe", profile::current(), &answers);
    assert!(now.contains("r9, 5, 1)"), "{now}");
    assert!(!now.contains("more arguments unknown"), "{now}");
}

#[test]
fn stack_width_never_silently_shortens_a_call_with_unplaced_slots() {
    let answers = Answers {
        stack: Some(StackReads {
            registers: 1,
            slots: 3,
        }),
        ..reads_fifth()
    };
    let now = text(&win64_caller(), "pe", profile::current(), &answers);
    assert!(now.contains("more arguments unknown"), "{now}");
    for complete_registers in [false, true] {
        let mut setup = vec![stack_store(0x20, 64, 7), stack_store(0x21, 8, 9)];
        if complete_registers {
            setup.push(write("r9", constant(4)));
        }
        let ir = win64_with(setup);
        let shown = text(&ir, "pe", profile::current(), &reads_fifth());
        assert!(shown.contains("more arguments unknown"), "{shown}");
        assert!(!has_stack(&win64_call(ir, &reads_fifth(), false)));
    }
}

#[test]
fn a_partial_store_cannot_supply_an_argument_built_from_multiple_stores() {
    let cases = [
        vec![stack_store(0x20, 32, 1), stack_store(0x24, 32, 2)],
        vec![stack_store(0x24, 32, 2), stack_store(0x20, 32, 1)],
        vec![
            store(based("rsp", 0x20), read("rbx")),
            stack_store(0x20, 8, 1),
        ],
        vec![stack_store(0x20, 64, 1), stack_store(0x1f, 16, 2)],
        vec![
            stack_store(0x20, 64, 1),
            Effect::Write {
                destination: memory(based("rsp", 0x18), 128),
                value: crate::decompile::ssa_build::tests::read_bits("xmm0", 128),
                zero_extend_upper: false,
            },
        ],
    ];
    for setup in cases {
        let ir = win64_with(setup);
        let shown = text(
            &ir,
            "pe",
            profile::before_x64_call_evidence(),
            &reads_fifth(),
        );
        assert!(shown.contains("sub_9000(rcx)"), "{shown}");
        let now = text(&ir, "pe", profile::current(), &reads_fifth());
        assert!(now.contains("more arguments unknown"), "{now}");
        assert!(!has_stack(&win64_call(ir, &reads_fifth(), false)));
    }
}

#[test]
fn an_unknown_store_stops_stack_recovery_before_an_older_store() {
    let unknown = store(based("rdi", 0), constant(2));
    let whole = stack_store(0x20, 64, 1);
    let ir = win64_with(vec![whole.clone(), unknown.clone()]);
    assert!(win64_call(ir.clone(), &reads_fifth(), false).incomplete_arguments);
    assert!(!has_stack(&win64_call(ir, &reads_fifth(), false)));
    // A later full write settles every byte, whatever came before it.
    let ir = win64_with(vec![unknown, stack_store(0x24, 32, 3), whole]);
    assert!(has_stack(&win64_call(ir, &reads_fifth(), false)));
}

#[test]
fn outgoing_overlap_is_checked_even_after_a_full_set_of_registers() {
    let ir = win64_with(vec![
        stack_store(0x20, 64, 7),
        stack_store(0x21, 8, 9),
        write("r9", constant(4)),
    ]);
    // Before the call-boundaries layer the older argument walk took 7.
    let before = text(&ir, "pe", profile::before_call_boundaries(), &reads_fifth());
    assert!(before.contains("/*?*/ 7)"), "{before}");
    let now = win64_call(ir, &reads_fifth(), false);
    assert_eq!(now.args.len(), 4, "{now:?}");
    assert!(!has_stack(&now));
}

#[test]
fn narrow_arguments_survive_without_a_competing_store() {
    let ir = win64_with(vec![
        stack_store(0x20, 32, 1),
        stack_store(0x20, 32, 77),
        stack_store(0x1c, 32, 0),
    ]);
    let before = text(
        &ir,
        "pe",
        profile::before_x64_call_evidence(),
        &reads_fifth(),
    );
    assert!(before.contains("r9, 0x4d)"), "{before}");
    let widths = Answers {
        widths: Some(stack_extent(&[0x28])),
        ..reads_fifth()
    };
    let now = text(&ir, "pe", profile::current(), &widths);
    assert!(now.contains("r9, 0x4d)"), "{now}");
}

#[test]
fn a_crossing_store_keeps_only_the_slot_a_later_store_replaced_in_full() {
    let ir = program(vec![
        write("rsp", sub(read("rsp"), constant(0x38))),
        stack_store(0x28, 64, 1),
        stack_store(0x27, 16, 2),
        stack_store(0x20, 64, 3),
        write("r9", constant(4)),
        call(CallConvention::MicrosoftX64, Some(6)),
        write("rsp", add(read("rsp"), constant(0x38))),
        ret(),
    ]);
    let now = win64_call(ir, &reads_fifth(), false);
    assert_eq!(now.args.len(), 5, "{now:?}");
    assert!(matches!(
        now.args[4].place,
        ArgPlace::Stack { offset: 0x20 }
    ));
}

#[test]
fn a_narrow_argument_needs_a_complete_store_walk() {
    let mut setup = vec![stack_store(0x24, 32, 1)];
    setup.extend((1..=256).map(|i| stack_store(-(i * 8), 64, 2)));
    setup.push(stack_store(0x20, 32, 3));
    let ir = win64_with(setup);
    let before = win64_call_under(
        ir.clone(),
        &reads_fifth(),
        false,
        profile::before_x64_call_evidence(),
    );
    assert!(!has_stack(&before));
    let now = text(&ir, "pe", profile::current(), &reads_fifth());
    assert!(now.contains("r9, /*?*/ 3)"), "{now}");
}

#[test]
fn a_slot_the_caller_reads_back_or_passes_by_address_is_its_own() {
    let ir = program(vec![
        write("rsp", sub(read("rsp"), constant(0x28))),
        stack_store(0x20, 64, 7),
        call(CallConvention::MicrosoftX64, Some(3)),
        write("rax", add(read("rax"), load(based("rsp", 0x20)))),
        write("rsp", add(read("rsp"), constant(0x28))),
        ret(),
    ]);
    assert!(!has_stack(&win64_call(ir, &reads_fifth(), false)));
    let ir = win64_with(vec![
        stack_store(0x20, 64, 7),
        write("rcx", add(read("rsp"), constant(0x20))),
    ]);
    assert!(!has_stack(&win64_call(ir, &reads_fifth(), false)));
}

#[test]
fn a_call_or_memory_join_ends_the_stack_store_walk() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    let ir = win64_with(vec![
        stack_store(0x20, 64, 7),
        call(CallConvention::MicrosoftX64, Some(3)),
        write("rcx", constant(1)),
        write("rdx", constant(2)),
        write("r8", constant(3)),
        write("r9", constant(4)),
    ]);
    let second = win64_call(ir, &reads_fifth(), false);
    assert_eq!(second.args.len(), 4);
    assert!(!has_stack(&second));
    let ir = function(vec![
        block(
            0,
            &[4, 6],
            vec![
                write("rsp", sub(read("rsp"), constant(0x28))),
                stack_store(0x20, 64, 7),
                compare(read("rcx"), constant(0)),
                branch(6, Some("e")),
            ],
        ),
        block(4, &[6], vec![stack_store(0x20, 64, 8), branch(6, None)]),
        block(
            6,
            &[],
            vec![
                call(CallConvention::MicrosoftX64, Some(7)),
                write("rsp", add(read("rsp"), constant(0x28))),
                ret(),
            ],
        ),
    ]);
    assert!(!has_stack(&win64_call(ir, &reads_fifth(), false)));
}

#[test]
fn stack_reads_do_not_override_a_tail_call_unknown_register_or_prototype() {
    use crate::decompile::ssa_build::tests::{block, bounded_opaque, branch, function};
    let tail = function(vec![block(
        0,
        &[0x9000],
        vec![stack_store(0x20, 64, 7), branch(0x9000, None)],
    )]);
    assert!(!has_stack(&win64_call(tail, &reads_fifth(), true)));
    let unknown = win64_with(vec![
        bounded_opaque(&["r8"], false, false),
        stack_store(0x20, 64, 7),
    ]);
    assert!(!has_stack(&win64_call(unknown, &reads_fifth(), false)));
    let declared = Answers {
        prototype: Some(Prototype {
            parameters: 2,
            variadic: false,
            row: 4,
        }),
        ..reads_fifth()
    };
    let call = win64_call(win64_caller(), &declared, false);
    assert_eq!(call.arity, crate::decompile::calls::Source::Prototype);
    assert_eq!(call.args.len(), 2);
    assert!(!has_stack(&call));
}

#[test]
fn only_the_stack_store_layer_removes_an_overwritten_argument() {
    struct Covered;
    impl CalleeSource for Covered {
        fn argument_reads(&self, address: u64, _: CallConvention) -> Option<u32> {
            (address == 0x9000).then_some(1)
        }

        fn stack_argument_reads_for(
            &self,
            address: u64,
            convention: CallConvention,
            cover_stores: bool,
        ) -> Option<StackReads> {
            let registers = self.argument_reads(address, convention)?;
            let reads = crate::decompile::callee_reads::BodyReads {
                stack: 1,
                stack_store_interiors: 1,
                ..Default::default()
            };
            let (slots, _) = reads.stack_masks(cover_stores);
            Some(StackReads { registers, slots })
        }
    }
    let caller = win64_caller();
    let before = profile::before_stack_store_coverage();
    let after = profile::before_x64_call_evidence();
    assert_eq!(after.id, before.id | (1 << 75));
    assert!(!before.has_stack_store_coverage() && after.has_stack_store_coverage());
    let previous = text(&caller, "pe", before, &Covered);
    let current = text(&caller, "pe", after, &Covered);
    assert!(
        previous.contains("sub_9000(rcx, /*?*/ rdx, /*?*/ r8, /*?*/ r9, 0x4d)"),
        "{previous}"
    );
    assert!(current.contains("sub_9000(rcx)"), "{current}");
    assert!(current.contains("= 0x4d;"), "{current}");
    assert_eq!(text(&caller, "pe", before, &Covered), previous);
}

#[test]
fn a_win64_call_shows_the_stack_argument_its_callee_reads() {
    let ir = win64_caller();
    let callees = Answers {
        stack: Some(StackReads {
            registers: 0b1,
            slots: 0b1,
        }),
        registers: Some(0b1),
        ..Answers::default()
    };
    let now = text(&ir, "pe", profile::current(), &callees);
    assert!(
        now.contains("sub_9000(rcx, /*?*/ rdx, /*?*/ r8, /*?*/ r9, 0x4d)"),
        "{now}"
    );
    assert!(now.contains("/* arguments inferred */"), "{now}");
    assert!(!now.contains("local_"), "{now}");
    // Earlier profiles keep their text: the store prints as a local.
    let before = text(&ir, "pe", profile::before_call_boundaries(), &callees);
    assert!(before.contains("sub_9000(rcx)"), "{before}");
    assert!(before.contains("= 0x4d;"), "{before}");
}

#[test]
fn a_stack_argument_needs_both_the_store_and_the_callee_read() {
    let ir = win64_caller();
    // The callee reads no stack slot: nothing is added.
    let callees = Answers {
        stack: Some(StackReads {
            registers: 0b1,
            slots: 0,
        }),
        registers: Some(0b1),
        ..Answers::default()
    };
    let now = text(&ir, "pe", profile::current(), &callees);
    assert!(now.contains("sub_9000(rcx)"), "{now}");
    // The callee reads the second slot too, which the caller did not
    // store: retain the first, and mark the missing suffix.
    let callees = Answers {
        stack: Some(StackReads {
            registers: 0b1,
            slots: 0b11,
        }),
        registers: Some(0b1),
        ..Answers::default()
    };
    let before = text(&ir, "pe", profile::before_x64_call_evidence(), &callees);
    assert!(before.contains("sub_9000(rcx)"), "{before}");
    let now = text(&ir, "pe", profile::current(), &callees);
    assert!(
        now.contains("r9, 0x4d /* , more arguments unknown */"),
        "{now}"
    );
    // No answer about the callee: nothing is added.
    let callees = Answers {
        registers: Some(0b1),
        ..Answers::default()
    };
    let now = text(&ir, "pe", profile::current(), &callees);
    assert!(now.contains("sub_9000(rcx)"), "{now}");
}

#[test]
fn a_sysv_call_shows_its_seventh_argument() {
    // `call7` of the review's args2.so: `push rax; mov qword [rsp], 6;
    // call take7; inc rax; pop rcx; ret`.
    let ir = program(vec![
        write("rsp", sub(read("rsp"), constant(8))),
        store(based("rsp", 0), read("rax")),
        store(based("rsp", 0), constant(6)),
        call(CallConvention::SysvAmd64, Some(4)),
        write("rax", add(read("rax"), constant(1))),
        write("rcx", load(based("rsp", 0))),
        write("rsp", add(read("rsp"), constant(8))),
        ret(),
    ]);
    let callees = Answers {
        stack: Some(StackReads {
            registers: 0b1,
            slots: 0b1,
        }),
        ..Answers::default()
    };
    let now = text(&ir, "elf", profile::current(), &callees);
    assert!(
        now.contains("sub_9000(/*?*/ rdi, /*?*/ rsi, /*?*/ rdx, /*?*/ rcx, /*?*/ r8, /*?*/ r9, 6)")
            || now
                .contains("sub_9000(rdi, /*?*/ rsi, /*?*/ rdx, /*?*/ rcx, /*?*/ r8, /*?*/ r9, 6)"),
        "{now}"
    );
    assert!(!now.contains("unknown arguments"), "{now}");
    let before = text(&ir, "elf", profile::before_call_boundaries(), &callees);
    assert!(before.contains("unknown arguments"), "{before}");
}

#[test]
fn incoming_stack_parameters_read_under_their_declared_names() {
    // Microsoft x64 `pick5`: `mov eax, ecx; xor eax, [rsp + 0x28]; ret`.
    let ir = straight_line(vec![instruction(
        0,
        LiftStatus::Exact,
        vec![write(
            "rax",
            Value::Binary {
                op: BinaryOp::Xor,
                left: Box::new(crate::decompile::ssa_build::tests::read_bits("rcx", 32)),
                right: Box::new(load32(based("rsp", 0x28))),
                bits: 32,
            },
        )],
    )]);
    let mut ir = ir;
    ir.blocks[0]
        .instructions
        .push(instruction(1, LiftStatus::Exact, vec![ret()]));
    ir.status = crate::analysis::AnalysisStatus::Complete;
    let now = text(&ir, "pe", profile::current(), &Answers::default());
    assert!(now.contains("uint32_t stack_28)"), "{now}");
    assert!(now.contains("^ stack_28"), "{now}");
    assert!(!now.contains("rsp + 0x28"), "{now}");
    let before = text(
        &ir,
        "pe",
        profile::before_call_boundaries(),
        &Answers::default(),
    );
    assert!(before.contains("uint64_t stack_28)"), "{before}");
    assert!(before.contains("*(uint32_t*)(rsp + 0x28)"), "{before}");
}

#[test]
fn a_reloaded_store_or_an_interior_load_is_not_a_named_incoming_parameter() {
    let overwritten = program(vec![
        store(based("rsp", 0x28), constant(7)),
        write("rax", load(based("rsp", 0x28))),
        ret(),
    ]);
    let interior = program(vec![write("rax", load32(based("rsp", 0x2c))), ret()]);
    for ir in [overwritten, interior] {
        let now = text(&ir, "pe", profile::current(), &Answers::default());
        assert!(!now.contains("stack_28"), "{now}");
        assert!(now.contains("return "), "{now}");
    }
}

#[test]
fn a_partial_overwrite_is_not_a_read_of_the_original_parameter() {
    let ir = program(vec![
        stack_store(0x2c, 32, 7),
        write("rax", load(based("rsp", 0x28))),
        ret(),
    ]);
    let now = text(&ir, "pe", profile::current(), &Answers::default());
    assert!(!now.contains("return stack_28;"), "{now}");
    assert!(now.contains("*(uint64_t*)(rsp + 0x28)"), "{now}");
}

#[test]
fn an_exported_function_keeps_its_result() {
    // `return rcx * 3;`, whose only caller in the image ignores the result.
    let ir = program(vec![
        write("rax", add(read("rcx"), add(read("rcx"), read("rcx")))),
        ret(),
    ]);
    let local = Answers {
        unread: true,
        ..Answers::default()
    };
    let now = text(&ir, "pe", profile::current(), &local);
    assert!(now.contains("void sub_0("), "{now}");
    let exported = Answers {
        unread: true,
        exported: true,
        ..Answers::default()
    };
    let now = text(&ir, "pe", profile::current(), &exported);
    assert!(!now.contains("void sub_0("), "{now}");
    assert!(now.contains("return "), "{now}");
    // Earlier profiles keep their text.
    let before = text(&ir, "pe", profile::before_call_boundaries(), &exported);
    assert!(before.contains("void sub_0("), "{before}");
}

#[test]
fn the_layer_is_bit_52_over_unwind_parts() {
    // The current-signature-reads layer (bit 51) and the floats-and-saves
    // layer (bit 55) apply over it.
    let boundaries = profile::before_current_signature_reads();
    assert_eq!(
        boundaries,
        profile::with_call_boundaries(profile::before_call_boundaries())
    );
    assert_eq!(
        boundaries.id,
        profile::before_call_boundaries().id | (1 << 52)
    );
    assert!(boundaries.has_call_boundaries());
    assert!(profile::current().has_call_boundaries());
    assert!(!profile::before_call_boundaries().has_call_boundaries());
    assert!(profile::before_call_boundaries().has_unwind_parts());
    assert_eq!(
        profile::without_call_boundaries(boundaries),
        profile::before_call_boundaries()
    );
}
