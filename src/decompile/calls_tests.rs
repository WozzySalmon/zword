//! Tests of call-site recovery and the local function summary.
//!
//! Expected argument lists, parameter places and return registers are
//! those of the conventions themselves: the Microsoft x64 convention
//! (RCX, RDX, R8, R9, then the stack above 32 bytes of home space; the
//! callee sees its fifth parameter at entry RSP + 0x28), the System V
//! AMD64 convention (RDI, RSI, RDX, RCX, R8, R9, then the stack) and
//! AAPCS64 (X0 to X7, then the stack; result in X0).

use super::*;
use crate::decompile::emit::tests::{check_citations, check_traces, run, side, text};
use crate::decompile::ssa_build::tests::{
    absolute, add, based, bounded_opaque, call, constant, instruction, load, location, memory,
    read, read_bits, store, straight_line, write,
};
use crate::decompile::summary::{ParamPlace, Returns};
use crate::ir::{ControlTarget, Effect, FunctionIr, InstructionIr, LiftStatus, Value};
use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
use crate::pe_metadata::{PeImportTable, PeString};

/// One instruction per effect at consecutive addresses; a call is marked
/// partial, as the lifter marks it.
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
                instruction(0x1000 + index as u64, status, vec![effect])
            })
            .collect(),
    )
}

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

fn register_return() -> Effect {
    Effect::RegisterReturn {
        target: read("x30"),
    }
}

fn set(root: &str, value: u64) -> Effect {
    write(root, constant(value))
}

fn adjust(root: &str, by: i64) -> Effect {
    write(root, add(read(root), constant(by as u64)))
}

fn import(slot: u64, library: &str, name: Option<&str>, ordinal: Option<u16>) -> PeImportTransfer {
    PeImportTransfer {
        use_site: PeImportUse {
            slot_address: slot,
            load_address: 0,
            setup_address: None,
        },
        target: PeImportTarget {
            slot_address: slot,
            iat_file_offset: 0x800,
            descriptor_file_offset: 0x700,
            lookup_file_offset: 0x780,
            library: PeString {
                text: library.to_owned(),
                file_offset: 0x900,
            },
            name: name.map(|name| PeString {
                text: name.to_owned(),
                file_offset: 0x910,
            }),
            ordinal,
            table: PeImportTable::Ordinary,
        },
    }
}

fn through_slot(mut instruction: InstructionIr, transfer: PeImportTransfer) -> InstructionIr {
    instruction.pe_import = Some(Box::new(transfer));
    instruction
}

fn places(function: &Function, call: &RecoveredCall) -> Vec<String> {
    call.args
        .iter()
        .map(|arg| match arg.place {
            ArgPlace::Register(var) => function.var_name(var),
            ArgPlace::Stack { offset } => format!("stack+{offset:#x}"),
        })
        .collect()
}

#[test]
fn microsoft_x64_call_takes_four_registers_then_the_stack_above_the_home_space() {
    let ir = program(vec![
        adjust("rsp", -0x38),
        // Inside the 32 bytes of home space: not an argument.
        store(based("rsp", 0x18), constant(99)),
        // The fifth and sixth arguments, above the home space.
        store(based("rsp", 0x20), constant(5)),
        store(based("rsp", 0x28), constant(6)),
        set("r9", 4),
        set("r8", 3),
        set("rdx", 2),
        set("rcx", 1),
        call(CallConvention::MicrosoftX64, None),
        adjust("rsp", 0x38),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let emitted = output.emitted.as_ref().expect("emitted");
    let function = output.ssa.hir().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(
        places(function, call),
        ["rcx", "rdx", "r8", "r9", "stack+0x20", "stack+0x28"]
    );
    assert_eq!(
        call.args
            .iter()
            .map(|arg| arg.confidence)
            .collect::<Vec<_>>(),
        [
            Confidence::Medium,
            Confidence::Medium,
            Confidence::Medium,
            Confidence::Medium,
            Confidence::Low,
            Confidence::Low
        ]
    );
    assert_eq!(call.arity, Source::Heuristic);
    assert_eq!(call.kind, CalleeKind::Address);
    assert_eq!(call.convention, Some(CallConvention::MicrosoftX64));
    let text = text(&output);
    // The result in RAX is the value that the function returns. The
    // stores that pass the two stack arguments are shown as arguments.
    assert!(
        text.contains("return sub_9000(1, 2, 3, 4, /*?*/ 5, /*?*/ 6);"),
        "{text}"
    );
    assert!(
        header(&text)
            .contains("2 stores of stack arguments shown only as the arguments of their calls"),
        "{text}"
    );
    assert!(!text.contains("99)"), "{text}");
    assert_eq!(emitted.summary.returns, Returns::Value);
    assert_eq!(emitted.summary.return_register.as_deref(), Some("rax"));
    assert_eq!(check_traces("win64 call", &ir, &output), 6);
    check_citations("win64 call", &output);
}

#[test]
fn mips_o32_call_recovers_word_slots_after_the_home_area() {
    use crate::ir::{
        EffectiveAddress, EffectiveAddressParts, Location, MIPS_O32_IR_SCHEMA_VERSION,
    };
    use crate::mips_ir::{constant32, read_gpr, write_gpr};

    let adjust = |by: i32| {
        write_gpr(
            29,
            Value::Binary {
                op: BinaryOp::Add,
                left: Box::new(read_gpr(29)),
                right: Box::new(constant32(by as u32)),
                bits: 32,
            },
        )
        .unwrap()
    };
    let store = |offset: i64, bits: u16, value: u64| Effect::Write {
        destination: Location::Memory {
            address: EffectiveAddress::from(EffectiveAddressParts {
                segment: None,
                linear_bits: None,
                base: Some(crate::decompile::ssa_build::tests::slice("mips_r29", 0, 32)),
                index: None,
                index_signed: false,
                scale: 1,
                displacement: offset,
                address_bits: 32,
                absolute: None,
            }),
            bits,
        },
        value: Value::Constant { value, bits },
        zero_extend_upper: false,
    };
    let registers = ["mips_r4", "mips_r5", "mips_r6", "mips_r7"];
    for overwrite in [false, true] {
        let mut effects = vec![
            adjust(-0x30),
            store(0xc, 32, 99),
            store(0x10, 32, 5),
            store(0x14, 32, 6),
        ];
        if overwrite {
            effects.push(store(0x11, 8, 0xff));
        }
        effects.extend((4..=6).map(|reg| write_gpr(reg, constant32(u32::from(reg - 3))).unwrap()));
        effects.push(write_gpr(7, constant32(88)).unwrap());
        let addr = 0x1000 + effects.len() as u64 * 4;
        effects.push(write_gpr(31, constant32((addr + 8) as u32)).unwrap());
        let mut records: Vec<_> = effects
            .into_iter()
            .enumerate()
            .map(|(index, effect)| {
                let mut item =
                    instruction(0x1000 + index as u64 * 4, LiftStatus::Exact, vec![effect]);
                item.size = 4;
                item.bytes = "00000000".into();
                item
            })
            .collect();
        let mut call_slot = instruction(
            addr + 4,
            LiftStatus::Exact,
            vec![
                Effect::MipsDelaySlot {
                    transfer_address: addr,
                },
                write_gpr(7, constant32(4)).unwrap(),
                Effect::AbiCall {
                    target: ControlTarget::Direct { address: 0x9000 },
                    convention: CallConvention::MipsO32,
                    link_address: Some(addr + 8),
                    go_evidence: None,
                },
            ],
        );
        call_slot.size = 4;
        call_slot.bytes = "04000724".into();
        records.push(call_slot);
        records.push(instruction(addr + 8, LiftStatus::Exact, vec![adjust(0x30)]));
        records.push(instruction(
            addr + 9,
            LiftStatus::Exact,
            vec![Effect::MipsReturn {
                target: read_gpr(31),
            }],
        ));
        let mut ir = straight_line(records);
        ir.schema_version = MIPS_O32_IR_SCHEMA_VERSION;
        let output = run(&ir, Some(side("ps-x-exe", "mipsel")));
        let emitted = output.emitted.as_ref().expect("emitted");
        let function = output.ssa.hir().unwrap();
        let [call] = emitted.calls.calls.as_slice() else {
            panic!("one call expected");
        };
        let actual = places(function, call);
        assert_eq!(call.convention, Some(CallConvention::MipsO32));
        assert_eq!(&actual[..4], &registers);
        assert!(
            text(&output).contains("sub_9000(1, 2, 3, 4"),
            "{}",
            text(&output)
        );
        if overwrite {
            assert_eq!(actual.len(), 4);
        } else {
            assert_eq!(&actual[4..], &["stack+0x10", "stack+0x14"]);
        }
    }
}

#[test]
fn a_register_holding_its_entry_value_past_the_last_set_one_is_not_an_argument() {
    // RDX is set; RCX passes through; R8 and R9 are untouched.
    let ir = program(vec![
        set("rdx", 7),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    assert!(text.contains("sub_9000(rcx, 7);"), "{text}");
    // Nothing is set: no argument is claimed.
    let ir = program(vec![call(CallConvention::MicrosoftX64, None), ret()]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    assert!(
        text_of(&output).contains("sub_9000();"),
        "{}",
        text_of(&output)
    );
}

fn text_of(output: &crate::decompile::pipeline::Output) -> String {
    text(output)
}

#[test]
fn an_argument_register_a_previous_call_left_unknown_ends_the_list() {
    // After the first call RCX is unknown. Setting RDX alone does not make
    // RCX an argument, and no unknown value is printed.
    let ir = program(vec![
        set("rcx", 1),
        call(CallConvention::MicrosoftX64, None),
        set("rdx", 2),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let emitted = output.emitted.as_ref().unwrap();
    assert_eq!(emitted.calls.calls[0].args.len(), 1);
    assert_eq!(emitted.calls.calls[1].args.len(), 0);
    assert!(!text(&output).contains("unknown_"), "{}", text(&output));
    assert_eq!(emitted.stats.live_unknowns, 0);
}

#[test]
fn a_narrow_argument_is_its_low_bits_only_over_what_a_call_clobbered() {
    // call f; mov rcx, 5; mov dl, 7; call g. The Microsoft x64 convention
    // makes RDX volatile, so after f its upper 56 bits are undefined and a
    // caller that sets only DL passes g an 8-bit argument: g(5, 7).
    let narrow = Effect::Write {
        destination: location("rdx", 0, 8),
        value: Value::Constant { value: 7, bits: 8 },
        zero_extend_upper: false,
    };
    let ir = program(vec![
        call(CallConvention::MicrosoftX64, None),
        set("rcx", 5),
        narrow.clone(),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let printed = text(&output);
    assert!(printed.contains("sub_9000(5, 7);"), "{printed}");
    assert!(!printed.contains("unknown_rdx"), "{printed}");
    // The same write over what an unmodeled instruction left in RDX: the
    // instruction may have set the upper bits the callee reads, so the
    // argument is the whole register, unknown upper part included.
    let ir = straight_line(vec![
        instruction(
            0x1000,
            LiftStatus::Partial,
            vec![bounded_opaque(&["rdx"], false, false)],
        ),
        instruction(0x1001, LiftStatus::Exact, vec![set("rcx", 5)]),
        instruction(0x1002, LiftStatus::Exact, vec![narrow]),
        instruction(
            0x1003,
            LiftStatus::Partial,
            vec![call(CallConvention::MicrosoftX64, None)],
        ),
        instruction(0x1004, LiftStatus::Exact, vec![ret()]),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let printed = text(&output);
    assert!(!printed.contains("sub_9000(5, 7);"), "{printed}");
    assert!(printed.contains("unknown_rdx"), "{printed}");
}

#[test]
fn sysv_call_takes_six_registers_then_the_stack() {
    let ir = program(vec![
        adjust("rsp", -0x18),
        store(based("rsp", 0), constant(7)),
        set("r9", 6),
        set("r8", 5),
        set("rcx", 4),
        set("rdx", 3),
        set("rsi", 2),
        set("rdi", 1),
        call(CallConvention::SysvAmd64, None),
        adjust("rsp", 0x18),
        ret(),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let emitted = output.emitted.as_ref().expect("emitted");
    let function = output.ssa.hir().unwrap();
    let [recovered] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(
        places(function, recovered),
        ["rdi", "rsi", "rdx", "rcx", "r8", "r9", "stack+0x0"]
    );
    let text = text(&output);
    assert!(
        text.contains("sub_9000(1, 2, 3, 4, 5, 6, /*?*/ 7);"),
        "{text}"
    );
    assert_eq!(check_traces("sysv call", &ir, &output), 6);
    check_citations("sysv call", &output);

    // Two registers set: two arguments, in the convention's order.
    let ir = program(vec![
        set("rsi", 2),
        set("rdi", 1),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    assert!(text_of(&output).contains("sub_9000(1, 2);"));
}

#[test]
fn aapcs64_call_takes_eight_registers_and_returns_in_x0() {
    let mut effects: Vec<Effect> = (0..8)
        .rev()
        .map(|index| set(&format!("x{index}"), 10 + index))
        .collect();
    effects.push(call(CallConvention::Aapcs64, Some(0x1009)));
    effects.push(register_return());
    let ir = program(effects);
    let output = run(&ir, Some(side("elf", "aarch64")));
    let emitted = output.emitted.as_ref().expect("emitted");
    let function = output.ssa.hir().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(
        places(function, call),
        ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]
    );
    let text = text(&output);
    assert!(
        text.contains("return sub_9000(0xa, 0xb, 0xc, 0xd, 0xe, 0xf, 0x10, 0x11);"),
        "{text}"
    );
    assert_eq!(emitted.summary.return_register.as_deref(), Some("x0"));
    assert_eq!(check_traces("aapcs64 call", &ir, &output), 6);
    check_citations("aapcs64 call", &output);
}

#[test]
fn summary_lists_used_parameter_places_of_each_convention() {
    // Microsoft x64: the body uses R8 and its fifth parameter, which the
    // callee finds above the return address and the home space.
    let ir = program(vec![
        store(based("rsp", 8), read("rcx")),
        write("rax", add(read("r8"), load(based("rsp", 0x28)))),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    assert_eq!(summary.convention, Some(CallConvention::MicrosoftX64));
    let names: Vec<&str> = summary
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(names, ["rcx", "rdx", "r8", "r9", "stack_28"]);
    assert_eq!(
        summary.params.last().unwrap().place,
        ParamPlace::Stack { offset: 0x28 }
    );
    // RDX is listed only because R8 is used; R9 because a stack
    // parameter follows the registers.
    assert_eq!(summary.params[0].confidence, Confidence::Medium);
    assert_eq!(summary.params[1].confidence, Confidence::Low);
    assert_eq!(summary.params[2].confidence, Confidence::Medium);
    assert_eq!(summary.params[3].confidence, Confidence::Low);
    assert_eq!(summary.params[4].confidence, Confidence::Low);
    assert_eq!(summary.returns, Returns::Value);
    let text = text(&output);
    assert!(
        text.contains("uint64_t sub_0(uint64_t rcx, uint64_t rdx, uint64_t r8, uint64_t r9, uint64_t stack_28) {"),
        "{text}"
    );

    // System V: the seventh parameter is at entry RSP + 8.
    let ir = program(vec![
        write("rax", add(read("rsi"), load(based("rsp", 8)))),
        ret(),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    let names: Vec<&str> = summary
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(names, ["rdi", "rsi", "rdx", "rcx", "r8", "r9", "stack_8"]);

    // AAPCS64: X0 to X2 used; the result is X0.
    let ir = program(vec![
        write("x0", add(read("x0"), read("x2"))),
        register_return(),
    ]);
    let output = run(&ir, Some(side("elf", "aarch64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    let names: Vec<&str> = summary
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(names, ["x0", "x1", "x2"]);
    assert_eq!(summary.returns, Returns::Value);
    assert_eq!(summary.return_register.as_deref(), Some("x0"));
}

#[test]
fn summary_tells_a_returned_value_from_an_untouched_register() {
    // RAX is never written: nothing is returned. RBX is read and never
    // written: it is preserved.
    let ir = program(vec![
        store(absolute(0x2000), add(read("rcx"), read("rbx"))),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    assert_eq!(summary.returns, Returns::Nothing);
    assert!(summary.preserved.iter().any(|name| name == "rbx"));
    assert!(text(&output).contains("void sub_0(uint64_t rcx) {"));
    // The last `return;` of a `void` function is its closing brace.
    assert!(text(&output).ends_with(";\n}"));
    assert!(!text(&output).contains("return"));
    // A preserved register the function overwrites is not preserved.
    let ir = program(vec![
        store(absolute(0x2000), read("rsi")),
        set("rbx", 1),
        set("rax", 2),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    assert_eq!(summary.returns, Returns::Value);
    assert!(!summary.preserved.iter().any(|name| name == "rbx"));
    assert!(summary.preserved.iter().any(|name| name == "rsi"));
}

#[test]
fn a_call_through_an_import_slot_is_named_and_a_jump_through_one_is_a_tail_call() {
    let slot = 0x0001_4000_3000;
    let named = |effect: Effect, address: u64| {
        let status = match effect {
            Effect::AbiCall { .. } => LiftStatus::Partial,
            _ => LiftStatus::Exact,
        };
        through_slot(
            instruction(address, status, vec![effect]),
            import(slot, "KERNEL32.dll", Some("CreateFileW"), None),
        )
    };
    let ir = straight_line(vec![
        instruction(0x1000, LiftStatus::Exact, vec![set("rcx", 0x10)]),
        named(
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(slot)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            0x1001,
        ),
        instruction(0x1002, LiftStatus::Exact, vec![set("rdx", 5)]),
        instruction(0x1003, LiftStatus::Exact, vec![write("rcx", read("rax"))]),
        through_slot(
            instruction(
                0x1004,
                LiftStatus::Exact,
                vec![Effect::Branch {
                    target: ControlTarget::Indirect {
                        value: load(absolute(slot + 8)),
                    },
                    condition: None,
                }],
            ),
            import(slot + 8, "KERNEL32.dll", Some("CloseHandle"), None),
        ),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let emitted = output.emitted.as_ref().expect("emitted");
    let text = text(&output);
    // The handle is read once, by the tail call: the call prints there.
    assert!(
        text.contains("return CloseHandle(CreateFileW(0x10), 5); /* tail call */"),
        "{text}"
    );
    assert!(!text.contains("__jump_indirect"), "{text}");
    let kinds: Vec<(CalleeKind, bool)> = emitted
        .calls
        .calls
        .iter()
        .map(|call| (call.kind, call.tail))
        .collect();
    assert_eq!(
        kinds,
        [(CalleeKind::Import, false), (CalleeKind::Import, true)]
    );
    // Both transfers are assumed calls; nothing else stands in the way of
    // a complete result.
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete
    );
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(confidence.abi_assumed_calls, 2);
    assert_eq!(confidence.heuristic_arity_calls, 2);
    assert_eq!(confidence.live_unknown_values, 0);
    assert_eq!(confidence.min, Confidence::Medium);
    // The stored rows keep the slot and the library the name came from.
    let provenance = output.provenance.as_ref().unwrap();
    assert_eq!(provenance.calls.len(), 2);
    assert_eq!(provenance.calls[0].import_slot, Some(slot));
    assert_eq!(provenance.calls[0].library.as_deref(), Some("KERNEL32.dll"));
    assert_eq!(provenance.calls[0].import_slot_file_offset, Some(0x800));
    assert_eq!(provenance.calls[1].name.as_deref(), Some("CloseHandle"));
    assert!(provenance.calls[1].tail);
    assert_eq!(check_traces("import calls", &ir, &output), 6);
    check_citations("import calls", &output);

    let profile =
        crate::decompile::profile::with_call_site_evidence(crate::decompile::profile::native());
    let annotated =
        crate::decompile::emit::tests::run_profile(&ir, Some(side("pe", "x86_64")), profile);
    assert_eq!(annotated.decompilation.text(), output.decompilation.text());
    let call_line = |lines: &[crate::decompile::SourceLine]| {
        lines
            .iter()
            .position(|line| line.text.contains("CloseHandle(CreateFileW"))
            .unwrap()
    };
    let original = &output.decompilation.lines[call_line(&output.decompilation.lines)];
    let current = &annotated.decompilation.lines[call_line(&annotated.decompilation.lines)];
    assert_eq!(current.source, original.source);
    assert!(original.call_sites.is_empty());
    assert_eq!(
        current
            .call_sites
            .iter()
            .map(|site| (site.source.address, site.indirect, site.tail))
            .collect::<Vec<_>>(),
        [(0x1004, true, true), (0x1001, true, false)]
    );
}

/// `mov rcx, 7; sub rsp, 0x28; [add rsp, 0x28;] jmp 0x9000` where the graph
/// did not follow the jump to 0x9000 (another function's declared start).
fn direct_tail_jump(restore: bool, named: bool) -> crate::decompile::pipeline::Output {
    use crate::decompile::ssa_build::tests::{block, branch, function};
    let mut effects = vec![set("rcx", 7), adjust("rsp", -0x28)];
    if restore {
        effects.push(adjust("rsp", 0x28));
    }
    effects.push(branch(0x9000, None));
    let jump = effects.len() as u64 - 1;
    let ir = function(vec![block(0, &[0x9000], effects)]);
    let mut side = side("pe", "x86_64");
    if named {
        side.tail_jumps = vec![jump];
    }
    run(&ir, Some(side))
}

#[test]
fn a_jump_to_another_function_with_the_entry_stack_is_a_tail_call() {
    let output = direct_tail_jump(true, true);
    let printed = text(&output);
    assert!(
        printed.contains("return sub_9000(7); /* tail call */"),
        "{printed}"
    );
    assert!(!printed.contains("__jump_unrecovered"), "{printed}");
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete
    );
    let emitted = output.emitted.as_ref().expect("emitted");
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert!(call.tail);
    assert_eq!(call.target, Some(0x9000));
    // With 0x28 bytes of this function's frame still allocated, the jump
    // does not return to this function's caller: it stays unrecovered.
    let unrestored = text(&direct_tail_jump(false, true));
    assert!(
        unrestored.contains("__jump_unrecovered(0x9000)"),
        "{unrestored}"
    );
    // Without the graph's evidence that 0x9000 starts a function, nothing
    // changes either.
    let output = direct_tail_jump(true, false);
    assert!(text(&output).contains("__jump_unrecovered(0x9000)"));
    assert_ne!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete
    );
}

#[test]
fn a_tail_call_to_an_unknown_callee_forwards_the_function_own_parameters() {
    use crate::decompile::ssa_build::tests::{block, branch, function};
    // The function's documented signature says it takes two parameters; the
    // tail jump to 0x9000, a callee with no code in the image, hands them on
    // as they arrived. Before the fix the call printed `sub_9000(?)` under
    // the current profile.
    struct Own;
    impl CalleeSource for Own {
        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            matches!(callee, Callee::Address(0)).then_some(Prototype {
                parameters: 2,
                variadic: false,
                row: 4,
            })
        }
    }
    let ir = function(vec![block(0, &[0x9000], vec![branch(0x9000, None)])]);
    let mut side = side("elf", "x86_64");
    side.tail_jumps = vec![0];
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let output = crate::decompile::pipeline::native(
        ir,
        Some(side),
        crate::decompile::profile::current(),
        &options,
        &Own,
    );
    let printed = text(&output);
    assert!(
        printed.contains("sub_9000(/*?*/ rdi, /*?*/ rsi)"),
        "{printed}"
    );
    assert!(!printed.contains("sub_9000(?)"), "{printed}");
}

#[test]
fn a_tail_jump_after_a_join_passes_the_joined_arguments() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    // python3.12 0x6f9400: `test rsi, rsi; je cold; L: mov edx, 9;
    // jmp strncpy` with `cold: mov esi, K; jmp L`.
    let ir = function(vec![
        block(
            0,
            &[2, 0x30],
            vec![compare(read("rsi"), constant(0)), branch(0x30, Some("e"))],
        ),
        block(2, &[0x9000], vec![set("rdx", 9), branch(0x9000, None)]),
        block(0x30, &[2], vec![set("rsi", 0x70ae96), branch(2, None)]),
    ]);
    let mut side = side("elf", "x86_64");
    side.tail_jumps = vec![3];
    let printed = text(&run(&ir, Some(side)));
    // rdi, never named, is passed as it arrived; rsi is the join.
    assert!(
        printed.contains("return sub_9000(rdi, ") && printed.contains(", 9); /* tail call */"),
        "{printed}"
    );
}

#[test]
fn an_indirect_jump_through_a_code_pointer_in_tail_position_is_a_tail_call() {
    use crate::decompile::ssa_build::tests::{block, function};
    // jmp [rcx + 0x10]: a method slot of the object in rcx.
    let jump = |target: Value| Effect::Branch {
        target: ControlTarget::Indirect { value: target },
        condition: None,
    };
    let ir = function(vec![block(0, &[], vec![jump(load(based("rcx", 0x10)))])]);
    let printed = text(&run(&ir, Some(side("elf", "x86_64"))));
    assert!(printed.contains("/* tail call */"), "{printed}");
    assert!(!printed.contains("__jump_indirect"), "{printed}");
    // jmp [0x5000 + rdi*8]: a destination computed from an index (a
    // dispatch table) is no code pointer as such and stays unresolved.
    let indexed = crate::ir::EffectiveAddress::from(crate::ir::EffectiveAddressParts {
        index: Some(crate::decompile::ssa_build::tests::slice("rdi", 0, 64)),
        scale: 8,
        displacement: 0x5000,
        absolute: None,
        ..absolute(0).into_parts()
    });
    let ir = function(vec![block(0, &[], vec![jump(load(indexed))])]);
    let printed = text(&run(&ir, Some(side("elf", "x86_64"))));
    assert!(printed.contains("__jump_indirect"), "{printed}");
}

#[test]
fn a_tail_jump_keeps_the_note_of_a_table_row_outside_the_blocks() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    use crate::jump_table::{JumpTableEntry, JumpTableEvidence};
    // 0: test rdi; je 0x30. 2: jmp 0x9000 (a tail jump).
    // 0x30: jmp [0x5000 + rdi*8] with rows 0x40 and 0x99; only 0x40 was
    // recovered, so an edge still leaves the blocks after the tail jump
    // is converted.
    let indexed = crate::ir::EffectiveAddress::from(crate::ir::EffectiveAddressParts {
        index: Some(crate::decompile::ssa_build::tests::slice("rdi", 0, 64)),
        scale: 8,
        displacement: 0x5000,
        absolute: None,
        ..absolute(0).into_parts()
    });
    let dispatch = Effect::Branch {
        target: ControlTarget::Indirect {
            value: load(indexed),
        },
        condition: None,
    };
    let ir = function(vec![
        block(
            0,
            &[2, 0x30],
            vec![compare(read("rdi"), constant(0)), branch(0x30, Some("e"))],
        ),
        block(2, &[0x9000], vec![branch(0x9000, None)]),
        block(0x30, &[0x40, 0x99], vec![dispatch]),
        block(0x40, &[], vec![ret()]),
    ]);
    let row = |index: u32, target_address: u64| JumpTableEntry {
        index,
        entry_address: 0x5000 + u64::from(index) * 8,
        file_offset: 0,
        bytes: String::new(),
        target_address,
    };
    let table = JumpTableEvidence {
        encoding: "absolute64".to_owned(),
        selector: "rdi".to_owned(),
        guard_address: 0,
        alternate_guard_address: None,
        index_remap: None,
        selector_proof: None,
        reentry_guards: Vec::new(),
        default_address: Some(0),
        table_address: 0x5000,
        table_file_offset: 0,
        target_base: None,
        entries: vec![row(0, 0x40), row(1, 0x99)],
        assumptions: Vec::new(),
    };
    let build = |rows: Vec<JumpTableEntry>| {
        let mut ir = ir.clone();
        ir.blocks[2].successors = rows.iter().map(|row| row.target_address).collect();
        let mut function = crate::decompile::ssa_build::build(&ir, &Default::default())
            .expect("build")
            .function;
        // The tail jump's target is outside the blocks either way.
        assert!(function.has_issue(IssueKind::MissingSuccessor));
        let mut side = side("elf", "x86_64");
        side.tail_jumps = vec![2];
        side.jump_tables = vec![(
            0x30,
            JumpTableEvidence {
                entries: rows,
                ..table.clone()
            },
        )];
        assert_eq!(prepare(&mut function, Some(&side), 0), 1);
        function.has_issue(IssueKind::MissingSuccessor)
    };
    assert!(build(table.entries.clone()));
    // With every row a block, only the converted jump left the blocks.
    assert!(!build(vec![row(0, 0x40)]));
}

#[test]
fn a_jump_left_as_it_is_adds_nothing_to_the_function() {
    use crate::decompile::ssa_build::tests::{block, function};
    // jmp rcx in a function that touches no memory: with no memory state
    // the jump stays unresolved, and the argument registers the function
    // never names (rdx, r8, r9) are not added to it.
    let jump = Effect::Branch {
        target: ControlTarget::Indirect { value: read("rcx") },
        condition: None,
    };
    let ir = function(vec![block(0, &[], vec![jump])]);
    let mut function = crate::decompile::ssa_build::build(&ir, &Default::default())
        .expect("build")
        .function;
    let (vars, values) = (function.vars.len(), function.values.len());
    assert_eq!(prepare(&mut function, Some(&side("pe", "x86_64")), 0), 0);
    assert_eq!((function.vars.len(), function.values.len()), (vars, values));
}

#[test]
fn import_names_from_the_image_cannot_break_out_of_an_identifier() {
    let target = |name: Option<&str>, ordinal| import(0x3000, "evil*/.dll", name, ordinal).target;
    assert_eq!(
        import_name(&target(Some("CreateFileW"), None)),
        "CreateFileW"
    );
    assert_eq!(import_name(&target(Some("?f@@YAXXZ"), None)), "?f@@YAXXZ");
    // Comment terminators, quotes, brackets, spaces and newlines are
    // replaced; a leading digit is prefixed.
    assert_eq!(
        import_name(&target(Some("a*/b\n(c) \"d\""), None)),
        "a__b__c___d_"
    );
    assert_eq!(import_name(&target(Some("9lives"), None)), "_9lives");
    assert_eq!(import_name(&target(None, Some(17))), "evil___ordinal_17");
    assert_eq!(import_name(&target(None, None)), "import_3000");
    assert_eq!(import_name(&target(Some(""), Some(3))), "evil___ordinal_3");
    let long = "x".repeat(4_000);
    assert_eq!(import_name(&target(Some(&long), None)).len(), 160);
}

#[test]
fn an_ordinal_import_of_a_dotted_library_is_one_identifier() {
    // shell32 imports ordinal 850 of `Windows.Storage.dll`. C has no `.` in
    // an identifier, so the name is the library stem with its dot spelled
    // `_`, then `_ordinal_850`.
    let target = import(0x3000, "Windows.Storage.dll", None, Some(850)).target;
    assert_eq!(import_name(&target), "Windows_Storage_ordinal_850");
    assert_eq!(import_display_name(&target), "Windows_Storage_ordinal_850");
}

/// A name source as a table of the image would answer it: one function
/// name at 0x9000 and at the entry, one import bound to the slot 0x5000.
struct Tables;

impl CalleeSource for Tables {
    fn name(&self, address: u64) -> Option<String> {
        match address {
            0x9000 => Some("ns::Helper".to_owned()),
            0 => Some("entry_point".to_owned()),
            _ => None,
        }
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        (slot == 0x5000).then(|| "free".to_owned())
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        // free(void *): one parameter.
        matches!(callee, Callee::Slot(0x5000)).then_some(Prototype {
            parameters: 1,
            variadic: false,
            row: 7,
        })
    }
}

fn native_with(
    ir: FunctionIr,
    format: &str,
    source: &dyn CalleeSource,
) -> crate::decompile::pipeline::Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    crate::decompile::pipeline::native(
        ir,
        Some(side(format, "x86_64")),
        crate::decompile::profile::native(),
        &options,
        source,
    )
}

#[test]
fn a_call_through_a_named_slot_takes_the_imported_name() {
    // mov rdi, 1; call [0x5000]: the target is read from a slot that a
    // relocation binds to `free`.
    let ir = program(vec![
        set("rdi", 1),
        Effect::AbiCall {
            target: ControlTarget::Indirect {
                value: load(absolute(0x5000)),
            },
            convention: CallConvention::SysvAmd64,
            link_address: None,
            go_evidence: None,
        },
        ret(),
    ]);
    let output = native_with(ir, "elf", &Tables);
    let emitted = output.emitted.as_ref().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(call.kind, CalleeKind::Symbol);
    assert_eq!(call.name.as_deref(), Some("free"));
    assert_eq!(call.slot, Some(0x5000));
    assert_eq!(call.target, None);
    assert_eq!(call.arity, Source::Prototype);
    assert!(text(&output).contains("free(1);"), "{}", text(&output));
    // The slot is kept as the call's evidence.
    let provenance = output.provenance.as_ref().unwrap();
    assert_eq!(provenance.calls[0].import_slot, Some(0x5000));
    // Without a name for the slot the call stays indirect.
    let ir = program(vec![
        Effect::AbiCall {
            target: ControlTarget::Indirect {
                value: load(absolute(0x6000)),
            },
            convention: CallConvention::SysvAmd64,
            link_address: None,
            go_evidence: None,
        },
        ret(),
    ]);
    let output = native_with(ir, "elf", &Tables);
    let emitted = output.emitted.as_ref().unwrap();
    assert_eq!(emitted.calls.calls[0].kind, CalleeKind::Indirect);
    assert_eq!(emitted.calls.calls[0].slot, None);
}

/// A PE image's tables: the load configuration names the CFG dispatch slot
/// 0x7000, the import table binds the slot 0x5000 to `CoTaskMemFree`, and
/// an export names 0x9000 `DllMain`.
struct Guarded;

impl CalleeSource for Guarded {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x9000).then(|| "DllMain".to_owned())
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        match slot {
            0x7000 => Some("_guard_dispatch_icall".to_owned()),
            0x5000 => Some("CoTaskMemFree".to_owned()),
            _ => None,
        }
    }
}

#[test]
fn a_cfg_dispatch_whose_target_register_is_known_takes_the_target_name() {
    // `mov rax, [0x5000]; mov rcx, 7; call [0x7000]`: the dispatcher jumps to
    // RAX with the arguments in place, so the call is a call of the import
    // bound to 0x5000 (what `__guard_dispatch_icall_fptr` does in winnt.h's
    // description of CFG: it validates and jumps to RAX).
    let guarded = |rax: Value| {
        program(vec![
            adjust("rsp", -0x28),
            write("rax", rax),
            set("rcx", 7),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(0x7000)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            adjust("rsp", 0x28),
            ret(),
        ])
    };
    let output = native_with(guarded(load(absolute(0x5000))), "pe", &Guarded);
    let printed = text(&output);
    let emitted = output.emitted.as_ref().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected: {printed}");
    };
    assert_eq!(call.name.as_deref(), Some("CoTaskMemFree"), "{printed}");
    assert_eq!(call.slot, Some(0x5000));
    assert_eq!(call.via.as_deref(), Some("_guard_dispatch_icall"));
    assert!(
        printed.contains("/* via _guard_dispatch_icall */"),
        "{printed}"
    );
    assert!(!printed.contains("_guard_dispatch_icall("), "{printed}");

    // A constant code address an export names.
    let output = native_with(guarded(constant(0x9000)), "pe", &Guarded);
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(call.name.as_deref(), Some("DllMain"), "{}", text(&output));
    assert_eq!(call.target, Some(0x9000));

    // A target read from an object (a vtable slot): no name, the call keeps
    // the dispatcher's and nothing claims otherwise.
    let output = native_with(guarded(load(based("rdx", 0x18))), "pe", &Guarded);
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(
        call.name.as_deref(),
        Some("_guard_dispatch_icall"),
        "{}",
        text(&output)
    );
    assert_eq!(call.via, None);
    // A constant nothing names keeps the dispatcher's name too.
    let output = native_with(guarded(constant(0x8000)), "pe", &Guarded);
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(
        call.name.as_deref(),
        Some("_guard_dispatch_icall"),
        "{}",
        text(&output)
    );
}

/// shell32 `0x180236a94` (and `0x1802785e4`): an object a call returned is
/// set up with stores and calls and then released through its vtable,
/// `mov rax, [rbx]; mov rcx, rbx; mov rax, [rax+8]; call
/// __guard_dispatch_icall`. The dispatcher jumps to RAX.
fn dispatch_after_history(stores: u64) -> FunctionIr {
    let mut effects = vec![
        adjust("rsp", -0x28),
        call(CallConvention::MicrosoftX64, None),
        write("rbx", read("rax")),
    ];
    for index in 0..stores {
        effects.push(store(
            based("rbx", 0x10 + 8 * index as i64),
            add(read("rdx"), constant(index + 1)),
        ));
    }
    effects.extend([
        write("rax", load(based("rbx", 0))),
        write("rcx", read("rbx")),
        write("rax", load(based("rax", 8))),
        Effect::AbiCall {
            target: ControlTarget::Indirect {
                value: load(absolute(0x7000)),
            },
            convention: CallConvention::MicrosoftX64,
            link_address: None,
            go_evidence: None,
        },
        adjust("rsp", 0x28),
        ret(),
    ]);
    program(effects)
}

#[test]
fn a_cfg_dispatch_shows_its_target_however_long_the_history_of_the_object() {
    // The dispatcher's contract hands it the target in RAX. Whether the
    // register was computed "for the call alone" is not in question, and
    // the size of the expression behind the object must not decide whether
    // the target is printed: without it the text is a call of the
    // dispatcher with no target at all.
    let row_75 = crate::decompile::profile::x86_carried_load();
    for stores in [1, 80] {
        let options = crate::decompile::ssa_build::BuildOptions {
            call_results: true,
            ..Default::default()
        };
        let output = crate::decompile::pipeline::native(
            dispatch_after_history(stores),
            Some(side("pe", "x86_64")),
            row_75,
            &options,
            &Guarded,
        );
        let printed = text(&output);
        let emitted = output.emitted.as_ref().unwrap();
        let call = emitted
            .calls
            .calls
            .iter()
            .find(|call| call.name.as_deref() == Some("_guard_dispatch_icall"))
            .unwrap_or_else(|| panic!("a dispatch call expected: {printed}"));
        assert!(
            call.carried.is_some(),
            "{stores} stores: no target register\n{printed}"
        );
        assert!(
            printed.contains("_guard_dispatch_icall(")
                && printed.contains(", rax=*(uint64_t*)(*(uint64_t*)"),
            "{stores} stores:\n{printed}"
        );
    }
    // Rows before 75 keep their saved bytes: there the long history still
    // hides the target, and the short one shows it.
    for (stores, shown) in [(1, true), (80, false)] {
        let output = native_with(dispatch_after_history(stores), "pe", &Guarded);
        let carried = output
            .emitted
            .as_ref()
            .unwrap()
            .calls
            .calls
            .iter()
            .find(|call| call.name.as_deref() == Some("_guard_dispatch_icall"))
            .map(|call| call.carried.is_some());
        assert_eq!(carried, Some(shown), "{stores} stores, the native row");
    }
}

fn row_81(ir: FunctionIr, source: &dyn CalleeSource) -> crate::decompile::pipeline::Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let row = crate::decompile::profile::with_readable(
        crate::decompile::profile::with_explicit_call_arguments(
            crate::decompile::profile::x86_guard_dispatch(),
        ),
    );
    assert!(row.dispatches_guard_targets());
    crate::decompile::pipeline::native(ir, Some(side("pe", "x86_64")), row, &options, source)
}

/// Windows queue #8: from row 81 a dispatch whose target no table names
/// is a call through the target, with the call's own arguments (rcx here,
/// as at the dispatch), and the dispatcher in a note; row 75 keeps
/// `_guard_dispatch_icall(..., rax=...)`.
#[test]
fn a_cfg_dispatch_is_a_call_through_its_target_from_row_81() {
    let output = row_81(dispatch_after_history(80), &Guarded);
    let printed = text(&output);
    let emitted = output.emitted.as_ref().unwrap();
    let call = emitted
        .calls
        .calls
        .iter()
        .find(|call| call.cfg_dispatch)
        .unwrap_or_else(|| panic!("a dispatch call expected: {printed}"));
    assert_eq!(call.name.as_deref(), Some("_guard_dispatch_icall"));
    assert!(call.carried.is_some());
    assert!(
        printed.contains("(**(uint64_t*)(*(uint64_t*)")
            && printed.contains("/* via _guard_dispatch_icall, the Control Flow Guard dispatch */"),
        "{printed}"
    );
    assert!(
        !printed.contains("_guard_dispatch_icall(") && !printed.contains("rax="),
        "{printed}"
    );
    // The arguments are the call's (rcx, the object), not the target.
    assert!(
        call.args
            .iter()
            .all(|arg| arg.value != call.carried.unwrap().value),
        "{printed}"
    );
    // A target a table names keeps its name, as before.
    let named = row_81(
        program(vec![
            adjust("rsp", -0x28),
            write("rax", load(absolute(0x5000))),
            set("rcx", 7),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(0x7000)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            adjust("rsp", 0x28),
            ret(),
        ]),
        &Guarded,
    );
    let call = &named.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(call.name.as_deref(), Some("CoTaskMemFree"));
    assert!(!call.cfg_dispatch);
}

/// An image without a load configuration (bootmgfw.efi): a direct call to
/// a `jmp [slot]` thunk whose slot holds the address of `jmp rax`.
struct UnnamedGuard;

impl CalleeSource for UnnamedGuard {
    fn guard_dispatch_start(&self, address: u64) -> bool {
        address == 0x6000
    }

    fn guard_dispatch_slot(&self, slot: u64) -> bool {
        slot == 0x7010
    }
}

/// `call [slot]` straight through the dispatch slot of such an image.
#[test]
fn a_call_through_an_unnamed_dispatch_slot_shows_its_target() {
    let output = row_81(
        program(vec![
            adjust("rsp", -0x28),
            write("rax", load(based("rcx", 0x10))),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(0x7010)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            adjust("rsp", 0x28),
            ret(),
        ]),
        &UnnamedGuard,
    );
    let printed = text(&output);
    assert!(
        printed.contains("(**(uint64_t*)(rcx + 0x10))(")
            && printed.contains("/* via _guard_dispatch_icall, the Control Flow Guard dispatch */")
            && !printed.contains("0x7010"),
        "{printed}"
    );
}

#[test]
fn a_dispatch_the_load_configuration_does_not_name_is_found_by_its_routine() {
    let ir = || {
        program(vec![
            adjust("rsp", -0x28),
            write("rax", load(based("rcx", 8))),
            Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x6000 },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            adjust("rsp", 0x28),
            ret(),
        ])
    };
    let output = row_81(ir(), &UnnamedGuard);
    let printed = text(&output);
    assert!(
        printed.contains("(**(uint64_t*)(rcx + 8))(")
            && printed.contains("/* via sub_6000, the Control Flow Guard dispatch */"),
        "{printed}"
    );
    // Row 75 does not ask: the thunk is an ordinary callee there.
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let old = crate::decompile::pipeline::native(
        ir(),
        Some(side("pe", "x86_64")),
        crate::decompile::profile::x86_carried_load(),
        &options,
        &UnnamedGuard,
    );
    assert!(text(&old).contains("sub_6000("), "{}", text(&old));
}

/// `_guard_check_icall` takes the target in rcx and returns: one argument.
struct CheckSlot;

impl CalleeSource for CheckSlot {
    fn slot_name(&self, slot: u64) -> Option<String> {
        (slot == 0x7008).then(|| "_guard_check_icall".to_owned())
    }
}

#[test]
fn a_cfg_check_shows_the_target_it_checks() {
    let output = row_81(
        program(vec![
            adjust("rsp", -0x28),
            write("rcx", load(based("rdx", 0x10))),
            set("r8", 3),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(0x7008)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            adjust("rsp", 0x28),
            ret(),
        ]),
        &CheckSlot,
    );
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(call.name.as_deref(), Some("_guard_check_icall"));
    assert_eq!(call.args.len(), 1, "{}", text(&output));
}

/// A source that knows the function at 0x9000 only from a vtable slot.
struct VtableSlot;

impl CalleeSource for VtableSlot {
    fn inferred_name(&self, address: u64) -> Option<String> {
        (address == 0x9000).then(|| "vtable_5000::vfunc_1".to_owned())
    }
}

#[test]
fn a_callee_named_by_a_vtable_slot_is_printed_under_that_name_and_stays_an_address() {
    let ir = program(vec![
        set("rdi", 2),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let output = native_with(ir, "elf", &VtableSlot);
    let printed = text(&output);
    assert!(printed.contains("vtable_5000::vfunc_1(2);"), "{printed}");
    let emitted = output.emitted.as_ref().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    // The name is inferred, not read from a table: the callee is still an
    // address, and the printed name's token is derived, not observed.
    assert_eq!(call.kind, CalleeKind::Address);
    assert_eq!(call.target, Some(0x9000));
    assert_eq!(VtableSlot.start(0x9000), None);
}

#[test]
fn a_named_entry_and_callee_are_printed_under_their_names() {
    let ir = program(vec![
        set("rdi", 2),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let output = native_with(ir, "elf", &Tables);
    let printed = text(&output);
    // A qualified name keeps its scope separator.
    assert!(printed.contains("ns::Helper(2);"), "{printed}");
    // The program's entry is address 0, which the source names: the name is
    // recorded in the summary. The definition line keeps the address name,
    // which the emitter owns (and the gate's C parser counts the definition
    // line as a call, so a name there would score as a named call).
    let summary = &output.emitted.as_ref().unwrap().summary;
    assert_eq!(summary.name.as_deref(), Some("entry_point"));
    assert!(printed.contains(" sub_0("), "{printed}");
    // Without a source the summary has no name.
    let ir = program(vec![
        set("rdi", 2),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let output = native_with(ir, "elf", &NoCallees);
    assert_eq!(output.emitted.as_ref().unwrap().summary.name, None);
    assert!(text(&output).contains(" sub_0("), "{}", text(&output));
}

#[test]
fn go_register_abi_calls_show_their_integer_arguments() {
    // Go's ABIInternal on amd64 passes integer arguments in RAX, RBX, RCX,
    // RDI, RSI, R8, R9, R10, R11 (Go internal ABI specification).
    assert_eq!(
        argument_registers(CallConvention::GoInternalAmd64),
        ["rax", "rbx", "rcx", "rdi", "rsi", "r8", "r9", "r10", "r11"]
    );
    // On arm64 it is R0 through R15.
    assert_eq!(
        argument_registers(CallConvention::GoInternalArm64).len(),
        16
    );
    assert_eq!(
        argument_registers(CallConvention::GoInternalArm64)[15],
        "x15"
    );
    let ir = program(vec![
        set("rbx", 2),
        set("rax", 1),
        call(CallConvention::GoInternalAmd64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let emitted = output.emitted.as_ref().unwrap();
    let function = output.ssa.hir().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(places(function, call), ["rax", "rbx"]);
}

#[test]
fn decorated_imports_are_printed_qualified() {
    let target = |name: &str| import(0x3000, "SHLWAPI.dll", Some(name), None).target;
    assert_eq!(
        import_display_name(&target("?Release@CFoo@@UEAAKXZ")),
        "CFoo::Release"
    );
    // A plain name and an undecodable decoration fall back to the raw name.
    assert_eq!(import_display_name(&target("CreateFileW")), "CreateFileW");
    assert_eq!(
        import_display_name(&target("??$Make@H@@YAXXZ")),
        import_name(&target("??$Make@H@@YAXXZ"))
    );
}

#[test]
fn a_prototype_source_fixes_the_argument_count() {
    struct Declared;
    impl CalleeSource for Declared {
        fn name(&self, address: u64) -> Option<String> {
            (address == 0x9000).then(|| "checked_add".to_owned())
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            matches!(callee, Callee::Address(0x9000)).then_some(Prototype {
                parameters: 2,
                variadic: false,
                row: 4,
            })
        }
    }
    // Three registers are set, but the declared callee takes two.
    let ir = program(vec![
        set("r8", 3),
        set("rdx", 2),
        set("rcx", 1),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let output = crate::decompile::pipeline::native(
        ir,
        Some(side("pe", "x86_64")),
        crate::decompile::profile::native(),
        &options,
        &Declared,
    );
    let emitted = output.emitted.as_ref().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(call.kind, CalleeKind::Symbol);
    assert_eq!(call.arity, Source::Prototype);
    assert_eq!(call.args.len(), 2);
    assert!(
        call.args
            .iter()
            .all(|arg| arg.confidence == Confidence::High)
    );
    assert!(
        text(&output).contains("checked_add(1, 2);"),
        "{}",
        text(&output)
    );
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(confidence.prototype_calls, 1);
    assert_eq!(confidence.heuristic_arity_calls, 0);
}

fn xor(left: Value, right: Value) -> Value {
    Value::Binary {
        op: BinaryOp::Xor,
        left: Box::new(left),
        right: Box::new(right),
        bits: 64,
    }
}

fn header(text: &str) -> &str {
    text.lines().next().unwrap_or_default()
}

#[test]
fn a_return_register_set_for_a_call_alone_is_shown_with_the_call() {
    // The Microsoft x64 convention passes nothing in RAX. `mov rax, [rcx];
    // mov rax, [rax+8]; call helper` therefore hands the helper a value
    // outside the convention, as code built with an indirect-call guard
    // hands the guard its target. Nothing else reads the value: without
    // showing it the real subject of the call would be dropped as dead.
    let ir = program(vec![
        adjust("rsp", -0x28),
        write("rax", load(based("rcx", 0))),
        write("rax", load(based("rax", 8))),
        call(CallConvention::MicrosoftX64, None),
        adjust("rsp", 0x28),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    assert!(
        text.contains("sub_9000(rax=*(uint64_t*)(*(uint64_t*)rcx + 8));"),
        "{text}"
    );
    assert!(
        header(&text).contains("rax is set for 1 call, which the convention does not pass"),
        "{text}"
    );
    let emitted = output.emitted.as_ref().unwrap();
    let function = output.ssa.hir().unwrap();
    let carried = emitted.calls.calls[0].carried.expect("a carried register");
    assert!(
        matches!(carried.place, ArgPlace::Register(var) if function.var_name(var) == "rax"),
        "{carried:?}"
    );
    // It is no argument of the convention, and it lowers the confidence.
    assert!(emitted.calls.calls[0].args.is_empty());
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(confidence.min, Confidence::Low);
    // RCX is read through it, so RCX is a parameter.
    assert_eq!(emitted.summary.params.len(), 1, "{text}");
    assert_eq!(check_traces("carried", &ir, &output), 6);
    check_citations("carried", &output);
    let provenance = output.provenance.as_ref().unwrap();
    assert_eq!(
        provenance.calls[0].carried_register.as_deref(),
        Some("rax"),
        "{text}"
    );
}

#[test]
fn a_return_register_something_else_reads_is_a_leftover_and_not_shown() {
    // The value is stored before the call: RAX merely still holds it.
    let ir = program(vec![
        write("rax", load(based("rcx", 0))),
        store(based("rdx", 0), read("rax")),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    assert!(!text.contains("rax="), "{text}");
    assert!(
        output.emitted.as_ref().unwrap().calls.calls[0]
            .carried
            .is_none()
    );
    assert_eq!(check_traces("leftover", &ir, &output), 6);

    // `mov eax, [rcx]; mov [rdx], eax; call`: the store read the 32 bits
    // the load produced; RAX still holds their zero extension, which only
    // the call could read. The result of the instruction was used
    // elsewhere, so this is a leftover too.
    let ir = program(vec![
        Effect::Write {
            destination: location("rax", 0, 32),
            value: Value::Read {
                location: Box::new(memory(based("rcx", 0), 32)),
            },
            zero_extend_upper: true,
        },
        Effect::Write {
            destination: memory(based("rdx", 0), 32),
            value: read_bits("rax", 32),
            zero_extend_upper: false,
        },
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text_of(&output);
    assert!(!text.contains("rax="), "{text}");
    assert_eq!(check_traces("narrow leftover", &ir, &output), 6);

    // The result of an earlier call that is still in RAX is no evidence
    // either: most calls leave a result nobody reads.
    let ir = program(vec![
        set("rcx", 1),
        call(CallConvention::MicrosoftX64, None),
        set("rcx", 2),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text_of(&output);
    assert!(!text.contains("rax="), "{text}");
    assert!(!header(&text).contains("rax is set"), "{text}");

    // System V passes the count of vector registers of a variadic call in
    // AL: RAX set before a call is within that convention.
    let ir = program(vec![
        set("rax", 0),
        set("rdi", 1),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let text = text_of(&output);
    assert!(text.contains("sub_9000(1);"), "{text}");
    assert!(!header(&text).contains("rax is set"), "{text}");
}

/// A function protected by a stack cookie, as MSVC emits it: the cookie
/// is stored scrambled with RSP, the return value is computed, and the
/// check is called with the unscrambled cookie in the first argument
/// register just before the return.
fn cookie_protected(convention: CallConvention, first: &str) -> FunctionIr {
    program(vec![
        adjust("rsp", -0x38),
        store(based("rsp", 0x28), xor(load(absolute(0x5000)), read("rsp"))),
        write("rax", load(based("rdx", 0))),
        write(first, xor(load(based("rsp", 0x28)), read("rsp"))),
        call(convention, None),
        adjust("rsp", 0x38),
        ret(),
    ])
}

#[test]
fn a_stack_cookie_check_keeps_the_return_value_under_the_microsoft_convention() {
    // The return value is in RAX before the check is called, and the
    // function returns it: the checking routine changes no register its
    // caller reads. Returning the "result" of the check would name the
    // wrong value in every protected function.
    let ir = cookie_protected(CallConvention::MicrosoftX64, "rcx");
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    // The check passes while the cookie is intact, which the header
    // states: it runs but is not printed, and neither is the store of the
    // cookie that only it reads. The value loaded before it is returned.
    assert!(text.contains("return *(uint64_t*)rdx;"), "{text}");
    assert!(!text.contains("__security_check_cookie("), "{text}");
    assert!(
        header(&text).contains("the stack cookie is intact: 1 check and its store not shown"),
        "{text}"
    );
    // The callee is named after MSVC's check routine: the name follows from
    // the shape of the call, and the target address stays the call's own.
    assert_eq!(
        output.emitted.as_ref().unwrap().calls.calls[0]
            .name
            .as_deref(),
        Some("__security_check_cookie")
    );
    assert!(!text.contains("sub_9000"), "{text}");
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(
        (call.kind, call.target),
        (CalleeKind::Address, Some(0x9000))
    );
    // It is an assumption about this callee, and it is listed as one.
    assert!(
        header(&text).contains("1 stack-cookie check taken to keep rax"),
        "{text}"
    );
    let emitted = output.emitted.as_ref().unwrap();
    assert!(emitted.calls.calls[0].keeps_result);
    assert!(emitted.calls.calls[0].carried.is_none());
    assert_eq!(emitted.summary.returns, Returns::Value);
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(confidence.min, Confidence::Low);
    assert_eq!(confidence.abi_assumed_calls, 1);
    assert!(output.provenance.as_ref().unwrap().calls[0].keeps_result);
    assert_eq!(check_traces("cookie", &ir, &output), 6);
    check_citations("cookie", &output);
}

#[test]
fn only_a_loaded_value_scrambled_with_the_stack_pointer_marks_a_stack_cookie_check() {
    // The same code with an argument that is a loaded value combined with
    // something other than a stack address: an ordinary call, whose
    // result is returned.
    let ir = program(vec![
        adjust("rsp", -0x38),
        write("rax", load(based("rdx", 0))),
        write("rcx", xor(load(based("r8", 0)), read("r9"))),
        call(CallConvention::MicrosoftX64, None),
        adjust("rsp", 0x38),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    assert!(text.contains("return sub_9000("), "{text}");
    assert!(!header(&text).contains("stack-cookie"), "{text}");
    assert!(!output.emitted.as_ref().unwrap().calls.calls[0].keeps_result);
    assert_eq!(check_traces("not a cookie", &ir, &output), 6);

    // A fragment that starts inside a protected function reads the cookie
    // through a frame register it did not set up, and scrambles it with
    // the stack pointer it was entered with: still the check.
    let ir = program(vec![
        write("rax", load(based("rdx", 0))),
        write("rcx", xor(load(based("rbp", -9)), read("rsp"))),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text_of(&output);
    // Its reload is not of this frame: the check is left out, the load
    // through the frame register stays with nothing to show it.
    assert!(!text.contains("__security_check_cookie("), "{text}");
    assert!(text.contains("return *(uint64_t*)rdx;"), "{text}");
    assert!(header(&text).contains("stack-cookie"), "{text}");
    assert!(
        header(&text).contains("the stack cookie is intact: 1 check not shown"),
        "{text}"
    );
    assert_eq!(check_traces("fragment cookie", &ir, &output), 6);

    // Under System V RAX is an input of the convention and the check is
    // reached only on failure; the result of the call stays its own.
    let ir = cookie_protected(CallConvention::SysvAmd64, "rdi");
    let output = run(&ir, Some(side("elf", "x86_64")));
    let text = text_of(&output);
    assert!(!header(&text).contains("stack-cookie"), "{text}");
    assert!(!output.emitted.as_ref().unwrap().calls.calls[0].keeps_result);
    // Nor is it named after the MSVC routine.
    assert!(!text.contains("__security_check_cookie"), "{text}");
    assert_eq!(check_traces("sysv cookie", &ir, &output), 6);
}

#[test]
fn random_programs_keep_their_trace_as_a_microsoft_x64_image() {
    use crate::decompile::dom::tests::Rng;
    use crate::decompile::ssa_build::tests::Generator;

    let mut generator = Generator {
        rng: Rng(0x5eed_ca11),
    };
    let mut compared = 0;
    for round in 0..200 {
        let ir = generator.function();
        let name = format!("random program {round}");
        let output = run(&ir, Some(side("pe", "x86_64")));
        compared += check_traces(&name, &ir, &output);
        check_citations(&name, &output);
    }
    assert!(compared >= 1_000, "{compared}");
}

/// `bl 0x9000` from Go code whose callee the runtime tables do not prove:
/// the lifter's `GoUnresolved`, with the caller's table evidence.
fn unproven_go_call(next: u64) -> Effect {
    Effect::AbiCall {
        target: ControlTarget::Direct { address: 0x9000 },
        convention: CallConvention::GoUnresolved,
        link_address: Some(next),
        go_evidence: Some(Box::new(crate::analysis::GoCallEvidence {
            layout: crate::go_pclntab::GoPclnLayout::Go120,
            caller_entry: 0,
            caller_table_entry_file_offset: 0x100,
            callee: None,
            stack_callee: None,
            abi: None,
        })),
    }
}

fn arm64(ir: FunctionIr, source: &dyn CalleeSource) -> crate::decompile::pipeline::Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    crate::decompile::pipeline::native(
        ir,
        Some(side("elf", "aarch64")),
        crate::decompile::profile::native(),
        &options,
        source,
    )
}

#[test]
fn an_unproven_go_call_is_assumed_to_follow_the_register_abi() {
    // mov x0, #5; mov x1, #6; bl f; add x2, x0, #1; str x2, [0x5000]; ret.
    // Go's ABIInternal on arm64 passes and returns integers in R0 to R15 and
    // keeps RSP, R28 (g) and R29: f is shown with its two arguments, its
    // first result is what X0 holds after the call, and the stack pointer
    // survives the call.
    let ir = program(vec![
        set("x0", 5),
        set("x1", 6),
        unproven_go_call(0x1003),
        write("x2", add(read("x0"), constant(1))),
        store(absolute(0x5000), read("x2")),
        store(absolute(0x5008), read("x28")),
        register_return(),
    ]);
    let output = arm64(ir.clone(), &NoCallees);
    let printed = text(&output);
    assert!(printed.contains("v1 = sub_9000(5, 6);"), "{printed}");
    assert!(
        printed.contains("*(uint64_t*)0x5000 = v1 + 1;"),
        "{printed}"
    );
    assert!(printed.contains("*(uint64_t*)0x5008 = x28;"), "{printed}");
    assert!(!printed.contains("unknown"), "{printed}");
    // The stored IR is the one the HIR was built from: the call keeps its
    // Go evidence, which still proves no callee, under the assumed
    // convention.
    let calls: Vec<&Effect> = output
        .ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .flat_map(|instruction| &instruction.effects)
        .filter(|effect| matches!(effect, Effect::AbiCall { .. }))
        .collect();
    assert!(matches!(
        calls.as_slice(),
        [Effect::AbiCall {
            convention: CallConvention::GoInternalArm64,
            go_evidence: Some(evidence),
            ..
        }] if evidence.callee.is_none()
    ));
    let function = output.ssa.hir().unwrap();
    assert!(!function.has_issue(IssueKind::UnresolvedCallAbi));
    assert!(function.assumptions.iter().any(|assumption| assumption.kind
        == AssumptionKind::CallAbi {
            convention: CallConvention::GoInternalArm64
        }));
    let emitted = output.emitted.as_ref().unwrap();
    assert_eq!(
        emitted.summary.convention,
        Some(CallConvention::GoInternalArm64)
    );
    assert!(check_traces("go call", &output.ir, &output) > 0);
    check_citations("go call", &output);
    // As the lifter left it, the call preserved nothing.
    let mut unresolved = ir;
    assert_eq!(assume_go_register_abi(&mut unresolved, None), 0);
}

#[test]
fn a_go_call_names_its_further_integer_results() {
    // mov x0, #5; mov x1, #6; mov x2, #7; bl f; str x1, [0x5000];
    // str x3, [0x5008]; str x16, [0x5010]; ret. Go's ABIInternal on arm64
    // returns integer results in R0 to R15 in order: what X1 and X3 hold
    // after the call are its second and fourth results, written after the
    // arguments as `&x1=` and `&x3=`. X16 is no result register and stays
    // unknown; the first result is the call's value, which the function
    // returns. The convention passes arguments in the same registers and no
    // signature bounds them, so X3, up to the last result read, is shown as
    // an argument the callee may not take, with its entry value.
    let ir = program(vec![
        set("x0", 5),
        set("x1", 6),
        set("x2", 7),
        unproven_go_call(0x1003),
        store(absolute(0x5000), read("x1")),
        store(absolute(0x5008), read("x3")),
        store(absolute(0x5010), read("x16")),
        register_return(),
    ]);
    let output = arm64(ir, &NoCallees);
    let printed = text(&output);
    let call = printed
        .lines()
        .find(|line| line.contains("sub_9000("))
        .unwrap_or_else(|| panic!("{printed}"));
    let call = call.trim();
    assert!(
        call.contains("= sub_9000(5, 6, 7, /*?*/ x3, &x1=v"),
        "{printed}"
    );
    assert!(call.contains(", &x3=v"), "{printed}");
    // The variables written through `&x1=` and `&x3=` are what is stored.
    let written = |register: &str| {
        let rest = &call[call.find(&format!("&{register}=")).unwrap() + register.len() + 2..];
        rest[..rest.find([',', ')']).unwrap()].to_owned()
    };
    let (second, fourth) = (written("x1"), written("x3"));
    assert!(
        printed.contains(&format!("*(uint64_t*)0x5000 = {second};")),
        "{printed}"
    );
    assert!(
        printed.contains(&format!("*(uint64_t*)0x5008 = {fourth};")),
        "{printed}"
    );
    assert!(printed.contains("unknown_x16"), "{printed}");
    assert!(check_traces("go results", &output.ir, &output) > 0);
    check_citations("go results", &output);
}

#[test]
fn a_further_go_result_is_no_evidence_of_an_argument() {
    // mov x0, #1; bl f; mov x0, #2; mov x1, #3; bl g; ret. After f, X2 to
    // X15 hold whatever f returned there; g is shown with the two
    // arguments the function set, not with f's further results.
    let ir = program(vec![
        set("x0", 1),
        unproven_go_call(0x1003),
        set("x0", 2),
        set("x1", 3),
        unproven_go_call(0x1003),
        register_return(),
    ]);
    let output = arm64(ir, &NoCallees);
    let printed = text(&output);
    let calls: Vec<&str> = printed
        .lines()
        .map(str::trim)
        .filter(|line| line.contains("sub_9000("))
        .collect();
    assert_eq!(calls.len(), 2, "{printed}");
    assert!(calls[0].starts_with("sub_9000(1)"), "{printed}");
    assert!(calls[1].contains("sub_9000(2, 3)"), "{printed}");
    assert!(!printed.contains("&x"), "{printed}");
}

/// `runtime.spillArgs` as the Mach-O symbol table spells it, with Go's
/// `.abi0` suffix, printed as an identifier.
struct SpillArgs;

impl CalleeSource for SpillArgs {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x9000)
            .then(|| crate::decompile::callees::go_identifier("runtime.spillArgs.abi0"))
    }

    fn start(&self, address: u64) -> Option<Start> {
        (address == 0x9000).then_some(Start::Go)
    }
}

#[test]
fn go_spill_args_keeps_every_register() {
    // mov x26, #7; mov x3, #9; bl runtime.spillArgs; str x26, [0x5000];
    // str x3, [0x5008]; ret. runtime.spillArgs (asm_arm64.s) only stores
    // registers to the buffer R20 points to: X26, the closure context, and
    // X3 hold after the call what they held before.
    let ir = program(vec![
        set("x26", 7),
        set("x3", 9),
        unproven_go_call(0x1003),
        store(absolute(0x5000), read("x26")),
        store(absolute(0x5008), read("x3")),
        register_return(),
    ]);
    let printed = text(&arm64(ir.clone(), &SpillArgs));
    assert!(printed.contains("*(uint64_t*)0x5000 = 7;"), "{printed}");
    assert!(printed.contains("*(uint64_t*)0x5008 = 9;"), "{printed}");
    assert!(!printed.contains("unknown"), "{printed}");
    // Any other Go callee leaves X26 unknown and returns a result in X3.
    let printed = text(&arm64(ir, &NoCallees));
    assert!(printed.contains("unknown_x26"), "{printed}");
    assert!(printed.contains("&x3="), "{printed}");
}

#[test]
fn a_further_result_of_one_go_call_may_be_an_argument_of_the_next() {
    // mov x0, #1; mov x1, #2; bl f; bl g; str x1, [0x5000]; ret. After f,
    // X1 holds f's second result; g's own second result is read, so g may
    // take X1: it is shown as the variable f's `&x1=` wrote, marked as an
    // argument g may not take.
    let ir = program(vec![
        set("x0", 1),
        set("x1", 2),
        unproven_go_call(0x1003),
        unproven_go_call(0x1004),
        store(absolute(0x5000), read("x1")),
        register_return(),
    ]);
    let output = arm64(ir, &NoCallees);
    let printed = text(&output);
    let calls: Vec<&str> = printed
        .lines()
        .map(str::trim)
        .filter(|line| line.contains("sub_9000("))
        .collect();
    assert_eq!(calls.len(), 2, "{printed}");
    let first = calls[0];
    let written = &first[first.find("&x1=").unwrap_or_else(|| panic!("{printed}")) + 4..];
    let written = &written[..written.find(')').unwrap()];
    assert!(
        calls[1].contains(&format!("/*?*/ {written}, &x1=")),
        "{printed}"
    );
    assert!(check_traces("go result into argument", &output.ir, &output) > 0);
}

struct WriteBarrier;

/// The routine as the image's name table answers for it: Go's table spells
/// it `runtime.gcWriteBarrier2`, and the name source prints it as a C
/// identifier.
impl CalleeSource for WriteBarrier {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x9000)
            .then(|| crate::decompile::callees::display_name("runtime.gcWriteBarrier2", "elf"))
    }

    fn start(&self, address: u64) -> Option<Start> {
        (address == 0x9000).then_some(Start::Go)
    }
}

/// The same name from a table other than Go's: a C symbol.
struct NotGoWriteBarrier;

impl CalleeSource for NotGoWriteBarrier {
    fn name(&self, address: u64) -> Option<String> {
        WriteBarrier.name(address)
    }
}

#[test]
fn the_write_barrier_contract_reads_the_printed_name_from_gos_table() {
    // Regression: the contract compared the table's dotted spelling with
    // the printed name, which never has a dot, so it never applied.
    assert_eq!(
        crate::decompile::callees::display_name("runtime.gcWriteBarrier2", "elf"),
        "runtime_gcWriteBarrier2"
    );
    let ir = program(vec![
        set("x3", 7),
        unproven_go_call(0x1003),
        store(based("x25", 0), read("x3")),
        register_return(),
    ]);
    let printed = text(&arm64(ir.clone(), &WriteBarrier));
    // x25 after the barrier is its result, the address the store uses.
    assert!(
        printed.contains("*(uint64_t*)runtime_gcWriteBarrier2() = 7;"),
        "{printed}"
    );
    // A routine of that name outside Go's table has no runtime contract:
    // under the register convention X3 after the call is its fourth
    // integer result ("Go internal ABI specification", arm64 R0-R15), not
    // the 7 from before the call.
    let printed = text(&arm64(ir, &NotGoWriteBarrier));
    assert!(printed.contains("&x3="), "{printed}");
    assert!(!printed.contains("= 7;"), "{printed}");
}

#[test]
fn a_go_write_barrier_keeps_the_registers_it_does_not_use() {
    // mov x3, #7; mov x5, #9; bl runtime.gcWriteBarrier2;
    // str x3, [x25]; str x5, [x25, #8]; ret. The runtime's own contract:
    // the routine returns a buffer pointer in R25 and clobbers no other
    // general-purpose register but R27 (and LR through the call).
    let ir = program(vec![
        set("x3", 7),
        set("x5", 9),
        unproven_go_call(0x1003),
        store(based("x25", 0), read("x3")),
        store(based("x25", 8), read("x5")),
        register_return(),
    ]);
    let output = arm64(ir.clone(), &WriteBarrier);
    let printed = text(&output);
    assert!(
        printed.contains("v1 = runtime_gcWriteBarrier2("),
        "{printed}"
    );
    assert!(printed.contains("*(uint64_t*)v1 = 7;"), "{printed}");
    assert!(printed.contains("*(uint64_t*)(v1 + 8) = 9;"), "{printed}");
    assert!(!printed.contains("unknown"), "{printed}");
    assert!(check_traces("write barrier", &output.ir, &output) > 0);
    check_citations("write barrier", &output);
    // Any other callee returns its fourth and sixth integer results in X3
    // and X5 under the register convention: results of the call, not the
    // values from before it.
    let output = arm64(ir, &NoCallees);
    let printed = text(&output);
    assert!(printed.contains("&x3="), "{printed}");
    assert!(printed.contains("&x5="), "{printed}");
    assert!(
        !printed.contains("= 7;") && !printed.contains("= 9;"),
        "{printed}"
    );
}

#[test]
fn a_go_stack_growth_call_stays_unresolved_for_the_restart_rule() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    // 0: cmp sp, x16; b.ls 0x10; 8: ret
    // 0x10: bl runtime.morestack (unproven); b 0 (restart at the entry).
    // The call returns no result and keeps no register: assuming Go's
    // register convention for it would name a result the restart never
    // delivers, so it stays unresolved for the builder's restart rule.
    let ir = function(vec![
        block(
            0,
            &[0x10, 8],
            vec![compare(read("sp"), read("x16")), branch(0x10, Some("ls"))],
        ),
        block(8, &[], vec![register_return()]),
        block(0x10, &[0], vec![unproven_go_call(0x14), branch(0, None)]),
    ]);
    let mut assumed = ir.clone();
    assert_eq!(
        assume_go_register_abi(&mut assumed, Some(&side("elf", "aarch64"))),
        0
    );
    // The same call followed by anything else is assumed to follow it.
    let ir = function(vec![
        block(0, &[0x10], vec![branch(0x10, None)]),
        block(0x10, &[], vec![unproven_go_call(0x14), register_return()]),
    ]);
    let mut assumed = ir.clone();
    assert_eq!(
        assume_go_register_abi(&mut assumed, Some(&side("elf", "aarch64"))),
        1
    );
}

/// A source that answers which argument registers the function at 0x9000
/// reads, and counts how often it is asked.
struct Reads {
    mask: u32,
    asked: std::cell::Cell<u32>,
}

impl Reads {
    fn new(mask: u32) -> Self {
        Self {
            mask,
            asked: std::cell::Cell::new(0),
        }
    }
}

impl CalleeSource for Reads {
    fn argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u32> {
        self.asked.set(self.asked.get() + 1);
        (address == 0x9000).then_some(self.mask)
    }
}

fn pe_tail_jump_alone() -> FunctionIr {
    use crate::decompile::ssa_build::tests::{block, branch, function};
    // jmp 0x9000, a function start: the wrapper sets nothing.
    function(vec![block(0, &[0x9000], vec![branch(0x9000, None)])])
}

fn pe_native(ir: FunctionIr, source: &dyn CalleeSource) -> crate::decompile::pipeline::Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let mut side = side("pe", "x86_64");
    side.tail_jumps = vec![0];
    crate::decompile::pipeline::native(
        ir,
        Some(side),
        crate::decompile::profile::native(),
        &options,
        source,
    )
}

#[test]
fn a_tail_jump_forwards_what_the_callee_reads() {
    // The callee reads RCX and R8 (the first and third Microsoft x64
    // argument registers); RDX comes between them, so it is passed too,
    // marked uncertain because the callee does not read it.
    let source = Reads::new(0b0101);
    let output = pe_native(pe_tail_jump_alone(), &source);
    let printed = text(&output);
    assert!(
        printed.contains("return sub_9000(rcx, /*?*/ rdx, r8); /* tail call */"),
        "{printed}"
    );
    let emitted = output.emitted.as_ref().expect("emitted");
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(call.arity, Source::Summary);
    let function = output.ssa.hir().unwrap();
    assert_eq!(places(function, call), ["rcx", "rdx", "r8"]);
    assert_eq!(
        call.args
            .iter()
            .map(|arg| arg.confidence)
            .collect::<Vec<_>>(),
        [Confidence::Medium, Confidence::Low, Confidence::Medium]
    );
    // The wrapper's own parameters are what it hands on.
    let names: Vec<&str> = emitted
        .summary
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(names, ["rcx", "rdx", "r8"]);
    // A callee that reads only RCX is handed RCX; one that reads nothing,
    // or a source without an answer, shows nothing forwarded.
    let printed = text(&pe_native(pe_tail_jump_alone(), &Reads::new(0b1)));
    assert!(printed.contains("return sub_9000(rcx);"), "{printed}");
    let printed = text(&pe_native(pe_tail_jump_alone(), &Reads::new(0)));
    assert!(printed.contains("sub_9000(/* forwarded */)"), "{printed}");
    let printed = text(&pe_native(pe_tail_jump_alone(), &NoCallees));
    assert!(printed.contains("sub_9000(/* forwarded */)"), "{printed}");
}

#[test]
fn a_call_with_no_argument_of_its_own_shows_what_the_callee_reads() {
    // call 0x9000; ret under System V: the callee reads RDI, which still
    // holds the caller's entry value.
    let ir = program(vec![call(CallConvention::SysvAmd64, None), ret()]);
    let source = Reads::new(0b1);
    let printed = text(&native_with(ir, "elf", &source));
    assert!(printed.contains("sub_9000(rdi);"), "{printed}");
    assert_eq!(source.asked.get(), 1);
    // A second call finds RDI unknown (the first call may have changed
    // it): nothing can be shown for it, whatever the callee reads.
    let ir = program(vec![
        call(CallConvention::SysvAmd64, None),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let printed = text(&native_with(ir, "elf", &Reads::new(0b1)));
    assert!(
        printed.contains("sub_9000(rdi);") && printed.contains("sub_9000();"),
        "{printed}"
    );
    // A caller that sets an argument register shows its own arguments; the
    // callee's reads are not asked for.
    let ir = program(vec![
        set("rsi", 5),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let source = Reads::new(0b111);
    let printed = text(&native_with(ir, "elf", &source));
    assert!(printed.contains("sub_9000(rdi, 5);"), "{printed}");
    assert_eq!(source.asked.get(), 0);
}

#[test]
fn a_tail_jump_through_a_slot_places_the_registers_the_function_never_names() {
    // A message-send stub: mov x1, #0x41; ldr x16, [0x5000]; br x16. X0 is
    // never named: the receiver reaches the callee as it came, so the
    // selector register after it can be shown.
    let ir = program(vec![
        set("x1", 0x41),
        write("x16", load(absolute(0x5000))),
        Effect::Branch {
            target: ControlTarget::Indirect { value: read("x16") },
            condition: None,
        },
    ]);
    struct Send;
    impl CalleeSource for Send {
        fn slot_name(&self, slot: u64) -> Option<String> {
            (slot == 0x5000).then(|| "objc_msgSend".to_owned())
        }
    }
    let printed = text(&arm64(ir, &Send));
    assert!(
        printed.contains("return objc_msgSend(x0, 0x41); /* tail call */"),
        "{printed}"
    );
}

/// `bl runtime.morestack_noctxt` as the lifter marks it from Go's tables.
fn morestack_call(next: u64) -> Effect {
    Effect::AbiCall {
        target: ControlTarget::Direct { address: 0x9000 },
        convention: CallConvention::GoMorestackArm64,
        link_address: Some(next),
        go_evidence: None,
    }
}

#[test]
fn go_stack_growth_shows_the_link_copy_it_reads() {
    // mov x3, x30; bl runtime.morestack_noctxt; ret. The runtime's
    // assembly reads the prologue's copy of LR in R3.
    let ir = program(vec![
        write("x3", read("x30")),
        morestack_call(0x1002),
        register_return(),
    ]);
    let output = arm64(ir, &NoCallees);
    let printed = text(&output);
    assert!(printed.contains("sub_9000(x3=x30);"), "{printed}");
    let emitted = output.emitted.as_ref().expect("emitted");
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert!(call.args.is_empty());
    assert_eq!(
        call.carried.map(|carried| carried.confidence),
        Some(Confidence::Medium)
    );
    // An R3 the function did not set is not shown.
    let ir = program(vec![morestack_call(0x1001), register_return()]);
    let printed = text(&arm64(ir, &NoCallees));
    assert!(printed.contains("sub_9000();"), "{printed}");
}

/// Go's table names the write barrier's common body `gcWriteBarrier`.
struct BarrierBody;

impl CalleeSource for BarrierBody {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x9000).then(|| "gcWriteBarrier".to_owned())
    }

    fn start(&self, address: u64) -> Option<Start> {
        (address == 0x9000).then_some(Start::Go)
    }
}

#[test]
fn a_jump_to_the_write_barrier_body_shows_the_byte_count_it_reads() {
    use crate::decompile::ssa_build::tests::{block, branch, function};
    // runtime.gcWriteBarrier1: mov x25, #8; b gcWriteBarrier. The body
    // "accepts the number of bytes of buffer needed in R25".
    let ir = function(vec![block(
        0,
        &[0x9000],
        vec![set("x25", 8), branch(0x9000, None)],
    )]);
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let mut arm = side("elf", "aarch64");
    arm.tail_jumps = vec![1];
    let run = |source: &dyn CalleeSource| {
        text(&crate::decompile::pipeline::native(
            ir.clone(),
            Some(arm.clone()),
            crate::decompile::profile::native(),
            &options,
            source,
        ))
    };
    let printed = run(&BarrierBody);
    assert!(
        printed.contains("return gcWriteBarrier(x25=8); /* tail call */"),
        "{printed}"
    );
    // A C function of that name reads no such register.
    let printed = run(&Tables);
    assert!(!printed.contains("x25="), "{printed}");
}

#[test]
fn a_register_an_unmodeled_instruction_may_change_is_not_handed_to_a_tail_jump() {
    use crate::decompile::ssa_build::tests::{block, branch, function};
    // An unmodeled instruction, then jmp 0x9000 under Microsoft x64. The
    // function never names RCX, but the instruction may have changed any
    // register: at the jump RCX is not known to hold the entry value, so
    // nothing can be shown as handed on, whatever the callee reads.
    let jump = |first: Vec<Effect>| {
        let mut effects = first;
        effects.push(branch(0x9000, None));
        let jump = effects.len() as u64 - 1;
        let ir = function(vec![block(0, &[0x9000], effects)]);
        let options = crate::decompile::ssa_build::BuildOptions {
            call_results: true,
            ..Default::default()
        };
        let mut side = side("pe", "x86_64");
        side.tail_jumps = vec![jump];
        crate::decompile::pipeline::native(
            ir,
            Some(side),
            crate::decompile::profile::native(),
            &options,
            &Reads::new(0b1),
        )
    };
    let output = jump(vec![Effect::Opaque {
        reason: "not modeled".to_owned(),
    }]);
    let printed = text(&output);
    assert!(
        printed.contains("return sub_9000(/* forwarded */); /* tail call */"),
        "{printed}"
    );
    // Nor is RCX a parameter of the function.
    let emitted = output.emitted.as_ref().expect("emitted");
    assert!(emitted.summary.params.is_empty(), "{printed}");
    // Without the instruction RCX reaches the jump as it came.
    let printed = text(&jump(Vec::new()));
    assert!(printed.contains("return sub_9000(rcx);"), "{printed}");
}

#[test]
fn explicit_call_arguments_distinguish_unknown_inferred_and_declared() {
    use crate::decompile::{pipeline, profile, ssa_build::BuildOptions};

    struct PrototypeTakesOne;
    impl CalleeSource for PrototypeTakesOne {
        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            matches!(callee, Callee::Address(0x9000)).then_some(Prototype {
                parameters: 1,
                variadic: false,
                row: 7,
            })
        }
    }

    let print = |ir: FunctionIr, source: &dyn CalleeSource| {
        text(&pipeline::native(
            ir,
            Some(side("elf", "x86_64")),
            profile::with_explicit_call_arguments(profile::native()),
            &BuildOptions {
                call_results: true,
                ..BuildOptions::default()
            },
            source,
        ))
    };
    let caller = program(vec![
        set("rdi", 5),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let inferred = print(caller.clone(), &NoCallees);
    assert!(
        inferred.contains("sub_9000(5) /* arguments inferred */"),
        "{inferred}"
    );
    let declared = print(caller, &PrototypeTakesOne);
    assert!(declared.contains("sub_9000(5);"), "{declared}");
    assert!(!declared.contains("arguments inferred"), "{declared}");

    let missing = program(vec![
        bounded_opaque(&["rdi"], false, false),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    for source in [&NoCallees as &dyn CalleeSource, &PrototypeTakesOne] {
        let unknown = print(missing.clone(), source);
        assert!(unknown.contains("sub_9000(?)"), "{unknown}");
        assert!(!unknown.contains("sub_9000()"), "{unknown}");
    }
}

/// The valid-C layer: a call's count comes from the callee's closed body,
/// up or down from the caller's writes, or from earlier calls clobbering
/// every argument register; where nothing gives it, the list is a comment.
#[test]
fn valid_c_calls_print_their_count_or_say_it_is_unknown() {
    use crate::decompile::{pipeline, profile, ssa_build::BuildOptions};

    struct Closed(Option<u32>);
    impl CalleeSource for Closed {
        fn closed_argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u32> {
            self.0.filter(|_| address == 0x9000)
        }
    }

    let print = |ir: FunctionIr, source: &dyn CalleeSource, valid_c: bool| {
        let explicit = profile::with_explicit_call_arguments(profile::native());
        text(&pipeline::native(
            ir,
            Some(side("elf", "x86_64")),
            if valid_c {
                profile::with_valid_c(explicit)
            } else {
                explicit
            },
            &BuildOptions {
                call_results: true,
                ..BuildOptions::default()
            },
            source,
        ))
    };
    // The caller's writes give the count where they show one: a callee
    // that reads fewer, or nothing, does not take away what the caller set.
    let three = program(vec![
        set("rdi", 5),
        set("rsi", 6),
        set("rdx", 7),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    for reads in [Some(0b11), Some(0), None] {
        let kept = print(three.clone(), &Closed(reads), true);
        assert!(
            kept.contains("sub_9000(5, 6, 7) /* arguments inferred */"),
            "{kept}"
        );
    }
    // Where the caller set nothing, a closed callee that reads RDI and RSI
    // takes the caller's entry values in them.
    let entry = program(vec![call(CallConvention::SysvAmd64, None), ret()]);
    let forwarded = print(entry, &Closed(Some(0b11)), true);
    assert!(
        forwarded.contains("sub_9000(rdi, rsi) /* arguments inferred */"),
        "{forwarded}"
    );
    // A callee whose closed body reads nothing takes nothing.
    let none = program(vec![call(CallConvention::SysvAmd64, None), ret()]);
    let empty = print(none.clone(), &Closed(Some(0)), true);
    assert!(empty.contains("sub_9000();"), "{empty}");
    // Without an answer the count is unknown, and the text says so in a
    // comment; earlier profiles print `?`.
    let unknown = print(none.clone(), &Closed(None), true);
    assert!(
        unknown.contains("sub_9000(/* unknown arguments */)"),
        "{unknown}"
    );
    assert!(!unknown.contains('?'), "{unknown}");
    let old = print(none, &Closed(None), false);
    assert!(old.contains("sub_9000(?)"), "{old}");
    // Every argument register clobbered by an earlier call: none is passed.
    let after_call = program(vec![
        call(CallConvention::SysvAmd64, None),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let clobbered = print(after_call, &Closed(None), true);
    // The first call finds the entry values, which may be arguments; the
    // second finds what the first clobbered.
    assert!(
        clobbered.contains("sub_9000(/* unknown arguments */);"),
        "{clobbered}"
    );
    assert!(clobbered.contains("return sub_9000();"), "{clobbered}");
}

#[test]
fn format_strings_count_the_arguments_their_conversions_take() {
    use super::{FormatFamily, format_conversions, format_family};
    assert_eq!(format_family("fprintf"), Some(FormatFamily::Printf));
    assert_eq!(format_family("__fprintf_chk"), Some(FormatFamily::Printf));
    assert_eq!(format_family("__isoc99_sscanf"), Some(FormatFamily::Scanf));
    assert_eq!(format_family("syslog"), Some(FormatFamily::Printf));
    assert_eq!(format_family("printf_like_helper"), None);
    let printf = |text| format_conversions(text, FormatFamily::Printf);
    let scanf = |text| format_conversions(text, FormatFamily::Scanf);
    assert_eq!(printf("no conversion %%\n"), Some((0, 0)));
    assert_eq!(printf("%d %s %-08lx %p"), Some((4, 0)));
    assert_eq!(printf("%*d %.*s"), Some((4, 0)));
    assert_eq!(printf("%5.2f and %Lg, %d"), Some((1, 2)));
    assert_eq!(printf("%m: %s"), Some((1, 0)));
    assert_eq!(printf("%1$d"), None);
    assert_eq!(printf("%y"), None);
    assert_eq!(scanf("%d %*s %[^,] %lf"), Some((3, 0)));
    assert_eq!(scanf("%[]x]%n"), Some((2, 0)));
}

#[test]
fn explicit_call_arguments_show_only_the_objc_stub_receiver() {
    use crate::decompile::{pipeline, profile, ssa_build::BuildOptions};

    struct Stubs;
    impl CalleeSource for Stubs {
        fn name(&self, address: u64) -> Option<String> {
            (address == 0x9000).then(|| "objc_msgSend$pathAsText".to_owned())
        }
    }

    let ir = program(vec![
        write("x21", read("x3")),
        write("x0", read("x2")),
        call(CallConvention::Aapcs64, Some(0x1003)),
        write("x19", read("x0")),
        write("x0", read("x21")),
        call(CallConvention::Aapcs64, Some(0x1006)),
        write("x0", add(read("x19"), read("x0"))),
        register_return(),
    ]);
    let render = |ir: &FunctionIr, profile| {
        pipeline::native(
            ir.clone(),
            Some(side("macho", "aarch64")),
            profile,
            &BuildOptions {
                call_results: true,
                ..BuildOptions::default()
            },
            &Stubs,
        )
    };
    let run = |profile| render(&ir, profile);
    let historical = run(profile::native());
    let historical_text = text(&historical);
    assert_eq!(
        historical_text.matches("objc_msgSend_pathAsText(").count(),
        2,
        "{historical_text}"
    );
    assert!(
        !historical_text.contains("objc_msgSend_pathAsText(?)"),
        "{historical_text}"
    );
    let result = run(profile::with_explicit_call_arguments(profile::native()));
    let listing = text(&result);
    let historical_emitted = historical.emitted.as_ref().unwrap();
    let current_emitted = result.emitted.as_ref().unwrap();
    assert_eq!(current_emitted.summary, historical_emitted.summary);
    assert!(!current_emitted.summary.params.is_empty());
    for (current, historical) in current_emitted
        .calls
        .calls
        .iter()
        .zip(&historical_emitted.calls.calls)
    {
        assert_eq!(current.args, historical.args);
        assert!(!current.args.is_empty());
    }
    assert_eq!(
        listing.matches("objc_msgSend_pathAsText(x2 /* inferred receiver */, ... /* argument count unknown */)").count(),
        1,
        "{listing}"
    );
    assert_eq!(
        listing.matches("objc_msgSend_pathAsText(x3 /* inferred receiver */, ... /* argument count unknown */)").count(),
        1,
        "{listing}"
    );
    assert!(listing.contains("return"), "{listing}");
    assert_eq!(check_traces("Objective-C selector calls", &ir, &result), 6);
    check_citations("Objective-C selector calls", &result);
    assert_eq!(
        result
            .emitted
            .as_ref()
            .unwrap()
            .calls
            .calls
            .iter()
            .map(|row| row.instruction)
            .collect::<Vec<_>>(),
        [2, 5]
    );

    let loaded_input = program(vec![
        write("x0", load(based("x2", 8))),
        call(CallConvention::Aapcs64, Some(0x1002)),
        register_return(),
    ]);
    let loaded = render(
        &loaded_input,
        profile::with_explicit_call_arguments(profile::native()),
    );
    let listing = text(&loaded);
    assert!(
        listing.lines().any(|line| line.contains("*(uint64_t*)")
            && line.contains("x2")
            && line.trim_end().ends_with(';')),
        "{listing}"
    );
    assert!(listing.contains("objc_msgSend_pathAsText("), "{listing}");
    assert!(
        listing.contains("/* inferred receiver */, ... /* argument count unknown */"),
        "{listing}"
    );
}

/// An ARM32 graph of a verified mode has AAPCS32 from IR schema 61, so its
/// tail calls are converted under it too; earlier schemas, and a graph
/// without a mode, name no convention.
#[test]
fn arm32_tail_calls_take_aapcs32_from_schema_61_only() {
    use crate::ir::ARM32_INDIRECT_IR_SCHEMA_VERSION as SCHEMA;
    let mut arm = side("elf", "arm");
    assert_eq!(image_convention(SCHEMA, &arm), None);
    arm.arm_mode = Some(crate::arm32::ArmMode::Thumb);
    assert_eq!(
        image_convention(SCHEMA, &arm),
        Some(CallConvention::Aapcs32)
    );
    assert_eq!(image_convention(SCHEMA - 1, &arm), None);
    assert_eq!(
        image_convention(SCHEMA, &side("elf", "x86_64")),
        Some(CallConvention::SysvAmd64)
    );
}

#[test]
fn a_callee_read_whole_that_takes_nothing_is_called_with_no_arguments() {
    // The callee source says the callee takes no register argument at all
    // (`callee_reads::NO_ARGUMENTS`): `()`, not `(?)`.
    // The count comes from the callee's own body (`Source::Summary`), not
    // a guess with nothing found (`Source::Heuristic`, printed `(?)`).
    let arity = |mask: u32| {
        let ir = program(vec![call(CallConvention::SysvAmd64, None), ret()]);
        let output = native_with(ir, "elf", &Reads::new(mask));
        let emitted = output.emitted.as_ref().expect("emitted");
        let [call] = emitted.calls.calls.as_slice() else {
            panic!("one call expected");
        };
        (call.arity, call.args.len(), text(&output))
    };
    let (source, count, printed) = arity(crate::decompile::callee_reads::NO_ARGUMENTS);
    assert_eq!((source, count), (Source::Summary, 0), "{printed}");
    assert!(printed.contains("sub_9000();"), "{printed}");
    // A plain `0` (no read seen, a lower bound) says nothing.
    let (source, count, _) = arity(0);
    assert_eq!((source, count), (Source::Heuristic, 0));
}

/// Answers which argument registers a callee reads from its code in the
/// image.
struct ImageReads(crate::image::Image);

impl CalleeSource for ImageReads {
    fn argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
        use crate::decompile::callee_reads::{analyze, resolve_reads};
        // The integer registers are the low 16 bits, `f1` is bit 16.
        resolve_reads(address, |entry| analyze(&self.0, entry, convention))
            .map(|mask| mask & 0xffff)
    }

    fn float_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u8> {
        use crate::decompile::callee_reads::{analyze, resolve_reads};
        resolve_reads(address, |entry| analyze(&self.0, entry, convention))
            .map(|mask| (mask >> 16) as u8)
    }
}

#[test]
fn a_powerpc_float_the_callee_reads_is_handed_on() {
    let image = dol_image(
        "power-float-handed-on",
        &[
            (
                0x8000_3100,
                &[
                    0x7c08_02a6, // mflr r0
                    0x9421_fff0, // stwu r1, -0x10(r1)
                    0x9001_0014, // stw r0, 0x14(r1)
                    0x3863_0008, // addi r3, r3, 8
                    0x4800_0021, // bl 0x80003130
                    0x8001_0014, // lwz r0, 0x14(r1)
                    0x7c08_03a6, // mtlr r0
                    0x3821_0010, // addi r1, r1, 0x10
                    0x4e80_0020, // blr
                ],
            ),
            // stfs f1, 0(r3); blr
            (0x8000_3130, &[0xd023_0000, 0x4e80_0020]),
            // `int f(const char *format, ...)`: the prologue saves `f1` to
            // `f8` and `r4` to `r10` for `va_arg`; the body reads `r3`.
            (
                0x8000_3140,
                &[
                    0x9421_ff90, // stwu r1, -0x70(r1)
                    0x4086_0024, // bne cr1, 0x80003168
                    0xd821_0028, // stfd f1, 0x28(r1)
                    0xd841_0030,
                    0xd861_0038,
                    0xd881_0040,
                    0xd8a1_0048,
                    0xd8c1_0050,
                    0xd8e1_0058,
                    0xd901_0060, // stfd f8, 0x60(r1)
                    0x9081_000c, // stw r4, 0xc(r1)
                    0x90a1_0010,
                    0x90c1_0014,
                    0x90e1_0018,
                    0x9101_001c,
                    0x9121_0020,
                    0x9141_0024, // stw r10, 0x24(r1)
                    0x8063_0000, // lwz r3, 0(r3)
                    0x3821_0070, // addi r1, r1, 0x70
                    0x4e80_0020, // blr
                ],
            ),
        ],
    );
    let variadic =
        crate::decompile::callee_reads::analyze(&image, 0x8000_3140, CallConvention::Ppc32Sysv)
            .expect("reads");
    assert_eq!(variadic.direct, 0b1);
    let limits = crate::analysis::Limits {
        max_instructions: 256,
        max_blocks: 64,
    };
    let graph = crate::analysis::analyze_function(&image, 0x8000_3100, limits).unwrap();
    let printed = crate::decompile::pipeline::run_with(
        &graph,
        &crate::decompile::pipeline::Context::current(),
        &ImageReads(image),
    )
    .decompilation
    .text();
    assert!(
        printed.contains("(uint32_t ppc32_r3, uint64_t ppc_f1) {")
            && printed.contains("sub_80003130(ppc32_r3 + 8, /*double*/ ppc_f1)"),
        "{printed}"
    );
}

#[test]
fn a_powerpc_call_keeps_cr4_whose_save_is_not_shown() {
    let image = dol_image(
        "power-condition-kept",
        &[
            (
                0x8000_3100,
                &[
                    0x9421_fff0, // stwu r1, -0x10(r1)
                    0x7c08_02a6, // mflr r0
                    0x7d80_0026, // mfcr r12
                    0x9001_0014, // stw r0, 0x14(r1)
                    0x9181_0008, // stw r12, 8(r1)
                    0x2e03_0000, // cmpwi cr4, r3, 0
                    0x4800_0029, // bl 0x80003140
                    0x4092_0008, // bne cr4, +8
                    0x3860_0007, // li r3, 7
                    0x8001_0014, // lwz r0, 0x14(r1)
                    0x8181_0008, // lwz r12, 8(r1)
                    0x7c08_03a6, // mtlr r0
                    0x7d80_8120, // mtcrf 8, r12
                    0x3821_0010, // addi r1, r1, 0x10
                    0x4e80_0020, // blr
                ],
            ),
            (0x8000_3140, &[0x8063_0000, 0x4e80_0020]),
        ],
    );
    let limits = crate::analysis::Limits {
        max_instructions: 256,
        max_blocks: 64,
    };
    let graph = crate::analysis::analyze_function(&image, 0x8000_3100, limits).unwrap();
    let output = crate::decompile::pipeline::run_with(
        &graph,
        &crate::decompile::pipeline::Context::current(),
        &ImageReads(image),
    )
    .decompilation;
    let printed = output.text();
    assert!(!printed.contains("unknown"), "{printed}");
    assert!(!printed.contains("ppc_cr0"), "{printed}");
    assert!(printed.contains("ppc_cr not shown"), "{printed}");
    assert!(
        printed.contains("ppc32_r3 == 0") || printed.contains("ppc32_r3 != 0"),
        "{printed}"
    );
    assert_eq!(
        output.status,
        crate::decompile::DecompilationStatus::Complete,
        "{printed}"
    );
}

/// A GameCube executable whose one text section, at 0x80003100, holds `code`.
fn dol_image(name: &str, code: &[(u32, &[u32])]) -> crate::image::Image {
    let mut file = vec![0_u8; 0x200];
    let mut put = |offset: usize, word: u32| {
        file[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
    };
    put(0x00, 0x100);
    put(0x48, 0x8000_3100);
    put(0x90, 0x100);
    put(0xe0, 0x8000_3100);
    for (address, words) in code {
        for (index, word) in words.iter().enumerate() {
            put((address - 0x8000_3000) as usize + 4 * index, *word);
        }
    }
    let path = std::env::temp_dir().join(format!("zword-{name}-{}.dol", std::process::id()));
    std::fs::write(&path, &file).unwrap();
    let image = crate::image::Image::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    image
}

#[test]
fn a_powerpc_scratch_register_is_an_argument_only_when_the_callee_reads_it() {
    // Each caller loads `r9`, the seventh argument register, for its own
    // use and never touches `r4` to `r8`.
    let direct = |bl: u32| {
        [
            0x7c08_02a6, // mflr r0
            0x9421_fff0, // stwu r1, -0x10(r1)
            0x9001_0014, // stw r0, 0x14(r1)
            0x8123_0000, // lwz r9, 0(r3)
            0x9123_0004, // stw r9, 4(r3)
            0x3863_0008, // addi r3, r3, 8
            bl,
            0x8001_0014, // lwz r0, 0x14(r1)
            0x7c08_03a6, // mtlr r0
            0x3821_0010, // addi r1, r1, 0x10
            0x4e80_0020, // blr
        ]
    };
    let image = dol_image(
        "power-scratch-argument",
        &[
            // A virtual call: `r9` is the vtable pointer.
            (
                0x8000_3100,
                &[
                    0x7c08_02a6, // mflr r0
                    0x9421_fff0, // stwu r1, -0x10(r1)
                    0x9001_0014, // stw r0, 0x14(r1)
                    0x8123_0014, // lwz r9, 0x14(r3)
                    0x8009_0010, // lwz r0, 0x10(r9)
                    0x3863_0008, // addi r3, r3, 8
                    0x7c09_03a6, // mtctr r0
                    0x4e80_0421, // bctrl
                    0x8001_0014, // lwz r0, 0x14(r1)
                    0x7c08_03a6, // mtlr r0
                    0x3821_0010, // addi r1, r1, 0x10
                    0x4e80_0020, // blr
                ],
            ),
            (0x8000_3130, &direct(0x4800_0079)), // bl 0x800031c0
            (0x8000_3160, &direct(0x4800_0051)), // bl 0x800031c8
            (0x8000_3190, &direct(0x4800_0029)), // bl 0x800031d0
            // Callees: `lwz r3, 0(r3)`, `add r3, r3, r5`, `add r3, r3, r9`.
            (0x8000_31c0, &[0x8063_0000, 0x4e80_0020]),
            (0x8000_31c8, &[0x7c63_2a14, 0x4e80_0020]),
            (0x8000_31d0, &[0x7c63_4a14, 0x4e80_0020]),
        ],
    );
    let callees = ImageReads(image);
    let arguments = |entry: u64| {
        let limits = crate::analysis::Limits {
            max_instructions: 256,
            max_blocks: 64,
        };
        let graph = crate::analysis::analyze_function(&callees.0, entry, limits).unwrap();
        let printed = crate::decompile::pipeline::run_with(
            &graph,
            &crate::decompile::pipeline::Context::current(),
            &callees,
        )
        .decompilation
        .text();
        let signature = printed.lines().find(|line| line.ends_with(") {")).unwrap();
        let parameters = signature.matches("ppc32_r").count();
        (parameters, printed)
    };
    // Nothing else is known of a callee called through a pointer: `r9` was
    // read to find it, so it is not an argument.
    let (parameters, printed) = arguments(0x8000_3100);
    assert_eq!(parameters, 1, "{printed}");
    assert!(printed.contains("(ppc32_r3 + 8)"), "{printed}");
    // The callee reads `r3` alone.
    let (parameters, printed) = arguments(0x8000_3130);
    assert_eq!(parameters, 1, "{printed}");
    assert!(printed.contains("sub_800031c0(ppc32_r3 + 8)"), "{printed}");
    // It reads `r5`: the registers up to `r5` stay, `r9` does not.
    let (parameters, printed) = arguments(0x8000_3160);
    assert_eq!(parameters, 3, "{printed}");
    assert!(
        printed.contains("sub_800031c8(ppc32_r3 + 8, ppc32_r4, ppc32_r5)"),
        "{printed}"
    );
    // It reads `r9`: a seventh argument.
    let (parameters, printed) = arguments(0x8000_3190);
    assert_eq!(parameters, 6, "{printed}");
    assert!(
        printed.contains(
            "sub_800031d0(ppc32_r3 + 8, ppc32_r4, ppc32_r5, ppc32_r6, ppc32_r7, ppc32_r8, "
        ),
        "{printed}"
    );
}

#[test]
fn a_console_request_names_the_version_of_its_rules() {
    use crate::decompile::{callees::source_digest_for_profile, profile};
    assert_ne!(
        source_digest_for_profile(profile::current().id),
        source_digest_for_profile(profile::before_console().id)
    );
}
