//! Objective-C message sends recovered from synthetic IR (System V AMD64
//! and AAPCS64): `objc_msgSend(id self, SEL op, ...)` (objc/message.h)
//! takes the receiver in rdi / x0 and the selector in rsi / x1;
//! `objc_msgSend_stret` on x86-64 takes the struct return pointer first;
//! `objc_msgSendSuper2(struct objc_super *, SEL, ...)` looks the method up
//! from the superclass of the class in the struct.

use super::calls::{CalleeSource, Prototype};
use super::emit::tests::{side, text};
use super::objc_messages::{self, Entry, Receiver, SelectorBasis};
use super::pipeline::Output;
use super::profile;
use super::ssa_build::tests::{
    absolute, block, branch, compare, constant, function, instruction, load, read, straight_line,
    write,
};
use crate::ir::{CallConvention, ControlTarget, Effect, FunctionIr, IrBlock, LiftStatus};

const SEND: u64 = 0x9000;
const SUPER2: u64 = 0x9100;
const STUB: u64 = 0x9200;
const ALLOC: u64 = 0x9300;
const STRET: u64 = 0x9400;
const SEL_DO: u64 = 0x6000;
const SEL_CREATE: u64 = 0x6008;
const SEL_DO_AGAIN: u64 = 0x6010;
const CLASS_BAR: u64 = 0x6800;

/// The names and Objective-C tables of a small image. `method` names the
/// function at entry 0.
struct Image {
    method: Option<&'static str>,
}

impl CalleeSource for Image {
    fn name(&self, address: u64) -> Option<String> {
        match address {
            SEND => Some("objc_msgSend".to_owned()),
            SUPER2 => Some("objc_msgSendSuper2".to_owned()),
            // As `callees::display_name` prints the stub.
            STUB => Some("objc_msgSend_doThing_with".to_owned()),
            ALLOC => Some("objc_alloc".to_owned()),
            STRET => Some("objc_msgSend_stret".to_owned()),
            _ => None,
        }
    }

    fn prototype(&self, callee: &super::calls::Callee<'_>) -> Option<Prototype> {
        // objc_alloc(Class): one parameter.
        matches!(callee, super::calls::Callee::Address(ALLOC)).then_some(Prototype {
            parameters: 1,
            variadic: false,
            row: 1,
        })
    }

    fn objc_selector(&self, slot: u64) -> Option<String> {
        match slot {
            // The stub's address answers its selector (callees::Builder::objc).
            SEL_DO | SEL_DO_AGAIN | STUB => Some("doThing:with:".to_owned()),
            SEL_CREATE => Some("create".to_owned()),
            // A hostile selector that would end a C comment.
            0x6018 => Some("evil*/ x = 1; /*:".to_owned()),
            _ => None,
        }
    }

    fn objc_class_ref(&self, slot: u64) -> Option<String> {
        match slot {
            CLASS_BAR => Some("Bar".to_owned()),
            // The function's entry answers the method it implements.
            0 => self.method.map(str::to_owned),
            _ => None,
        }
    }
}

fn call(target: u64, convention: CallConvention) -> Effect {
    Effect::AbiCall {
        target: ControlTarget::Direct { address: target },
        convention,
        link_address: None,
        go_evidence: None,
    }
}

/// One instruction per effect from 0x1000, the calls partial.
fn line(effects: Vec<Effect>) -> FunctionIr {
    straight_line(
        effects
            .into_iter()
            .enumerate()
            .map(|(index, effect)| {
                let status = match effect {
                    Effect::AbiCall { .. } => LiftStatus::Partial,
                    _ => LiftStatus::Exact,
                };
                instruction(0x1000 + index as u64 * 4, status, vec![effect])
            })
            .collect(),
    )
}

fn emit(
    ir: FunctionIr,
    arch: &str,
    image: &Image,
    profile: &'static profile::SemanticProfile,
) -> Output {
    let options = super::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    super::pipeline::native(ir, Some(side("macho", arch)), profile, &options, image)
}

/// Today's annotating profile over the native row with call-site evidence.
fn annotating() -> &'static profile::SemanticProfile {
    profile::with_objc_messages(profile::with_call_site_evidence(profile::native()))
}

fn sends(output: &Output, image: &Image) -> Vec<objc_messages::MessageSend> {
    let emitted = output.emitted.as_ref().expect("emitted");
    let super::pipeline::SsaDocument::Pruned(ssa) = &output.ssa else {
        panic!("no SSA");
    };
    objc_messages::sends(&ssa.function, &emitted.calls, image).0
}

#[test]
fn x86_64_selector_from_a_selector_reference_and_receiver_from_a_class_reference() {
    let image = Image { method: None };
    let ir = line(vec![
        write("rdi", load(absolute(CLASS_BAR))),
        write("rsi", load(absolute(SEL_CREATE))),
        call(SEND, CallConvention::SysvAmd64),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let output = emit(ir, "x86_64", &image, annotating());
    let found = sends(&output, &image);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].address, 0x1008);
    assert_eq!(found[0].entry, Entry::Send);
    assert_eq!(found[0].selector, "create");
    assert_eq!(
        found[0].selector_basis,
        SelectorBasis::SelectorReference(SEL_CREATE)
    );
    assert_eq!(
        found[0].receiver,
        Receiver::ClassObject {
            class: "Bar".to_owned(),
            slot: CLASS_BAR
        }
    );
    let printed = text(&output);
    // The call is printed as before, the send after it as a comment.
    assert!(printed.contains("objc_msgSend("), "{printed}");
    assert!(printed.contains("/* objc: [Bar create] */"), "{printed}");
}

/// A profile without call-site evidence (a sweep's readable dispatcher)
/// finds the call's line by the callee name token's origin.
#[test]
fn sends_are_annotated_without_call_site_evidence() {
    let image = Image { method: None };
    let ir = line(vec![
        write("rdi", load(absolute(CLASS_BAR))),
        write("rsi", load(absolute(SEL_CREATE))),
        call(SEND, CallConvention::SysvAmd64),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let plain = profile::with_objc_messages(profile::with_readable(profile::native()));
    assert!(plain.renders_objc_messages() && !plain.has_call_site_evidence());
    let printed = text(&emit(ir, "x86_64", &image, plain));
    let line = printed
        .lines()
        .find(|line| line.contains("objc_msgSend("))
        .expect("call");
    assert!(line.ends_with("/* objc: [Bar create] */"), "{printed}");
}

#[test]
fn arm64_selector_stub_names_the_selector_and_self_is_the_methods_class() {
    let image = Image {
        method: Some("-[Foo run]"),
    };
    // x0 still holds self at the stub call.
    let ir = line(vec![
        call(STUB, CallConvention::Aapcs64),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let output = emit(ir, "aarch64", &image, annotating());
    let found = sends(&output, &image);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].entry, Entry::Stub(STUB));
    assert_eq!(found[0].selector, "doThing:with:");
    assert_eq!(found[0].selector_basis, SelectorBasis::StubName(STUB));
    assert!(found[0].selector_basis.observed());
    assert_eq!(
        found[0].receiver,
        Receiver::SelfOf {
            class: "Foo".to_owned(),
            class_method: false
        }
    );
    let printed = text(&output);
    assert!(
        printed.contains("/* objc: [self doThing:with:] self: instance of Foo or a subclass */"),
        "{printed}"
    );
    // The method is named from the tables above its definition.
    assert!(
        printed.contains("// Objective-C method: -[Foo run]"),
        "{printed}"
    );
}

#[test]
fn self_is_unknown_outside_a_method_and_after_it_is_replaced() {
    // Not an IMP: the entry value of x0 is not known to be any class.
    let image = Image { method: None };
    let ir = line(vec![
        write("x1", load(absolute(SEL_DO))),
        call(SEND, CallConvention::Aapcs64),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let output = emit(ir, "aarch64", &image, annotating());
    let found = sends(&output, &image);
    assert_eq!(found[0].receiver, Receiver::Unknown);
    assert!(
        text(&output).contains("/* objc: [? doThing:with:] receiver class unknown */"),
        "{}",
        text(&output)
    );
    // In a method, a receiver that is not the entry value of x0 (here a
    // constant) is unknown too: no class is guessed.
    let image = Image {
        method: Some("-[Foo run]"),
    };
    let ir = line(vec![
        write("x0", constant(0x7000)),
        write("x1", load(absolute(SEL_DO))),
        call(SEND, CallConvention::Aapcs64),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let output = emit(ir, "aarch64", &image, annotating());
    assert_eq!(sends(&output, &image)[0].receiver, Receiver::Unknown);
}

#[test]
fn super2_looks_up_from_the_superclass_of_the_methods_class() {
    let image = Image {
        method: Some("+[Foo make]"),
    };
    let ir = line(vec![
        write("x0", read("sp")),
        write("x1", load(absolute(SEL_CREATE))),
        call(SUPER2, CallConvention::Aapcs64),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let output = emit(ir, "aarch64", &image, annotating());
    let found = sends(&output, &image);
    assert_eq!(found[0].entry, Entry::Super);
    assert_eq!(
        found[0].receiver,
        Receiver::Super {
            class: "Foo".to_owned(),
            class_method: true
        }
    );
    assert!(
        text(&output).contains("/* objc: [super create] lookup from the superclass of Foo */"),
        "{}",
        text(&output)
    );
    // Outside a method the super struct's class is not known.
    let image = Image { method: None };
    let output = emit(
        line(vec![
            write("x0", read("sp")),
            write("x1", load(absolute(SEL_CREATE))),
            call(SUPER2, CallConvention::Aapcs64),
            Effect::Return { stack_pop_bytes: 0 },
        ]),
        "aarch64",
        &image,
        annotating(),
    );
    assert_eq!(sends(&output, &image)[0].receiver, Receiver::Unknown);
}

#[test]
fn an_allocated_instance_has_the_class_it_was_allocated_from() {
    let image = Image { method: None };
    let ir = line(vec![
        write("x0", load(absolute(CLASS_BAR))),
        call(ALLOC, CallConvention::Aapcs64),
        write("x1", load(absolute(SEL_DO))),
        call(SEND, CallConvention::Aapcs64),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let output = emit(ir, "aarch64", &image, annotating());
    let found = sends(&output, &image);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(
        found[0].receiver,
        Receiver::Allocated {
            class: "Bar".to_owned(),
            slot: CLASS_BAR,
            allocator: "objc_alloc".to_owned()
        }
    );
    assert!(
        text(&output)
            .contains("/* objc: [(Bar instance) doThing:with:] receiver from objc_alloc */"),
        "{}",
        text(&output)
    );
}

#[test]
fn x86_64_struct_return_sends_take_the_selector_from_rdx() {
    let image = Image { method: None };
    let ir = line(vec![
        write("rdi", constant(0x7100)),
        write("rsi", load(absolute(CLASS_BAR))),
        write("rdx", load(absolute(SEL_CREATE))),
        call(STRET, CallConvention::SysvAmd64),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let output = emit(ir, "x86_64", &image, annotating());
    let found = sends(&output, &image);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].entry, Entry::SendStret);
    assert_eq!(found[0].selector, "create");
    assert_eq!(found[0].receiver.class(), Some("Bar"));
}

#[test]
fn a_join_of_loads_of_one_selector_is_an_inferred_selector() {
    let image = Image { method: None };
    // if (rcx == 0) rsi = sel_ref_a else rsi = sel_ref_b; both hold
    // doThing:with:.
    let ir = function(vec![
        IrBlock {
            start: 0,
            successors: vec![0x20, 0x10],
            instructions: vec![
                instruction(
                    0,
                    LiftStatus::Exact,
                    vec![compare(read("rcx"), constant(0))],
                ),
                instruction(1, LiftStatus::Exact, vec![branch(0x20, Some("e"))]),
            ],
        },
        IrBlock {
            start: 0x10,
            successors: vec![0x30],
            instructions: vec![
                instruction(
                    0x10,
                    LiftStatus::Exact,
                    vec![write("rsi", load(absolute(SEL_DO)))],
                ),
                instruction(0x11, LiftStatus::Exact, vec![branch(0x30, None)]),
            ],
        },
        block(
            0x20,
            &[0x30],
            vec![write("rsi", load(absolute(SEL_DO_AGAIN)))],
        ),
        IrBlock {
            start: 0x30,
            successors: Vec::new(),
            instructions: vec![
                instruction(
                    0x30,
                    LiftStatus::Exact,
                    vec![write("rdi", constant(0x7000))],
                ),
                instruction(
                    0x31,
                    LiftStatus::Partial,
                    vec![call(SEND, CallConvention::SysvAmd64)],
                ),
                instruction(
                    0x32,
                    LiftStatus::Exact,
                    vec![Effect::Return { stack_pop_bytes: 0 }],
                ),
            ],
        },
    ]);
    let output = emit(ir, "x86_64", &image, annotating());
    let found = sends(&output, &image);
    assert_eq!(found.len(), 1, "{found:?}\n{}", text(&output));
    assert_eq!(found[0].selector, "doThing:with:");
    assert_eq!(
        found[0].selector_basis,
        SelectorBasis::Dataflow(vec![SEL_DO, SEL_DO_AGAIN])
    );
    assert!(!found[0].selector_basis.observed());
    assert!(
        text(&output).contains("receiver class unknown; selector inferred */"),
        "{}",
        text(&output)
    );
}

#[test]
fn names_from_the_image_cannot_end_the_comment() {
    let image = Image { method: None };
    let ir = line(vec![
        write("rdi", constant(0x7000)),
        write("rsi", load(absolute(0x6018))),
        call(SEND, CallConvention::SysvAmd64),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let printed = text(&emit(ir, "x86_64", &image, annotating()));
    let comment = printed
        .lines()
        .find(|line| line.contains("/* objc:"))
        .expect("annotated");
    let start = comment.find("/* objc:").unwrap();
    assert_eq!(comment[start..].matches("*/").count(), 1, "{comment}");
    assert!(comment.contains("[? evil?/?x?=?1;?/?:]"), "{comment}");
}

#[test]
fn profiles_without_the_annotation_keep_their_text() {
    let image = Image {
        method: Some("-[Foo run]"),
    };
    let ir = || {
        line(vec![
            write("rdi", load(absolute(CLASS_BAR))),
            write("rsi", load(absolute(SEL_CREATE))),
            call(SEND, CallConvention::SysvAmd64),
            Effect::Return { stack_pop_bytes: 0 },
        ])
    };
    let before = profile::with_call_site_evidence(profile::native());
    let old = text(&emit(ir(), "x86_64", &image, before));
    let new = text(&emit(ir(), "x86_64", &image, annotating()));
    assert!(
        !old.contains("objc:") && !old.contains("Objective-C method"),
        "{old}"
    );
    // The annotated text is the earlier text with the two comments added.
    let stripped: String = new
        .lines()
        .filter(|line| !line.starts_with("// Objective-C method:"))
        .map(|line| match line.find(" /* objc:") {
            Some(at) => &line[..at],
            None => line,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(stripped.trim_end(), old.trim_end());
    assert_ne!(new, old);
}

#[test]
fn the_annotation_twin_is_selected_for_mach_o_graphs_only() {
    let current = profile::current();
    assert!(current.renders_objc_messages());
    assert!(!profile::before_objc_messages().renders_objc_messages());
    assert_eq!(
        profile::base_profile_id(current.id),
        profile::base_profile_id(profile::before_objc_messages().id)
    );
    assert_eq!(profile::profile(current.id), Some(current));
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.exception_cleanup = None;
    graph.format = "macho".to_owned();
    let macho = profile::for_graph(current, &graph);
    assert!(macho.renders_objc_messages());
    assert_eq!(profile::profile(macho.id), Some(macho));
    graph.format = "elf".to_owned();
    let elf = profile::for_graph(current, &graph);
    assert!(!elf.renders_objc_messages());
    // The other lazy twins of `current()` (constant literals, library
    // types, readable text, inferred types, readable structure, readable
    // declarations, named types, exact casts, struct types, propagated
    // types, callee types, array types, cast types, names, return types) apply to every
    // format.
    assert_eq!(
        elf,
        profile::with_mba_add(profile::with_use_types(profile::with_return_types(
            profile::with_names(profile::with_cast_types(profile::with_array_types(
                profile::with_callee_types(profile::with_propagated_types(
                    profile::with_struct_types(profile::with_exact_casts(
                        profile::with_named_types(profile::with_readable_declarations(
                            profile::with_readable_structure(profile::with_inferred_types(
                                profile::with_readable_text(profile::with_library_types(
                                    profile::with_constant_literals(profile::for_graph(
                                        profile::before_objc_messages(),
                                        &graph
                                    ))
                                ))
                            ))
                        ))
                    ))
                ))
            )))
        )))
    );
    // Every published profile keeps its id and passes: the dispatcher id
    // published before semantic rows 83, 84 and 85 still resolves, and the
    // dispatcher now names the next row.
    assert_eq!(profile::profile(0x1fb052).map(|row| row.id), Some(0x1fb052));
    assert_eq!(profile::profile(0x1fb053).map(|row| row.id), Some(0x1fb053));
    assert_eq!(profile::profile(0x1fb054).map(|row| row.id), Some(0x1fb054));
    assert_eq!(profile::before_objc_messages().id, 0x1fb055);
    assert_eq!(
        profile::with_objc_messages(profile::before_objc_messages()).id,
        0x3fb055
    );
    for id in [
        0x3046, 0xb046, 0x1b046, 0x1fb048, 0x1fb049, 0x1fb04b, 0x1fb050,
    ] {
        let row = profile::profile(id).expect("published");
        assert!(!row.renders_objc_messages(), "{id:#x}");
        assert_eq!(row.id, id);
    }
}
