//! Tests of the argument registers a callee reads.
//!
//! Bit `i` stands for the `i`th integer argument register of the
//! convention as the conventions list them: Microsoft x64 RCX, RDX, R8,
//! R9; System V AMD64 RDI, RSI, RDX, RCX, R8, R9. The expected masks are
//! written from the instructions of each body by hand.

use super::*;
use crate::decompile::ssa_build::tests::{
    add, based, block, call, compare, constant, function, instruction, load, read, store,
    straight_line, write,
};
use crate::ir::{Effect, FunctionIr, LiftStatus};

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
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
                instruction(0x1000 + index as u64, status, vec![effect])
            })
            .collect(),
    )
}

fn reads(ir: &FunctionIr, convention: CallConvention) -> BodyReads {
    jump_reads(ir, convention, &[])
}

fn jump_reads(ir: &FunctionIr, convention: CallConvention, tail_jumps: &[u64]) -> BodyReads {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let build = ssa_build::build(ir, &options).expect("builds");
    body_reads(&build.function, convention, tail_jumps)
}

#[test]
fn registers_read_before_written_are_read() {
    // rax = rcx + r8: the first and third Microsoft x64 argument registers.
    let ir = program(vec![write("rax", add(read("rcx"), read("r8"))), ret()]);
    let found = reads(&ir, CallConvention::MicrosoftX64);
    assert_eq!(found.direct, 0b0101);
    assert!(found.forwarded.is_empty());
    // The same body under System V: RCX is the fourth register, R8 the
    // fifth.
    let found = reads(&ir, CallConvention::SysvAmd64);
    assert_eq!(found.direct, 0b1_1000);
}

#[test]
fn a_register_written_first_or_only_observed_is_not_read() {
    // RDX is set before it is read; RCX and R9 reach the return untouched.
    let ir = program(vec![
        write("rdx", constant(7)),
        write("rax", add(read("rdx"), constant(1))),
        ret(),
    ]);
    assert_eq!(
        reads(&ir, CallConvention::MicrosoftX64),
        BodyReads::default()
    );
    // A body that only returns reads nothing.
    let ir = program(vec![ret()]);
    assert_eq!(
        reads(&ir, CallConvention::MicrosoftX64),
        BodyReads::default()
    );
}

#[test]
fn zeroing_a_register_with_itself_is_not_a_read() {
    // xor r9, r9; sub r8, r8: both registers become zero whatever they
    // held. rax = r9 + r8 then reads only the zeros.
    let xor = |root: &str| crate::ir::Value::Binary {
        op: crate::ir::BinaryOp::Xor,
        left: Box::new(read(root)),
        right: Box::new(read(root)),
        bits: 64,
    };
    let sub = |root: &str| crate::ir::Value::Binary {
        op: crate::ir::BinaryOp::Subtract,
        left: Box::new(read(root)),
        right: Box::new(read(root)),
        bits: 64,
    };
    let ir = program(vec![
        write("r9", xor("r9")),
        write("r8", sub("r8")),
        write("rax", add(read("r9"), read("r8"))),
        ret(),
    ]);
    assert_eq!(reads(&ir, CallConvention::MicrosoftX64).direct, 0);
    // xor r9, rdx reads both.
    let ir = program(vec![
        write(
            "r9",
            crate::ir::Value::Binary {
                op: crate::ir::BinaryOp::Xor,
                left: Box::new(read("r9")),
                right: Box::new(read("rdx")),
                bits: 64,
            },
        ),
        write("rax", read("r9")),
        ret(),
    ]);
    assert_eq!(reads(&ir, CallConvention::MicrosoftX64).direct, 0b1010);
}

#[test]
fn pe_zeroed_arguments_prove_all_entry_uses_and_keep_the_shared_lower_bound() {
    use crate::strings::fixtures;
    let check = |code: &[u8], before, after| {
        let scratch = fixtures::Scratch::new("pe-zeroed");
        let path = fixtures::write(&scratch.0, &fixtures::pe64_sections(code, &[0; 16]));
        let image = Image::open(&path).unwrap();
        let entry = image.info.entry.unwrap();
        let convention = CallConvention::MicrosoftX64;
        let old = analyze(&image, entry, convention).unwrap();
        assert_eq!(old.direct, before, "{code:x?}");
        for enabled in [true, false] {
            let (plain, closed) = analyze_pair(&image, entry, convention, enabled);
            assert_eq!(plain.as_ref(), Some(&old), "{code:x?}");
            let Some(CachedBody::Body(reads)) = closed else {
                panic!("{code:x?}")
            };
            assert_eq!(
                reads.direct,
                if enabled { after } else { before },
                "{code:x?}"
            );
            assert_eq!(reads.forwarded, old.forwarded);
        }
    };
    // xor r8d,r8d; mov rax,[rcx]; ret and sub r9d,r9d; ret.
    check(&[0x45, 0x33, 0xc0, 0x48, 0x8b, 1, 0xc3], 5, 1);
    check(&[0x45, 0x2b, 0xc9, 0xc3], 8, 0);
    // The old mask misses a return alias. Dropping R9 would hide R8 too.
    check(&[0x4c, 0x89, 0xc0, 0x45, 0x33, 0xc9, 0xc3], 8, 8);
    // A branch consumes ZF, which is independent of incoming EDX.
    check(&[0x33, 0xd2, 0x74, 1, 0xc3, 0xc3], 2, 0);
    // Different operands, a partial write and genuine low reads.
    check(&[0x45, 0x33, 0xc1, 0xc3], 12, 12);
    check(&[0x66, 0x45, 0x33, 0xc0, 0xc3], 4, 4);
    check(&[0x41, 0x8b, 0xc0, 0x45, 0x33, 0xc0, 0xc3], 4, 4);
    check(&[0x41, 0x0f, 0xb6, 0xc0, 0x45, 0x33, 0xc0, 0xc3], 4, 4);
    // A home-space spill or a load using R8 as its base precedes the clear.
    check(
        &[0x44, 0x89, 0x44, 0x24, 0x18, 0x45, 0x33, 0xc0, 0xc3],
        4,
        4,
    );
    check(&[0x41, 0x8a, 0, 0x45, 0x33, 0xc0, 0xc3], 4, 4);
    // mov r8b,[rcx] keeps the upper portion of the incoming register.
    check(&[0x44, 0x8a, 1, 0x41, 0x8b, 0xc0, 0xc3], 5, 5);
    // A conditional clear leaves the original value on one side of a join.
    check(
        &[
            0x85, 0xc9, 0x74, 3, 0x45, 0x33, 0xc0, 0x41, 0x8b, 0xc0, 0xc3,
        ],
        5,
        5,
    );

    // The pinned lift leaves 0f 01 fa opaque. Its summary stays open.
    let bytes = fixtures::pe64_sections(&[0x45, 0x33, 0xc0, 0x0f, 1, 0xfa, 0xc3], &[0; 16]);
    let scratch = fixtures::Scratch::new("pe-zeroed-opaque");
    let image = Image::open(&fixtures::write(&scratch.0, &bytes)).unwrap();
    let entry = image.info.entry.unwrap();
    let abi = CallConvention::MicrosoftX64;
    assert_eq!(analyze_pair(&image, entry, abi, false).1, None);
    assert_eq!(analyze_pair(&image, entry, abi, true).1, None);
}

#[test]
fn pe_zeroed_arguments_keep_lower_inputs_across_calls_and_joins() {
    use crate::decompile::{callees, calls::CalleeSource, pipeline, profile};
    use crate::strings::fixtures;

    let root = fixtures::Scratch::new("pe-handoff");
    let check = |wrapper: &[u8], leaf: &[u8], expected| {
        let mut text = [0xcc; 0x90];
        // The entry passes its incoming registers to an unnamed wrapper.
        text[..14].copy_from_slice(&[
            0x48, 0x83, 0xec, 0x28, 0xe8, 0x17, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0xc3,
        ]);
        text[0x20..0x20 + wrapper.len()].copy_from_slice(wrapper);
        text[0x80..0x80 + leaf.len()].copy_from_slice(leaf);
        let path = fixtures::write(&root.0, &fixtures::pe64_sections(&text, &[0; 16]));
        let snapshot = crate::store::snapshot_input(&path, &root.0, 4096).unwrap();
        let image = Image::open(&snapshot.path).unwrap();
        let names = callees::for_binary(&root.0, &snapshot.binary_id, Some(&image));
        let graph =
            crate::analysis::analyze_function(&image, image.info.entry.unwrap(), LIMITS).unwrap();
        let run = |profile| {
            pipeline::run_with(
                &graph,
                &pipeline::Context::for_profile(profile),
                names.as_ref(),
            )
            .decompilation
            .text()
        };
        let old = run(profile::before_pe_zeroed_arguments());
        let now = run(profile::current());
        let call = |text: &str| {
            text.lines()
                .find(|line| line.contains("sub_140001020("))
                .unwrap()
                .to_owned()
        };
        assert!(call(&old).contains("r9)"), "{old}");
        if expected == 9 {
            assert_eq!(call(&now), call(&old));
        } else {
            assert!(call(&now).contains("sub_140001020(rcx)"), "{now}");
        }
        let abi = CallConvention::MicrosoftX64;
        let answer = || names.closed_argument_reads(0x1_4000_1020, abi);
        assert_eq!(answer(), Some(9));
        let _new = pe_zeroed_arguments(true);
        assert_eq!(answer(), Some(expected));
        assert_eq!(names.argument_reads(0x1_4000_1020, abi), Some(9));
        {
            let _old = pe_zeroed_arguments(false);
            assert_eq!(answer(), Some(9));
        }
        assert_eq!(answer(), Some(expected));
    };
    let clear = [0x45, 0x33, 0xc9, 0xc3]; // xor r9d,r9d; ret
    // A single transparent wrapper reads RCX and can drop R9.
    let mut straight = vec![
        0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0xc1, 8, 0xe8, 0x53, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28,
        0xc3,
    ];
    check(&straight, &clear, 1);
    // A helper may preserve a volatile register which the wrapper
    // returns by copying it into RAX after the call.
    straight.splice(13..13, [0x4c, 0x89, 0xc0]);
    check(&straight, &clear, 9);
    // test rcx,rcx; jz return_r8; call leaf; ret; return_r8: mov rax,r8; ret.
    let alternative = [
        0x48, 0x85, 0xc9, 0x74, 14, 0x48, 0x83, 0xec, 0x28, 0xe8, 0x52, 0, 0, 0, 0x48, 0x83, 0xc4,
        0x28, 0xc3, 0x4c, 0x89, 0xc0, 0xc3,
    ];
    check(&alternative, &clear, 9);
    // A join that conditionally clears R9 can still hand it on. Preserve
    // the call even if another summary would miss the helper's uses.
    let joined = [
        0x48, 0x83, 0xec, 0x28, 0x48, 0x85, 0xc9, 0x74, 3, 0x45, 0x33, 0xc9, 0x8b, 0xd1, 0x44,
        0x8b, 0xc1, 0xe8, 0x4a, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0xc3,
    ];
    check(&joined, &[0x4c, 0x89, 0xc8, 0xc3], 9);
    check(&joined, &[0xff, 0xe0], 9);
    check(&joined, &[0x0f, 1, 0xfa, 0xc3], 9);
    check(
        &joined,
        &[0xe8, 4, 0, 0, 0, 0x4c, 0x89, 0xc8, 0xc3, 0xc3],
        9,
    );
}

#[test]
fn pe_zeroed_arguments_preserve_floating_and_stack_positions_at_the_call() {
    use crate::decompile::{callees, calls::CalleeSource, pipeline, profile};
    use crate::strings::fixtures;

    let root = fixtures::Scratch::new("pe-other");
    for leaf in [
        // movd eax,xmm1; xor r9d,r9d; ret
        &[0x66, 0x0f, 0x7e, 0xc8, 0x45, 0x33, 0xc9, 0xc3][..],
        // The fifth argument, a load crossing into it, and one beyond
        // the stack summary's slot mask.
        &[0x48, 0x8b, 0x44, 0x24, 0x28, 0x45, 0x33, 0xc9, 0xc3],
        &[0x48, 0x8b, 0x44, 0x24, 0x24, 0x45, 0x33, 0xc9, 0xc3],
        &[
            0x48, 0x8b, 0x84, 0x24, 0x30, 0x01, 0, 0, 0x45, 0x33, 0xc9, 0xc3,
        ],
    ] {
        let mut text = [0xcc; 0x50];
        text[..14].copy_from_slice(&[
            0x48, 0x83, 0xec, 0x28, 0xe8, 0x17, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0xc3,
        ]);
        text[0x20..0x20 + leaf.len()].copy_from_slice(leaf);
        let path = fixtures::write(&root.0, &fixtures::pe64_sections(&text, &[0; 16]));
        let snapshot = crate::store::snapshot_input(&path, &root.0, 4096).unwrap();
        let image = Image::open(&snapshot.path).unwrap();
        let names = callees::for_binary(&root.0, &snapshot.binary_id, Some(&image));
        let graph =
            crate::analysis::analyze_function(&image, image.info.entry.unwrap(), LIMITS).unwrap();
        let call = |profile| {
            let text = pipeline::run_with(
                &graph,
                &pipeline::Context::for_profile(profile),
                names.as_ref(),
            )
            .decompilation
            .text();
            let line = text
                .lines()
                .find(|line| line.contains("sub_140001020("))
                .unwrap();
            assert!(line.contains("r9)"), "{leaf:x?} {text}");
            line.to_owned()
        };
        assert_eq!(
            call(profile::current()),
            call(profile::before_pe_zeroed_arguments())
        );
        let _new = pe_zeroed_arguments(true);
        assert_eq!(
            names.closed_argument_reads(0x1_4000_1020, CallConvention::MicrosoftX64),
            Some(8)
        );
    }
}

#[test]
fn a_variadic_prologue_saving_every_register_is_not_a_read_of_each() {
    // The System V variadic prologue: the register save area receives
    // RSI, RDX, RCX, R8 and R9, and AL (the vector register count) is
    // tested. The fixed parameter RDI is used as a pointer.
    let mut effects = vec![compare(read("rax"), constant(0))];
    for (slot, root) in ["rsi", "rdx", "rcx", "r8", "r9"].iter().enumerate() {
        effects.push(store(based("rsp", -0xa8 + 8 * slot as i64), read(root)));
    }
    effects.push(write("rax", load(based("rdi", 0))));
    effects.push(ret());
    let ir = program(effects.clone());
    assert_eq!(reads(&ir, CallConvention::SysvAmd64).direct, 0b1);
    // Without the AL test the stores are reads like any other.
    effects.remove(0);
    let ir = program(effects);
    assert_eq!(reads(&ir, CallConvention::SysvAmd64).direct, 0b11_1111);
}

#[test]
fn a_spill_of_an_argument_register_is_a_read() {
    // mov [rsp+8], rcx: the home-space spill MSVC writes for a parameter.
    let ir = program(vec![store(based("rsp", 8), read("rcx")), ret()]);
    assert_eq!(reads(&ir, CallConvention::MicrosoftX64).direct, 0b0001);
}

#[test]
fn registers_handed_unchanged_to_a_call_are_forwarded_not_read() {
    // RDX is set for the call; RCX, R8 and R9 still hold their entry
    // values when the call to 0x9000 reads its arguments.
    let ir = program(vec![
        write("rdx", constant(2)),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let found = reads(&ir, CallConvention::MicrosoftX64);
    assert_eq!(found.direct, 0);
    assert_eq!(found.forwarded, vec![(0x9000, 0b1101)]);
    // Only what the destination reads of them counts: R8 and R9 here.
    assert_eq!(found.resolve(|_| Some(0b1110)), 0b1100);
    // A destination without an answer contributes nothing.
    assert_eq!(found.resolve(|_| None), 0);
    // A call under another convention hands nothing on.
    let found = reads(&ir, CallConvention::SysvAmd64);
    assert!(found.forwarded.is_empty());
}

#[test]
fn registers_in_place_at_a_jump_out_are_forwarded() {
    // rcx += 8, then a jump to 0x5000, which is not part of the body: RDX,
    // R8 and R9 reach it as they came, RCX does not (and was read).
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rcx", add(read("rcx"), constant(8))),
            Effect::Branch {
                target: crate::ir::ControlTarget::Direct { address: 0x5000 },
                condition: None,
            },
        ],
    )]);
    // The jump (instruction 1) is one the graph names as a jump to a
    // function start.
    let found = jump_reads(&ir, CallConvention::MicrosoftX64, &[1]);
    assert_eq!(found.direct, 0b0001);
    assert_eq!(found.forwarded, vec![(0x5000, 0b1110)]);
    // An exit the graph does not name (a traversal cut short) continues
    // in the same function: nothing is handed on there.
    let found = reads(&ir, CallConvention::MicrosoftX64);
    assert_eq!(found.direct, 0b0001);
    assert!(found.forwarded.is_empty());
}

#[test]
fn forwarding_is_followed_through_chains_without_looping() {
    let body = |direct: u32, forwarded: Vec<(u64, u32)>| BodyReads {
        direct,
        forwarded,
        exact: false,
        ..BodyReads::default()
    };
    // A hands RCX and RDX to B; B reads RDX and hands RCX back to A. Only
    // RDX is read anywhere on the chain.
    let table = |address: u64| match address {
        0xa => Some(body(0, vec![(0xb, 0b11)])),
        0xb => Some(body(0b10, vec![(0xa, 0b01)])),
        _ => None,
    };
    assert_eq!(resolve_reads(0xa, table), Some(0b10));
    assert_eq!(resolve_reads(0xb, table), Some(0b10));
    assert_eq!(resolve_reads(0xc, table), None);
    // F0 -> F1 -> F2 -> F3 -> F4 forward RCX, and only F4 reads it: four
    // steps are past the depth, three are not.
    let chain = |reader: u64| {
        move |address: u64| {
            (address <= 4).then(|| {
                if address == reader {
                    body(1, Vec::new())
                } else {
                    body(0, vec![(address + 1, 1)])
                }
            })
        }
    };
    assert_eq!(MAX_DEPTH, 3);
    assert_eq!(resolve_reads(0, chain(4)), Some(0));
    assert_eq!(resolve_reads(0, chain(3)), Some(1));
}

#[test]
fn a_register_never_named_is_not_handed_on_after_an_unmodeled_instruction() {
    // An unmodeled instruction, then a jump to the function at 0x5000.
    // The body names no argument register; without the instruction all
    // four Microsoft x64 registers reach the jump as they came, after it
    // none is known to.
    let jump = |first: Vec<Effect>| {
        let mut effects = first;
        effects.push(Effect::Branch {
            target: crate::ir::ControlTarget::Direct { address: 0x5000 },
            condition: None,
        });
        let jump = effects.len() as u64 - 1;
        jump_reads(
            &function(vec![block(0, &[], effects)]),
            CallConvention::MicrosoftX64,
            &[jump],
        )
    };
    assert_eq!(jump(Vec::new()).forwarded, vec![(0x5000, 0b1111)]);
    let found = jump(vec![Effect::Opaque {
        reason: "not modeled".to_owned(),
    }]);
    assert_eq!(found, BodyReads::default());
}

#[test]
fn one_answer_looks_at_a_bounded_number_of_bodies() {
    // Function 0 hands RCX to the functions 1 to 200, and only `reader`
    // reads it. One answer looks at no more than MAX_BODIES bodies (64:
    // function 0 and the destinations 1 to 63, in order).
    fn body(
        reader: u64,
        asked: &std::cell::Cell<usize>,
    ) -> impl FnMut(u64) -> Option<BodyReads> + '_ {
        move |address: u64| {
            asked.set(asked.get() + 1);
            Some(if address == 0 {
                BodyReads {
                    direct: 0,
                    forwarded: (1..=200).map(|destination| (destination, 1)).collect(),
                    exact: false,
                    ..BodyReads::default()
                }
            } else {
                BodyReads {
                    direct: u32::from(address == reader),
                    forwarded: Vec::new(),
                    exact: false,
                    ..BodyReads::default()
                }
            })
        }
    }
    assert_eq!(MAX_BODIES, 64);
    let asked = std::cell::Cell::new(0);
    assert_eq!(resolve_reads(0, body(63, &asked)), Some(1));
    assert_eq!(asked.get(), 64);
    let asked = std::cell::Cell::new(0);
    assert_eq!(resolve_reads(0, body(64, &asked)), Some(0));
    assert_eq!(asked.get(), 64);
    let asked = std::cell::Cell::new(0);
    assert_eq!(resolve_reads(0, body(200, &asked)), Some(0));
    assert_eq!(asked.get(), 64);
}

#[test]
fn a_body_read_while_the_capture_failed_is_not_remembered() {
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicU64, Ordering};

    // An x86-64 ELF whose one segment maps `mov rax, rdi; ret` at 0x1000
    // (read, execute): under System V the function reads its first argument.
    let code = [0x48_u8, 0x89, 0xf8, 0xc3];
    let mut bytes = vec![0_u8; 0x100 + code.len()];
    bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    bytes[16..18].copy_from_slice(&2_u16.to_le_bytes());
    bytes[18..20].copy_from_slice(&62_u16.to_le_bytes());
    bytes[24..32].copy_from_slice(&0x1000_u64.to_le_bytes());
    bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
    bytes[54..56].copy_from_slice(&56_u16.to_le_bytes());
    bytes[56..58].copy_from_slice(&1_u16.to_le_bytes());
    bytes[64..68].copy_from_slice(&1_u32.to_le_bytes());
    bytes[68..72].copy_from_slice(&5_u32.to_le_bytes());
    bytes[72..80].copy_from_slice(&0x100_u64.to_le_bytes());
    bytes[80..88].copy_from_slice(&0x1000_u64.to_le_bytes());
    bytes[96..104].copy_from_slice(&(code.len() as u64).to_le_bytes());
    bytes[104..112].copy_from_slice(&(code.len() as u64).to_le_bytes());
    bytes[0x100..].copy_from_slice(&code);
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "zword-callee-reads-{}-{}.elf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, &bytes).unwrap();
    let pages = crate::image::input::PagedSnapshot::capture(
        std::fs::File::open(&path).unwrap(),
        bytes.len() as u64,
        &format!("{:x}", Sha256::digest(&bytes)),
        16,
    )
    .unwrap();
    let handle = Image::open_paged_snapshot(&path, std::sync::Arc::clone(&pages)).unwrap();
    let _ = std::fs::remove_file(&path);

    let mut reads = StoredReads::new(PathBuf::from("unused"), "unused".to_owned());
    reads.use_owned_snapshot(handle.owned_snapshot().expect("a verified capture"));
    let convention = CallConvention::SysvAmd64;
    let key = (0x1000_u64, std::mem::discriminant(&convention));
    let remembered = |reads: &StoredReads| reads.bodies.lock().unwrap().contains_key(&key);
    // The reader's own handle opens while the capture reads well.
    assert!(reads.image().is_some());
    assert_eq!(handle.capture_failure(), None);

    // The function's bytes cannot be read: there is no answer, the capture
    // is marked, and "no answer" is not what later callers are told.
    pages.forget_resident_pages();
    pages.inject_read_failures(usize::MAX);
    assert!(reads.body(0x1000, convention).is_none());
    assert_eq!(reads.argument_reads(0x1000, convention), None);
    let cause = handle.capture_failure().expect("the capture is marked");
    assert!(cause.contains("injected page read failure"), "{cause}");
    assert!(!remembered(&reads));

    // Reads work again: the body is analyzed and answered, and still not
    // remembered for a capture that failed once.
    pages.inject_read_failures(0);
    assert!(reads.body(0x1000, convention).is_some());
    assert!(reads.argument_reads(0x1000, convention).is_some());
    assert!(!remembered(&reads));
}

#[test]
fn arm32_tail_evidence_matches_the_v134_fallback_with_or_without_user_entries() {
    use crate::annotations::{Source, tools::Writer};
    use crate::arm32::ArmMode;
    use crate::function_definitions::{self, Requested};
    use crate::function_index::{self, Stored};
    use crate::onecall::Session;
    use crate::strings::{fixtures, import_fixture};

    let bytes = include_bytes!("../../tests/fixtures/arm32_modes/cortex-a-branches.elf");
    let scratch = fixtures::Scratch::new("arm32-tail-index");
    let root = &scratch.0;
    let id = import_fixture(root, bytes);
    let open = || {
        Ok((
            crate::store::open_snapshot(root, &id)?,
            crate::lookup::open_image_in_store(root, &id)?,
        ))
    };
    let (snapshot, opened) = open().unwrap();
    let crate::lookup::OpenedImage::Image(image) = opened else {
        panic!("expected a native ELF image");
    };
    assert!(matches!(
        function_index::load(root, &id).unwrap(),
        Stored::Absent
    ));
    let read = || StoredReads::new(root.clone(), id.clone());
    let fallback = read().read_arm32_tail_entries().unwrap();
    assert!(fallback.contains(&(0x10074, ArmMode::Arm)));
    assert!(fallback.contains(&(0x10094, ArmMode::Thumb)));
    assert!(!fallback.iter().any(|(address, _)| *address == 0x1008c));

    let cached = function_index::build(root, &id, &snapshot, &image).unwrap();
    assert!(cached.is_arm32_tail_evidence_index());
    assert_eq!(read().read_arm32_tail_entries().unwrap(), fallback);

    let session = Session::new(root, &id, &open);
    function_definitions::define(
        &session,
        &[Requested {
            address: "0x1008c".to_owned(),
            name: Some("unrelated_user_entry".to_owned()),
        }],
        false,
        &Writer {
            by: Source::User,
            ..Default::default()
        },
    )
    .unwrap();
    let with_user = function_index::build(root, &id, &snapshot, &image).unwrap();
    assert!(with_user.header.user_definitions.is_some());
    assert!(with_user.at_entry(0x1008c).is_some());
    assert!(!with_user.is_arm32_tail_evidence_index());
    assert_eq!(read().read_arm32_tail_entries().unwrap(), fallback);

    let reads = read();
    let token = super::super::cancel::CancelToken::new();
    token.cancel();
    assert!(!super::super::cancel::scoped(Some(token.id()), || {
        reads.discovered_arm32_tail_entry(0x10094, ArmMode::Thumb)
    }));
    assert!(reads.arm32_tail_entries.lock().unwrap().is_none());
    assert!(reads.discovered_arm32_tail_entry(0x10094, ArmMode::Thumb));
}

#[test]
fn arm32_tail_evidence_is_never_cached_after_a_failed_capture_read() {
    use crate::arm32::ArmMode;
    use crate::strings::fixtures;
    use sha2::{Digest, Sha256};

    let bytes = include_bytes!("../../tests/fixtures/arm32_modes/cortex-a-branches.elf");
    let scratch = fixtures::Scratch::new("arm32-tail-capture");
    let path = scratch.0.join("input.elf");
    std::fs::write(&path, bytes).unwrap();
    let pages = crate::image::input::PagedSnapshot::capture(
        std::fs::File::open(&path).unwrap(),
        bytes.len() as u64,
        &format!("{:x}", Sha256::digest(bytes)),
        16,
    )
    .unwrap();
    let handle = Image::open_paged_snapshot(&path, Arc::clone(&pages)).unwrap();
    let mut reads = StoredReads::new(scratch.0.clone(), "unused".to_owned());
    reads.use_owned_snapshot(handle.owned_snapshot().unwrap());
    assert!(reads.image().is_some());
    pages.forget_resident_pages();
    pages.inject_read_failures(usize::MAX);
    assert!(!reads.discovered_arm32_tail_entry(0x10094, ArmMode::Thumb));
    assert!(handle.capture_failure().is_some());
    assert!(reads.arm32_tail_entries.lock().unwrap().is_none());
}

/// An exact empty answer needs every body on the way to be exact: one
/// that only hands its registers on to a function reading none of them
/// reads none; an inexact body anywhere leaves no exact answer.
#[test]
fn exact_reads_follow_only_exact_bodies() {
    let body = |direct: u32, forwarded: Vec<(u64, u32)>, exact: bool| BodyReads {
        direct,
        forwarded,
        exact,
        ..BodyReads::default()
    };
    let table = |inexact: u64| {
        move |address: u64| {
            Some(match address {
                // Hands r1 and r2 to 2 and r0 to 3.
                1 => body(0, vec![(2, 0b0110), (3, 0b0001)], inexact != 1),
                // Reads nothing and hands r1 back to 1 (a cycle).
                2 => body(0, vec![(1, 0b0010)], inexact != 2),
                3 => body(0, Vec::new(), inexact != 3),
                _ => return None,
            })
        }
    };
    assert_eq!(resolve_exact_reads(1, table(0)), Some(0));
    for inexact in [1, 2, 3] {
        assert_eq!(resolve_exact_reads(1, table(inexact)), None, "{inexact}");
    }
    // A read anywhere on the chain is in the answer.
    let reads_r2 = |address: u64| {
        Some(match address {
            1 => body(0, vec![(2, 0b0110)], true),
            _ => body(0b0100, Vec::new(), true),
        })
    };
    assert_eq!(resolve_exact_reads(1, reads_r2), Some(0b0100));
    // A destination without an answer leaves none.
    let missing = |address: u64| (address == 1).then(|| body(0, vec![(9, 1)], true));
    assert_eq!(resolve_exact_reads(1, missing), None);
}

/// A reader keeps one answer of a function once for every profile it
/// answers under, and answers each profile as a map by entry and profile
/// would: the first answer a profile gets is kept, a profile without one
/// has none, and a profile past the bits is kept by its id.
#[test]
fn signatures_keep_one_answer_for_the_profiles_it_answers() {
    let signature = |name: &str| {
        Some(Arc::new(BodySignature {
            name: name.to_owned(),
            params: Vec::new(),
            returns: BodyReturn::Void,
        }))
    };
    let mut signatures = Signatures::default();
    let (a, b, c) = (signature("a"), signature("b"), None);
    // One answer under profiles 10 and 11 (bits 1 and 2), and one under a
    // profile past the bits.
    signatures.insert(
        0x1000,
        &[(10, Some(1 << 1)), (11, Some(1 << 2)), (99, None)],
        &a,
    );
    assert_eq!(signatures.by_entry[&0x1000].len(), 1);
    for (profile, bit) in [(10, Some(1 << 1)), (11, Some(1 << 2)), (99, None)] {
        let held = signatures.get(0x1000, profile, bit).unwrap();
        assert!(Arc::ptr_eq(held.as_ref().unwrap(), a.as_ref().unwrap()));
    }
    // A profile with no answer has none, at this entry or another.
    assert!(signatures.get(0x1000, 12, Some(1 << 3)).is_none());
    assert!(signatures.get(0x2000, 10, Some(1 << 1)).is_none());
    // The first answer a profile got is kept; a new profile takes the new
    // answer, and the same answer again joins the record that holds it.
    signatures.insert(0x1000, &[(10, Some(1 << 1)), (12, Some(1 << 3))], &b);
    let held = signatures.get(0x1000, 10, Some(1 << 1)).unwrap();
    assert!(Arc::ptr_eq(held.as_ref().unwrap(), a.as_ref().unwrap()));
    let held = signatures.get(0x1000, 12, Some(1 << 3)).unwrap();
    assert!(Arc::ptr_eq(held.as_ref().unwrap(), b.as_ref().unwrap()));
    signatures.insert(0x1000, &[(13, Some(1 << 4))], &a);
    assert_eq!(signatures.by_entry[&0x1000].len(), 2);
    // "No signature" is an answer too, kept once.
    signatures.insert(0x3000, &[(10, Some(1 << 1))], &c);
    signatures.insert(0x3000, &[(11, Some(1 << 2))], &c);
    assert_eq!(signatures.by_entry[&0x3000].len(), 1);
    assert_eq!(signatures.get(0x3000, 11, Some(1 << 2)), Some(&None));
    assert_eq!(signatures.len(), 3);
}

/// A reader keeps the answers read under a sweep plan's analyzer apart from
/// those of one-function commands (`Current`): a process that ran both, or
/// sweeps of plans with different analyzers, never hands one's answer to
/// the other. A plan that analyzes under `Current` shares the commands'.
#[test]
fn signatures_read_under_a_plans_analyzer_are_kept_apart() {
    use crate::analysis::AnalysisProfile;
    let latest = super::super::profile::current().id;
    let before = super::super::profile::before_current_signature_reads().id;
    assert_eq!(signature_partition(latest), None);
    {
        let _plan = plan_analysis(AnalysisProfile::PreShiftedDispatch);
        let shifted = signature_partition(latest);
        assert!(shifted.is_some());
        // Profiles before the layer read with the pinned analyzer anyway.
        assert_eq!(signature_partition(before), None);
        {
            let _other = plan_analysis(AnalysisProfile::PrePeTolerantDirectory);
            assert!(signature_partition(latest).is_some());
            assert_ne!(signature_partition(latest), shifted);
        }
        assert_eq!(signature_partition(latest), shifted);
        let _current = plan_analysis(AnalysisProfile::Current);
        assert_eq!(signature_partition(latest), None);
    }
    assert_eq!(signature_partition(latest), None);
}

/// A Thumb callee whose body holds a coprocessor word, and its caller.
///
/// `distance` of the Cortex-M fixture (0x08000040, called by the reset
/// handler as `distance(sink, 5)`) is replaced by
///
/// ```text
/// nop
/// mcr p0, #0, r0, c5, c6, #0    @ ee05 0016
/// bx  lr
/// ```
///
/// which reads R0 and writes no core register. The lift before the Thumb
/// coprocessor layer (bit 85) reads the word as a shifted-register
/// operation that writes R0 from registers that are no arguments (the
/// function prints `return 0;`), so the summary says, exactly, that the
/// body reads no argument register, and the caller passes none. Under the layer the word
/// is a coprocessor transfer the summary does not model: there is no exact
/// answer and the caller keeps the registers it sets.
#[test]
fn a_thumb_coprocessor_callee_is_summarized_under_the_layer_its_caller_has() {
    use crate::decompile::calls::CalleeSource;
    use crate::decompile::pipeline::{GraphSideInfo, build_options, native};
    use crate::decompile::profile;
    use sha2::{Digest, Sha256};

    struct Stored(StoredReads);
    impl CalleeSource for Stored {
        fn argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
            self.0.argument_reads(address, convention)
        }
        fn closed_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
            self.0.closed_argument_reads(address, convention, |_| None)
        }
    }

    let mut bytes = include_bytes!("../../tests/fixtures/arm32_modes/cortex-m.elf").to_vec();
    assert_eq!(
        bytes[0x140..0x148],
        [0x40, 0x1a, 0x48, 0xbf, 0x40, 0x42, 0x70, 0x47]
    );
    bytes[0x140..0x148].copy_from_slice(&[0x00, 0xbf, 0x05, 0xee, 0x16, 0x00, 0x70, 0x47]);
    let scratch = crate::strings::fixtures::Scratch::new("thumb-coprocessor-callee");
    let path = scratch.0.join("callee.elf");
    std::fs::write(&path, &bytes).unwrap();
    let pages = crate::image::input::PagedSnapshot::capture(
        std::fs::File::open(&path).unwrap(),
        bytes.len() as u64,
        &format!("{:x}", Sha256::digest(&bytes)),
        16,
    )
    .unwrap();
    let image = Image::open_paged_snapshot(&path, pages).unwrap();
    const CALLER: u64 = 0x0800_0010;
    const CALLEE: u64 = 0x0800_0040;
    let convention = CallConvention::Aapcs32;

    // The shared summary keeps both lifts: the earlier one's answer, which
    // is wrong, and the one under the layer.
    let summary = analyze(&image, CALLEE, convention).unwrap();
    assert_eq!((summary.direct, summary.exact), (0, true));
    let layered = summary.thumb_coprocessors.as_deref().unwrap();
    assert_eq!((layered.direct, layered.exact), (0, false));
    assert_eq!(layered.thumb_coprocessors, None);
    // A body without such a word has one answer.
    let scale = analyze(&image, 0x0800_0038, convention).unwrap();
    assert_eq!((scale.direct, scale.exact), (1, true));
    assert_eq!(scale.thumb_coprocessors, None);

    let mut reads = StoredReads::new(scratch.0.clone(), "unused".to_owned());
    reads.use_owned_snapshot(image.owned_snapshot().expect("a verified capture"));
    let callees = Stored(reads);
    let text = |entry: u64, dispatcher: &'static profile::SemanticProfile| {
        let graph = crate::analysis::analyze_function_with_profile(
            &image,
            entry,
            LIMITS,
            crate::analysis::AnalysisProfile::Current,
            None,
        )
        .unwrap();
        let profile = profile::for_graph(dispatcher, &graph);
        assert_eq!(
            profile.has_thumb_coprocessors(),
            dispatcher.has_thumb_coprocessors()
        );
        let ir = crate::ir::lift_function_for_profile(&graph, profile);
        let side = GraphSideInfo::for_semantics(&graph, profile, &callees);
        let output = native(ir, side, profile, &build_options(profile), &callees);
        assert_eq!(
            output.decompilation.status,
            crate::decompile::DecompilationStatus::Complete
        );
        output.decompilation.text()
    };
    let before = profile::before_thumb_coprocessors();
    let now = profile::current();

    // Before the layer, both from the one shared cache and in either order:
    // the caller drops the argument the callee reads.
    for _ in 0..2 {
        let old = text(CALLER, before);
        assert!(old.contains("g_20000000 = sub_8000040();"), "{old}");
        let new = text(CALLER, now);
        assert!(
            new.contains("g_20000000 = sub_8000040(g_20000000, 5) /* arguments inferred */;"),
            "{new}"
        );
        // The other callee, which has no such word, is answered alike.
        for text in [&old, &new] {
            assert!(
                text.contains("g_20000000 = sub_8000038(g_20000000) /* arguments inferred */;"),
                "{text}"
            );
        }
    }
    // The scope ends with the decompilation that opened it.
    assert_eq!(callees.0.argument_reads(CALLEE, convention), Some(0));
    {
        let _layer = thumb_coprocessor_reads(true);
        assert_eq!(callees.0.argument_reads(CALLEE, convention), None);
        assert_eq!(callees.0.argument_reads(0x0800_0038, convention), Some(1));
        assert_eq!(
            callees
                .0
                .closed_argument_reads(CALLEE, convention, |_| None),
            None
        );
        {
            let _earlier = thumb_coprocessor_reads(false);
            assert_eq!(callees.0.argument_reads(CALLEE, convention), Some(0));
        }
        assert_eq!(callees.0.argument_reads(CALLEE, convention), None);
    }
    assert_eq!(callees.0.argument_reads(CALLEE, convention), Some(0));
    assert_eq!(
        callees
            .0
            .closed_argument_reads(CALLEE, convention, |_| None),
        Some(0)
    );

    // What the callee prints on its own, under each.
    let old = text(CALLEE, before);
    assert!(
        old.contains("uint32_t sub_8000040() {\n    return 0;"),
        "{old}"
    );
    let new = text(CALLEE, now);
    assert!(new.contains("__arm_mcr(0, 0, arm_r0, 5, 6, 0);"), "{new}");

    // The callee evidence a plan records is named apart under the layer.
    assert_ne!(
        crate::decompile::callees::source_digest_for_profile(now.id),
        crate::decompile::callees::source_digest_for_profile(before.id)
    );
}

#[test]
fn a_register_handed_on_as_another_argument_is_read_when_the_callee_reads_that_one() {
    // A (`TFree(p)`) hands its first register to B as B's second; B reads
    // its second. A reads its first; a register B ignores is not read.
    let table = |address: u64| match address {
        0xa => Some(BodyReads {
            direct: 0,
            forwarded: Vec::new(),
            moved: vec![(0xb, 0b001, 0b010), (0xb, 0b100, 0b001)],
            whole: false,
            ..BodyReads::default()
        }),
        0xb => Some(BodyReads {
            direct: 0b010,
            ..BodyReads::default()
        }),
        _ => None,
    };
    assert_eq!(resolve_reads(0xa, table), Some(0b001));
}

/// A 32-bit little-endian R5900/EABI64 executable whose code (`words` at
/// 0x100100 and on) is one PT_LOAD.
fn r5900_image(name: &str, words: &[(u64, &[u32])]) -> crate::image::Image {
    let mut elf = vec![0_u8; 0x800];
    let put16 = |b: &mut [u8], o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    let put32 = |b: &mut [u8], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    elf[0..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
    put16(&mut elf, 16, 2);
    put16(&mut elf, 18, 8);
    put32(&mut elf, 20, 1);
    put32(&mut elf, 24, 0x100100);
    put32(&mut elf, 28, 52);
    put32(&mut elf, 36, 0x2092_4001);
    put16(&mut elf, 40, 52);
    put16(&mut elf, 42, 32);
    put16(&mut elf, 44, 1);
    for (at, value) in [(52, 1), (56, 0x100), (60, 0x100100), (64, 0x100100)] {
        put32(&mut elf, at, value);
    }
    for (at, value) in [(68, 0x700), (72, 0x700), (76, 7), (80, 0x10)] {
        put32(&mut elf, at, value);
    }
    for (address, code) in words {
        for (index, word) in code.iter().enumerate() {
            put32(&mut elf, (address - 0x100000) as usize + 4 * index, *word);
        }
    }
    let path = std::env::temp_dir().join(format!("zword-{name}-{}.elf", std::process::id()));
    std::fs::write(&path, &elf).unwrap();
    let image = crate::image::Image::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    image
}

#[test]
fn r5900_reads_follow_the_halves_read_and_skip_a_variadic_save_area() {
    let image = r5900_image(
        "r5900-callee-reads",
        &[
            // `a1 = a0->next; if (a1) a1 = a1->next; a0->first = a1;`:
            // both writes of `$a1` set its low half, which is all `sw` reads.
            (
                0x100100,
                &[
                    0x8c85_0004, // lw $a1, 4($a0)
                    0x10a0_0002, // beq $a1, $zero, 0x100110
                    0x0000_0000, // nop
                    0x8ca5_0008, // lw $a1, 8($a1)
                    0x03e0_0008, // jr $ra
                    0xac85_0000, // sw $a1, 0($a0)
                ],
            ),
            // `int f(const char *format, ...)`: the prologue saves `$a1` to
            // `$t3` for `va_arg`.
            (
                0x100200,
                &[
                    0x27bd_ffc0, // addiu $sp, $sp, -64
                    0xffa5_0008, // sd $a1, 8($sp)
                    0xffa6_0010, // sd $a2, 16($sp)
                    0xffa7_0018, // sd $a3, 24($sp)
                    0xffa8_0020, // sd $t0, 32($sp)
                    0xffa9_0028, // sd $t1, 40($sp)
                    0xffaa_0030, // sd $t2, 48($sp)
                    0xffab_0038, // sd $t3, 56($sp)
                    0x8c82_0000, // lw $v0, 0($a0)
                    0x03e0_0008, // jr $ra
                    0x27bd_0040, // addiu $sp, $sp, 64
                ],
            ),
            // A spill of `$a1` alone is still a read of it.
            (
                0x100300,
                &[
                    0x27bd_fff0, // addiu $sp, $sp, -16
                    0xffa5_0000, // sd $a1, 0($sp)
                    0x03e0_0008, // jr $ra
                    0x27bd_0010, // addiu $sp, $sp, 16
                ],
            ),
        ],
    );
    let convention = CallConvention::R5900Eabi64;
    let found = analyze(&image, 0x100100, convention).expect("reads");
    assert_eq!(found.direct, 0b1);
    assert!(found.whole);
    let found = analyze(&image, 0x100200, convention).expect("reads");
    assert_eq!(found.direct, 0b1);
    assert!(found.whole);
    let found = analyze(&image, 0x100300, convention).expect("reads");
    assert_eq!(found.direct, 0b10);
}

#[test]
fn an_r5900_callee_takes_nothing_when_nothing_it_hands_on_is_read() {
    let image = r5900_image(
        "r5900-reads-nothing",
        &[
            // `return a0->x;`
            (0x100100, &[0x03e0_0008, 0x8c82_0000]),
            // `return g;`
            (
                0x100200,
                &[
                    0x3c02_0010, // lui $v0, 0x10
                    0x03e0_0008, // jr $ra
                    0x8c42_0700, // lw $v0, 0x700($v0)
                ],
            ),
            // Wrappers that call each with every register as it came.
            (
                0x100300,
                &[
                    0x27bd_fff0, // addiu $sp, $sp, -16
                    0xffbf_0000, // sd $ra, 0($sp)
                    0x0c04_0080, // jal 0x100200
                    0x0000_0000, // nop
                    0xdfbf_0000, // ld $ra, 0($sp)
                    0x03e0_0008, // jr $ra
                    0x27bd_0010, // addiu $sp, $sp, 16
                ],
            ),
            (
                0x100400,
                &[
                    0x27bd_fff0, // addiu $sp, $sp, -16
                    0xffbf_0000, // sd $ra, 0($sp)
                    0x0c04_0040, // jal 0x100100
                    0x0000_0000, // nop
                    0xdfbf_0000, // ld $ra, 0($sp)
                    0x03e0_0008, // jr $ra
                    0x27bd_0010, // addiu $sp, $sp, 16
                ],
            ),
        ],
    );
    let convention = CallConvention::R5900Eabi64;
    let nothing = |entry: u64| reads_nothing(entry, |address| analyze(&image, address, convention));
    assert!(nothing(0x100200));
    assert!(nothing(0x100300));
    assert!(!nothing(0x100100));
    assert!(!nothing(0x100400));
}

#[test]
fn with_adjacent_reads_a_register_handed_on_past_a_gap_is_not_read() {
    // 1 reads a0 and hands a1 to t3 on to 2, which reads t1: the register
    // 1 left as it came is not its sixth argument. 3 reads a0 and hands a1
    // on to 4, which reads it.
    let bodies = |address: u64| {
        Some(match address {
            1 => BodyReads {
                direct: 0b1,
                forwarded: vec![(2, 0b1111_1110)],
                ..BodyReads::default()
            },
            2 => BodyReads {
                direct: 0b10_0000,
                ..BodyReads::default()
            },
            3 => BodyReads {
                direct: 0b1,
                forwarded: vec![(4, 0b1111_1110)],
                ..BodyReads::default()
            },
            4 => BodyReads {
                direct: 0b10,
                ..BodyReads::default()
            },
            _ => return None,
        })
    };
    assert_eq!(resolve_reads(1, bodies), Some(0b10_0001));
    assert_eq!(resolve_reads_with(1, true, bodies), Some(0b1));
    assert_eq!(resolve_reads_with(3, true, bodies), Some(0b11));
}
