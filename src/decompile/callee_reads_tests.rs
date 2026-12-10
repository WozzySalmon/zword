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
        moved: Vec::new(),
        whole: false,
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
                    moved: Vec::new(),
                    whole: false,
                }
            } else {
                BodyReads {
                    direct: u32::from(address == reader),
                    forwarded: Vec::new(),
                    moved: Vec::new(),
                    whole: false,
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
fn a_register_handed_on_as_another_argument_is_read_when_the_callee_reads_that_one() {
    // A (`TFree(p)`) hands its first register to B as B's second; B reads
    // its second. A reads its first; a register B ignores is not read.
    let table = |address: u64| match address {
        0xa => Some(BodyReads {
            direct: 0,
            forwarded: Vec::new(),
            moved: vec![(0xb, 0b001, 0b010), (0xb, 0b100, 0b001)],
            whole: false,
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
