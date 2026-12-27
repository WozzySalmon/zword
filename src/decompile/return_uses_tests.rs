//! Tests of the return-types layer: the caller index on hand-assembled
//! x86-64 bytes, and the layer's change to synthetic functions.

use std::sync::Arc;

use super::*;
use crate::decompile::calls::{Callee, CalleeSource, Prototype};
use crate::decompile::emit::tests::{check_citations, side};
use crate::decompile::pipeline::{self, Output};
use crate::decompile::profile;
use crate::decompile::ssa_build::tests::{
    absolute, constant, instruction, memory, read, straight_line, write,
};
use crate::ir::{CallConvention, ControlTarget, Effect, LiftStatus};

/// The function the tests ask about, at `base + 0x100`: `ret`.
const CALLEE: u64 = 0x100;

/// Executable bytes from `base`: a `call` of `base + CALLEE` at `base`
/// followed by `after`, the callee's `ret`, and `extra` bytes at offsets
/// from `base`; int3 everywhere else.
fn code(base: u64, after: &[u8], extra: &[(u64, &[u8])]) -> Vec<(u64, Vec<u8>)> {
    let mut bytes = vec![0xcc_u8; 0x200];
    // call rel32: the displacement from the call's end (base + 5).
    let displacement = (CALLEE as i64 - 5) as i32;
    bytes[0] = 0xe8;
    bytes[1..5].copy_from_slice(&displacement.to_le_bytes());
    bytes[5..5 + after.len()].copy_from_slice(after);
    bytes[CALLEE as usize] = 0xc3;
    for (offset, extra) in extra {
        let offset = *offset as usize;
        bytes[offset..offset + extra.len()].copy_from_slice(extra);
    }
    vec![(base, bytes)]
}

/// The unread-result answer for `base + CALLEE` of an ELF image at a
/// position-independent base.
fn answer(after: &[u8], extra: &[(u64, &[u8])]) -> Option<UnreadResult> {
    CallerIndex::scan(code(0x1000, after, extra), &[], None, 0).unread_result(0x1000 + CALLEE)
}

/// A `call` at `from` of `to`, as bytes.
fn call(from: u64, to: u64) -> [u8; 5] {
    let displacement = (to as i64 - (from as i64 + 5)) as i32;
    let mut bytes = [0xe8, 0, 0, 0, 0];
    bytes[1..].copy_from_slice(&displacement.to_le_bytes());
    bytes
}

#[test]
fn a_caller_that_overwrites_the_result_leaves_it_unread() {
    // call f; xor eax, eax; ret
    let unread = answer(&[0x31, 0xc0, 0xc3], &[]).expect("unread");
    assert_eq!(unread.calls, [0x1000]);
    assert!(unread.jumps.is_empty());
    // XMM0 may still hold what the callee left at the caller's return.
    assert!(unread.float_handed_on);
    // call f; mov eax, 1; ret
    assert!(answer(&[0xb8, 1, 0, 0, 0, 0xc3], &[]).is_some());
    // call f; nop dword [rax]; xor eax, eax; ret: a nop reads nothing.
    assert!(answer(&[0x0f, 0x1f, 0x00, 0x31, 0xc0, 0xc3], &[]).is_some());
    // call f; L: jmp L: no path reads.
    let looping = answer(&[0xeb, 0xfe], &[]).expect("unread");
    assert!(!looping.float_handed_on);
}

#[test]
fn any_read_of_a_result_register_is_a_use() {
    // call f; mov rbx, rax
    assert_eq!(answer(&[0x48, 0x89, 0xc3, 0xc3], &[]), None);
    // call f; test al, al: a part of RAX.
    assert_eq!(answer(&[0x84, 0xc0, 0xc3], &[]), None);
    // call f; mov rcx, rdx: the high half of a 128-bit result.
    assert_eq!(answer(&[0x48, 0x89, 0xd1, 0x31, 0xc0, 0xc3], &[]), None);
    // call f; movaps xmm1, xmm0: a floating-point result.
    assert_eq!(answer(&[0x0f, 0x28, 0xc8, 0x31, 0xc0, 0xc3], &[]), None);
    // call f; ret: the caller hands the result on.
    assert_eq!(answer(&[0xc3], &[]), None);
    // call f; syscall: the system call number is in RAX.
    assert_eq!(answer(&[0x0f, 0x05], &[]), None);
    // call f; jmp rcx: where it goes is not known.
    assert_eq!(answer(&[0xff, 0xe1], &[]), None);
    // call f; cmove eax, ecx; ret: a conditional move may keep RAX.
    assert_eq!(answer(&[0x0f, 0x44, 0xc1, 0xc3], &[]), None);
}

#[test]
fn every_path_after_the_call_is_followed() {
    // call f; test ecx, ecx; je +3; mov rbx, rax; xor eax, eax; ret
    assert_eq!(
        answer(
            &[0x85, 0xc9, 0x74, 0x03, 0x48, 0x89, 0xc3, 0x31, 0xc0, 0xc3],
            &[]
        ),
        None
    );
    // The branch skips the read instead: the fallthrough still reads.
    assert_eq!(
        answer(
            &[0x85, 0xc9, 0x75, 0x03, 0x48, 0x89, 0xc3, 0x31, 0xc0, 0xc3],
            &[]
        ),
        None
    );
    // Both arms overwrite RAX first.
    assert!(answer(&[0x85, 0xc9, 0x74, 0x02, 0x31, 0xc0, 0x31, 0xc0, 0xc3], &[]).is_some());
}

#[test]
fn a_callee_that_keeps_rax_hands_the_result_on() {
    // call f; call g; ret, where g overwrites RAX: the caller returns g's.
    let overwrite: &[u8] = &[0xb8, 1, 0, 0, 0, 0xc3];
    let after = call(0x1005, 0x1180);
    let mut caller = after.to_vec();
    caller.push(0xc3);
    assert!(answer(&caller, &[(0x180, overwrite)]).is_some());
    // g = `cmp rcx, 0; ret` keeps RAX (`__security_check_cookie`): the
    // caller returns f's result.
    let keep: &[u8] = &[0x48, 0x83, 0xf9, 0x00, 0xc3];
    assert_eq!(answer(&caller, &[(0x180, keep)]), None);
    // g = `mov [rcx], rax; ...`: g reads it.
    let read_it: &[u8] = &[0x48, 0x89, 0x01, 0x31, 0xc0, 0xc3];
    assert_eq!(answer(&caller, &[(0x180, read_it)]), None);
    // A call through a pointer overwrites it under the convention.
    let mut through = vec![0xff, 0x15, 0, 0, 0, 0];
    through.push(0xc3);
    assert!(answer(&through, &[]).is_some());
}

#[test]
fn data_scanned_in_pieces_takes_what_it_takes_whole() {
    let base = 0x1_4000_0000_u64;
    let code = vec![(base + 0x1000, vec![0xcc_u8; 0x200])];
    let ranges = code_ranges(&code);
    let executable = |address: u64| ranges.iter().any(|range| range.contains(&address));
    // Pointers and relative addresses into the code at shifting offsets,
    // ending with a word of four bytes.
    let mut bytes = Vec::new();
    for step in 0..40_u64 {
        bytes.extend_from_slice(&(base + 0x1000 + step * 8).to_le_bytes());
        bytes.extend_from_slice(&(0x1000 + step as u32 * 4).to_le_bytes());
        bytes.extend(std::iter::repeat_n(0, step as usize % 3));
    }
    bytes.extend_from_slice(&0x1010_u32.to_le_bytes());
    let start = base + 0x3000;
    let layout = PeLayout {
        image_base: base,
        exception_directory: Some(start + 0x10..start + 0x20),
    };
    // Every word of the segment, held whole.
    let mut whole = Vec::new();
    let mut offset = 0;
    while offset + 4 <= bytes.len() {
        let address = start + offset as u64;
        if let Some(value) = bytes.get(offset..offset + 8) {
            let value = u64::from_le_bytes(value.try_into().unwrap());
            if executable(value) {
                whole.push(value);
            }
        }
        if !(start + 0x10..start + 0x20).contains(&address) {
            let rva = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            if executable(base + u64::from(rva)) {
                whole.push(base + u64::from(rva));
            }
        }
        offset += 4;
    }
    assert!(whole.len() > 10);
    for piece in [1, 3, 4, 5, 7, 8, 13, 64, bytes.len()] {
        let mut taken = Vec::new();
        let mut words = DataWords::new(start, Some(&layout));
        for chunk in bytes.chunks(piece) {
            words.feed(chunk, &executable, &mut taken);
        }
        words.finish(&executable, &mut taken);
        assert_eq!(taken, whole, "pieces of {piece} bytes");
    }
}

#[test]
fn code_more_than_4_gib_apart_keeps_its_rows_whole() {
    let far = 0x2_0000_1000_u64;
    let mut segments = code(far, &[0x31, 0xc0, 0xc3], &[]);
    segments.insert(0, (0x1000, vec![0xcc_u8; 0x100]));
    let index = CallerIndex::scan(segments, &[], None, 0);
    assert!(matches!(index.calls, Sites::Wide(_)));
    let unread = index.unread_result(far + CALLEE).expect("unread");
    assert_eq!(unread.calls, [far]);
    assert!(index.is_direct_target(far + CALLEE) && !index.is_direct_target(far + 1));
    // Within 4 GiB the rows are offsets, with the same answers.
    let near = CallerIndex::scan(code(far, &[0x31, 0xc0, 0xc3], &[]), &[], None, 0);
    assert!(matches!(near.calls, Sites::Narrow { .. }));
    assert_eq!(near.unread_result(far + CALLEE), Some(unread));
}

#[test]
fn a_row_outside_its_code_keeps_every_row_whole() {
    let mut sites = Sites::for_code(0x1000, 0x2000);
    sites.push(0x1800, 0x1010);
    sites.push(0x1100, 0x1020);
    // Below the code's lowest address: no offset holds it.
    sites.push(0x1800, 0x10);
    sites.finish();
    assert!(matches!(sites, Sites::Wide(_)));
    let rows: Vec<(u64, u64)> = sites.all().iter().collect();
    assert_eq!(rows, [(0x1100, 0x1020), (0x1800, 0x10), (0x1800, 0x1010)]);
    let to: Vec<(u64, u64)> = sites.targeting(0x1800).iter().collect();
    assert_eq!(to, [(0x1800, 0x10), (0x1800, 0x1010)]);
}

#[test]
fn a_function_whose_address_may_be_taken_has_no_answer() {
    // lea rcx, [rip + f] at 0x1010.
    let displacement = (CALLEE as i64 - 0x17) as i32;
    let mut lea = vec![0x48, 0x8d, 0x0d];
    lea.extend_from_slice(&displacement.to_le_bytes());
    assert_eq!(answer(&[0x31, 0xc0, 0xc3], &[(0x10, &lea)]), None);
    // movabs rcx, f
    let mut movabs = vec![0x48, 0xb9];
    movabs.extend_from_slice(&(0x1000 + CALLEE).to_le_bytes());
    assert_eq!(answer(&[0x31, 0xc0, 0xc3], &[(0x10, &movabs)]), None);
    // A pointer in the data.
    let data = vec![(0x3000, (0x1000 + CALLEE).to_le_bytes().to_vec())];
    let index = CallerIndex::scan(code(0x1000, &[0x31, 0xc0, 0xc3], &[]), &data, None, 0);
    assert_eq!(index.unread_result(0x1000 + CALLEE), None);
}

#[test]
fn a_32_bit_immediate_takes_an_address_only_at_a_fixed_low_base() {
    // mov edi, f at a fixed base below 4 GiB.
    let base = 0x40_1000;
    let mut mov = vec![0xbf];
    mov.extend_from_slice(&((base + CALLEE) as u32).to_le_bytes());
    let fixed = CallerIndex::scan(
        code(base, &[0x31, 0xc0, 0xc3], &[(0x10, &mov)]),
        &[],
        None,
        0x40_0000,
    );
    assert_eq!(fixed.unread_result(base + CALLEE), None);
    // The same bytes in a position-independent image are a small number.
    let mut small = vec![0xbf];
    small.extend_from_slice(&((0x1000 + CALLEE) as u32).to_le_bytes());
    assert!(answer(&[0x31, 0xc0, 0xc3], &[(0x10, &small)]).is_some());
}

#[test]
fn a_pe_relative_address_takes_it_outside_the_exception_directory() {
    let base = 0x1_4000_0000_u64;
    let rva = (0x1000 + CALLEE) as u32;
    let layout = |directory: Option<std::ops::Range<u64>>| PeLayout {
        image_base: base,
        exception_directory: directory,
    };
    let data = vec![(base + 0x3000, rva.to_le_bytes().to_vec())];
    let code = || code(base + 0x1000, &[0x31, 0xc0, 0xc3], &[]);
    let entry = base + 0x1000 + CALLEE;
    // An export, an unwind handler, an exception table: unknown callers.
    let index = CallerIndex::scan(code(), &data, Some(&layout(None)), base);
    assert_eq!(index.unread_result(entry), None);
    // A row of the exception directory names the function's extent.
    let pdata = Some(base + 0x3000..base + 0x300c);
    let index = CallerIndex::scan(code(), &data, Some(&layout(pdata)), base);
    assert_eq!(
        index.unread_result(entry).map(|unread| unread.calls),
        Some(vec![base + 0x1000])
    );
}

#[test]
fn jumps_to_the_entry_are_listed() {
    // jmp f at 0x1040 (rel32) and jmp short f at 0x10f0.
    let jump = {
        let displacement = (CALLEE as i64 - 0x45) as i32;
        let mut bytes = vec![0xe9];
        bytes.extend_from_slice(&displacement.to_le_bytes());
        bytes
    };
    let short: &[u8] = &[0xeb, (CALLEE as i64 - 0xf2) as u8];
    let unread = answer(&[0x31, 0xc0, 0xc3], &[(0x40, &jump), (0xf0, short)]).expect("unread");
    assert_eq!(unread.jumps, [0x1040, 0x10f0]);
    // A function nothing calls has no answer.
    let index = CallerIndex::scan(code(0x1000, &[0x31, 0xc0, 0xc3], &[]), &[], None, 0);
    assert_eq!(index.unread_result(0x1180), None);
}

#[test]
fn too_many_call_sites_give_no_answer() {
    let mut bytes = vec![0xcc_u8; 0x1000];
    let target = 0xf00_u64;
    bytes[target as usize] = 0xc3;
    for site in 0..=MAX_CALL_SITES as u64 {
        let at = site * 8;
        bytes[at as usize..at as usize + 5].copy_from_slice(&call(at, target));
        bytes[at as usize + 5..at as usize + 8].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    }
    let index = CallerIndex::scan(vec![(0, bytes.clone())], &[], None, 0);
    assert_eq!(index.unread_result(target), None);
    // One site fewer is answered.
    bytes[(MAX_CALL_SITES * 8)..(MAX_CALL_SITES * 8 + 5)].copy_from_slice(&[0xcc; 5]);
    let index = CallerIndex::scan(vec![(0, bytes)], &[], None, 0);
    assert_eq!(
        index.unread_result(target).map(|unread| unread.calls.len()),
        Some(MAX_CALL_SITES)
    );
}

#[test]
fn floating_point_result_registers_are_recognised() {
    let writes = |bytes: &[u8]| bytes_write_float(0x1000, bytes);
    // movaps xmm0, xmm1; cvtsi2sd xmm0, eax; vxorps ymm0, ymm0, ymm0; fldz
    assert!(writes(&[0x0f, 0x28, 0xc1]));
    assert!(writes(&[0xf2, 0x0f, 0x2a, 0xc0]));
    assert!(writes(&[0xc5, 0xfc, 0x57, 0xc0]));
    assert!(writes(&[0xd9, 0xee]));
    // movaps xmm1, xmm0 only reads it; mov eax, 1 is an integer.
    assert!(!writes(&[0x0f, 0x28, 0xc8]));
    assert!(!writes(&[0xb8, 1, 0, 0, 0]));
    // Bytes that do not decode count.
    assert!(writes(&[0x0f, 0xff]));
}

// The layer's change to a function (`forget_unread_result`).

/// A name source that answers the unread-result question, and documents
/// the function's own prototype when asked to.
struct Callers {
    unread: Option<UnreadResult>,
    documented: bool,
}

impl CalleeSource for Callers {
    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        if !self.documented || !matches!(callee, Callee::Address(_)) {
            return None;
        }
        let family = crate::decompile::protos::Family::for_format("elf")?;
        let found = crate::decompile::protos::lookup(family, None, "strlen")?;
        crate::decompile::callees::convert(found.prototype, "elf", "x86_64")
    }

    fn unread_result(&self, _address: u64) -> Option<Arc<UnreadResult>> {
        self.unread.clone().map(Arc::new)
    }
}

fn decompile(
    ir: &FunctionIr,
    source: &Callers,
    profile: &'static profile::SemanticProfile,
) -> Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    pipeline::native(
        ir.clone(),
        Some(side("elf", "x86_64")),
        profile,
        &options,
        source,
    )
}

/// `rax = 0x4000; [0x6000] = rax; return`: what RAX holds at the return is
/// the last store's value.
fn leftover() -> FunctionIr {
    straight_line(vec![
        instruction(
            0x1000,
            LiftStatus::Exact,
            vec![write("rax", constant(0x4000))],
        ),
        instruction(
            0x1001,
            LiftStatus::Exact,
            vec![Effect::Write {
                destination: memory(absolute(0x6000), 64),
                value: read("rax"),
                zero_extend_upper: false,
            }],
        ),
        instruction(
            0x1002,
            LiftStatus::Exact,
            vec![Effect::Return { stack_pop_bytes: 0 }],
        ),
    ])
}

fn unread(calls: &[u64], jumps: &[u64]) -> Option<UnreadResult> {
    Some(UnreadResult {
        calls: calls.to_vec(),
        jumps: jumps.to_vec(),
        float_handed_on: false,
        reached_calls: Default::default(),
        vector: None,
        handed_on: Vec::new(),
        leftover: None,
    })
}

#[test]
fn a_result_no_caller_reads_is_no_result() {
    let ir = leftover();
    let source = Callers {
        unread: unread(&[0x5000, 0x5100], &[]),
        documented: false,
    };
    let before = decompile(&ir, &source, profile::before_return_types());
    let after = decompile(&ir, &source, profile::current());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    check_citations("unread result", &after);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("return 0x4000;"), "{old}");
    assert!(!old.contains("void sub_"), "{old}");
    assert!(text.contains("void sub_"), "{text}");
    assert!(!text.contains("return 0x4000"), "{text}");
    // The text says the value was dropped, with its evidence, on the
    // `// assumes:` line.
    assert!(
        text.contains(
            "the return value is not shown: every call in the image (2 sites) overwrites the \
             result registers before reading them"
        ),
        "{text}"
    );
    // The store stays.
    assert!(text.contains("0x4000"), "{text}");
    let returns = after
        .decompilation
        .library_types
        .as_ref()
        .and_then(|types| types.returns.as_ref())
        .expect("void reported");
    assert_eq!(returns.ty, "void");
    assert_eq!(returns.source, "callers");
    assert_eq!(returns.via, ["0x5000", "0x5100"]);
    assert_eq!(
        after.decompilation.library_types.as_ref().unwrap().basis,
        "inferred"
    );
}

#[test]
fn without_an_answer_the_result_stays() {
    let ir = leftover();
    let before = decompile(
        &ir,
        &Callers {
            unread: None,
            documented: false,
        },
        profile::before_return_types(),
    );
    for source in [
        // No caller evidence.
        Callers {
            unread: None,
            documented: false,
        },
        // A documented prototype of the function itself.
        Callers {
            unread: unread(&[0x5000], &[]),
            documented: true,
        },
        // A jump to the entry from code that is not the function's own:
        // that code's caller may read the result.
        Callers {
            unread: unread(&[0x5000], &[0x9000]),
            documented: false,
        },
    ] {
        let after = decompile(&ir, &source, profile::current());
        let text = after.decompilation.text();
        if !source.documented {
            assert_eq!(text, before.decompilation.text());
        }
        assert!(text.contains("return 0x4000;"), "{text}");
    }
    // A jump from the function's own code (a loop back to its entry) is
    // no other way in.
    let own = decompile(
        &ir,
        &Callers {
            unread: unread(&[0x5000], &[0x1001]),
            documented: false,
        },
        profile::current(),
    );
    assert!(own.decompilation.text().contains("void sub_"));
}

#[test]
fn a_callee_result_no_caller_reads_leaves_the_call_as_a_statement() {
    // `return sub_7000();` under the layers before.
    let ir = straight_line(vec![
        instruction(
            0x1000,
            LiftStatus::Partial,
            vec![Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x7000 },
                convention: CallConvention::SysvAmd64,
                link_address: None,
                go_evidence: None,
            }],
        ),
        instruction(
            0x1001,
            LiftStatus::Exact,
            vec![Effect::Return { stack_pop_bytes: 0 }],
        ),
    ]);
    let source = Callers {
        unread: unread(&[0x5000], &[]),
        documented: false,
    };
    let before = decompile(&ir, &source, profile::before_return_types());
    let after = decompile(&ir, &source, profile::current());
    check_citations("unread callee result", &after);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("return sub_7000("), "{old}");
    assert!(text.contains("void sub_"), "{text}");
    assert!(text.contains("sub_7000("), "{text}");
    assert!(!text.contains("return sub_7000("), "{text}");
}

#[test]
fn a_float_a_caller_may_hand_on_keeps_the_result() {
    // The synthetic instructions are `nop`s: they write no floating-point
    // register, so a caller's return hands nothing of theirs on.
    let ir = leftover();
    let mut answer = unread(&[0x5000], &[]).unwrap();
    answer.float_handed_on = true;
    let source = Callers {
        unread: Some(answer.clone()),
        documented: false,
    };
    let after = decompile(&ir, &source, profile::current());
    assert!(after.decompilation.text().contains("void sub_"));
    // An instruction writing XMM0 could be making a floating-point result
    // such a caller returns: the layer leaves the function alone.
    let mut floating = leftover();
    floating.blocks[0].instructions[0].bytes = "0f28c1".into();
    let after = decompile(&floating, &source, profile::current());
    assert!(after.decompilation.text().contains("return 0x4000;"));
    // Without a caller that could, it does not matter.
    answer.float_handed_on = false;
    let source = Callers {
        unread: Some(answer),
        documented: false,
    };
    let after = decompile(&floating, &source, profile::current());
    assert!(after.decompilation.text().contains("void sub_"));
}

#[test]
fn the_return_types_layer_is_bit_36_over_array_types() {
    let before = profile::before_return_types();
    let now = profile::before_use_types();
    assert_eq!(now, profile::with_return_types(before));
    assert_eq!(profile::before_mba_add(), profile::with_use_types(now));
    assert_eq!(
        profile::before_pair_results(),
        profile::with_mba_add(profile::with_use_types(now))
    );
    assert_eq!(
        profile::before_valid_c(),
        profile::with_pair_results(profile::with_mba_add(profile::with_use_types(now)))
    );
    assert_eq!(
        profile::before_source_structure(),
        profile::with_valid_c(profile::with_pair_results(profile::with_mba_add(
            profile::with_use_types(now)
        )))
    );
    assert_eq!(
        profile::before_source_returns(),
        profile::with_source_structure(profile::with_valid_c(profile::with_pair_results(
            profile::with_mba_add(profile::with_use_types(now))
        )))
    );
    assert_eq!(
        profile::before_unoptimized_switches(),
        profile::with_source_returns(profile::with_source_structure(profile::with_valid_c(
            profile::with_pair_results(profile::with_mba_add(profile::with_use_types(now)))
        )))
    );
    assert_eq!(
        profile::before_mba_carry_add(),
        profile::with_unoptimized_switches(profile::with_source_returns(
            profile::with_source_structure(profile::with_valid_c(profile::with_pair_results(
                profile::with_mba_add(profile::with_use_types(now))
            )))
        ))
    );
    assert_eq!(
        profile::before_loads_read_once(),
        profile::with_mba_carry_add(profile::before_mba_carry_add())
    );
    assert_eq!(
        profile::before_explicit_operands(),
        profile::with_loads_read_once(profile::before_loads_read_once())
    );
    assert_eq!(
        profile::before_called_starts(),
        profile::with_explicit_operands(profile::before_explicit_operands())
    );
    assert_eq!(
        profile::before_entry_spill_types(),
        profile::with_called_starts(profile::before_called_starts())
    );
    assert_eq!(
        profile::before_source_expressions(),
        profile::with_entry_spill_types(profile::before_entry_spill_types())
    );
    assert_eq!(
        profile::before_unwind_parts(),
        profile::with_source_expressions(profile::before_source_expressions())
    );
    assert_eq!(
        profile::before_call_boundaries(),
        profile::with_unwind_parts(profile::before_unwind_parts())
    );
    assert_eq!(
        profile::before_current_signature_reads(),
        profile::with_call_boundaries(profile::before_call_boundaries())
    );
    assert_eq!(
        profile::before_floats_and_saves(),
        profile::with_current_signature_reads(profile::before_current_signature_reads())
    );
    assert_eq!(
        profile::before_source_conditions(),
        profile::with_floats_and_saves(profile::before_floats_and_saves())
    );
    assert_eq!(
        profile::before_same_callee_answers(),
        profile::with_source_conditions(profile::before_source_conditions())
    );
    // The same-answers layer (bit 56) applies over it.
    assert_eq!(
        profile::before_arm32_tail_entries(),
        profile::with_same_callee_answers(profile::before_same_callee_answers())
    );
    assert_eq!(now.id, before.id | (1 << 36));
    assert!(now.has_return_types() && !before.has_return_types());
    assert!(now.has_array_types() && now.has_callee_types());
    assert_eq!(profile::without_return_types(now), before);
    assert_eq!(profile::profile(now.id), Some(now));
    // The callee sources take the layer's own digest.
    assert_ne!(
        crate::decompile::callees::source_digest_for_profile(now.id),
        crate::decompile::callees::source_digest_for_profile(before.id)
    );
}

/// The stripped Cortex-M3 fixture's vector table names `reset_handler`
/// (`0x08000011`) and `spin_handler` twice; nothing in the code calls or
/// jumps to either, so neither result is read: exception return restores
/// R0. `scale`, which the reset handler calls, has no such answer.
#[test]
fn cortex_m_vector_only_handlers_have_unread_results() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/arm32_modes/cortex-m.elf");
    let image = crate::image::Image::open(&path).expect("open the fixture");
    let index = CallerIndex::build(&image).expect("a Cortex-M handler index");
    let reset = index.unread_result(0x0800_0010).expect("reset_handler");
    assert_eq!(reset.vector, Some(0x0800_0004));
    assert!(reset.calls.is_empty() && reset.jumps.is_empty());
    assert_eq!(index.unread_result(0x0800_0038), None);
    assert_eq!(index.unread_result(0x0800_0048), None);
}

/// `f` at the base calls the callee and returns at once, handing on what it
/// left in RAX; `h` at base + 0x20 calls `f` and overwrites RAX. Under the
/// source-structure layer the callee's result is unread through `f`, which
/// the unwind table's ranges name; without the ranges, or with the return
/// outside `f`, it is read.
#[test]
fn a_caller_that_hands_the_result_to_callers_that_ignore_it_does_not_read_it() {
    let extra: &[(u64, &[u8])] = &[(0x20, &call(0x1020, 0x1000)), (0x25, &[0x31, 0xc0, 0xc3])];
    let functions = vec![(0x1000, 0x1006), (0x1020, 0x1028), (0x1100, 0x1101)];
    let mut index = CallerIndex::scan(code(0x1000, &[0xc3], extra), &[], None, 0);
    let callee = 0x1000 + CALLEE;
    // The return-types layer's own answer: `f` hands the result on.
    assert_eq!(index.unread_result(callee), None);
    // Without the unwind table the caller is not known.
    assert_eq!(index.unread_result_handed_on(callee), None);
    index.set_functions(functions.clone());
    let unread = index.unread_result_handed_on(callee).expect("unread");
    assert_eq!(unread.calls, [0x1000]);
    assert_eq!(unread.handed_on, [0x1000]);
    assert!(unread.handed_on_clause().contains("0x1000"));
    // `f`'s own result is unread as before, and the plain answer about
    // the callee is unchanged.
    assert!(index.unread_result(0x1000).is_some());
    assert_eq!(index.unread_result(callee), None);
    // A return outside the function the call lies in is no evidence.
    index.set_functions(vec![(0x1000, 0x1005), (0x1020, 0x1028), (0x1100, 0x1101)]);
    assert_eq!(index.unread_result_handed_on(callee), None);
    // Overlapping rows leave no table.
    index.set_functions(vec![(0x1000, 0x1030), (0x1020, 0x1028), (0x1100, 0x1101)]);
    assert_eq!(index.unread_result_handed_on(callee), None);
    // A caller of `f` that hands its result on too, with no caller of its
    // own: read.
    let extra: &[(u64, &[u8])] = &[(0x20, &call(0x1020, 0x1000)), (0x25, &[0xc3])];
    let mut index = CallerIndex::scan(code(0x1000, &[0xc3], extra), &[], None, 0);
    index.set_functions(functions);
    assert_eq!(index.unread_result_handed_on(callee), None);
}

#[test]
fn callees_rank_before_their_callers() {
    let entries = [0x1000, 0x2000, 0x3000, 0x4000];
    // 0x1000 calls 0x3000, which jumps to 0x2000; 0x4000 calls itself, and
    // a call reaches 0x5000, which is no candidate.
    let calls = [(0x3000, 0x1015), (0x4000, 0x4015), (0x5000, 0x1025)];
    let jumps = [(0x2000, 0x3010)];
    let order = CallOrder::new(&entries, &calls, &jumps);
    assert!(order.rank(1) < order.rank(2) && order.rank(2) < order.rank(0));
    let mut ranks: Vec<u32> = (0..4).map(|index| order.rank(index)).collect();
    ranks.sort_unstable();
    assert_eq!(ranks, [0, 1, 2, 3]);
    // Each candidate with a caller awaits it until the caller starts.
    assert!(order.awaits_caller(1) && order.awaits_caller(2));
    assert!(!order.awaits_caller(0) && !order.awaits_caller(3));
    // A candidate no other candidate calls is never settled by its callers.
    assert!(!order.callers_started(0) && !order.callers_started(3));
    order.start(0);
    assert!(order.awaits_caller(1) && !order.awaits_caller(2));
    assert!(order.callers_started(2) && !order.callers_started(1));
    order.start(2);
    assert!(!order.awaits_caller(1));
    assert!(order.callers_started(1));
}

#[test]
fn call_order_keeps_original_indices_for_unsorted_and_duplicate_entries() {
    let entries = [0x3000, 0x1000, 0x2000, 0x1000];
    let calls = [(0x3000, 0x1015), (0x2000, 0x3015)];
    let order = CallOrder::new(&entries, &calls, &[]);
    assert!(order.rank(2) < order.rank(0) && order.rank(0) < order.rank(3));
    assert!(order.awaits_caller(0) && order.awaits_caller(2));
    assert!(!order.awaits_caller(1) && !order.awaits_caller(3));
    // Of the duplicate entries, the later candidate owns the first call.
    order.start(1);
    assert!(order.awaits_caller(0));
    order.start(3);
    assert!(order.callers_started(0));
    order.start(0);
    assert!(order.callers_started(2));
}

#[test]
fn caller_indices_retain_the_full_index_across_the_narrow_boundary() {
    let last_narrow = u32::from(u16::MAX);
    let first_wide = last_narrow + 1;
    let mut narrow = super::Callers::new(first_wide as usize, 1);
    let mut wide = super::Callers::new(first_wide as usize + 1, 1);
    assert!(matches!(&narrow, super::Callers::Narrow(_)));
    assert!(matches!(&wide, super::Callers::Wide(_)));
    narrow.set(0, last_narrow);
    wide.set(0, first_wide);
    assert!(narrow.any(0..1, |caller| caller as u32 == last_narrow));
    assert!(wide.any(0..1, |caller| caller as u32 == first_wide));
}

/// The rows of some sites, as `(target, address)`.
fn site_rows(sites: &Sites) -> Vec<(u64, u64)> {
    sites.all().iter().collect()
}

/// A segment scanned in pieces of any size, each kept back by the span of
/// an instruction until the next arrives, gives the rows and addresses of
/// the segment scanned whole: opcodes that straddle a piece's end too.
#[test]
fn a_segment_scanned_in_pieces_gives_the_whole_scan() {
    let base = 0x40_0000_u64;
    // Bytes rich in the opcodes the scan reads, with displacements that
    // mostly stay in the segment.
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut bytes = Vec::new();
    while bytes.len() < 6000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let pick = [
            0xe8, 0xe9, 0xeb, 0x74, 0x0f, 0x8d, 0x48, 0xb8, 0x05, 0x00, 0x10, 0x40,
        ];
        let byte = pick[(state % pick.len() as u64) as usize];
        bytes.push(byte);
        let near = (state >> 16) as u8;
        match (byte, state % 3) {
            // A call or jump, or a `lea` of an address, a little further on.
            (0xe8 | 0xe9, 0) => bytes.extend_from_slice(&[near, 0, 0, 0]),
            (0x8d, 0) => bytes.extend_from_slice(&[0x05, near, 0, 0, 0]),
            (0x0f, 0) => bytes.extend_from_slice(&[0x84, near, 0, 0, 0]),
            // `movabs` of an address in the segment.
            (0x48, 0) => {
                bytes.push(0xb8);
                bytes.extend_from_slice(&(base + u64::from(near)).to_le_bytes());
            }
            _ => {}
        }
    }
    let ranges = vec![base..base + bytes.len() as u64];
    let mut whole = CodeScan::new(ranges.clone(), base);
    whole.piece(&bytes, base, bytes.len());
    let whole = whole.into_index(Code::default());
    assert!(!site_rows(&whole.calls).is_empty() && whole.tail_jump_rows().next().is_some());
    assert!(!whole.taken.is_empty());
    for size in [1, 2, 3, 9, 10, 11, 64, 1000, 6000, 10_000] {
        let mut scan = CodeScan::new(ranges.clone(), base);
        let (mut pending, mut at) = (Vec::new(), base);
        let mut read = 0;
        while read < bytes.len() {
            let end = (read + size).min(bytes.len());
            scan.stream(&mut pending, &mut at, &bytes[read..end], end == bytes.len());
            read = end;
        }
        assert!(pending.is_empty());
        let pieces = scan.into_index(Code::default());
        assert_eq!(site_rows(&pieces.calls), site_rows(&whole.calls), "{size}");
        assert_eq!(site_rows(&pieces.jumps), site_rows(&whole.jumps), "{size}");
        assert_eq!(
            pieces.tail_jump_rows().collect::<Vec<_>>(),
            whole.tail_jump_rows().collect::<Vec<_>>(),
            "{size}"
        );
        assert_eq!(pieces.taken, whole.taken, "{size}");
    }
    // The tail jumps are the jumps whose opcode is `jmp rel32`.
    let tails: Vec<(u64, u64)> = site_rows(&whole.jumps)
        .into_iter()
        .filter(|&(_, jump)| bytes[(jump - base) as usize] == 0xe9)
        .collect();
    assert_eq!(whole.tail_jump_rows().collect::<Vec<_>>(), tails);
}

/// An index of an image read from a paged verified capture keeps no copy
/// of the code and answers every question as the index that holds it does;
/// its windows are the held bytes at every address of the code.
#[test]
fn an_index_of_a_paged_capture_answers_as_one_holding_the_code() {
    use sha2::{Digest, Sha256};
    for name in ["hier-gcc-O2", "hier-mingw-O2.exe"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/classes")
            .join(name);
        let held = CallerIndex::build(&Image::open(&path).unwrap()).expect("an index");
        assert!(matches!(held.code, Code::Held(_)));
        let bytes = std::fs::read(&path).unwrap();
        let pages = crate::image::input::PagedSnapshot::capture(
            std::fs::File::open(&path).unwrap(),
            bytes.len() as u64,
            &format!("{:x}", Sha256::digest(&bytes)),
            2,
        )
        .unwrap();
        let image = Image::open_paged_snapshot(&path, pages).unwrap();
        let paged = CallerIndex::build(&image).expect("an index");
        let Code::Paged(code) = &paged.code else {
            panic!("{name}: the paged index holds its code");
        };
        assert!(!code.segments.is_empty());
        assert_eq!(site_rows(&paged.calls), site_rows(&held.calls), "{name}");
        assert_eq!(site_rows(&paged.jumps), site_rows(&held.jumps), "{name}");
        assert_eq!(
            paged.tail_jump_rows().collect::<Vec<_>>(),
            held.tail_jump_rows().collect::<Vec<_>>(),
            "{name}"
        );
        assert_eq!(paged.taken, held.taken, "{name}");
        assert_eq!(paged.functions, held.functions, "{name}");
        let Code::Held(segments) = &held.code else {
            unreachable!()
        };
        for (start, segment) in segments {
            for address in *start..=*start + segment.len() as u64 {
                assert_eq!(paged.code.window(address), held.code.window(address));
                assert_eq!(paged.code.contains(address), held.code.contains(address));
            }
        }
        let mut entries: Vec<u64> = site_rows(&held.calls)
            .into_iter()
            .chain(site_rows(&held.jumps))
            .map(|(target, _)| target)
            .collect();
        entries.sort_unstable();
        entries.dedup();
        assert!(entries.len() > 10, "{name}");
        for &entry in &entries {
            assert_eq!(paged.unread_result(entry), held.unread_result(entry));
            assert_eq!(
                paged.unread_result_handed_on(entry),
                held.unread_result_handed_on(entry)
            );
            assert_eq!(paged.second_result(entry), held.second_result(entry));
            assert_eq!(paged.is_direct_target(entry), held.is_direct_target(entry));
        }
        let (paged_order, held_order) = (paged.call_order(&entries), held.call_order(&entries));
        for index in 0..entries.len() {
            assert_eq!(paged_order.rank(index), held_order.rank(index));
        }
        assert_eq!(image.capture_failure(), None);
    }
}

/// An AArch64 `bl` or `b` (`call`) at `at` to `target`.
fn a64_branch(at: u64, target: u64, call: bool) -> [u8; 4] {
    let imm26 = ((target as i64 - at as i64) / 4) as u32 & 0x03ff_ffff;
    let opcode = if call { 0x9400_0000 } else { 0x1400_0000 };
    (opcode | imm26).to_le_bytes()
}

#[test]
fn aarch64_call_order_tracks_calls_and_jumps_between_candidates() {
    const BASE: u64 = 0x1_0000;
    const OUTSIDE: u64 = BASE + 0x10_0000;
    // 0x0: `bl 0x100`; 0x4: `b 0x200` (a tail jump); 0x8: `bl` outside
    // the code; 0x100 and 0x200: `ret`; 0x204: `b 0x100` from the third.
    let mut bytes = vec![0_u8; 0x300];
    let mut put = |offset: u64, word: [u8; 4]| {
        bytes[offset as usize..offset as usize + 4].copy_from_slice(&word);
    };
    put(0x0, a64_branch(BASE, BASE + 0x100, true));
    put(0x4, a64_branch(BASE + 4, BASE + 0x200, false));
    put(0x8, a64_branch(BASE + 8, OUTSIDE, true));
    put(0x100, 0xd65f_03c0_u32.to_le_bytes());
    put(0x200, 0xd65f_03c0_u32.to_le_bytes());
    put(0x204, a64_branch(BASE + 0x204, BASE + 0x100, false));
    let entries = [BASE, BASE + 0x100, BASE + 0x200, OUTSIDE];
    let extents = [BASE..BASE + bytes.len() as u64];
    let order = CallOrder::from_aarch64_code(&entries, &extents, |at, buffer| {
        let offset = (at - BASE) as usize;
        let size = buffer.len().min(bytes.len() - offset);
        buffer[..size].copy_from_slice(&bytes[offset..offset + size]);
        Some(size)
    })
    .expect("an order");
    assert!(order.rank(1) < order.rank(0) && order.rank(2) < order.rank(0));
    assert!(!order.awaits_caller(0) && !order.awaits_caller(3));
    // The `bl` belongs to the first function; the `b` at 0x204 to the third.
    assert!(order.awaits_caller(1) && order.awaits_caller(2));
    order.start(0);
    assert!(!order.awaits_caller(2) && order.awaits_caller(1));
    order.start(2);
    assert!(!order.awaits_caller(1) && order.callers_started(1));
}

#[test]
fn an_incomplete_aarch64_code_read_leaves_no_call_order() {
    let entries = [0x1000, 0x1040];
    let extents = [0x1000..0x1100];
    let order = CallOrder::from_aarch64_code(&entries, &extents, |at, buffer| {
        if at == entries[0] {
            buffer[..4].copy_from_slice(&a64_branch(at, entries[1], true));
            Some(4)
        } else {
            Some(3)
        }
    });
    assert!(order.is_none());
}

// A result register that reaches a later call (semantic profile bit 91).

/// call f; `between`; call h; xor eax, eax; ret, with h at 0x1180.
fn then_a_call(between: &[u8]) -> Vec<u8> {
    let mut caller = between.to_vec();
    caller.extend(call(0x1005 + between.len() as u64, 0x1180));
    caller.extend([0x31, 0xc0, 0xc3]);
    caller
}

/// h: cvttsd2si eax, xmm0; ret: it reads XMM0, its first argument.
const READS_XMM0: &[u8] = &[0xf2, 0x0f, 0x2c, 0xc0, 0xc3];

#[test]
fn a_float_register_that_reaches_a_call_is_recorded() {
    let h: &[(u64, &[u8])] = &[(0x180, READS_XMM0)];
    // call f; call h; xor eax, eax; ret: XMM0 is as f left it when h, which
    // may take it as its argument, is called. No return hands it on.
    let unread = answer(&then_a_call(&[]), h).expect("unread");
    assert!(unread.reached_calls.float_read);
    assert!(!unread.float_handed_on);
    assert!(unread.reached_calls.float_callees.is_empty());
    // call rcx: a call through a register may take it too.
    let unread = answer(&[0xff, 0xd1, 0x31, 0xc0, 0xc3], &[]).expect("unread");
    assert!(unread.reached_calls.float);
    // call [rip + 0]: an import slot, listed for its prototype to say.
    let unread = answer(&[0xff, 0x15, 0, 0, 0, 0, 0x31, 0xc0, 0xc3], &[]).expect("unread");
    assert!(!unread.reached_calls.float);
    assert_eq!(
        unread.reached_calls.float_callees,
        [ReachedCallee {
            callee: 0x100b,
            slot: true,
            al_zero: false,
        }]
    );
    // h: jmp [rip + 0], an import stub: listed by the stub's address.
    let stub: &[(u64, &[u8])] = &[(0x180, &[0xff, 0x25, 0, 0, 0, 0])];
    let unread = answer(&then_a_call(&[]), stub).expect("unread");
    assert!(!unread.reached_calls.float);
    assert_eq!(
        unread.reached_calls.float_callees,
        [ReachedCallee {
            callee: 0x1180,
            slot: false,
            al_zero: false,
        }]
    );
    // h: mov eax, 1; ret, or h: xorps xmm0, xmm0; xorps xmm1, xmm1; ret:
    // the body returns, or writes both, before reading either.
    for body in [
        &[0xb8, 1, 0, 0, 0, 0xc3][..],
        &[0x0f, 0x57, 0xc0, 0x0f, 0x57, 0xc9, 0xc3][..],
    ] {
        let unread = answer(&then_a_call(&[]), &[(0x180, body)]).expect("unread");
        // (RDX reaches the call too: bit 92's part of the answer.)
        assert!(!unread.reached_calls.float && unread.reached_calls.float_callees.is_empty());
    }
    // h: call g; ret, where g reads XMM0: two levels are followed.
    let mut nested = call(0x1180, 0x11c0).to_vec();
    nested.push(0xc3);
    let unread =
        answer(&then_a_call(&[]), &[(0x180, &nested), (0x1c0, READS_XMM0)]).expect("unread");
    assert!(unread.reached_calls.float_read);
    // h: jmp rcx: a body the walk cannot follow may read it. It is
    // listed: a prototype, where the image has one, may say.
    let unread = answer(&then_a_call(&[]), &[(0x180, &[0xff, 0xe1])]).expect("unread");
    assert!(!unread.reached_calls.float && !unread.reached_calls.float_read);
    assert_eq!(
        unread.reached_calls.float_callees,
        [ReachedCallee {
            callee: 0x1180,
            slot: false,
            al_zero: false,
        }]
    );
    // lea rdi, [rip]; mov eax, 1; call h: the integer registers a variadic
    // call sets do not touch it (`printf("%f\n", f(x))`).
    let unread = answer(
        &then_a_call(&[0x48, 0x8d, 0x3d, 0, 0, 0, 0, 0xb8, 1, 0, 0, 0]),
        h,
    )
    .expect("unread");
    assert!(unread.reached_calls.float_read);
    // xorps xmm0, xmm0; call h: XMM1, the second argument register, is
    // still what f left; this h does not read it, one that does may take
    // it (cvttsd2si eax, xmm1; ret).
    let unread = answer(&then_a_call(&[0x0f, 0x57, 0xc0]), h).expect("unread");
    assert!(!unread.reached_calls.float && unread.reached_calls.float_callees.is_empty());
    let second: &[(u64, &[u8])] = &[(0x180, &[0xf2, 0x0f, 0x2c, 0xc1, 0xc3])];
    let unread = answer(&then_a_call(&[0x0f, 0x57, 0xc0]), second).expect("unread");
    assert!(unread.reached_calls.float_read);
    // xorps xmm0, xmm0; xorps xmm1, xmm1; call h: both are the caller's.
    let unread = answer(&then_a_call(&[0x0f, 0x57, 0xc0, 0x0f, 0x57, 0xc9]), h).expect("unread");
    assert!(!unread.reached_calls.float && !unread.reached_calls.float_read);
    // No call after it: nothing is reached.
    let unread = answer(&[0x31, 0xc0, 0xeb, 0xfe], &[]).expect("unread");
    assert!(!unread.reached_calls.float && !unread.reached_calls.float_read);
    // The answer a profile before bit 91 reads has no such part, and its
    // JSON is the text it was.
    let unread = answer(&then_a_call(&[]), h).map(Arc::new);
    let old = visible_unread_result(unread.clone(), UnreadView::default()).unwrap();
    assert!(old.reached_calls.is_empty());
    assert_eq!(serde_json::to_string(&*old).unwrap(), r#"{"calls":[4096]}"#);
    let view = UnreadView {
        float_calls: true,
        ..UnreadView::default()
    };
    let new = visible_unread_result(unread.clone(), view).unwrap();
    assert!(new.reached_calls.float_read);
    // RDX reaches h as well, which a profile from bit 92 on is told.
    assert!(!new.reached_calls.second);
    let both = UnreadView {
        float_calls: true,
        second_calls: true,
    };
    let newest = visible_unread_result(unread, both).unwrap();
    assert_eq!(
        serde_json::to_string(&*newest).unwrap(),
        r#"{"calls":[4096],"reached_calls":{"float_read":true,"second":true}}"#
    );
    assert_eq!(
        serde_json::to_string(&*new).unwrap(),
        r#"{"calls":[4096],"reached_calls":{"float_read":true}}"#
    );
    assert_eq!(
        serde_json::from_str::<UnreadResult>(r#"{"calls":[4096]}"#).unwrap(),
        *old
    );
}

#[test]
fn what_a_caller_hands_on_reaches_the_calls_of_its_own_callers() {
    // g at 0x1000: call f; ret. Its caller at 0x1020: call g; call h; xor
    // eax, eax; ret: f's XMM0 is still there when h is called.
    let mut above = call(0x1020, 0x1000).to_vec();
    above.extend(call(0x1025, 0x1180));
    above.extend([0x31, 0xc0, 0xc3]);
    let extra: &[(u64, &[u8])] = &[(0x20, &above), (0x180, READS_XMM0)];
    let mut index = CallerIndex::scan(code(0x1000, &[0xc3], extra), &[], None, 0);
    index.set_functions(vec![
        (0x1000, 0x1006),
        (0x1020, 0x102d),
        (0x1100, 0x1101),
        (0x1180, 0x1185),
    ]);
    let unread = index
        .unread_result_handed_on(0x1000 + CALLEE)
        .expect("unread");
    assert_eq!(unread.handed_on, [0x1000]);
    assert!(unread.reached_calls.float_read);
}

/// The callers' evidence of a scanned image, as a callee source gives it:
/// the plain question answers as it did before bit 91. The code at 0x1180
/// is an import stub of the POSIX function named, when one is.
struct Scanned(CallerIndex, Option<&'static str>);

impl Scanned {
    /// The import whose stub is at `address`: the one the test names at
    /// 0x1180, and `int close(int)` at [`CLOSE_STUB`] (where a test puts
    /// a stub).
    fn import_at(&self, address: u64) -> Option<&'static str> {
        match address {
            0x1180 => self.1,
            CLOSE_STUB => Some("close"),
            _ => None,
        }
    }
}

/// Where a test may put an import stub of `int close(int)`.
const CLOSE_STUB: u64 = 0x1140;

impl CalleeSource for Scanned {
    fn name(&self, address: u64) -> Option<String> {
        self.import_at(address).map(|name| name.to_owned())
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        let Callee::Address(address) = *callee else {
            return None;
        };
        let name = self.import_at(address)?;
        let row =
            crate::decompile::protos::lookup_exact(crate::decompile::protos::Family::Posix, name)?;
        Some(Prototype {
            parameters: row.param_count() as u8,
            variadic: row.is_variadic(),
            row: row.row_id().0,
        })
    }

    fn unread_result(&self, address: u64) -> Option<Arc<UnreadResult>> {
        self.unread_result_viewed(address, UnreadView::default())
    }

    fn unread_result_viewed(&self, address: u64, view: UnreadView) -> Option<Arc<UnreadResult>> {
        visible_unread_result(self.0.unread_result(address).map(Arc::new), view)
    }
}

/// The function of `instructions` at `0x1000 + CALLEE` of an image whose
/// code is `code(0x1000, after, extra)`, under `requested`.
fn decompile_callee(
    format: &str,
    instructions: &[&[u8]],
    after: &[u8],
    extra: &[(u64, &[u8])],
    requested: &'static profile::SemanticProfile,
) -> Output {
    decompile_callee_importing(format, instructions, after, extra, None, requested)
}

/// [`decompile_callee`], where the code at 0x1180 is an import stub of
/// `import`.
fn decompile_callee_importing(
    format: &str,
    instructions: &[&[u8]],
    after: &[u8],
    extra: &[(u64, &[u8])],
    import: Option<&'static str>,
    requested: &'static profile::SemanticProfile,
) -> Output {
    decompile_units_importing(
        format,
        &[(instructions, &[])],
        after,
        extra,
        import,
        requested,
    )
}

/// [`decompile_callee_importing`] for a function of several blocks, each
/// with the indexes of its successors.
fn decompile_units_importing(
    format: &str,
    units: &[(&[&[u8]], &[usize])],
    after: &[u8],
    extra: &[(u64, &[u8])],
    import: Option<&'static str>,
    requested: &'static profile::SemanticProfile,
) -> Output {
    let body: Vec<u8> = units
        .iter()
        .flat_map(|(instructions, _)| instructions.concat())
        .collect();
    let mut extra = extra.to_vec();
    extra.push((CALLEE, &body));
    let source = Scanned(
        CallerIndex::scan(code(0x1000, after, &extra), &[], None, 0),
        import,
    );
    let graph = crate::decompile::system_float_values_tests::graph(
        format,
        "x86_64",
        0x1000 + CALLEE,
        units,
    );
    let selected = profile::for_graph(requested, &graph);
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let ir = crate::ir::lift_function_for_schema(&graph, selected.ir_schema);
    let side = pipeline::GraphSideInfo::for_semantics(&graph, selected, &source);
    pipeline::native(ir, side, selected, &options, &source)
}

/// `double f(double x) { return x * x; }`: mulsd xmm0, xmm0; ret.
const SQUARE: &[&[u8]] = &[&[0xf2, 0x0f, 0x59, 0xc0], &[0xc3]];

#[test]
fn a_float_result_passed_straight_into_a_call_is_kept() {
    // main: call f; call h; xor eax, eax; ret (`h(f(x))`): XMM0 is never
    // named between the calls, and h reads it.
    let h: &[(u64, &[u8])] = &[(0x180, READS_XMM0)];
    for format in ["elf", "pe"] {
        // Before bit 91 the callers' evidence says the result is unread:
        // the function is `void`, complete, and its multiplication is gone.
        let before = decompile_callee(
            format,
            SQUARE,
            &then_a_call(&[]),
            h,
            profile::before_float_result_calls(),
        );
        let old = before.decompilation.text();
        assert_eq!(
            before.decompilation.status,
            crate::decompile::DecompilationStatus::Complete,
            "{old}"
        );
        assert!(old.contains("void sub_1100() {\n}"), "{old}");
        assert!(old.contains("overwrites the result registers"), "{old}");
        // From bit 91 the call that XMM0 reaches may read it: the result
        // is not dropped.
        let after = decompile_callee(
            format,
            SQUARE,
            &then_a_call(&[]),
            h,
            profile::before_scalar_floats(),
        );
        let text = after.decompilation.text();
        assert_eq!(
            after.decompilation.status,
            crate::decompile::DecompilationStatus::Complete,
            "{text}"
        );
        assert!(
            text.contains(
                "/*double*/ uint64_t sub_1100(uint128_t xmm0) {\n    return /*double*/ \
                 (uint64_t)__x86_float_bits64_multiply__xmm0(mxcsr=mxcsr, xmm0=xmm0, \
                 src=(uint64_t)xmm0);\n}"
            ),
            "{text}"
        );
        assert!(!text.contains("void sub_1100"), "{text}");
        assert!(!text.contains("overwrites the result registers"), "{text}");
        let scalar = decompile_callee(format, SQUARE, &then_a_call(&[]), h, profile::current());
        assert_eq!(scalar.decompilation.status, after.decompilation.status);
        let text = scalar.decompilation.text();
        assert!(
            text.contains(
                "double sub_1100(double xmm0) {\n    return zw_mulsd(mxcsr, xmm0, xmm0);\n}"
            ),
            "{text}"
        );
        assert!(!text.contains("overwrites the result registers"), "{text}");
        // A caller that makes both registers its own before the next call
        // leaves the result unread under either profile.
        let own = then_a_call(&[0x0f, 0x57, 0xc0, 0x0f, 0x57, 0xc9]);
        for requested in [profile::before_float_result_calls(), profile::current()] {
            let unread = decompile_callee(format, SQUARE, &own, h, requested);
            let text = unread.decompilation.text();
            assert!(text.contains("void sub_1100() {\n}"), "{text}");
        }
    }
}

#[test]
fn an_import_that_a_float_result_reaches_is_judged_by_its_prototype() {
    // main: call f; lea rdi, [rip]; mov eax, 1; call h; xor eax, eax; ret,
    // where h is an import stub (jmp [rip + 0]).
    let stub: &[(u64, &[u8])] = &[(0x180, &[0xff, 0x25, 0, 0, 0, 0])];
    let caller = then_a_call(&[0x48, 0x8d, 0x3d, 0, 0, 0, 0, 0xb8, 1, 0, 0, 0]);
    let run = |import, requested| {
        decompile_callee_importing("elf", SQUARE, &caller, stub, import, requested)
            .decompilation
            .text()
    };
    // `printf("%f\n", f(x))`: a variadic callee may take XMM0.
    let old = run(Some("printf"), profile::before_float_result_calls());
    assert!(old.contains("void sub_1100() {\n}"), "{old}");
    // So may an import nothing declares.
    for import in [Some("printf"), None] {
        let text = run(import, profile::before_scalar_floats());
        assert!(
            text.contains("/*double*/ uint64_t sub_1100(uint128_t xmm0)"),
            "{text}"
        );
        let scalar = run(import, profile::current());
        assert!(scalar.contains("double sub_1100(double xmm0)"), "{scalar}");
        assert!(
            scalar.contains("return zw_mulsd(mxcsr, xmm0, xmm0);"),
            "{scalar}"
        );
    }
    // `size_t strlen(const char *)` takes no floating-point argument: the
    // call is no reader, and the result stays unread as before.
    let text = run(Some("strlen"), profile::current());
    assert_eq!(
        text,
        run(Some("strlen"), profile::before_float_result_calls())
    );
    assert!(text.contains("void sub_1100() {\n}"), "{text}");
}

#[test]
fn an_entry_value_a_later_call_may_take_is_not_ruled_out() {
    // `double id(double x) { return x; }` is a lone ret. Its caller hands
    // XMM0 to h untouched, so the callers do not show the value unread.
    let h: &[(u64, &[u8])] = &[(0x180, READS_XMM0)];
    let before = decompile_callee(
        "elf",
        &[&[0xc3]],
        &then_a_call(&[]),
        h,
        profile::before_float_result_calls(),
    );
    assert_eq!(
        before.decompilation.status,
        crate::decompile::DecompilationStatus::Complete
    );
    assert!(before.decompilation.unknowns.is_empty());
    let after = decompile_callee("elf", &[&[0xc3]], &then_a_call(&[]), h, profile::current());
    assert_eq!(
        after.decompilation.status,
        crate::decompile::DecompilationStatus::Partial
    );
    let reasons: Vec<&str> = after
        .decompilation
        .unknowns
        .iter()
        .map(|unknown| unknown.reason.as_str())
        .collect();
    assert_eq!(reasons, ["floating-point return value is not rendered"]);
}

#[test]
fn a_float_a_later_call_may_take_keeps_the_result() {
    let mut answer = unread(&[0x5000], &[]).unwrap();
    answer.reached_calls.float = true;
    let source = Callers {
        unread: Some(answer.clone()),
        documented: false,
    };
    // The synthetic instructions write no floating-point register: what a
    // later call takes is not theirs.
    let after = decompile(&leftover(), &source, profile::current());
    assert!(after.decompilation.text().contains("void sub_"));
    // An instruction writing XMM0 could be making the argument of the call
    // a caller reaches: the layer leaves the function alone.
    let mut floating = leftover();
    floating.blocks[0].instructions[0].bytes = "0f28c1".into();
    let after = decompile(&floating, &source, profile::current());
    assert!(after.decompilation.text().contains("return 0x4000;"));
    // A profile before the bit does not read that part of the answer, even
    // from a source that hands it over.
    let before = decompile(&floating, &source, profile::before_float_result_calls());
    assert!(before.decompilation.text().contains("void sub_"));
}

#[test]
fn a_block_copied_through_xmm0_is_no_float_result() {
    let h: &[(u64, &[u8])] = &[(0x180, READS_XMM0)];
    // movups xmm0, [rsi]; movups [rdi], xmm0; mov rax, rdi; ret: sixteen
    // bytes copied through the register, which no `double` is loaded
    // with. The text shows the copy, the floating-point layer finds no
    // value at the return, and the result no caller reads is still
    // dropped: the text is the one before bit 91.
    let copy: &[&[u8]] = &[
        &[0x0f, 0x10, 0x06],
        &[0x0f, 0x11, 0x07],
        &[0x48, 0x89, 0xf8],
        &[0xc3],
    ];
    let before = decompile_callee(
        "elf",
        copy,
        &then_a_call(&[]),
        h,
        profile::before_float_result_calls(),
    );
    let after = decompile_callee("elf", copy, &then_a_call(&[]), h, profile::current());
    let text = after.decompilation.text();
    assert!(text.contains("void sub_1100("), "{text}");
    assert_eq!(text, before.decompilation.text());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    // movsd xmm0, [rdi]; addsd xmm0, [rsi]; movsd [rdi], xmm0; mov rax,
    // rdi; ret: a `double` the function stores and may return as well.
    // The result stays.
    let sum: &[&[u8]] = &[
        &[0xf2, 0x0f, 0x10, 0x07],
        &[0xf2, 0x0f, 0x58, 0x06],
        &[0xf2, 0x0f, 0x11, 0x07],
        &[0x48, 0x89, 0xf8],
        &[0xc3],
    ];
    let before = decompile_callee(
        "elf",
        sum,
        &then_a_call(&[]),
        h,
        profile::before_float_result_calls(),
    );
    let old = before.decompilation.text();
    assert!(old.contains("void sub_1100("), "{old}");
    let after = decompile_callee("elf", sum, &then_a_call(&[]), h, profile::current());
    let text = after.decompilation.text();
    assert!(
        text.contains("uint64_t sub_1100(uint64_t *rdi, uint64_t rsi) {"),
        "{text}"
    );
    assert!(text.contains("return (uint64_t)rdi;"), "{text}");
}

// Registers cleared before a return (GCC's `-fzero-call-used-regs=all`).

/// fldz; fstp st(0): the x87 stack pushed and popped once.
const X87_CLEAR: &[&[u8]] = &[&[0xd9, 0xee], &[0xdd, 0xd8]];
const XOR_EAX: &[u8] = &[0x31, 0xc0];
const XOR_EDX: &[u8] = &[0x31, 0xd2];
const PXOR_XMM0: &[u8] = &[0x66, 0x0f, 0xef, 0xc0];
const PXOR_XMM1: &[u8] = &[0x66, 0x0f, 0xef, 0xc9];
const PXOR_XMM2: &[u8] = &[0x66, 0x0f, 0xef, 0xd2];
const RET: &[u8] = &[0xc3];

/// `void f(int *p) { *p = 1; }` built with every call-used register
/// cleared: mov dword [rdi], 1; fldz; fstp st(0); xor eax, eax; xor edx,
/// edx; pxor xmm0, xmm0; pxor xmm1, xmm1; pxor xmm2, xmm2; ret.
fn cleared_function() -> Vec<&'static [u8]> {
    let mut body: Vec<&[u8]> = vec![&[0xc7, 0x07, 1, 0, 0, 0]];
    body.extend(X87_CLEAR);
    body.extend([XOR_EAX, XOR_EDX, PXOR_XMM0, PXOR_XMM1, PXOR_XMM2, RET]);
    body
}

#[test]
fn registers_cleared_before_a_return_are_no_float_result() {
    // h is an import nothing declares, behind a stub (jmp [rip + 0]): it
    // may take XMM0, and nothing says that it does.
    let stub: &[(u64, &[u8])] = &[(0x180, &[0xff, 0x25, 0, 0, 0, 0])];
    let body = cleared_function();
    // call f; call h, and call f; call rcx: XMM0 is the zero the clearing
    // run left when the next call is reached. The run clears it after the
    // general-purpose registers and with XMM2, which returns nothing: no
    // value the function made. Every caller overwrites RAX, so the result
    // is dropped as it was before bit 91, with the same text.
    // (Each caller makes RDX its own first, xor edx, edx: what RDX
    // reaches is bit 92's part of the answer.)
    for caller in [
        then_a_call(XOR_EDX),
        vec![0x31, 0xd2, 0xff, 0xd1, 0x31, 0xc0, 0xc3],
    ] {
        let before = decompile_callee(
            "elf",
            &body,
            &caller,
            stub,
            profile::before_float_result_calls(),
        );
        let old = before.decompilation.text();
        assert!(old.contains("void sub_1100("), "{old}");
        assert!(old.contains("overwrites the result registers"), "{old}");
        let after = decompile_callee("elf", &body, &caller, stub, profile::current());
        assert_eq!(after.decompilation.text(), old);
        assert_eq!(after.decompilation.status, before.decompilation.status);
    }
    // test edi, edi; jz +5; jmp close; then the run and ret: a function
    // that also leaves by a tail call, whose only writes of XMM0 are the
    // run's.
    let with_a_tail_call: &[(&[&[u8]], &[usize])] = &[
        (&[&[0x85, 0xff], &[0x74, 0x05]], &[1, 2]),
        (&[&[0xe9, 0x37, 0, 0, 0]], &[]),
        (
            &[XOR_EAX, XOR_EDX, PXOR_XMM0, PXOR_XMM1, PXOR_XMM2, RET],
            &[],
        ),
    ];
    let caller = then_a_call(XOR_EDX);
    let before = decompile_units_importing(
        "elf",
        with_a_tail_call,
        &caller,
        STUB_AND_G,
        None,
        profile::before_float_result_calls(),
    );
    let old = before.decompilation.text();
    assert!(old.contains("void sub_1100("), "{old}");
    assert!(old.contains("overwrites the result registers"), "{old}");
    let after = decompile_units_importing(
        "elf",
        with_a_tail_call,
        &caller,
        STUB_AND_G,
        None,
        profile::current(),
    );
    assert_eq!(after.decompilation.text(), old);
    assert_eq!(after.decompilation.status, before.decompilation.status);
    // The same function with RAX left out of the run (mov eax, 1 before
    // it): the compiler clears every call-used register but the one the
    // function returns a value in, so the function has a result, whoever
    // reads it. Before bit 91 the callers decide alone.
    let mut returns_one: Vec<&[u8]> = vec![&[0xc7, 0x07, 1, 0, 0, 0], &[0xb8, 1, 0, 0, 0]];
    returns_one.extend(X87_CLEAR);
    returns_one.extend([XOR_EDX, PXOR_XMM0, PXOR_XMM1, PXOR_XMM2, RET]);
    let before = decompile_callee(
        "elf",
        &returns_one,
        &then_a_call(XOR_EDX),
        stub,
        profile::before_float_result_calls(),
    );
    let old = before.decompilation.text();
    assert!(old.contains("void sub_1100("), "{old}");
    let after = decompile_callee(
        "elf",
        &returns_one,
        &then_a_call(XOR_EDX),
        stub,
        profile::current(),
    );
    let text = after.decompilation.text();
    assert!(text.contains("uint64_t sub_1100("), "{text}");
    assert!(text.contains("return 1;"), "{text}");
    assert!(!text.contains("overwrites the result registers"), "{text}");
    // Two returns, `return 0` (xor eax, eax runs into the run) and
    // `return 1` (the run leaves RAX): one run that leaves it is enough.
    // test edi, edi; jz +0x17; mov eax, 1; run without RAX; ret; then
    // the run with RAX; ret.
    let two_returns: &[(&[&[u8]], &[usize])] = &[
        (&[&[0x85, 0xff], &[0x74, 0x14]], &[1, 2]),
        (
            &[
                &[0xb8, 1, 0, 0, 0],
                XOR_EDX,
                PXOR_XMM0,
                PXOR_XMM1,
                PXOR_XMM2,
                RET,
            ],
            &[],
        ),
        (
            &[XOR_EAX, XOR_EDX, PXOR_XMM0, PXOR_XMM1, PXOR_XMM2, RET],
            &[],
        ),
    ];
    let after = decompile_units_importing(
        "elf",
        two_returns,
        &caller,
        STUB_AND_G,
        None,
        profile::current(),
    );
    let text = after.decompilation.text();
    assert!(text.contains("uint64_t sub_1100("), "{text}");
    assert!(text.contains("return 1;"), "{text}");
    // call h; then the run without RAX: the function returns what h
    // returned (`int f(void) { return h(); }`). The result it keeps is
    // the one in RAX; the zero the run leaves in XMM0 is not shown as it.
    let mut returns_a_call: Vec<&[u8]> = vec![&[0xe8, 0x7b, 0, 0, 0]];
    returns_a_call.extend(X87_CLEAR);
    returns_a_call.extend([XOR_EDX, PXOR_XMM0, PXOR_XMM1, PXOR_XMM2, RET]);
    let after = decompile_callee(
        "elf",
        &returns_a_call,
        &then_a_call(XOR_EDX),
        stub,
        profile::current(),
    );
    let text = after.decompilation.text();
    assert!(text.contains("uint64_t sub_1100("), "{text}");
    assert!(!text.contains("xmm0"), "{text}");
    assert!(text.contains("return sub_1180("), "{text}");
    // A caller that reaches code whose body reads XMM0 first passes the
    // zero on as an argument: the result is not known to be unread.
    let reader: &[(u64, &[u8])] = &[(0x180, READS_XMM0)];
    let after = decompile_callee(
        "elf",
        &body,
        &then_a_call(XOR_EDX),
        reader,
        profile::current(),
    );
    let text = after.decompilation.text();
    assert!(!text.contains("void sub_1100"), "{text}");
    assert!(!text.contains("overwrites the result registers"), "{text}");
}

#[test]
fn a_zero_written_outside_a_clearing_run_may_be_a_float_result() {
    let stub: &[(u64, &[u8])] = &[(0x180, &[0xff, 0x25, 0, 0, 0, 0])];
    let kept = |body: &[&[u8]]| {
        let caller = then_a_call(XOR_EDX);
        let before = decompile_callee(
            "elf",
            body,
            &caller,
            stub,
            profile::before_float_result_calls(),
        );
        let old = before.decompilation.text();
        assert!(old.contains("void sub_1100("), "{old}");
        let after = decompile_callee("elf", body, &caller, stub, profile::current());
        let text = after.decompilation.text();
        assert!(!text.contains("void sub_1100"), "{text}");
        assert!(!text.contains("overwrites the result registers"), "{text}");
    };
    // `double f(void) { return 0.0; }` with the other registers cleared:
    // pxor xmm0, xmm0 makes the value before the run clears a
    // general-purpose register. A clearing run never clears the register
    // the function returns in, and clears XMM0 after RAX or RDX.
    kept(&[PXOR_XMM0, XOR_EAX, XOR_EDX, PXOR_XMM1, PXOR_XMM2, RET]);
    // xor eax, eax; pxor xmm0, xmm0; ret: no register that returns nothing
    // is cleared, so nothing shows the zero is not `return 0.0`.
    kept(&[XOR_EAX, PXOR_XMM0, RET]);
    // The same with XMM1, the second floating-point result register.
    kept(&[XOR_EAX, PXOR_XMM0, PXOR_XMM1, RET]);
    // A run separated from the return (a `nop` between) is not one.
    kept(&[XOR_EAX, PXOR_XMM0, PXOR_XMM2, &[0x90], RET]);
    // fldz without its fstp st(0) leaves a value on the x87 stack.
    kept(&[&[0xd9, 0xee], XOR_EAX, PXOR_XMM0, PXOR_XMM2, RET]);
}

/// mulsd xmm0, xmm0: a `double` the function makes.
const MULSD: &[u8] = &[0xf2, 0x0f, 0x59, 0xc0];

#[test]
fn a_float_made_before_a_clearing_run_does_not_reach_the_return() {
    let stub: &[(u64, &[u8])] = &[(0x180, &[0xff, 0x25, 0, 0, 0, 0])];
    let caller = then_a_call(XOR_EDX);
    // `void f(double *p, double x) { *p = x * x; }` with the registers
    // cleared: mulsd xmm0, xmm0; movsd [rdi], xmm0; then the run and ret.
    // The product is stored; at the only return XMM0 is the run's zero.
    let body: &[&[u8]] = &[
        MULSD,
        &[0xf2, 0x0f, 0x11, 0x07],
        XOR_EAX,
        XOR_EDX,
        PXOR_XMM0,
        PXOR_XMM1,
        PXOR_XMM2,
        RET,
    ];
    let before = decompile_callee(
        "elf",
        body,
        &caller,
        stub,
        profile::before_float_result_calls(),
    );
    let old = before.decompilation.text();
    assert!(old.contains("void sub_1100("), "{old}");
    assert!(old.contains("overwrites the result registers"), "{old}");
    let after = decompile_callee("elf", body, &caller, stub, profile::current());
    assert_eq!(after.decompilation.text(), old);
    assert_eq!(after.decompilation.status, before.decompilation.status);
    // test edi, edi; jz +7; mulsd xmm0, xmm0; xor eax, eax; ret; then the
    // run and a second ret: the first return leaves the product in XMM0.
    let two_returns: &[(&[&[u8]], &[usize])] = &[
        (&[&[0x85, 0xff], &[0x74, 0x07]], &[1, 2]),
        (&[MULSD, XOR_EAX, RET], &[]),
        (&[XOR_EAX, XOR_EDX, PXOR_XMM0, PXOR_XMM2, RET], &[]),
    ];
    let before = decompile_units_importing(
        "elf",
        two_returns,
        &caller,
        stub,
        None,
        profile::before_float_result_calls(),
    );
    let old = before.decompilation.text();
    assert!(old.contains("void sub_1100("), "{old}");
    let after =
        decompile_units_importing("elf", two_returns, &caller, stub, None, profile::current());
    let text = after.decompilation.text();
    assert!(!text.contains("void sub_1100"), "{text}");
    assert!(!text.contains("overwrites the result registers"), "{text}");
    // test edi, edi; jz +5; jmp close; mulsd xmm0, xmm0; the run; ret: the
    // run at the only `ret` clears XMM0, so the function returns nothing
    // there, whatever the callee it ends in leaves.
    let tail_call: &[(&[&[u8]], &[usize])] = &[
        (&[&[0x85, 0xff], &[0x74, 0x05]], &[1, 2]),
        (&[&[0xe9, 0x37, 0, 0, 0]], &[]),
        (&[MULSD, XOR_EAX, XOR_EDX, PXOR_XMM0, PXOR_XMM2, RET], &[]),
    ];
    let before = decompile_units_importing(
        "elf",
        tail_call,
        &caller,
        STUB_AND_G,
        None,
        profile::before_float_result_calls(),
    );
    let old = before.decompilation.text();
    assert!(old.contains("void sub_1100("), "{old}");
    let after = decompile_units_importing(
        "elf",
        tail_call,
        &caller,
        STUB_AND_G,
        None,
        profile::current(),
    );
    assert_eq!(after.decompilation.text(), old);
    // addsd xmm0, xmm0; jmp close (`return g(x + x)`): no `ret`, so no
    // run, and the sum may be the argument of a callee whose result is the
    // function's. The result stays.
    let no_return: &[(&[&[u8]], &[usize])] =
        &[(&[&[0xf2, 0x0f, 0x58, 0xc0], &[0xe9, 0x37, 0, 0, 0]], &[])];
    let after = decompile_units_importing(
        "elf",
        no_return,
        &caller,
        STUB_AND_G,
        None,
        profile::current(),
    );
    let text = after.decompilation.text();
    assert!(!text.contains("void sub_1100"), "{text}");
}

// An entry value of XMM0 at a return, and what its callers reach (bit 91).

/// `double f(int c, double x) { if (c) return g(x); return x; }`, and
/// equally a function of integers that ends one path in a tail call: test
/// edi, edi; jz +5; jmp close; ret, with the stub of `close` at
/// [`CLOSE_STUB`]. No instruction of it writes or reads a floating-point
/// register.
const PASSES_XMM0_ON: &[(&[&[u8]], &[usize])] = &[
    (&[&[0x85, 0xff], &[0x74, 0x05]], &[1, 2]),
    (&[&[0xe9, 0x37, 0, 0, 0]], &[]),
    (&[&[0xc3]], &[]),
];

/// An import stub at 0x1180 (jmp [rip + 0]) and the stub of `close`.
const STUB_AND_G: &[(u64, &[u8])] = &[
    (0x180, &[0xff, 0x25, 0, 0, 0, 0]),
    (0x140, &[0xff, 0x25, 0, 0, 0, 0]),
];

fn status_and_reasons(output: &Output) -> (crate::decompile::DecompilationStatus, Vec<String>) {
    (
        output.decompilation.status,
        output
            .decompilation
            .unknowns
            .iter()
            .map(|unknown| unknown.reason.clone())
            .collect(),
    )
}

#[test]
fn an_entry_value_is_reported_only_where_a_caller_reaches_a_known_reader() {
    use crate::decompile::DecompilationStatus::{Complete, Partial};
    const NOT_RENDERED: &str = "floating-point return value is not rendered";
    let run = |after: &[u8], extra: &[(u64, &[u8])], import, requested| {
        decompile_units_importing("elf", PASSES_XMM0_ON, after, extra, import, requested)
    };
    let before = profile::before_float_result_calls();
    let now = profile::current();
    // Three callers that reach a call nothing is known of with XMM0
    // untouched: through a register (call rcx), of an import nothing
    // declares, and of code of the image that calls through a register
    // itself (call rcx; ret). The function is what its callers made it before: a
    // pass-through of the caller's own XMM0 into such a call is not shown.
    let through_register: &[u8] = &[0xff, 0xd1, 0x31, 0xc0, 0xc3];
    let unfollowed: &[(u64, &[u8])] = &[
        (0x180, &[0xff, 0xd1, 0xc3]),
        (0x140, &[0xff, 0x25, 0, 0, 0, 0]),
    ];
    for (after, extra, import) in [
        (through_register.to_vec(), STUB_AND_G, None),
        (then_a_call(&[]), STUB_AND_G, None),
        (then_a_call(&[]), unfollowed, None),
    ] {
        let old = run(&after, extra, import, before);
        let new = run(&after, extra, import, now);
        let shown = old.decompilation.text();
        assert_eq!(
            status_and_reasons(&old),
            (Complete, Vec::new()),
            "{after:x?} {shown}"
        );
        assert_eq!(
            status_and_reasons(&new),
            (Complete, Vec::new()),
            "{after:x?}"
        );
        assert_eq!(new.decompilation.text(), shown);
    }
    // `sqrt(f(c, x))`: `double sqrt(double)` takes XMM0.
    let old = run(&then_a_call(&[]), STUB_AND_G, Some("sqrt"), before);
    assert_eq!(status_and_reasons(&old), (Complete, Vec::new()));
    let new = run(&then_a_call(&[]), STUB_AND_G, Some("sqrt"), now);
    assert_eq!(
        status_and_reasons(&new),
        (Partial, vec![NOT_RENDERED.to_owned()])
    );
    // `printf("%f", f(c, x))`: mov eax, 1 says one vector register holds
    // an argument.
    let one = then_a_call(&[0xb8, 1, 0, 0, 0]);
    let new = run(&one, STUB_AND_G, Some("printf"), now);
    assert_eq!(
        status_and_reasons(&new),
        (Partial, vec![NOT_RENDERED.to_owned()])
    );
    // AL as the function left it is not known to be zero.
    let new = run(&then_a_call(&[]), STUB_AND_G, Some("printf"), now);
    assert_eq!(
        status_and_reasons(&new),
        (Partial, vec![NOT_RENDERED.to_owned()])
    );
    // `printf("%d", n)` after the call: xor eax, eax says none does.
    for zero in [&[0x31, 0xc0][..], &[0xb8, 0, 0, 0, 0][..]] {
        let new = run(&then_a_call(zero), STUB_AND_G, Some("printf"), now);
        assert_eq!(status_and_reasons(&new), (Complete, Vec::new()));
    }
    // `size_t strlen(const char *)` takes none either.
    let new = run(&then_a_call(&[]), STUB_AND_G, Some("strlen"), now);
    assert_eq!(status_and_reasons(&new), (Complete, Vec::new()));
    // Code of the image whose body reads XMM0 first is a reader.
    let reads: &[(u64, &[u8])] = &[(0x180, READS_XMM0), (0x140, &[0xff, 0x25, 0, 0, 0, 0])];
    let new = run(&then_a_call(&[]), reads, None, now);
    assert_eq!(
        status_and_reasons(&new),
        (Partial, vec![NOT_RENDERED.to_owned()])
    );
}

/// A variadic function of the image: test al, al; je +4; movaps [rsp-0x18],
/// xmm0 (the save of the vector registers, skipped when AL is zero); xor
/// eax, eax; ret.
const VARIADIC: &[u8] = &[
    0x84, 0xc0, 0x74, 0x05, 0x0f, 0x29, 0x44, 0x24, 0xe8, 0x31, 0xc0, 0xc3,
];

/// A wrapper as compilers emit for `error(const char *)`: xor eax, eax;
/// jmp VARIADIC at 0x11a0.
const WRAPS_VARIADIC: &[u8] = &[0x31, 0xc0, 0xe9, 0x19, 0x00, 0x00, 0x00];

#[test]
fn the_vector_saves_of_a_variadic_function_are_read_only_with_al_nonzero() {
    let direct: &[(u64, &[u8])] = &[(0x180, VARIADIC)];
    let reached = |between: &[u8], image: &[(u64, &[u8])]| {
        answer(&then_a_call(between), image)
            .expect("unread")
            .reached_calls
    };
    // mov eax, 1 before the call: the saves run.
    assert!(reached(&[0xb8, 1, 0, 0, 0], direct).float_read);
    // xor eax, eax before the call: they do not, and nothing else reads
    // the register.
    let no_float = |reached: ReachedCalls| {
        !reached.float && !reached.float_read && reached.float_callees.is_empty()
    };
    assert!(no_float(reached(&[0x31, 0xc0], direct)));
    // Through a wrapper that zeroes AL itself, whatever the caller left.
    let wrapped: &[(u64, &[u8])] = &[(0x180, WRAPS_VARIADIC), (0x1a0, VARIADIC)];
    assert!(no_float(reached(&[], wrapped)));
    assert!(no_float(reached(&[0xb8, 1, 0, 0, 0], wrapped)));
    // push rax; pop rax before the test (the entry of a variadic function
    // that does not return, as in `fatal(const char *, ...)`): RAX is what
    // it was, so AL is still zero and the saves do not run.
    let mut probed = vec![0x50, 0x58];
    probed.extend(VARIADIC);
    let probed: &[(u64, &[u8])] = &[(0x180, &probed)];
    assert!(no_float(reached(&[0x31, 0xc0], probed)));
    assert!(reached(&[0xb8, 1, 0, 0, 0], probed).float_read);
    // push rdi; pop rax: another value, so AL is not known.
    let mut moved = vec![0x57, 0x58];
    moved.extend(VARIADIC);
    let moved: &[(u64, &[u8])] = &[(0x180, &moved)];
    assert!(reached(&[0x31, 0xc0], moved).float_read);
}

/// As `VARIADIC`, saving two registers: test al, al; je +10; movaps
/// [rsp - 0x28], xmm0; movaps [rsp - 0x18], xmm1; xor eax, eax; ret.
const VARIADIC_SAVES_TWO: &[u8] = &[
    0x84, 0xc0, 0x74, 0x0a, 0x0f, 0x29, 0x44, 0x24, 0xd8, 0x0f, 0x29, 0x4c, 0x24, 0xe8, 0x31, 0xc0,
    0xc3,
];

#[test]
fn a_variadic_call_with_al_one_passes_xmm0_alone() {
    let image: &[(u64, &[u8])] = &[(0x180, VARIADIC_SAVES_TWO)];
    let reached = |between: &[u8]| {
        answer(&then_a_call(between), image)
            .expect("unread")
            .reached_calls
    };
    let no_float = |reached: ReachedCalls| {
        !reached.float && !reached.float_read && reached.float_callees.is_empty()
    };
    // movapd xmm0, xmm2; mov eax, 1; call: the caller makes XMM0 its own
    // and says one vector register is passed. XMM1 is as the function
    // left it, and the callee's save of it stores no argument.
    let own_xmm0: &[u8] = &[0x66, 0x0f, 0x28, 0xc2];
    let with = |al: &[u8]| [own_xmm0, al].concat();
    assert!(no_float(reached(&with(&[0xb8, 1, 0, 0, 0]))));
    // mov eax, ecx: AL is not known at the call, and the saves may run
    // for two registers.
    assert!(reached(&with(&[0x89, 0xc8])).float_read);
    // mov eax, 2: XMM1 is passed.
    assert!(reached(&with(&[0xb8, 2, 0, 0, 0])).float_read);
    // mov eax, 1; mov eax, ecx: not known to be one any more.
    assert!(reached(&with(&[0xb8, 1, 0, 0, 0, 0x89, 0xc8])).float_read);
    // mov eax, 1 with XMM0 as the function left it: XMM0 is passed.
    assert!(reached(&[0xb8, 1, 0, 0, 0]).float_read);
    // A callee that reads XMM1 after its saves reads it whatever AL says:
    // test al, al; je +5; movaps [rsp - 0x18], xmm1; movaps xmm2, xmm1; ret.
    let reads_after: &[(u64, &[u8])] = &[(
        0x180,
        &[
            0x84, 0xc0, 0x74, 0x05, 0x0f, 0x29, 0x4c, 0x24, 0xe8, 0x0f, 0x28, 0xd1, 0xc3,
        ],
    )];
    assert!(
        answer(&then_a_call(&with(&[0xb8, 1, 0, 0, 0])), reads_after)
            .expect("unread")
            .reached_calls
            .float_read
    );
    // push rax; pop rax before the test keeps AL one as it keeps AL zero.
    let mut probed = vec![0x50, 0x58];
    probed.extend(VARIADIC_SAVES_TWO);
    let probed: &[(u64, &[u8])] = &[(0x180, &probed)];
    assert!(no_float(
        answer(&then_a_call(&with(&[0xb8, 1, 0, 0, 0])), probed)
            .expect("unread")
            .reached_calls
    ));
}

#[test]
fn the_answer_without_float_calls_is_the_rest_of_the_answer() {
    // Callers that reach a reader, a variadic function, a wrapper of one,
    // an import stub and a call through a register; with and without a
    // write of AL before the call.
    let images: [&[(u64, &[u8])]; 4] = [
        &[(0x180, READS_XMM0)],
        &[(0x180, VARIADIC)],
        &[(0x180, WRAPS_VARIADIC), (0x1a0, VARIADIC)],
        &[(0x180, &[0xff, 0x25, 0, 0, 0, 0])],
    ];
    let mut callers = vec![vec![0xff, 0xd1, 0x31, 0xc0, 0xc3]];
    for between in [&[][..], &[0x31, 0xc0][..], &[0xb8, 1, 0, 0, 0][..]] {
        callers.push(then_a_call(between));
    }
    let mut with_floats = 0;
    for image in images {
        for caller in &callers {
            let index = CallerIndex::scan(code(0x1000, caller, image), &[], None, 0);
            let entry = 0x1000 + CALLEE;
            let view = UnreadView {
                float_calls: false,
                second_calls: true,
            };
            let full = index.unread_result(entry);
            let plain = index.unread_result_without_float_calls(entry);
            assert_eq!(
                plain,
                full.as_ref().map(|full| UnreadResult {
                    reached_calls: full.reached_calls.visible(view),
                    ..full.clone()
                })
            );
            let handed_on = index.unread_result_handed_on(entry);
            assert_eq!(
                index.unread_result_handed_on_without_float_calls(entry),
                handed_on.as_ref().map(|full| UnreadResult {
                    reached_calls: full.reached_calls.visible(view),
                    ..full.clone()
                })
            );
            with_floats += usize::from(full.is_some_and(|full| {
                full.reached_calls.float
                    || full.reached_calls.float_read
                    || !full.reached_calls.float_callees.is_empty()
            }));
        }
    }
    assert!(with_floats >= 8);
}

#[test]
fn al_at_a_reached_call_is_recorded() {
    let stub: &[(u64, &[u8])] = &[(0x180, &[0xff, 0x25, 0, 0, 0, 0])];
    let listed = |between: &[u8]| {
        answer(&then_a_call(between), stub)
            .expect("unread")
            .reached_calls
            .float_callees
    };
    let at = |al_zero| ReachedCallee {
        callee: 0x1180,
        slot: false,
        al_zero,
    };
    assert_eq!(listed(&[]), [at(false)]);
    // xor eax, eax; sub eax, eax; mov eax, 0; xor al, al.
    for zero in [
        &[0x31, 0xc0][..],
        &[0x29, 0xc0][..],
        &[0xb8, 0, 0, 0, 0][..],
        &[0x30, 0xc0][..],
    ] {
        assert_eq!(listed(zero), [at(true)]);
    }
    // mov eax, 1; and xor eax, eax followed by inc eax.
    assert_eq!(listed(&[0xb8, 1, 0, 0, 0]), [at(false)]);
    assert_eq!(listed(&[0x31, 0xc0, 0xff, 0xc0]), [at(false)]);
    // A path with AL zero and one without list the call both ways:
    // test edi, edi; jz +2; xor eax, eax.
    assert_eq!(
        listed(&[0x85, 0xff, 0x74, 0x02, 0x31, 0xc0]),
        [at(false), at(true)]
    );
    // A variadic callee reached with AL zero takes no vector register:
    // the written result of `SQUARE` stays unread, as before bit 91.
    let caller = then_a_call(&[0x31, 0xc0]);
    let run = |requested| {
        decompile_callee_importing("elf", SQUARE, &caller, stub, Some("printf"), requested)
            .decompilation
            .text()
    };
    let text = run(profile::current());
    assert_eq!(text, run(profile::before_float_result_calls()));
    assert!(text.contains("void sub_1100() {\n}"), "{text}");
}
