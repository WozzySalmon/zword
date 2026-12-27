//! Floating-point return values and call arguments of the System V AMD64
//! and AAPCS64 conventions in the pseudocode (semantic row 83).
//!
//! Each case is a function given by its instruction bytes. The expected
//! text is worked out from the listing beside the case and the convention:
//! System V AMD64 returns a floating-point value in XMM0 and passes the
//! argument at position N in the Nth integer register or in XMM N; AAPCS64
//! does the same with X0 and V0. The positional rule holds only while one
//! kind of argument is used, so a call that mixes them keeps its
//! floating-point argument issue instead of showing a wrong position.

use super::DecompilationStatus;
use super::calls::NoCallees;
use super::hir::{Function, IssueKind};
use super::pipeline::{GraphSideInfo, Output, SsaDocument, native};
use super::profile::{self, SemanticProfile};
use super::ssa_build::BuildOptions;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph, GoCallEvidence};
use crate::go_pclntab::GoPclnLayout;
use crate::ir::{CallConvention, Effect, FunctionIr, lift_function_for_schema};

const ENTRY: u64 = 0x1_4000_1000;

const RET: &[u8] = &[0xc3];
/// A direct call. Only the callee's name depends on where it stands.
const CALL: &[u8] = &[0xe8, 0x00, 0x10, 0x00, 0x00];

/// A graph of `format` and `architecture`: blocks of instruction bytes laid
/// out one after another from `entry`, each with the indexes of its
/// successor blocks.
pub(super) fn graph(
    format: &str,
    architecture: &str,
    entry: u64,
    units: &[(&[&[u8]], &[usize])],
) -> FunctionGraph {
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = architecture.to_owned();
    graph.format = format.to_owned();
    graph.exception_cleanup = None;
    graph.call_targets.clear();
    graph.status = AnalysisStatus::Complete;
    graph.entry = entry;
    let template = graph.blocks[0].instructions[0].clone();
    let mut starts = Vec::new();
    let mut address = entry;
    for (instructions, _) in units {
        starts.push(address);
        address += instructions
            .iter()
            .map(|bytes| bytes.len() as u64)
            .sum::<u64>();
    }
    graph.blocks.clear();
    let mut count = 0;
    for (index, (instructions, successors)) in units.iter().enumerate() {
        let mut address = starts[index];
        let mut records = Vec::new();
        for bytes in instructions.iter() {
            let mut record = template.clone();
            record.address = address;
            record.size = bytes.len() as u32;
            record.bytes = crate::analysis::RecordBytes::new(&bytes);
            record.flow = "next".into();
            record.text = String::new();
            record.successors.clear();
            address += bytes.len() as u64;
            records.push(record);
            count += 1;
        }
        graph.blocks.push(Block {
            start: starts[index],
            instructions: records,
            successors: successors.iter().map(|&next| starts[next]).collect(),
        });
    }
    graph.instruction_count = count;
    graph.limits.max_instructions = 4096;
    graph.limits.max_blocks = 256;
    graph
}

/// One block of a System V AMD64 ELF function.
fn sysv(instructions: &[&[u8]]) -> FunctionGraph {
    graph("elf", "x86_64", ENTRY, &[(instructions, &[])])
}

/// One block of an AArch64 ELF function.
fn aapcs(words: &[u32]) -> FunctionGraph {
    let instructions: Vec<Vec<u8>> = words
        .iter()
        .map(|word| word.to_le_bytes().to_vec())
        .collect();
    let bytes: Vec<&[u8]> = instructions.iter().map(Vec::as_slice).collect();
    graph("elf", "aarch64", ENTRY, &[(&bytes.as_slice(), &[])])
}

struct Run {
    output: Output,
}

impl Run {
    fn text(&self) -> String {
        self.output.decompilation.text()
    }

    fn status(&self) -> DecompilationStatus {
        self.output.decompilation.status
    }

    fn function(&self) -> &Function {
        match &self.output.ssa {
            SsaDocument::Pruned(ssa) => &ssa.function,
            SsaDocument::Legacy(_) => panic!("the native pipeline fell back"),
        }
    }

    /// The floating-point issues, as (kind, address).
    fn float_issues(&self) -> Vec<(IssueKind, u64)> {
        self.function()
            .issues
            .iter()
            .filter(|issue| {
                matches!(
                    issue.kind,
                    IssueKind::FloatReturnNotRendered | IssueKind::FloatCallArgumentNotRendered
                )
            })
            .map(|issue| (issue.kind, issue.address.unwrap()))
            .collect()
    }

    /// The statements of the text: without the header comments, the
    /// signature and the closing brace.
    fn body(&self) -> Vec<String> {
        self.text()
            .lines()
            .filter(|line| line.starts_with("    "))
            .map(|line| line.trim().to_owned())
            .collect()
    }

    /// The signature line, without its opening brace.
    fn signature(&self) -> String {
        self.text()
            .lines()
            .find(|line| line.ends_with(" {") && !line.starts_with(' '))
            .unwrap_or_default()
            .trim_end_matches(" {")
            .to_owned()
    }
}

fn run_with(graph: &FunctionGraph, profile: &'static SemanticProfile) -> Run {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let ir = lift_function_for_schema(graph, profile.ir_schema);
    let side = GraphSideInfo::for_semantics(graph, profile, &NoCallees);
    Run {
        output: native(ir, side, profile, &options, &NoCallees),
    }
}

/// [`run_with`] on an IR already lifted and shaped by the caller.
fn run_ir_with(graph: &FunctionGraph, ir: FunctionIr, profile: &'static SemanticProfile) -> Run {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let side = GraphSideInfo::for_semantics(graph, profile, &NoCallees);
    Run {
        output: native(ir, side, profile, &options, &NoCallees),
    }
}

/// The dispatcher these tests read the text of: `current()` before the
/// inferred-types layer, which prints the same values.
fn dispatcher() -> &'static SemanticProfile {
    profile::before_inferred_types()
}

/// Under the profile the dispatcher selects for the graph.
fn run(graph: &FunctionGraph) -> Run {
    let selected = profile::for_graph(dispatcher(), graph);
    assert_eq!(
        profile::base_profile_id(selected.id),
        profile::SYSTEM_FLOAT_VALUES_PROFILE,
        "selected {}",
        selected.id
    );
    run_with(graph, selected)
}

/// Under the plain native row, as the function printed before row 83.
fn run_before(graph: &FunctionGraph) -> Run {
    run_with(graph, profile::native())
}

use IssueKind::{FloatCallArgumentNotRendered as Argument, FloatReturnNotRendered as Return};

#[test]
fn row_83_is_selected_for_system_v_and_aapcs64_graphs_only() {
    // A System V AMD64 ELF function is row 83: the top-level row of a
    // graph of its format and architecture.
    let selected = profile::for_graph(dispatcher(), &sysv(&[&[0x8b, 0xc7], RET]));
    assert_eq!(
        profile::base_profile_id(selected.id),
        profile::SYSTEM_FLOAT_VALUES_PROFILE
    );
    // An AArch64 ELF function too.
    let selected = profile::for_graph(dispatcher(), &aapcs(&[0x8b01_0000, 0xd65f_03c0]));
    assert_eq!(
        profile::base_profile_id(selected.id),
        profile::SYSTEM_FLOAT_VALUES_PROFILE
    );
    // A PE32+ x86-64 function is Microsoft x64 and keeps its row: rows 72
    // to 82 render or report its floating-point values already.
    let pe_instructions: &[&[u8]] = &[&[0x8b, 0xc7], RET];
    let pe = graph("pe", "x86_64", ENTRY, &[(&pe_instructions, &[])]);
    let selected = profile::for_graph(dispatcher(), &pe);
    assert_ne!(
        profile::base_profile_id(selected.id),
        profile::SYSTEM_FLOAT_VALUES_PROFILE
    );
    // A 32-bit function has no such row.
    let i386_instructions: &[&[u8]] = &[&[0x89, 0xc8], RET];
    let i386 = graph("elf", "i386", ENTRY, &[(&i386_instructions, &[])]);
    let selected = profile::for_graph(dispatcher(), &i386);
    assert_ne!(
        profile::base_profile_id(selected.id),
        profile::SYSTEM_FLOAT_VALUES_PROFILE
    );
}

#[test]
fn a_system_v_floating_point_return_is_shown_with_its_lane() {
    // cvtsi2sd xmm0, edi; ret: a double made from the first parameter.
    let run = run(&sysv(&[&[0xf2, 0x0f, 0x2a, 0xc7], RET]));
    assert_eq!(run.float_issues(), []);
    assert_eq!(run.status(), DecompilationStatus::Complete);
    assert!(
        run.signature().starts_with("/*double*/ uint64_t "),
        "{}",
        run.text()
    );
    assert!(
        run.body()
            .iter()
            .any(|line| line.starts_with("return /*double*/")),
        "{}",
        run.text()
    );
}

#[test]
fn an_aapcs64_floating_point_return_is_shown_with_its_lane() {
    // fmul d0, d0, d1; fadd d0, d0, d2; ret.
    let run = run(&aapcs(&[0x1e61_0800, 0x1e62_2800, 0xd65f_03c0]));
    assert_eq!(run.float_issues(), []);
    assert_eq!(run.status(), DecompilationStatus::Complete);
    assert!(
        run.signature().starts_with("/*double*/ uint64_t "),
        "{}",
        run.text()
    );
    assert!(
        run.body()
            .iter()
            .any(|line| line.starts_with("return /*double*/")),
        "{}",
        run.text()
    );
}

#[test]
fn the_float_parameter_is_listed_at_its_position() {
    // fmul d0, d0, d1; ret: the first two parameters arrive in V0 and V1.
    let run = run(&aapcs(&[0x1e61_0800, 0xd65f_03c0]));
    assert!(
        run.signature().contains("uint128_t v0, uint128_t v1"),
        "{}",
        run.text()
    );
}

#[test]
fn an_aapcs64_integer_return_keeps_its_integer_register() {
    // add x0, x0, x1; ret: no floating-point value is returned.
    let run = run(&aapcs(&[0x8b01_0000, 0xd65f_03c0]));
    assert_eq!(run.float_issues(), []);
    assert_eq!(run.status(), DecompilationStatus::Complete);
    assert!(
        !run.text().contains("/*double*/") && !run.text().contains("/*float*/"),
        "{}",
        run.text()
    );
    assert!(run.text().contains("return x0 + x1;"), "{}", run.text());
}

#[test]
fn a_floating_point_argument_is_reported_not_placed() {
    // cvtsi2sd xmm0, edi; call; ret: XMM0 is written for the call and the
    // text does not show it. The conventions number their floating-point
    // argument registers by value class, so the call keeps the value's
    // issue instead of showing it at a position that may be wrong.
    let run = run(&sysv(&[&[0xf2, 0x0f, 0x2a, 0xc7], CALL, RET]));
    assert_eq!(run.float_issues(), [(Argument, ENTRY)]);
    assert_eq!(run.status(), DecompilationStatus::Partial);
    assert!(!run.text().contains("/*double*/"), "{}", run.text());
}

#[test]
fn a_packed_value_at_a_return_is_reported_not_shown() {
    // movups xmm0, [rdi]; ret: a 128-bit vector is no scalar return value.
    let run = run(&sysv(&[&[0x0f, 0x10, 0x07], RET]));
    assert_eq!(run.float_issues(), [(Return, ENTRY)]);
    assert_eq!(run.status(), DecompilationStatus::Partial);
    assert!(!run.text().contains("/*"), "{}", run.text());
}

#[test]
fn the_plain_native_row_keeps_the_old_bytes() {
    // The same double is void under the row before 83, and complete: the
    // case row 83 exists to fix.
    let run = run_before(&sysv(&[&[0xf2, 0x0f, 0x2a, 0xc7], RET]));
    assert_eq!(run.float_issues(), []);
    assert_eq!(run.status(), DecompilationStatus::Complete);
    assert!(run.text().contains("void "), "{}", run.text());
}

/// The parameter names of the summary, in order.
fn parameter_names(run: &Run) -> Vec<String> {
    run.output
        .emitted
        .as_ref()
        .expect("the emitter ran")
        .summary
        .params
        .iter()
        .map(|param| param.name.clone())
        .collect()
}

/// Whether the reply marks the order between the two parameter classes as
/// unknown.
fn mixed_order_unknown(run: &Run) -> bool {
    run.output.decompilation.unknowns.iter().any(|unknown| {
        unknown
            .reason
            .starts_with("the order between integer and floating-point parameters")
    })
}

#[test]
fn a_return_register_that_still_holds_the_entry_value_is_reported() {
    // ret: double ident(double x){ return x; }. Nothing of the function
    // wrote XMM0; it may return its first parameter or nothing.
    let run = run(&sysv(&[RET]));
    assert_eq!(run.float_issues(), [(Return, ENTRY)]);
    assert_eq!(run.status(), DecompilationStatus::Partial);
    assert!(run.text().contains("void "), "{}", run.text());
}

#[test]
fn an_untouched_entry_value_or_call_result_at_calls_is_not_claimed() {
    // nop; call; call; pxor xmm0, xmm0; cvtsi2sd xmm0, eax; ret: XMM0 holds
    // the function's entry value at the first call and the first callee's
    // result at the second, and nothing reads either. The function reads no
    // floating-point argument register, so nothing says it received a
    // floating-point argument to hand on, and a result the next call takes
    // untouched is not claimed as its argument. Both were reported before
    // the evidence rule (`xmm_results::excuse`); the conversion's value at
    // the return is shown, as before.
    let run = run(&sysv(&[
        &[0x90],
        CALL,
        CALL,
        &[0x66, 0x0f, 0xef, 0xc0],
        &[0xf2, 0x0f, 0x2a, 0xc0],
        RET,
    ]));
    assert_eq!(run.float_issues(), [], "{}", run.text());
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

#[test]
fn an_entry_value_beside_a_floating_point_parameter_is_reported_at_a_call() {
    // movsd [rsp-8], xmm1; call; ret: the body reads XMM1's entry value, so
    // the function has floating-point parameters (XMM0 and XMM1), and XMM0
    // reaches the call untouched: void f(double a, double b) { spill(b);
    // g(a); }. The text does not show `a` at the call.
    let run = run(&sysv(&[&[0xf2, 0x0f, 0x11, 0x4c, 0x24, 0xf8], CALL, RET]));
    assert_eq!(run.float_issues(), [(Argument, ENTRY)], "{}", run.text());
    assert_eq!(run.status(), DecompilationStatus::Partial);
}

#[test]
fn a_call_result_the_function_reads_and_hands_on_is_reported() {
    // call; movsd [rsp-8], xmm0; call; ret: the first callee's XMM0 result is
    // stored (read as a double) and still in XMM0 at the second call:
    // g(keep(f())). The second call's argument is not shown.
    let run = run(&sysv(&[
        CALL,
        &[0xf2, 0x0f, 0x11, 0x44, 0x24, 0xf8],
        CALL,
        RET,
    ]));
    assert_eq!(run.float_issues(), [(Argument, ENTRY)], "{}", run.text());
    assert_eq!(run.status(), DecompilationStatus::Partial);
}

/// Image-wide evidence for the tests of `xmm_results::excuse`: the
/// prototype of one callee and what the callers of the function do with
/// its result.
struct Evidence {
    /// The callee's address, its name and its row of the POSIX table.
    callee: Option<(u64, &'static str)>,
    /// The answer of `unread_result` for the function at [`ENTRY`].
    unread: Option<super::return_uses::UnreadResult>,
}

impl super::calls::CalleeSource for Evidence {
    fn name(&self, address: u64) -> Option<String> {
        self.callee
            .filter(|(callee, _)| *callee == address)
            .map(|(_, name)| name.to_owned())
    }

    fn prototype(&self, callee: &super::calls::Callee<'_>) -> Option<super::calls::Prototype> {
        let (address, name) = self.callee?;
        if *callee != super::calls::Callee::Address(address) {
            return None;
        }
        let row = super::protos::lookup_exact(super::protos::Family::Posix, name)?;
        Some(super::calls::Prototype {
            parameters: row.param_count() as u8,
            variadic: row.is_variadic(),
            row: row.row_id().0,
        })
    }

    fn unread_result(
        &self,
        address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        (address == ENTRY)
            .then(|| self.unread.clone().map(std::sync::Arc::new))
            .flatten()
    }
}

/// [`run`] with `callees` as the image's evidence.
fn run_evidence(graph: &FunctionGraph, callees: &Evidence) -> Run {
    let selected = profile::for_graph(dispatcher(), graph);
    assert_eq!(
        profile::base_profile_id(selected.id),
        profile::SYSTEM_FLOAT_VALUES_PROFILE
    );
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let ir = lift_function_for_schema(graph, selected.ir_schema);
    let side = GraphSideInfo::for_semantics(graph, selected, callees);
    Run {
        output: native(ir, side, selected, &options, callees),
    }
}

/// `jmp rel32` to `ENTRY + 5 + 0x1000`, outside the graph.
const JUMP_OUT: &[u8] = &[0xe9, 0x00, 0x10, 0x00, 0x00];

#[test]
fn a_thunk_to_a_callee_with_integer_parameters_is_complete() {
    // jmp free: the thunk hands XMM0 on, but `void free(void *)` takes no
    // floating-point argument.
    let target = ENTRY + 5 + 0x1000;
    let evidence = Evidence {
        callee: Some((target, "free")),
        unread: None,
    };
    let run = run_evidence(&sysv(&[JUMP_OUT]), &evidence);
    assert_eq!(run.float_issues(), [], "{}", run.text());
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

/// The comment a register thunk's tail call carries from row 83.
const THUNK_NOTE: &str =
    "/* tail call: thunk; every register, floating-point included, passes through unchanged */";

#[test]
fn a_thunk_to_a_variadic_callee_says_every_register_passes_through() {
    // jmp printf: a variadic callee may take a double in XMM0 among its
    // unnamed arguments. The thunk writes nothing, so the callee receives
    // every register as the thunk did, and its text says so: the value is
    // not left out. Before the thunk rule this was reported.
    let target = ENTRY + 5 + 0x1000;
    let evidence = Evidence {
        callee: Some((target, "printf")),
        unread: None,
    };
    let run = run_evidence(&sysv(&[JUMP_OUT]), &evidence);
    assert!(run.text().contains(THUNK_NOTE), "{}", run.text());
    assert_eq!(run.float_issues(), [], "{}", run.text());
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

#[test]
fn a_thunk_behind_endbr64_is_a_thunk() {
    // endbr64; jmp printf: the landing pad writes nothing.
    let target = ENTRY + 4 + 5 + 0x1000;
    let evidence = Evidence {
        callee: Some((target, "printf")),
        unread: None,
    };
    let run = run_evidence(&sysv(&[&[0xf3, 0x0f, 0x1e, 0xfa], JUMP_OUT]), &evidence);
    assert!(run.text().contains(THUNK_NOTE), "{}", run.text());
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

#[test]
fn a_jump_after_a_store_of_xmm0_is_no_thunk_and_stays_reported() {
    // movsd [rsp-8], xmm0; jmp printf: the body writes memory, so it is no
    // thunk and its text does not say that the registers pass through; it
    // read XMM0 as a double, which reaches the variadic callee unshown.
    let target = ENTRY + 6 + 5 + 0x1000;
    let evidence = Evidence {
        callee: Some((target, "printf")),
        unread: None,
    };
    let run = run_evidence(
        &sysv(&[&[0xf2, 0x0f, 0x11, 0x44, 0x24, 0xf8], JUMP_OUT]),
        &evidence,
    );
    assert!(!run.text().contains("passes through"), "{}", run.text());
    assert_eq!(run.float_issues(), [(Argument, ENTRY)], "{}", run.text());
    assert_eq!(run.status(), DecompilationStatus::Partial);
}

#[test]
fn the_plain_row_prints_no_thunk_note() {
    // jmp printf before row 83: the text is the old one.
    let target = ENTRY + 5 + 0x1000;
    let evidence = Evidence {
        callee: Some((target, "printf")),
        unread: None,
    };
    let graph = sysv(&[JUMP_OUT]);
    let plain = profile::native();
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let ir = lift_function_for_schema(&graph, plain.ir_schema);
    let side = GraphSideInfo::for_semantics(&graph, plain, &evidence);
    let run = Run {
        output: native(ir, side, plain, &options, &evidence),
    };
    assert!(!run.text().contains("passes through"), "{}", run.text());
    assert!(run.text().contains("/* tail call */"), "{}", run.text());
}

fn unread(float_handed_on: bool) -> super::return_uses::UnreadResult {
    super::return_uses::UnreadResult {
        calls: vec![ENTRY + 0x4000],
        jumps: Vec::new(),
        float_handed_on,
        reached_calls: Default::default(),
        vector: None,
        handed_on: Vec::new(),
        leftover: None,
    }
}

#[test]
fn a_lone_return_whose_callers_ignore_its_result_is_complete() {
    // ret: every caller overwrites XMM0 before reading it, so the function
    // returns no floating-point value; `void` is right.
    let evidence = Evidence {
        callee: None,
        unread: Some(unread(false)),
    };
    let run = run_evidence(&sysv(&[RET]), &evidence);
    assert_eq!(run.float_issues(), [], "{}", run.text());
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

#[test]
fn a_lone_return_a_caller_hands_on_is_reported() {
    // ret: a caller returns while XMM0 may still hold what this function
    // left there, so its own caller may read it as a double.
    let evidence = Evidence {
        callee: None,
        unread: Some(unread(true)),
    };
    let run = run_evidence(&sysv(&[RET]), &evidence);
    assert_eq!(run.float_issues(), [(Return, ENTRY)], "{}", run.text());
    assert_eq!(run.status(), DecompilationStatus::Partial);
}

/// xorps xmm1, xmm1; movups [rsi], xmm1; test edi, edi; je L; `then`;
/// jmp M; L: mov eax, 2; M: ret. The vector store makes the function touch
/// a floating-point register, so its XMM0 entry value is observed.
fn two_paths(then: &[&[u8]]) -> FunctionGraph {
    let then_bytes: u8 = then.iter().map(|bytes| bytes.len() as u8).sum::<u8>() + 2;
    let mut then_block: Vec<&[u8]> = then.to_vec();
    let jump = [0xeb, 0x05];
    then_block.push(&jump);
    let je = [0x74, then_bytes];
    let units: &[(&[&[u8]], &[usize])] = &[
        (
            &[&[0x0f, 0x57, 0xc9], &[0x0f, 0x11, 0x0e], &[0x85, 0xff], &je],
            &[1, 2],
        ),
        (&then_block, &[3]),
        (&[&[0xb8, 0x02, 0x00, 0x00, 0x00]], &[3]),
        (&[RET], &[]),
    ];
    graph("elf", "x86_64", ENTRY, units)
}

#[test]
fn an_integer_return_set_on_every_path_is_the_return() {
    // Both paths set EAX before the join: int f(int c, void *p) { memset(p,
    // 0, 16); return c ? 1 : 2; }. The return shows an integer value, so
    // XMM0 is not claimed as the result.
    let run = run(&two_paths(&[&[0xb8, 0x01, 0x00, 0x00, 0x00]]));
    assert_eq!(run.float_issues(), [], "{}", run.text());
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

#[test]
fn a_return_with_no_integer_value_on_one_path_keeps_the_entry_value() {
    // Only the taken path sets EAX: on the other the function returns what
    // it received, which may be its floating-point parameter. No caller
    // evidence rules it out.
    let run = run(&two_paths(&[&[0x90]]));
    assert_eq!(run.float_issues(), [(Return, ENTRY)], "{}", run.text());
    assert_eq!(run.status(), DecompilationStatus::Partial);
}

#[test]
fn an_entry_value_a_tail_jump_hands_on_is_reported() {
    // jmp <outside>: void take(double x){ foo(x); }. Nothing names the
    // target, so the text prints an unrecovered jump, not a tail call: it
    // does not say that the registers pass through, and XMM0 stays
    // reported.
    let run = run(&sysv(&[&[0xe9, 0x00, 0x10, 0x00, 0x00]]));
    assert!(!run.text().contains("passes through"), "{}", run.text());
    assert_eq!(run.float_issues(), [(Argument, ENTRY)]);
    assert_eq!(run.status(), DecompilationStatus::Partial);
}

#[test]
fn an_entry_value_a_conditional_tail_jump_hands_on_is_reported() {
    // test edi, edi; je L; jmp <outside>; L: ret: two exits, so no thunk;
    // XMM0 reaches the jump and the return unshown.
    let units: &[(&[&[u8]], &[usize])] = &[
        (&[&[0x85, 0xff], &[0x74, 0x05]], &[1, 2]),
        (&[&[0xe9, 0x00, 0x10, 0x00, 0x00]], &[]),
        (&[RET], &[]),
    ];
    let graph = graph("elf", "x86_64", ENTRY, units);
    let run = run(&graph);
    assert!(!run.text().contains("passes through"), "{}", run.text());
    assert!(!run.float_issues().is_empty(), "{}", run.text());
    assert_eq!(run.status(), DecompilationStatus::Partial);
}

#[test]
fn an_integer_returning_call_wrapper_keeps_its_integer_result() {
    // call; ret: the text returns the callee's integer result (a leftover
    // in XMM0 is not claimed as the return).
    let run = run(&sysv(&[CALL, RET]));
    assert_eq!(run.float_issues(), []);
    assert_eq!(run.status(), DecompilationStatus::Complete);
    assert!(run.text().contains("return "), "{}", run.text());
}

/// A Go wrapper: `call target` under Go's register ABI, then `ret`.
fn go_wrapper(architecture: &str, prefix: &[&[u8]]) -> Run {
    let call: &[u8] = if architecture == "aarch64" {
        // bl +0x1000: a direct call outside the graph.
        &[0x00, 0x04, 0x00, 0x94]
    } else {
        CALL
    };
    let ret: &[u8] = if architecture == "aarch64" {
        &[0xc0, 0x03, 0x5f, 0xd6]
    } else {
        RET
    };
    let mut instructions: Vec<&[u8]> = prefix.to_vec();
    instructions.push(call);
    instructions.push(ret);
    let graph = graph("elf", architecture, ENTRY, &[(&instructions[..], &[])]);
    let selected = profile::for_graph(dispatcher(), &graph);
    assert_eq!(
        profile::base_profile_id(selected.id),
        profile::SYSTEM_FLOAT_VALUES_PROFILE
    );
    let mut ir = lift_function_for_schema(&graph, selected.ir_schema);
    let convention = if architecture == "aarch64" {
        CallConvention::GoInternalArm64
    } else {
        CallConvention::GoInternalAmd64
    };
    for block in &mut ir.blocks {
        for instruction in &mut block.instructions {
            for effect in &mut instruction.effects {
                let target = match effect {
                    Effect::Call { target } | Effect::AbiCall { target, .. } => target.clone(),
                    _ => continue,
                };
                *effect = Effect::AbiCall {
                    target,
                    convention,
                    link_address: None,
                    go_evidence: Some(Box::new(GoCallEvidence {
                        layout: GoPclnLayout::Go120,
                        caller_entry: ir.entry,
                        caller_table_entry_file_offset: 0,
                        callee: None,
                        stack_callee: None,
                        abi: None,
                    })),
                };
            }
        }
    }
    run_ir_with(&graph, ir, selected)
}

#[test]
fn a_go_wrapper_whose_float_result_is_a_call_is_reported() {
    // call; ret: the callee's result in XMM0/V0 reaches the return and no
    // integer return value is shown, so the floating-point return is not
    // silently dropped.
    for architecture in ["x86_64", "aarch64"] {
        let run = go_wrapper(architecture, &[]);
        assert_eq!(run.float_issues(), [(Return, ENTRY)], "{architecture}");
        assert_eq!(
            run.status(),
            DecompilationStatus::Partial,
            "{architecture}: {}",
            run.text()
        );
    }
}

#[test]
fn a_go_wrapper_that_tracks_an_integer_result_keeps_it() {
    // mov rax, rax; call; ret / mov x0, x0; bl; ret: the integer result
    // register is tracked, so the text shows the callee's integer result
    // and the floating-point register is not claimed as the return.
    for (architecture, prefix) in [
        ("x86_64", &[&[0x48, 0x89, 0xc0_u8][..]][..]),
        ("aarch64", &[&[0xe0, 0x03, 0x00, 0xaa_u8][..]][..]),
    ] {
        let run = go_wrapper(architecture, prefix);
        assert_eq!(run.float_issues(), [], "{architecture}: {}", run.text());
        assert_eq!(
            run.status(),
            DecompilationStatus::Complete,
            "{architecture}: {}",
            run.text()
        );
    }
}

#[test]
fn every_read_floating_point_position_is_listed() {
    // addsd xmm0, xmm1; addsd xmm0, xmm2; ... addsd xmm0, xmm7; ret: the
    // body reads all eight argument registers.
    let mut instructions: Vec<Vec<u8>> = vec![vec![0xf2, 0x0f, 0x58, 0xc1]];
    for register in 2..=7_u8 {
        instructions.push(vec![0xf2, 0x0f, 0x58, 0xc0 | register]);
    }
    instructions.push(vec![0xc3]);
    let bytes: Vec<&[u8]> = instructions.iter().map(Vec::as_slice).collect();
    let run = run(&sysv(&bytes));
    assert_eq!(
        parameter_names(&run),
        [
            "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7"
        ]
    );
    assert_eq!(run.status(), DecompilationStatus::Complete);
}

#[test]
fn a_mixed_signature_lists_both_classes_and_marks_its_order_unknown() {
    // addsd xmm0, xmm1; movsd [rsp-8], xmm0; mov rax, rdi; ret: the body
    // reads XMM0, XMM1 and RDI (the sum is stored, so both reads are
    // live). The merge of the two class orders is not recoverable, so the
    // signature lists each class in its own order and the reply says so.
    let run = run(&sysv(&[
        &[0xf2, 0x0f, 0x58, 0xc1],
        &[0xf2, 0x0f, 0x11, 0x44, 0x24, 0xf8],
        &[0x48, 0x89, 0xf8],
        RET,
    ]));
    assert_eq!(parameter_names(&run), ["rdi", "xmm0", "xmm1"]);
    assert!(
        run.signature()
            .contains("uint64_t rdi, uint128_t xmm0, uint128_t xmm1"),
        "{}",
        run.text()
    );
    assert_eq!(run.status(), DecompilationStatus::Partial);
    assert!(
        mixed_order_unknown(&run),
        "{:?}",
        run.output.decompilation.unknowns
    );
}

#[test]
fn an_unused_leading_float_position_is_its_float_register() {
    // movapd xmm0, xmm1; ret: double ident2(double x, double y){ return y; }.
    // The body reads XMM1 only. Position 0 is XMM0, its floating-point
    // register, never RDI.
    let run = run(&sysv(&[&[0x66, 0x0f, 0x28, 0xc1], RET]));
    assert_eq!(parameter_names(&run), ["xmm0", "xmm1"]);
    assert!(
        run.signature().contains("(uint128_t xmm0, uint128_t xmm1)"),
        "{}",
        run.text()
    );
    assert!(!run.signature().contains("rdi"), "{}", run.text());
    assert!(!mixed_order_unknown(&run));
}

#[test]
fn a_conversion_beside_a_float_argument_lists_every_parameter() {
    // cvtsi2sd xmm1, edi; mulsd xmm0, xmm1; ret: double f(int a, double b)
    // { return b * a; }. XMM0 is read (b), XMM1 is only written (the
    // conversion), and EDI is read (a). The conversion's lane-preserving
    // read of its own destination is no argument, but XMM0 is one: both
    // classes are listed and their order stays unknown.
    let run = run(&sysv(&[
        &[0xf2, 0x0f, 0x2a, 0xcf],
        &[0xf2, 0x0f, 0x59, 0xc1],
        RET,
    ]));
    assert_eq!(parameter_names(&run), ["rdi", "xmm0"]);
    assert_eq!(run.status(), DecompilationStatus::Partial);
    assert!(mixed_order_unknown(&run));
}

#[test]
fn a_conversion_of_an_integer_argument_takes_no_float_parameter() {
    // cvtsi2sd xmm0, edi; ret: double f(int a) { return (double)a; }. The
    // conversion reads xmm0 only to preserve its own upper lanes, so the
    // signature has one parameter, not two classes.
    let run = run(&sysv(&[&[0xf2, 0x0f, 0x2a, 0xc7], RET]));
    assert_eq!(parameter_names(&run), ["rdi"]);
    assert_eq!(run.status(), DecompilationStatus::Complete);
    assert!(!mixed_order_unknown(&run));
}

#[test]
fn a_read_float_argument_at_a_call_is_still_reported() {
    // cvttsd2si eax, xmm0; call; ret: the conversion reads the entry float
    // parameter, which the call then passes on. The text shows the
    // conversion's integer result, not the float value, so the function is
    // partial even though no place is shown.
    let run = run(&sysv(&[&[0xf2, 0x0f, 0x2c, 0xc0], CALL, RET]));
    assert_eq!(run.status(), DecompilationStatus::Partial, "{}", run.text());
    assert!(
        run.float_issues()
            .iter()
            .any(|(kind, _)| *kind == IssueKind::FloatCallArgumentNotRendered),
        "{}",
        run.text()
    );
}

#[test]
fn a_conditional_call_with_no_floating_value_stays_complete() {
    // test edi, edi; je L; call g; L: ret: one path calls and the other
    // does not, and no instruction touches a floating-point register. The
    // callee's floating-point result cannot reach the return through the
    // join, so the function stays complete.
    let units: &[(&[&[u8]], &[usize])] = &[
        (&[&[0x85, 0xff], &[0x74, 0x05]], &[1, 2]),
        (&[CALL], &[2]),
        (&[RET], &[]),
    ];
    let run = run(&graph("elf", "x86_64", ENTRY, units));
    assert_eq!(run.float_issues(), [], "{}", run.text());
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

#[test]
fn an_aapcs64_return_register_that_still_holds_the_entry_value_is_reported() {
    // ret: double ident(double x){ return x; } on AArch64.
    let run = run(&aapcs(&[0xd65f_03c0]));
    assert_eq!(run.float_issues(), [(Return, ENTRY)]);
    assert_eq!(run.status(), DecompilationStatus::Partial);
    assert!(run.text().contains("void "), "{}", run.text());
}

#[test]
fn a_text_partial_only_for_a_float_value_still_types_its_integer_parameters() {
    // test rsi, rsi; je L; jmp strlen; L: ret. On the path that returns,
    // XMM0 still holds the entry value and no caller evidence rules out
    // that it is the result, so the text is partial for that reason alone.
    // The jump hands RDI to `strlen`, which types it `const char *`. A
    // caller reading this function's own signature (the callee-types
    // layer) keeps that parameter type, but not a result type: the value
    // left out may be the result.
    let target = ENTRY + 10 + 0x1000;
    let units: &[(&[&[u8]], &[usize])] = &[
        (&[&[0x48, 0x85, 0xf6], &[0x74, 0x05]], &[1, 2]),
        (&[JUMP_OUT], &[]),
        (&[RET], &[]),
    ];
    let evidence = Evidence {
        callee: Some((target, "strlen")),
        unread: None,
    };
    let run = run_evidence(&graph("elf", "x86_64", ENTRY, units), &evidence);
    assert_eq!(run.float_issues(), [(Return, ENTRY)], "{}", run.text());
    assert_eq!(run.status(), DecompilationStatus::Partial);
    assert!(
        run.output
            .decompilation
            .unknowns
            .iter()
            .all(|unknown| unknown.reason == "floating-point return value is not rendered"),
        "{:?}",
        run.output.decompilation.unknowns
    );
    let signature = super::callee_reads::signature_of_output(&run.output, ENTRY, "elf", "x86_64")
        .unwrap_or_else(|| panic!("no signature: {}", run.text()));
    assert_eq!(
        signature
            .params
            .first()
            .cloned()
            .flatten()
            .map(|ty| ty.spelling().to_owned()),
        Some("const char *".to_owned()),
        "{}",
        run.text()
    );
    assert_eq!(signature.returns, super::library_types::BodyReturn::Unknown);
}

/// push rbp; mov rbp, rsp; sub rsp, 0xd0; mov [rbp-0xa8], rsi;
/// test al, al; je T; movaps [rbp-0x80+0x10*N], xmmN for N = 0..7;
/// T: lea rax, [rbp-0xb0]; mov [rbp-0xb8], rax; `body`; call; leave; ret.
/// The prologue of `void f(const char *fmt, ...)` that fills the System V
/// register save area at rbp-0xb0 (`va_start`): the general-register
/// slots at +0..+0x30, the XMM slots at +0x30..+0xb0, and `reg_save_area`
/// set to its address.
fn variadic(stores: &[&[u8]], body: &[&[u8]]) -> FunctionGraph {
    let size: u8 = stores.iter().map(|bytes| bytes.len() as u8).sum();
    let je = [0x74, size];
    let head: Vec<&[u8]> = vec![
        &[0x55],
        &[0x48, 0x89, 0xe5],
        &[0x48, 0x81, 0xec, 0xd0, 0x00, 0x00, 0x00],
        &[0x48, 0x89, 0xb5, 0x58, 0xff, 0xff, 0xff],
        &[0x84, 0xc0],
        &je,
    ];
    let mut tail: Vec<&[u8]> = vec![
        &[0x48, 0x8d, 0x85, 0x50, 0xff, 0xff, 0xff],
        &[0x48, 0x89, 0x85, 0x48, 0xff, 0xff, 0xff],
    ];
    tail.extend_from_slice(body);
    tail.extend_from_slice(&[CALL, &[0xc9], RET]);
    let units: &[(&[&[u8]], &[usize])] = &[(&head, &[1, 2]), (stores, &[2]), (&tail, &[])];
    graph("elf", "x86_64", ENTRY, units)
}

/// movaps [rbp-0x80+0x10*N], xmmN for N = 0..7.
const SAVE_AREA: [&[u8]; 8] = [
    &[0x0f, 0x29, 0x45, 0x80],
    &[0x0f, 0x29, 0x4d, 0x90],
    &[0x0f, 0x29, 0x55, 0xa0],
    &[0x0f, 0x29, 0x5d, 0xb0],
    &[0x0f, 0x29, 0x65, 0xc0],
    &[0x0f, 0x29, 0x6d, 0xd0],
    &[0x0f, 0x29, 0x75, 0xe0],
    &[0x0f, 0x29, 0x7d, 0xf0],
];

#[test]
fn a_va_start_save_area_is_no_floating_point_use() {
    // The stores copy XMM0..XMM7 into the save area for `va_arg`: XMM0's
    // entry value reaching the call is not a floating-point argument the
    // function has, and XMM0..XMM7 are no parameters its body uses. The
    // stores are still shown.
    let ir_graph = variadic(&SAVE_AREA, &[]);
    let ir = lift_function_for_schema(&ir_graph, dispatcher().ir_schema);
    let spill = super::xmm_results::variadic_spill(&ir).expect("the save area");
    assert_eq!(spill.stores.len(), 8);
    assert_eq!(spill.saved, 0xff);
    assert_eq!(super::xmm_results::spilled_only(&ir, &spill), 0xff);
    let run = run(&ir_graph);
    assert_eq!(run.float_issues(), [], "{}", run.text());
    assert!(!run.signature().contains("xmm"), "{}", run.signature());
    assert!(!mixed_order_unknown(&run), "{}", run.text());
    assert!(
        run.body().iter().any(|line| line.ends_with("= xmm7;")),
        "{}",
        run.text()
    );
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

#[test]
fn a_save_area_slot_read_back_at_a_fixed_offset_is_no_va_start_spill() {
    // movsd xmm1, [rbp-0x80] after the prologue reads the XMM0 slot
    // directly, not through `va_arg`: the area is not only the `va_list`'s,
    // the stores are not exempt, and XMM0 stays a parameter whose value
    // reaches the call unshown.
    let reload: &[u8] = &[0xf2, 0x0f, 0x10, 0x4d, 0x80];
    let ir_graph = variadic(&SAVE_AREA, &[reload]);
    let ir = lift_function_for_schema(&ir_graph, dispatcher().ir_schema);
    assert_eq!(super::xmm_results::variadic_spill(&ir), None);
    let run = run(&ir_graph);
    assert!(!run.float_issues().is_empty(), "{}", run.text());
    assert!(run.signature().contains("xmm0"), "{}", run.signature());
    assert_eq!(run.status(), DecompilationStatus::Partial);
}

#[test]
fn a_register_the_body_uses_beside_the_save_area_stays_reported() {
    // movsd [rbp-0xc0], xmm0 after the prologue: the body reads XMM0 as a
    // double outside the save area, so XMM0 is a floating-point parameter
    // and its value still reaches the call unshown.
    let keep: &[u8] = &[0xf2, 0x0f, 0x11, 0x85, 0x40, 0xff, 0xff, 0xff];
    let ir_graph = variadic(&SAVE_AREA, &[keep]);
    let ir = lift_function_for_schema(&ir_graph, dispatcher().ir_schema);
    let spill = super::xmm_results::variadic_spill(&ir).expect("the save area");
    assert_eq!(super::xmm_results::spilled_only(&ir, &spill), 0xfe);
    let run = run(&ir_graph);
    assert_eq!(run.float_issues(), [(Argument, ENTRY)], "{}", run.text());
    assert!(run.signature().contains("xmm0"), "{}", run.signature());
    assert!(!run.signature().contains("xmm1"), "{}", run.signature());
    assert_eq!(run.status(), DecompilationStatus::Partial);
}

#[test]
fn stores_out_of_save_area_order_are_no_va_start_spill() {
    // The XMM slots swapped (XMM1 stored first) are not the save area's
    // layout.
    let mut stores = SAVE_AREA;
    stores.swap(0, 1);
    let ir = lift_function_for_schema(&variadic(&stores, &[]), dispatcher().ir_schema);
    assert_eq!(super::xmm_results::variadic_spill(&ir), None);
}

#[test]
fn a_float_written_for_a_callee_with_integer_parameters_is_no_argument() {
    // cvtsi2sd xmm0, edi; jmp free: XMM0 holds a double nothing shows,
    // but `void free(void *)` takes no floating-point argument, so the tail
    // call leaves nothing out (the conversion is dead).
    let target = ENTRY + 4 + 5 + 0x1000;
    let evidence = Evidence {
        callee: Some((target, "free")),
        unread: None,
    };
    let run = run_evidence(&sysv(&[&[0xf2, 0x0f, 0x2a, 0xc7], JUMP_OUT]), &evidence);
    assert_eq!(run.float_issues(), [], "{}", run.text());
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

#[test]
fn a_float_written_for_a_callee_that_may_read_xmm0_stays_reported() {
    // The same body with `jmp printf`: a variadic callee may read the
    // double in XMM0.
    let target = ENTRY + 4 + 5 + 0x1000;
    let evidence = Evidence {
        callee: Some((target, "printf")),
        unread: None,
    };
    let run = run_evidence(&sysv(&[&[0xf2, 0x0f, 0x2a, 0xc7], JUMP_OUT]), &evidence);
    assert_eq!(run.float_issues(), [(Argument, ENTRY)], "{}", run.text());
    assert_eq!(run.status(), DecompilationStatus::Partial);
}

#[test]
fn a_thunk_whose_graph_names_its_jump_target_is_a_thunk() {
    // endbr64; jmp f, where the graph lists f (another function of the
    // image, with no prototype) as the block's successor: still one block
    // that leaves the function, so a thunk.
    let target = ENTRY + 4 + 5 + 0x1000;
    let evidence = Evidence {
        callee: Some((target, "zword_test_callee")),
        unread: None,
    };
    let mut graph = sysv(&[&[0xf3, 0x0f, 0x1e, 0xfa], JUMP_OUT]);
    graph.blocks[0].successors.push(target);
    let run = run_evidence(&graph, &evidence);
    assert!(run.text().contains(THUNK_NOTE), "{}", run.text());
    assert_eq!(run.float_issues(), [], "{}", run.text());
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

#[test]
fn a_zeroing_idiom_after_the_save_area_reads_nothing() {
    // pxor xmm0, xmm0; movups [rbp-0xd8], xmm0 after the prologue: the
    // zero does not depend on XMM0, so XMM0's entry value is read only by
    // the save area.
    let zero: &[&[u8]] = &[
        &[0x66, 0x0f, 0xef, 0xc0],
        &[0x0f, 0x11, 0x85, 0x28, 0xff, 0xff, 0xff],
    ];
    let ir_graph = variadic(&SAVE_AREA, zero);
    let ir = lift_function_for_schema(&ir_graph, dispatcher().ir_schema);
    let spill = super::xmm_results::variadic_spill(&ir).expect("the save area");
    assert_eq!(super::xmm_results::spilled_only(&ir, &spill), 0xff);
    let run = run(&ir_graph);
    assert_eq!(run.float_issues(), [], "{}", run.text());
    assert!(!run.signature().contains("xmm"), "{}", run.signature());
    assert_eq!(
        run.status(),
        DecompilationStatus::Complete,
        "{}",
        run.text()
    );
}

#[test]
fn an_exclusive_or_of_two_registers_reads_both() {
    // pxor xmm0, xmm1; movups [rbp-0xd8], xmm0: the result depends on both
    // entry values, so XMM0 and XMM1 are parameters the body uses.
    let mix: &[&[u8]] = &[
        &[0x66, 0x0f, 0xef, 0xc1],
        &[0x0f, 0x11, 0x85, 0x28, 0xff, 0xff, 0xff],
    ];
    let ir_graph = variadic(&SAVE_AREA, mix);
    let ir = lift_function_for_schema(&ir_graph, dispatcher().ir_schema);
    let spill = super::xmm_results::variadic_spill(&ir).expect("the save area");
    assert_eq!(super::xmm_results::spilled_only(&ir, &spill), 0xfc);
    let run = run(&ir_graph);
    assert!(run.signature().contains("xmm1"), "{}", run.signature());
    assert_eq!(run.status(), DecompilationStatus::Partial, "{}", run.text());
}
