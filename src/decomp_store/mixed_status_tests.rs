//! Schema 9 records an SSA status both in the manifest and in provenance.
//! A mixed register signature used to demote only the manifest's status.
//! Replaying those pins still requires the original provenance bytes.

use super::*;
use crate::analysis::{FunctionGraph, InstructionDecoder, InstructionSet, RecordBytes};
use crate::decompile::calls::{CalleeSource, NoCallees};
use crate::decompile::pipeline;

const PREVIOUS: ProfileId = 0xffff_c1f0_1cff_ffff_efff_ffff_ffff_b055;
const STATUS_BIT: ProfileId = 1 << 105;
const REASON: &str = "the order between integer and floating-point parameters is not determined by the registers the body reads";

fn previous() -> &'static SemanticProfile {
    profile::profile(PREVIOUS).expect("the dispatcher through the ELF i386 stack words layer")
}

fn sysv() -> FunctionGraph {
    // cvtsi2sd xmm1, edi; mulsd xmm0, xmm1; ret
    crate::analysis::test_x64_graph(
        &[0xf2, 0x0f, 0x2a, 0xcf, 0xf2, 0x0f, 0x59, 0xc1, 0xc3],
        ENTRY,
        ENTRY,
    )
}

struct Run {
    output: Output,
    log: CalleeLog,
}

fn run(graph: &FunctionGraph, source: &dyn CalleeSource, request: &'static SemanticProfile) -> Run {
    let selected = profile::for_graph(request, graph);
    assert_eq!(
        profile::for_graph_with_callees(request, graph, source).id,
        selected.id
    );
    let recording = Recording::for_graph(source, selected, graph);
    let context = pipeline::Context::for_profile(request);
    let mut output = pipeline::run_owned_with(graph.clone(), &context, &recording);
    assert_eq!(output.profile.id, selected.id);
    assert!(output.fallback.is_none());
    assert!(output.provenance.is_some());
    output.release_working_state();
    Run {
        output,
        log: recording.into_log(),
    }
}

fn check_mixed(output: &Output, names: &[&str], stored: SsaStatus) {
    let doc = output.provenance.as_ref().unwrap();
    let summary = doc.summary.as_ref().unwrap();
    let params: Vec<_> = summary.params.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(params, names);
    assert_eq!(output.decompilation.status, DecompilationStatus::Partial);
    let reasons = &output.decompilation.unknowns;
    assert_eq!(reasons.len(), 1, "{reasons:?}");
    assert_eq!(reasons[0].address, None);
    assert_eq!(reasons[0].reason, REASON);
    assert_eq!(output.decompilation.omitted_unknowns, 0);
    assert_eq!(output.ssa.status(), SsaStatus::Partial);
    assert_eq!(
        doc.status, stored,
        "mixed parameter order in SSA provenance"
    );
}

#[test]
fn current_mixed_parameter_order_is_partial_in_provenance() {
    let current = run(&sysv(), &NoCallees, profile::current());
    check_mixed(&current.output, &["rdi", "xmm0"], SsaStatus::Partial);
}

/// The two runs must differ only in the selected bit and, for the first
/// demotion to partial, the one serialized status in the provenance slot.
fn compare(old: &Run, new: &Run, demoted: bool) -> Result<()> {
    let (before, after) = (&old.output, &new.output);
    assert_eq!(before.profile.id & STATUS_BIT, 0);
    assert_eq!(
        after.profile.id ^ before.profile.id,
        profile::before_individual_frame_declarations().id ^ PREVIOUS
    );
    assert_eq!(old.log.encode(ENTRY)?, new.log.encode(ENTRY)?);
    assert_eq!(
        serde_json::to_vec(&before.ir)?,
        serde_json::to_vec(&after.ir)?
    );
    assert_eq!(
        serde_json::to_vec(&before.decompilation)?,
        serde_json::to_vec(&after.decompilation)?
    );
    assert_eq!(before.ssa.status(), after.ssa.status());
    let mut expected = before.provenance.as_deref().unwrap().clone();
    if demoted {
        assert_eq!(
            profile::before_individual_frame_declarations().id,
            PREVIOUS | STATUS_BIT
        );
        assert_eq!(
            profile::before_console().id,
            PREVIOUS
                | STATUS_BIT
                | (1 << 93)
                | (1 << 94)
                | (1 << 95)
                | (1 << 96)
                | (1 << 97)
                | (1 << 98)
                | (1 << 99)
                | (1 << 106)
                | (1 << 107)
                | (1 << 108)
        );
        assert_eq!(expected.status, SsaStatus::Complete);
        assert_eq!(before.ssa.status(), SsaStatus::Partial);
        expected.status = SsaStatus::Partial;
    }
    assert_eq!(after.provenance.as_deref(), Some(&expected));
    Ok(())
}

// These ELF x64 examples have no grouped local declarations. Replay
// through the intermediate status policy as well as the current one.
fn compare_elf(graph: &FunctionGraph, old: &Run, fresh: &Run, demoted: bool) -> Result<()> {
    let status = run(
        graph,
        &NoCallees,
        profile::before_individual_frame_declarations(),
    );
    compare(old, &status, demoted)?;
    let (before, after) = (&status.output, &fresh.output);
    // Bits 93, 94, 96, 98 and 106 to 108 all select these graphs.
    assert_eq!(
        before.profile.id ^ after.profile.id,
        (1 << 93) | (1 << 94) | (1 << 96) | (1 << 98) | (1 << 106) | (1 << 107) | (1 << 108)
    );
    assert_eq!(status.log.encode(ENTRY)?, fresh.log.encode(ENTRY)?);
    assert_eq!(
        serde_json::to_vec(&before.ir)?,
        serde_json::to_vec(&after.ir)?
    );
    assert_eq!(
        serde_json::to_vec(&before.decompilation)?,
        serde_json::to_vec(&after.decompilation)?
    );
    assert_eq!(before.ssa.status(), after.ssa.status());
    assert_eq!(before.provenance, after.provenance);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Direct,
    Sweep,
    Batch,
}

fn publish(root: &Path, graph_id: &str, run: &Run, layout: Layout) -> Result<String> {
    let output = &run.output;
    let log = Some(&run.log);
    let saved = match layout {
        Layout::Direct => save_output(root, BINARY_ID, graph_id, output)?,
        Layout::Sweep => save_output_for_sweep(root, BINARY_ID, graph_id, output, log)?,
        Layout::Batch => {
            let (saved, staged) = stage_output_batch(root, BINARY_ID, graph_id, output, log)?;
            let mut writer = batch_pack::BatchWriter::new(root, BINARY_ID)?;
            writer.append(staged.context("missing semantic batch entry")?)?;
            writer.commit()?;
            saved
        }
    };
    Ok(saved.artifact_id)
}

fn verify(root: &Path, id: &str, run: &Run, layout: Layout) -> Result<()> {
    let out = &run.output;
    let ir = serde_json::to_vec(&out.ir)?;
    let ssa = serde_json::to_vec(&out.provenance)?;
    let (mut storage, manifest) = read_manifest(root, BINARY_ID, ENTRY, id)?;
    assert!(manifest.matches_profile(out.profile));
    assert_eq!(manifest.ssa.bytes, ssa.len() as u64);
    assert_eq!(manifest.ssa.derived, layout != Layout::Direct);
    if layout == Layout::Direct {
        assert_eq!(manifest.ssa.sha256, format!("{:x}", Sha256::digest(&ssa)));
        assert!(manifest.documents_sha256.is_none());
    } else {
        assert_eq!(manifest.layout, Some(IR_UNRECORDED_LAYOUT));
        assert!(manifest.ir.is_none());
        let answers = run.log.encode(ENTRY)?;
        assert_eq!(
            storage.read_blob(manifest.callees.as_ref().unwrap())?,
            answers
        );
        let digest = Sha256::new()
            .chain_update(answers)
            .chain_update(&ssa)
            .finalize();
        assert_eq!(manifest.documents_sha256, Some(format!("{digest:x}")));
    }
    let page =
        read_decompilation_page(root, BINARY_ID, ENTRY, id, 0, MAX_DECOMPILATION_PAGE_LINES)?;
    assert!(page.next_offset.is_none());
    assert_eq!(page.artifact.status, out.decompilation.status);
    assert_eq!(page.artifact.ssa_status, out.ssa.status());
    assert_eq!(page.artifact.ssa_schema_version, 9);
    assert_eq!(page.artifact.omitted_unknowns, 0);
    assert_eq!(
        page.artifact.unknown_count,
        out.decompilation.unknowns.len()
    );
    assert_eq!(
        serde_json::to_vec(&page.lines)?,
        serde_json::to_vec(&out.decompilation.lines)?
    );
    let reasons = read_decompilation_diagnostics(root, BINARY_ID, ENTRY, id)?;
    assert_eq!(
        serde_json::to_vec(&reasons)?,
        serde_json::to_vec(&out.decompilation.unknowns)?
    );

    // Either document must be able to start a cold replay. No source image
    // has been saved. Layout 140 verifies the SSA even on the IR path.
    for (kind, schema, bytes) in [
        (SemanticDocument::Ir, out.ir.schema_version, ir),
        (SemanticDocument::Ssa, 9, ssa),
    ] {
        clear_derived_documents();
        batch_pack::clear_caches();
        let read = read_whole_document(root, id, kind)?;
        assert_eq!(read, (u128::from(schema), bytes));
    }
    assert_eq!(
        read_provenance_for_evidence(root, BINARY_ID, ENTRY, id, MAX_BLOB_BYTES)?.as_ref(),
        out.provenance.as_deref()
    );
    Ok(())
}

// Captured before the status change, under the library tests' fixed
// analyzer version. The two compact layouts must have the same pin.
#[test]
fn prior_dispatcher_replays_the_original_complete_document() -> Result<()> {
    let graph = sysv();
    let old = run(&graph, &NoCallees, previous());
    check_mixed(&old.output, &["rdi", "xmm0"], SsaStatus::Complete);
    assert_eq!(
        old.output.profile.id,
        0xfb4b_c070_1c03_f000_03df_ffff_ffdc_b053
    );
    let bytes = serde_json::to_vec(&old.output.provenance)?;
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "5a1c38b8ae22a3b940de51f47f8fe15c34b1bd717d04aea496a10cd2f43a384d"
    );
    for layout in [Layout::Direct, Layout::Sweep, Layout::Batch] {
        let root = TestStore::new()?;
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let id = publish(&root.0, &graph_id, &old, layout)?;
        verify(&root.0, &id, &old, layout)?;
        assert_eq!(
            graph_id,
            "ad2dd8e65b1bdb0fe6ab9392d2ea6003572cc086e700b0404aed9ea4bb990f60"
        );
        assert_eq!(
            id,
            if layout == Layout::Direct {
                "8c236f06f3d65fcf0f35de4f7435a4156b5a69c20311ff22a81ee350be0696b7"
            } else {
                "634e15a4ef1093f953f0889fda50885b1f0dd6b37fbf160622f8b8fa8d4093c7"
            }
        );
    }
    Ok(())
}

fn ordered_pins(
    graph: &FunctionGraph,
    runs: [&Run; 2],
    has_current: bool,
    layout: Layout,
    order: [usize; 2],
) -> Result<[String; 2]> {
    let store = TestStore::new()?;
    let root = &store.0;
    let graph_id = crate::store::save_function(root, BINARY_ID, graph)?.artifact_id;
    let mut pins = [None, None];
    for i in order {
        pins[i] = Some(publish(root, &graph_id, runs[i], layout)?);
        for (run, expected) in runs.iter().zip(&pins) {
            let selected = run.output.profile;
            let hit =
                cached_decompilation_for_profile(root, BINARY_ID, ENTRY, &graph_id, selected)?;
            assert_eq!(&hit.map(|s| s.artifact_id), expected);
            if layout == Layout::Batch {
                let hit = cached_batch_decompilation_for_profile(
                    root, BINARY_ID, ENTRY, &graph_id, selected,
                )?;
                assert_eq!(&hit.map(|s| s.artifact_id), expected);
            }
        }
        let current = pipeline::cached_current_for_pin(root, BINARY_ID, ENTRY, &graph_id)?;
        if has_current {
            assert_eq!(current.map(|s| s.artifact_id), pins[1]);
        } else {
            assert!(current.is_none());
        }
    }
    let ids = pins.map(Option::unwrap);
    assert_ne!(ids[0], ids[1]);
    for i in order {
        verify(root, &ids[i], runs[i], layout)?;
    }
    Ok(ids)
}

#[test]
fn mixed_status_caches_keep_both_pins_in_either_order() -> Result<()> {
    let graph = sysv();
    let old = run(&graph, &NoCallees, previous());
    let status = run(
        &graph,
        &NoCallees,
        profile::before_individual_frame_declarations(),
    );
    let fresh = run(&graph, &NoCallees, profile::current());
    compare_elf(&graph, &old, &fresh, true)?;
    for (runs, has_current) in [
        ([&old, &status], false),
        ([&status, &fresh], true),
        ([&old, &fresh], true),
    ] {
        let both = |layout| -> Result<_> {
            let forward = ordered_pins(&graph, runs, has_current, layout, [0, 1])?;
            assert_eq!(
                forward,
                ordered_pins(&graph, runs, has_current, layout, [1, 0])?
            );
            Ok(forward)
        };
        let direct = both(Layout::Direct)?;
        let sweep = both(Layout::Sweep)?;
        assert_eq!(sweep, both(Layout::Batch)?);
        assert_ne!(direct[0], sweep[0]);
        assert_ne!(direct[1], sweep[1]);
    }
    Ok(())
}

#[test]
fn replay_with_the_other_status_profile_fails_even_for_ir() -> Result<()> {
    let graph = sysv();
    let old = run(&graph, &NoCallees, previous());
    let status = run(
        &graph,
        &NoCallees,
        profile::before_individual_frame_declarations(),
    );
    let fresh = run(&graph, &NoCallees, profile::current());
    compare_elf(&graph, &old, &fresh, true)?;
    // Isolate bit 105 as well as crossing the current declaration profile.
    for later in [&status, &fresh] {
        check_crossed_profiles(&graph, [&old, later])?;
    }
    Ok(())
}

fn check_crossed_profiles(graph: &FunctionGraph, runs: [&Run; 2]) -> Result<()> {
    let store = TestStore::new()?;
    let root = &store.0;
    let graph_id = crate::store::save_function(root, BINARY_ID, graph)?.artifact_id;
    for i in [0, 1] {
        let id = publish(root, &graph_id, runs[i], Layout::Sweep)?;
        let (mut storage, manifest) = read_manifest(root, BINARY_ID, ENTRY, &id)?;
        let other = runs[1 - i].output.profile;
        assert!(!manifest.matches_profile(other));
        // Deliberately derive the recorded bytes under the other policy.
        // Keep both real manifests and their cache hints untouched.
        let mut crossed: Manifest = serde_json::from_slice(&serde_json::to_vec(&*manifest)?)?;
        crossed.index_pack(manifest.blobs().map(|blob| blob.bytes).sum())?;
        crossed.semantic_profile = other.id;
        let other_bytes = serde_json::to_vec(&runs[1 - i].output.provenance)?.len();
        let expected = format!(
            "the derived SSA document has {other_bytes} bytes where {} are recorded",
            manifest.ssa.bytes
        );
        for kind in [SemanticDocument::Ssa, SemanticDocument::Ir] {
            let error = derive_document(root, &id, &mut storage, &crossed, kind, true).unwrap_err();
            assert!(!error.is::<StaleArtifact>());
            assert!(error.to_string().contains(&expected), "{error:#}");
        }
    }
    Ok(())
}

#[test]
fn single_classes_and_already_partial_mixed_bodies_keep_their_status() -> Result<()> {
    let cases: &[(&[u8], SsaStatus)] = &[
        // cvtsi2sd xmm0, edi; ret. Only the integer argument is read.
        (&[0xf2, 0x0f, 0x2a, 0xc7, 0xc3], SsaStatus::Complete),
        // mulsd xmm0, xmm1; ret. Only floating arguments.
        (&[0xf2, 0x0f, 0x59, 0xc1, 0xc3], SsaStatus::Complete),
        // movups [rdi], xmm1; movups xmm0, [rsi]; ret. An unrendered
        // packed return already made the body partial.
        (
            &[0x0f, 0x11, 0x0f, 0x0f, 0x10, 0x06, 0xc3],
            SsaStatus::Partial,
        ),
    ];
    for &(bytes, status) in cases {
        let graph = crate::analysis::test_x64_graph(bytes, ENTRY, ENTRY);
        let old = run(&graph, &NoCallees, previous());
        let new = run(&graph, &NoCallees, profile::current());
        assert_eq!(old.output.provenance.as_ref().unwrap().status, status);
        assert_eq!(old.output.ssa.status(), status);
        let reasons = &old.output.decompilation.unknowns;
        if status == SsaStatus::Partial {
            assert_eq!(reasons.len(), 2, "{reasons:?}");
            assert!(reasons[0].reason.contains("floating-point return value"));
            assert_eq!(reasons[1].reason, REASON);
        } else {
            assert!(reasons.is_empty());
        }
        compare_elf(&graph, &old, &new, false)?;
    }
    Ok(())
}

fn arm_graph(isa: InstructionSet, instructions: &[&[u8]]) -> FunctionGraph {
    let mut graph = crate::ir::arm64e_x1_tests::graph(0, ENTRY, "next");
    graph.format = "elf".into();
    graph.arm_mode = isa.arm_mode();
    if graph.arm_mode.is_some() {
        graph.architecture = "arm".into();
        graph.schema_version = 2;
    } else {
        graph.schema_version = crate::analysis::AARCH64_REGISTER_OFFSET_SCHEMA;
    }
    graph.instruction_count = instructions.len();
    let block = &mut graph.blocks[0];
    let mut record = block.instructions.pop().unwrap();
    let mut address = ENTRY;
    for (i, &bytes) in instructions.iter().enumerate() {
        let decoded = InstructionDecoder::new(isa, bytes, address).decode();
        assert_eq!(decoded.len(), bytes.len());
        record.address = address;
        record.bytes = RecordBytes::new(bytes);
        record.size = bytes.len() as u32;
        record.text = decoded.text(&mut None);
        address += u64::from(record.size);
        record.successors.clear();
        if i + 1 == instructions.len() {
            record.flow = "return".into();
        } else {
            record.successors.push(address);
        }
        block.instructions.push(record.clone());
    }
    graph
}

fn arm_replay(graph: &FunctionGraph, source: &dyn CalleeSource, names: &[&str]) -> Result<()> {
    let old = run(graph, source, previous());
    // Bit 95 adds caller widths to ARM32 graphs and is checked on its own.
    let new = run(graph, source, profile::before_arm32_caller_widths());
    check_mixed(&old.output, names, SsaStatus::Complete);
    for result in [&old, &new] {
        let store = TestStore::new()?;
        let graph_id = crate::store::save_function(&store.0, BINARY_ID, graph)?.artifact_id;
        let id = publish(&store.0, &graph_id, result, Layout::Batch)?;
        verify(&store.0, &id, result, Layout::Batch)?;
    }
    check_mixed(&new.output, names, SsaStatus::Partial);
    compare(&old, &new, true)
}

#[test]
fn aapcs64_mixed_parameters_replay_under_each_pin() -> Result<()> {
    // ldr d1, [x0]; fmul d0, d0, d1; ret
    let a64 = arm_graph(
        InstructionSet::Aarch64,
        &[
            &0xfd40_0001u32.to_le_bytes(),
            &0x1e61_0800u32.to_le_bytes(),
            &0xd65f_03c0u32.to_le_bytes(),
        ],
    );
    arm_replay(&a64, &NoCallees, &["x0", "v0"])
}

#[test]
fn thumb_mixed_parameters_replay_with_the_recorded_float_convention() -> Result<()> {
    struct HardFloat;
    impl CalleeSource for HardFloat {
        fn arm32_vfp_arguments(&self) -> bool {
            true
        }
    }

    // vcvt.s32.f32 s15, s0; vmov r1, s15; add r0, r1; bx lr
    let thumb = arm_graph(
        InstructionSet::Arm32(crate::arm32::ArmMode::Thumb),
        &[
            &[0xfd, 0xee, 0xc0, 0x7a],
            &[0x17, 0xee, 0x90, 0x1a],
            &[0x08, 0x44],
            &[0x70, 0x47],
        ],
    );
    // The same Thumb code without VFP argument evidence does not infer D0.
    let soft = run(&thumb, &NoCallees, profile::before_arm32_caller_widths());
    let doc = soft.output.provenance.as_ref().unwrap();
    assert!(!doc.summary.as_ref().unwrap().mixed_parameter_classes());
    compare(&run(&thumb, &NoCallees, previous()), &soft, false)?;
    arm_replay(&thumb, &HardFloat, &["arm_r0", "arm_d0"])
}

// ARM32 ELF graphs under the current request, in every store layout: the
// profile chosen for them has the caller-width layer (bit 95) and, for A32
// code with a frame of the ARM Procedure Call Standard, the frame layer
// (bit 97). What is published under those pins must replay from either
// document, with the recorded answers of the image (VFP arguments and the
// output layout).
#[test]
fn arm32_graphs_replay_under_the_current_profile_in_every_layout() -> Result<()> {
    use crate::arm32::ArmMode::{Arm, Thumb};
    struct HardFloat;
    impl CalleeSource for HardFloat {
        fn arm32_vfp_arguments(&self) -> bool {
            true
        }
        fn arm32_output_layout(&self) -> bool {
            true
        }
    }
    const WIDTHS: ProfileId = 1 << 95;
    const FRAMES: ProfileId = 1 << 97;
    assert_eq!(profile::current().id & (WIDTHS | FRAMES), WIDTHS | FRAMES);

    // mov ip, sp; push {fp, ip, lr, pc}; sub fp, ip, #4; add r0, r0, r1;
    // ldm sp, {fp, sp, pc}.
    let framed = arm_graph(
        InstructionSet::Arm32(Arm),
        &[
            &0xe1a0_c00du32.to_le_bytes(),
            &0xe92d_d800u32.to_le_bytes(),
            &0xe24c_b004u32.to_le_bytes(),
            &0xe080_0001u32.to_le_bytes(),
            &0xe89d_a800u32.to_le_bytes(),
        ],
    );
    // add r0, r0, r1; bx lr.
    let plain = arm_graph(
        InstructionSet::Arm32(Arm),
        &[&0xe080_0001u32.to_le_bytes(), &0xe12f_ff1eu32.to_le_bytes()],
    );
    // vcvt.s32.f32 s15, s0; vmov r1, s15; add r0, r1; bx lr
    let thumb = arm_graph(
        InstructionSet::Arm32(Thumb),
        &[
            &[0xfd, 0xee, 0xc0, 0x7a],
            &[0x17, 0xee, 0x90, 0x1a],
            &[0x08, 0x44],
            &[0x70, 0x47],
        ],
    );
    for (graph, bits) in [
        (&framed, WIDTHS | FRAMES),
        (&plain, WIDTHS),
        (&thumb, WIDTHS),
    ] {
        for source in [&NoCallees as &dyn CalleeSource, &HardFloat] {
            let result = run(graph, source, profile::current());
            assert_eq!(result.output.profile.id & (WIDTHS | FRAMES), bits);
            assert_eq!(
                profile::profile(result.output.profile.id).map(|found| found.id),
                Some(result.output.profile.id)
            );
            for layout in [Layout::Direct, Layout::Sweep, Layout::Batch] {
                let store = TestStore::new()?;
                let graph_id = crate::store::save_function(&store.0, BINARY_ID, graph)?.artifact_id;
                let id = publish(&store.0, &graph_id, &result, layout)?;
                verify(&store.0, &id, &result, layout)?;
                // Publishing the same run again names the same artifact.
                assert_eq!(publish(&store.0, &graph_id, &result, layout)?, id);
            }
        }
    }
    Ok(())
}

// A 0.2.3 semantic request in a same-version store. Reopening these
// documents must preserve the original split between header and body.
#[test]
fn released_mixed_parameter_profile_keeps_the_original_provenance() -> Result<()> {
    let request = profile::before_arm32_call_arguments();
    assert_eq!(request.id, 0xff0d_c070_1cff_ffff_efff_ffff_ffff_b055);
    let graph = sysv();
    let old = run(&graph, &NoCallees, request);
    check_mixed(&old.output, &["rdi", "xmm0"], SsaStatus::Complete);
    for layout in [Layout::Direct, Layout::Sweep, Layout::Batch] {
        let root = TestStore::new()?;
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let id = publish(&root.0, &graph_id, &old, layout)?;
        verify(&root.0, &id, &old, layout)?;
    }
    Ok(())
}
