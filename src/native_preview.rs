//! Bounded native function analysis over a private, content-identified input.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::Serialize;

use crate::{
    analysis::{self, AnalysisStatus, BoundaryConfidence, Limits},
    artifact::{self, ArtifactKind},
    decompile::{
        self, Coverage, DecompilationStatus, SourceLine, SourceSpan, provenance::Provenance,
        tokens::TokenKind,
    },
    discovery::{self, FunctionCandidate},
    image::Image,
    ir,
    native_view::{ImageSource, SourceIdentity, ViewSelection},
    store,
};

pub const MAX_INSTRUCTIONS: usize = 1024;
pub const MAX_LINES: usize = 128;
pub const MAX_FUNCTIONS: usize = 8;
pub const MAX_INPUT_BYTES: u64 = 128 * 1024 * 1024;
pub const MAX_EVIDENCE_INSTRUCTIONS: usize = 32;
pub const MAX_EVIDENCE_BYTES: usize = 128;
const MAX_EVIDENCE_BATCH_BYTES: usize = 512;
const MAX_EVIDENCE_BATCH_ROWS: usize = 128;
const MAX_LINE_TEXT_BYTES: usize = 64 * 1024;
const MAX_CONTROL_SOURCES_PER_LINE: usize = 16;
const MAX_CONTROL_SOURCES_PER_PREVIEW: usize = 64;
const MAX_CONTROL_SOURCE_ROWS_PER_PREVIEW: usize = 128;

#[derive(Debug, Clone, Copy)]
pub struct PreviewLimits {
    pub max_instructions: usize,
    pub max_lines: usize,
    pub evidence_instructions: usize,
    pub evidence_address: Option<u64>,
}

#[derive(Clone, Copy)]
struct EvidenceBudget {
    bytes: usize,
    rows: usize,
}

impl EvidenceBudget {
    fn single() -> Self {
        Self {
            bytes: MAX_EVIDENCE_BYTES,
            rows: MAX_EVIDENCE_INSTRUCTIONS,
        }
    }

    fn batch() -> Self {
        Self {
            bytes: MAX_EVIDENCE_BATCH_BYTES,
            rows: MAX_EVIDENCE_BATCH_ROWS,
        }
    }

    fn consume(&mut self, window: &InstructionEvidence) {
        self.bytes = self.bytes.saturating_sub(window.returned_bytes);
        self.rows = self.rows.saturating_sub(window.returned_instructions);
    }
}

impl Default for PreviewLimits {
    fn default() -> Self {
        Self {
            max_instructions: 256,
            max_lines: 64,
            evidence_instructions: 0,
            evidence_address: None,
        }
    }
}

impl PreviewLimits {
    fn validate(self) -> Result<()> {
        ensure!(
            (1..=MAX_INSTRUCTIONS).contains(&self.max_instructions)
                && (1..=MAX_LINES).contains(&self.max_lines)
                && self.evidence_instructions <= MAX_EVIDENCE_INSTRUCTIONS
                && (self.evidence_instructions > 0 || self.evidence_address.is_none()),
            "native preview limits exceed the supported bounds"
        );
        Ok(())
    }
}

#[derive(Clone, Serialize)]
pub struct EntryPreview {
    pub status: DecompilationStatus,
    pub artifact_sha256: String,
    pub size: u64,
    pub storage: &'static str,
    pub analysis_scope: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<ArtifactKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate: Option<FunctionCandidate>,
    /// Caller-provided preferred virtual address, separate from discovery evidence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_address: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boundary_confidence: Option<BoundaryConfidence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selection: Option<ViewSelection>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SourceIdentity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_status: Option<AnalysisStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decompilation_status: Option<DecompilationStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coverage: Option<Coverage>,
    pub output_truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction_evidence: Option<InstructionEvidence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_sources_are: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_citation_next: Option<&'static str>,
    pub lines: Vec<PreviewLine>,
    pub observed: Vec<ObservedInstruction>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Clone, Serialize)]
pub struct ObservedInstruction {
    pub address: u64,
    pub size: u32,
    pub source_index: u32,
    pub file_offset: u64,
    pub data_base64: String,
}

#[derive(Clone, Serialize)]
pub struct InstructionEvidence {
    pub status: &'static str,
    pub scope: &'static str,
    pub requested_instructions: usize,
    pub returned_instructions: usize,
    pub returned_bytes: usize,
    pub max_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_address: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_address: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_address: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
}

impl InstructionEvidence {
    fn unavailable(limits: PreviewLimits, address: Option<u64>) -> Option<Self> {
        (limits.evidence_instructions > 0).then_some(Self {
            status: "unsupported",
            scope: "contiguous_recorded_instructions_from_start",
            requested_instructions: limits.evidence_instructions,
            returned_instructions: 0,
            returned_bytes: 0,
            max_bytes: MAX_EVIDENCE_BYTES,
            start_address: limits.evidence_address.or(address),
            end_address: None,
            next_address: None,
            reason: Some("native_analysis_unavailable"),
        })
    }
}

#[derive(Clone, Serialize)]
pub struct PreviewLine {
    #[serde(flatten)]
    pub line: SourceLine,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_is: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_citation_status: Option<&'static str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub control_sources: Vec<ControlSource>,
}

#[derive(Clone, Serialize)]
pub struct ControlSource {
    #[serde(flatten)]
    pub instruction: SourceSpan,
    pub source_index: u32,
    pub file_offset: u64,
}

#[derive(Serialize)]
pub struct FunctionPreviews {
    pub status: DecompilationStatus,
    pub previews: Vec<EntryPreview>,
}

/// Preview the executable header entry from one transient copy. The source
/// path must be authorized by the caller. The result contains no store pins.
pub fn preview_native_entry(
    source: &Path,
    store_root: &Path,
    max_input_bytes: u64,
    limits: PreviewLimits,
) -> Result<EntryPreview> {
    preview(source, store_root, max_input_bytes, limits, None, None)
}

/// Preview reachable code from the caller's preferred virtual address.
/// Only this supplied address and its traversal are evaluated.
pub fn preview_native_function(
    source: &Path,
    store_root: &Path,
    max_input_bytes: u64,
    address: u64,
    limits: PreviewLimits,
) -> Result<EntryPreview> {
    preview(
        source,
        store_root,
        max_input_bytes,
        limits,
        Some(address),
        None,
    )
}

/// Preview supplied addresses in order from one transient copy and image.
pub fn preview_native_functions(
    source: &Path,
    store_root: &Path,
    max_input_bytes: u64,
    addresses: &[u64],
    limits: PreviewLimits,
    fileset_ordinal: Option<usize>,
) -> Result<FunctionPreviews> {
    let first = first_address(addresses, limits)?;
    let input = store::transient_input(source, store_root, max_input_bytes.min(MAX_INPUT_BYTES))?;
    let mut base = new_preview(
        input.binary_id.clone(),
        input.size,
        "transient",
        Some(first),
        limits,
    );
    let image = open_local_preview(&input.path, fileset_ordinal, &mut base);
    Ok(analyze_group(image, base, addresses, limits))
}

/// Preview code in a member of a transient copy of a local Mach-O collection.
pub fn preview_fileset_function(
    source: &Path,
    store_root: &Path,
    max_input_bytes: u64,
    ordinal: usize,
    address: u64,
    limits: PreviewLimits,
) -> Result<EntryPreview> {
    preview(
        source,
        store_root,
        max_input_bytes,
        limits,
        Some(address),
        Some(ordinal),
    )
}

/// Preview an already verified store snapshot or selected view. The resolver
/// supplies verified backing snapshots. No new analysis artifact is published.
pub fn preview_verified_native_function(
    path: &Path,
    artifact_sha256: &str,
    address: u64,
    limits: PreviewLimits,
    mut resolve: impl FnMut(&str) -> Result<PathBuf>,
) -> Result<EntryPreview> {
    preview_verified_native_function_with_limits(path, artifact_sha256, address, limits, |id, _| {
        resolve(id)
    })
}

/// Like [`preview_verified_native_function`], passing the per-object byte limit
/// to the snapshot resolver before it verifies a dependency.
pub fn preview_verified_native_function_with_limits(
    path: &Path,
    artifact_sha256: &str,
    address: u64,
    limits: PreviewLimits,
    resolve: impl FnMut(&str, Option<u64>) -> Result<PathBuf>,
) -> Result<EntryPreview> {
    limits.validate()?;
    store::validate_binary_id(artifact_sha256)?;
    let mut preview = new_preview(
        artifact_sha256.to_owned(),
        fs::metadata(path)?.len(),
        "snapshot",
        Some(address),
        limits,
    );
    let result = (|| {
        if let Some(image) = open_verified_preview(path, artifact_sha256, resolve, &mut preview)? {
            analyze_image(
                &image,
                limits,
                EvidenceBudget::single(),
                &mut None,
                &mut preview,
            )?;
        }
        Ok(())
    })();
    Ok(finish_preview(preview, result))
}

/// Preview supplied addresses using one verified snapshot or selected view.
pub fn preview_verified_native_functions(
    path: &Path,
    artifact_sha256: &str,
    addresses: &[u64],
    limits: PreviewLimits,
    mut resolve: impl FnMut(&str) -> Result<PathBuf>,
) -> Result<FunctionPreviews> {
    preview_verified_native_functions_with_limits(
        path,
        artifact_sha256,
        addresses,
        limits,
        |id, _| resolve(id),
    )
}

/// Like [`preview_verified_native_functions`], passing the per-object byte limit
/// to the snapshot resolver before it verifies a dependency.
pub fn preview_verified_native_functions_with_limits(
    path: &Path,
    artifact_sha256: &str,
    addresses: &[u64],
    limits: PreviewLimits,
    resolve: impl FnMut(&str, Option<u64>) -> Result<PathBuf>,
) -> Result<FunctionPreviews> {
    let first = first_address(addresses, limits)?;
    store::validate_binary_id(artifact_sha256)?;
    let mut base = new_preview(
        artifact_sha256.to_owned(),
        fs::metadata(path)?.len(),
        "snapshot",
        Some(first),
        limits,
    );
    let image = open_verified_preview(path, artifact_sha256, resolve, &mut base);
    Ok(analyze_group(image, base, addresses, limits))
}

fn first_address(addresses: &[u64], limits: PreviewLimits) -> Result<u64> {
    limits.validate()?;
    ensure!(
        (1..=MAX_FUNCTIONS).contains(&addresses.len()),
        "native preview needs 1..={MAX_FUNCTIONS} addresses"
    );
    ensure!(
        addresses.len() == 1 || limits.evidence_address.is_none(),
        "evidence_address requires one requested function address"
    );
    Ok(addresses[0])
}

fn open_verified_preview(
    path: &Path,
    artifact_sha256: &str,
    resolve: impl FnMut(&str, Option<u64>) -> Result<PathBuf>,
    preview: &mut EntryPreview,
) -> Result<Option<Image>> {
    let kind = artifact::kind(path)?;
    preview.kind = Some(kind);
    if !matches!(
        kind,
        ArtifactKind::MachOFilesetView
            | ArtifactKind::MachOSliceView
            | ArtifactKind::DyldCacheView
            | ArtifactKind::RawFirmwareView
    ) && !standalone(kind, path)?
    {
        preview.status = DecompilationStatus::Unsupported;
        preview.message = Some(
            "Native preview requires a standalone executable or a selected image view.".to_owned(),
        );
        return Ok(None);
    }
    let (image, sources, selection) =
        ImageSource::open_verified_with_limits(path, artifact_sha256, resolve)?;
    preview.sources = sources;
    preview.selection = selection;
    Ok(Some(image))
}

fn analyze_group(
    image: Result<Option<Image>>,
    mut base: EntryPreview,
    addresses: &[u64],
    limits: PreviewLimits,
) -> FunctionPreviews {
    let image = match image {
        Ok(image) => image,
        Err(error) => {
            base = finish_preview(base, Err(error));
            None
        }
    };
    let mut callees = None;
    let mut evidence_budget = EvidenceBudget::batch();
    let previews: Vec<_> = addresses
        .iter()
        .map(|&address| {
            let mut preview = base.clone();
            preview.requested_address = Some(address);
            preview.instruction_evidence = InstructionEvidence::unavailable(limits, Some(address));
            if let Some(image) = &image {
                let result =
                    analyze_image(image, limits, evidence_budget, &mut callees, &mut preview);
                if let Some(window) = &preview.instruction_evidence {
                    evidence_budget.consume(window);
                }
                return finish_preview(preview, result);
            }
            preview
        })
        .collect();
    let first = previews[0].status;
    let status = if previews.iter().all(|preview| preview.status == first) {
        first
    } else {
        DecompilationStatus::Partial
    };
    FunctionPreviews { status, previews }
}

fn preview(
    source: &Path,
    store_root: &Path,
    max_input_bytes: u64,
    limits: PreviewLimits,
    address: Option<u64>,
    fileset_ordinal: Option<usize>,
) -> Result<EntryPreview> {
    limits.validate()?;
    let input = store::transient_input(source, store_root, max_input_bytes.min(MAX_INPUT_BYTES))?;
    let mut preview = new_preview(
        input.binary_id.clone(),
        input.size,
        "transient",
        address,
        limits,
    );
    let result = (|| {
        if let Some(image) = open_local_preview(&input.path, fileset_ordinal, &mut preview)? {
            analyze_image(
                &image,
                limits,
                EvidenceBudget::single(),
                &mut None,
                &mut preview,
            )?;
        }
        Ok(())
    })();
    Ok(finish_preview(preview, result))
}

fn new_preview(
    id: String,
    size: u64,
    storage: &'static str,
    address: Option<u64>,
    limits: PreviewLimits,
) -> EntryPreview {
    EntryPreview {
        status: DecompilationStatus::Failed,
        artifact_sha256: id,
        size,
        storage,
        analysis_scope: if address.is_some() {
            "native_requested_address"
        } else {
            "native_image_entry"
        },
        kind: None,
        architecture: None,
        candidate: None,
        requested_address: address,
        boundary_confidence: None,
        selection: None,
        sources: Vec::new(),
        graph_status: None,
        decompilation_status: None,
        coverage: None,
        output_truncated: false,
        instruction_evidence: InstructionEvidence::unavailable(limits, address),
        control_sources_are: None,
        control_citation_next: None,
        lines: Vec::new(),
        observed: Vec::new(),
        warnings: Vec::new(),
        message: None,
    }
}

fn finish_preview(mut preview: EntryPreview, result: Result<()>) -> EntryPreview {
    if let Err(error) = result {
        preview.status = if crate::image::unsupported_native_layout(&error) {
            DecompilationStatus::Unsupported
        } else {
            DecompilationStatus::Failed
        };
        preview.message = Some(format!("{error:#}").chars().take(512).collect());
    }
    preview
}

fn standalone(kind: ArtifactKind, path: &Path) -> Result<bool> {
    Ok(match kind {
        ArtifactKind::Elf
        | ArtifactKind::Pe
        | ArtifactKind::PsxExe
        | ArtifactKind::Dol
        | ArtifactKind::Xbe => true,
        ArtifactKind::MachO => artifact::inspect(path, 0)?.fat.is_none(),
        _ => false,
    })
}

fn open_local_preview(
    path: &Path,
    fileset_ordinal: Option<usize>,
    preview: &mut EntryPreview,
) -> Result<Option<Image>> {
    let kind = artifact::kind(path)?;
    preview.kind = Some(kind);
    if let Some(ordinal) = fileset_ordinal {
        if kind != ArtifactKind::MachOFileset {
            preview.status = DecompilationStatus::Unsupported;
            preview.message = Some("A fileset ordinal requires a Mach-O fileset input.".to_owned());
            return Ok(None);
        }
        let image = Image::open_fileset(path, ordinal, true)?;
        preview.selection = Some(ViewSelection::MachoFileset { ordinal });
        preview.sources.push(SourceIdentity {
            source_index: 0,
            sha256: preview.artifact_sha256.clone(),
            size: preview.size,
        });
        return Ok(Some(image));
    }
    if !standalone(kind, path)? {
        preview.status = DecompilationStatus::Unsupported;
        preview.message = Some(
            if preview.requested_address.is_some() {
                "Native function preview requires a supported standalone ELF, PE, thin Mach-O, PS-X EXE, Xbox XBE, or GameCube/Wii DOL."
            } else {
                "Native entry preview requires a supported standalone ELF, PE, thin Mach-O, PS-X EXE, Xbox XBE, or GameCube/Wii DOL."
            }
            .to_owned(),
        );
        return Ok(None);
    }
    let mut image = Image::open(path)?;
    image.require_preview_stack_failure_proof();
    Ok(Some(image))
}

fn analyze_image(
    image: &Image,
    limits: PreviewLimits,
    evidence_budget: EvidenceBudget,
    callees: &mut Option<decompile::callees::CalleeNames>,
    preview: &mut EntryPreview,
) -> Result<()> {
    preview.architecture = Some(image.info.architecture.clone());
    if let Some(address) = preview.requested_address.or(image.info.entry)
        && let Some(encryption) = image.encryption_at(address)
    {
        preview.status = DecompilationStatus::Unsupported;
        preview.message = Some(encryption.target_message(address));
        return Ok(());
    }
    if !analysis::supports(image) {
        preview.status = DecompilationStatus::Unsupported;
        preview.message = Some("Instruction set is unsupported for native preview.".to_owned());
        return Ok(());
    }
    let (entry, mode) = if let Some(address) = preview.requested_address {
        if !image.is_executable_address(address) {
            preview.status = DecompilationStatus::Unsupported;
            preview.message =
                Some("The requested address is outside file-backed executable code.".to_owned());
            return Ok(());
        }
        (address, None)
    } else {
        let Some(candidate) = discovery::native_entry_candidate(image)? else {
            preview.status = DecompilationStatus::Unsupported;
            preview.message = Some("No supported file-backed executable header entry.".to_owned());
            return Ok(());
        };
        let target = (candidate.address, candidate.arm_mode);
        preview.candidate = Some(candidate);
        target
    };
    let graph = analysis::analyze_function_with_profile(
        image,
        entry,
        Limits {
            max_instructions: limits.max_instructions,
            max_blocks: limits.max_instructions.min(64),
        },
        analysis::AnalysisProfile::Current,
        mode,
    )?;
    if preview.requested_address.is_some() {
        preview.boundary_confidence = Some(graph.boundary_confidence);
    }
    preview.graph_status = Some(graph.status);
    preview.warnings = graph
        .warnings
        .iter()
        .take(8)
        .map(|message| message.chars().take(256).collect())
        .collect();
    // Read names from the preview's private image, without starting a
    // stored symbol scan or materializing an analysis artifact.
    let callees =
        callees.get_or_insert_with(|| decompile::callees::CalleeNames::build(image, None));
    let render = |callees: &decompile::callees::CalleeNames| {
        let context = decompile::pipeline::Context::current();
        decompile::pipeline::run_with(&graph, &context, callees)
    };
    let output = if preview.storage == "transient" && preview.selection.is_none() {
        callees.with_macho_preview_stack_failure(image, &graph.call_targets, render)
    } else {
        render(callees)
    };
    let rendered = output.decompilation;
    let provenance = output.provenance;
    preview.decompilation_status = Some(rendered.status);
    preview.coverage = Some(rendered.coverage);

    let mut lines = Vec::new();
    let mut text_bytes = 0;
    for line in rendered.lines {
        text_bytes += line.text.len();
        if lines.len() >= limits.max_lines || text_bytes > MAX_LINE_TEXT_BYTES {
            preview.output_truncated = true;
            break;
        }
        lines.push(line);
    }
    let mut spans = BTreeMap::new();
    if let Some(instruction) = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .find(|instruction| instruction.address == entry)
    {
        spans.insert((entry, instruction.size), instruction.bytes.to_hex());
    }
    for span in lines.iter().filter_map(|line| line.source.as_ref()) {
        spans.insert((span.address, span.size), span.bytes.clone());
    }
    let mut observed = spans
        .into_iter()
        .map(|((address, size), expected)| {
            observed_instruction(
                image,
                &preview.sources,
                &SourceSpan {
                    address,
                    size,
                    bytes: expected.to_owned(),
                },
            )
            .map(|row| ((address, size), row))
        })
        .collect::<Result<BTreeMap<_, _>>>()
        .context("verifying native preview source evidence")?;
    let terminators = graph
        .blocks
        .iter()
        .filter_map(|block| block.instructions.last())
        .filter(|instruction| instruction.flow == "conditional_branch")
        .map(|instruction| {
            (
                (instruction.address, instruction.size),
                SourceSpan {
                    address: instruction.address,
                    size: instruction.size,
                    bytes: instruction.bytes.to_hex(),
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    let mut control_seen = BTreeSet::new();
    let mut control_rows_total = 0;
    let lines = lines
        .into_iter()
        .map(|line| {
            let (sites, mut partial, mut truncated, is_condition) =
                control_sites(&line, provenance.as_deref(), &terminators);
            let mut control_sources = Vec::new();
            for site in sites {
                let key = (site.address, site.size);
                if control_sources.len() >= MAX_CONTROL_SOURCES_PER_LINE
                    || control_rows_total >= MAX_CONTROL_SOURCE_ROWS_PER_PREVIEW
                    || (control_seen.len() >= MAX_CONTROL_SOURCES_PER_PREVIEW
                        && !control_seen.contains(&key))
                {
                    truncated = true;
                    break;
                }
                let verified = if let Some(row) = observed.get(&key) {
                    let expected = ir::decode_hex(&site.bytes);
                    let actual = STANDARD.decode(&row.data_base64).ok();
                    (expected == actual).then(|| row.clone())
                } else {
                    observed_instruction(image, &preview.sources, &site).ok()
                };
                match verified {
                    Some(row) => {
                        control_sources.push(ControlSource {
                            instruction: site.clone(),
                            source_index: row.source_index,
                            file_offset: row.file_offset,
                        });
                        observed.entry(key).or_insert(row);
                        control_seen.insert(key);
                        control_rows_total += 1;
                    }
                    None => partial = true,
                }
            }
            PreviewLine {
                source_is: (is_condition && line.source.is_some())
                    .then_some("lowest_cited_instruction"),
                control_citation_status: is_condition.then_some(if truncated && partial {
                    "partial_truncated"
                } else if truncated {
                    "truncated"
                } else if partial {
                    "partial"
                } else {
                    "verified_cited_transfers"
                }),
                control_sources,
                line,
            }
        })
        .collect::<Vec<_>>();
    if lines
        .iter()
        .any(|line| line.control_citation_status.is_some())
    {
        preview.control_sources_are = Some("conditional_transfer_bytes_for_cited_tokens_only");
    }
    if lines.iter().any(|line| {
        matches!(
            line.control_citation_status,
            Some("truncated" | "partial_truncated")
        )
    }) {
        preview.control_citation_next = Some(
            "Import the same input, then use its binary_id with instructions_at and an address/window to inspect omitted branches and predicate instructions.",
        );
    }
    if limits.evidence_instructions > 0 {
        let start = limits.evidence_address.unwrap_or(entry);
        let (window, rows) = collect_instruction_window(
            graph.blocks.iter().flat_map(|block| &block.instructions),
            start,
            limits.evidence_instructions,
            evidence_budget,
            |span| observed_instruction(image, &preview.sources, span),
        );
        for row in rows {
            observed.entry((row.address, row.size)).or_insert(row);
        }
        preview.instruction_evidence = Some(window);
    }
    preview.status = match rendered.status {
        DecompilationStatus::Complete if preview.output_truncated => DecompilationStatus::Partial,
        status => status,
    };
    preview.lines = lines;
    preview.observed = observed.into_values().collect();
    Ok(())
}

fn observed_instruction(
    image: &Image,
    sources: &[SourceIdentity],
    span: &SourceSpan,
) -> Result<ObservedInstruction> {
    let bytes = image.read_code_evidence(span.address, span.size as usize)?;
    ensure!(
        bytes.bytes.len() == span.size as usize
            && ir::decode_hex(&span.bytes).as_deref() == Some(bytes.bytes.as_slice()),
        "source evidence differs from the decoded instruction at 0x{:x}",
        span.address
    );
    if !sources.is_empty() {
        ensure!(
            sources.iter().any(|source| {
                source.source_index == bytes.source_index
                    && bytes
                        .file_offset
                        .checked_add(u64::from(span.size))
                        .is_some_and(|end| end <= source.size)
            }),
            "native preview has no verified backing range for 0x{:x}",
            span.address
        );
    }
    Ok(ObservedInstruction {
        address: span.address,
        size: span.size,
        source_index: bytes.source_index,
        file_offset: bytes.file_offset,
        data_base64: STANDARD.encode(bytes.bytes),
    })
}

fn collect_instruction_window<'a>(
    records: impl IntoIterator<Item = &'a analysis::InstructionRecord>,
    start: u64,
    requested: usize,
    budget: EvidenceBudget,
    mut verify: impl FnMut(&SourceSpan) -> Result<ObservedInstruction>,
) -> (InstructionEvidence, Vec<ObservedInstruction>) {
    let mut index = BTreeMap::<u64, Option<&analysis::InstructionRecord>>::new();
    for record in records {
        let slot = index.entry(record.address).or_insert(Some(record));
        if slot
            .as_ref()
            .is_some_and(|prior| prior.size != record.size || prior.bytes != record.bytes)
        {
            *slot = None;
        }
    }
    let mut window = InstructionEvidence {
        status: "partial",
        scope: "contiguous_recorded_instructions_from_start",
        requested_instructions: requested,
        returned_instructions: 0,
        returned_bytes: 0,
        max_bytes: MAX_EVIDENCE_BYTES.min(budget.bytes),
        start_address: Some(start),
        end_address: None,
        next_address: None,
        reason: None,
    };
    let mut rows = Vec::new();
    let mut cursor = start;
    loop {
        if rows.len() == requested {
            window.status = "complete";
            window.next_address = index.get(&cursor).and_then(|record| record.map(|_| cursor));
            break;
        }
        let record = match index.get(&cursor) {
            Some(Some(record)) => record,
            Some(None) => {
                window.status = if rows.is_empty() {
                    "unsupported"
                } else {
                    "partial"
                };
                window.reason = Some("ambiguous_recorded_instruction");
                break;
            }
            None => {
                window.status = if rows.is_empty() {
                    "unsupported"
                } else {
                    "partial"
                };
                window.reason = Some(if rows.is_empty() {
                    "start_not_recorded"
                } else if index.range(cursor..).next().is_some() {
                    "recorded_code_gap"
                } else {
                    "recorded_prefix_ended"
                });
                break;
            }
        };
        let Some(next) = cursor.checked_add(u64::from(record.size)) else {
            window.reason = Some("instruction_address_overflow");
            break;
        };
        if record.size == 0 {
            window.reason = Some("zero_sized_recorded_instruction");
            break;
        }
        if rows.len() >= budget.rows {
            window.status = "truncated";
            window.reason = Some("batch_row_cap");
            window.next_address = Some(cursor);
            break;
        }
        if window.returned_bytes + record.size as usize > window.max_bytes {
            window.status = "truncated";
            window.reason = Some(if budget.bytes < MAX_EVIDENCE_BYTES {
                "batch_byte_cap"
            } else {
                "byte_cap"
            });
            window.next_address = Some(cursor);
            break;
        }
        let span = SourceSpan {
            address: record.address,
            size: record.size,
            bytes: record.bytes.to_hex(),
        };
        let Ok(row) = verify(&span) else {
            window.reason = Some("original_bytes_unavailable_or_mismatched");
            break;
        };
        window.returned_instructions += 1;
        window.returned_bytes += record.size as usize;
        rows.push(row);
        cursor = next;
        window.end_address = Some(cursor);
    }
    (window, rows)
}

fn control_sites(
    line: &SourceLine,
    provenance: Option<&Provenance>,
    terminators: &BTreeMap<(u64, u32), SourceSpan>,
) -> (Vec<SourceSpan>, bool, bool, bool) {
    let mut is_condition = false;
    let mut partial = false;
    let mut truncated = false;
    let mut seen = BTreeSet::new();
    let mut sites = Vec::new();
    for token in &line.tokens {
        let Some(end) = (token.start as usize).checked_add(token.len as usize) else {
            continue;
        };
        let text = line.text.get(token.start as usize..end);
        let control_token = if !is_condition {
            token.kind == TokenKind::Keyword && matches!(text, Some("if" | "while"))
        } else {
            token.kind == TokenKind::Operator && matches!(text, Some("&&" | "||"))
        };
        if !control_token {
            continue;
        }
        is_condition = true;
        let Some(provenance) = provenance else {
            partial = true;
            continue;
        };
        if token.origin_truncated {
            partial = true;
            continue;
        }
        let [index] = provenance.members(token.origin) else {
            partial = true;
            continue;
        };
        let Some(&(address, size, _)) = provenance.instructions.get(*index as usize) else {
            partial = true;
            continue;
        };
        let Some(span) = terminators.get(&(address, size)) else {
            partial = true;
            continue;
        };
        if seen.insert((address, size)) {
            if sites.len() >= MAX_CONTROL_SOURCES_PER_LINE {
                truncated = true;
                continue;
            }
            sites.push(span.clone());
        }
    }
    if !is_condition
        && (line.text.trim_start().starts_with("if (")
            || line.text.trim_start().starts_with("while ("))
    {
        is_condition = true;
        partial = true;
    }
    (sites, partial, truncated, is_condition)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::BoundaryConfidence,
        decompile::{origin::Basis, provenance::Counts, tokens::Token},
        ssa::SsaStatus,
    };

    fn compound_fixture(
        gates: usize,
    ) -> (SourceLine, Provenance, BTreeMap<(u64, u32), SourceSpan>) {
        let text = format!(
            "if ({}) return v1;",
            (0..gates)
                .map(|index| format!("p{index}"))
                .collect::<Vec<_>>()
                .join(" || ")
        );
        let mut tokens = vec![Token {
            start: 0,
            len: 2,
            kind: TokenKind::Keyword,
            origin: 1,
            basis: Basis::Derived,
            origin_truncated: false,
            entity: None,
            assumption: None,
        }];
        for (index, (start, _)) in text.match_indices("||").enumerate() {
            tokens.push(Token {
                start: start as u32,
                len: 2,
                kind: TokenKind::Operator,
                origin: (index + 2) as u32,
                basis: Basis::Derived,
                origin_truncated: false,
                entity: None,
                assumption: None,
            });
        }
        let line = SourceLine {
            text,
            source: Some(SourceSpan {
                address: 0xffc,
                size: 4,
                bytes: "00000094".to_owned(),
            }),
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens,
        };
        let instructions = (0..gates)
            .map(|index| (0x1000 + 4 * index as u64, 4, 0))
            .collect::<Vec<_>>();
        let origins = std::iter::once(Vec::new())
            .chain((0..gates).map(|index| vec![index as u32]))
            .collect();
        let provenance = Provenance {
            schema_version: 1,
            source_schema_version: 1,
            entry: 0x1000,
            status: SsaStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instructions,
            origins,
            truncated_origins: Vec::new(),
            summary: None,
            calls: Vec::new(),
            assumptions: Vec::new(),
            issues: Vec::new(),
            omitted_issues: 0,
            confidence: None,
            counts: Counts::default(),
        };
        let terminators = (0..gates)
            .map(|index| {
                let address = 0x1000 + 4 * index as u64;
                (
                    (address, 4),
                    SourceSpan {
                        address,
                        size: 4,
                        bytes: "00000035".to_owned(),
                    },
                )
            })
            .collect();
        (line, provenance, terminators)
    }

    #[test]
    fn compound_condition_cites_each_conditional_transfer_and_keeps_source() {
        let (line, provenance, terminators) = compound_fixture(4);
        let original_text = line.text.clone();
        let original_source = line.source.clone();
        let (sites, partial, truncated, is_condition) =
            control_sites(&line, Some(&provenance), &terminators);
        assert!(is_condition);
        assert!(!partial);
        assert!(!truncated);
        assert_eq!(
            sites.iter().map(|site| site.address).collect::<Vec<_>>(),
            [0x1000, 0x1004, 0x1008, 0x100c]
        );
        assert!(sites.iter().all(|site| site.bytes == "00000035"));
        assert_eq!(line.text, original_text);
        assert_eq!(line.source, original_source);
        assert_eq!(line.source.as_ref().unwrap().address, 0xffc);
    }

    #[test]
    fn missing_and_capped_control_origins_are_explicit() {
        let (line, provenance, terminators) = compound_fixture(4);
        let (sites, partial, truncated, is_condition) = control_sites(&line, None, &terminators);
        assert!(is_condition);
        assert!(partial);
        assert!(!truncated);
        assert!(sites.is_empty());
        let mut missing = terminators.clone();
        missing.remove(&(0x1008, 4));
        let (sites, partial, truncated, _) = control_sites(&line, Some(&provenance), &missing);
        assert_eq!(sites.len(), 3);
        assert!(partial);
        assert!(!truncated);
        let (line, provenance, terminators) = compound_fixture(MAX_CONTROL_SOURCES_PER_LINE + 1);
        let (sites, partial, truncated, _) = control_sites(&line, Some(&provenance), &terminators);
        assert_eq!(sites.len(), MAX_CONTROL_SOURCES_PER_LINE);
        assert!(!partial);
        assert!(truncated);
    }

    fn instruction_records(count: usize) -> Vec<analysis::InstructionRecord> {
        (0..count)
            .map(|index| analysis::InstructionRecord {
                address: 0x1000 + 4 * index as u64,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex("14010035").unwrap(),
                text: "cbnz w20, 0x1100".to_owned(),
                flow: "conditional_branch".into(),
                successors: smallvec::SmallVec::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            })
            .collect()
    }

    fn authored_byte_read(span: &SourceSpan) -> Result<ObservedInstruction> {
        ensure!(
            ir::decode_hex(&span.bytes).as_deref() == Some(&[0x14, 0x01, 0x00, 0x35][..]),
            "authored bytes do not match"
        );
        Ok(ObservedInstruction {
            address: span.address,
            size: span.size,
            source_index: 0,
            file_offset: span.address - 0x1000,
            data_base64: STANDARD.encode([0x14, 0x01, 0x00, 0x35]),
        })
    }

    #[test]
    fn instruction_window_is_contiguous_verified_and_paged() {
        let records = instruction_records(21);
        let (window, rows) = collect_instruction_window(
            &records,
            0x1000,
            20,
            EvidenceBudget::single(),
            authored_byte_read,
        );
        assert_eq!(window.status, "complete");
        assert_eq!(window.returned_instructions, 20);
        assert_eq!(window.returned_bytes, 80);
        assert_eq!(window.end_address, Some(0x1050));
        assert_eq!(window.next_address, Some(0x1050));
        assert_eq!(rows.len(), 20);
        assert!(rows.iter().enumerate().all(|(index, row)| {
            row.address == 0x1000 + 4 * index as u64 && row.file_offset == 4 * index as u64
        }));
        let (next, rows) = collect_instruction_window(
            &records,
            window.next_address.unwrap(),
            20,
            EvidenceBudget::single(),
            authored_byte_read,
        );
        assert_eq!(next.status, "partial");
        assert_eq!(next.reason, Some("recorded_prefix_ended"));
        assert_eq!(rows.len(), 1);
    }

    #[test]
    fn instruction_window_reports_byte_cap_gap_and_unverified_bytes() {
        let records = instruction_records(21);
        let (capped, rows) = collect_instruction_window(
            &records,
            0x1000,
            20,
            EvidenceBudget {
                bytes: 16,
                rows: 32,
            },
            authored_byte_read,
        );
        assert_eq!(capped.status, "truncated");
        assert_eq!(capped.reason, Some("batch_byte_cap"));
        assert_eq!(capped.next_address, Some(0x1010));
        assert_eq!(rows.len(), 4);
        let mut gap = instruction_records(3);
        gap[2].address = 0x100c;
        let (partial, rows) = collect_instruction_window(
            &gap,
            0x1000,
            3,
            EvidenceBudget::single(),
            authored_byte_read,
        );
        assert_eq!(partial.status, "partial");
        assert_eq!(partial.reason, Some("recorded_code_gap"));
        assert_eq!(rows.len(), 2);
        let (partial, rows) =
            collect_instruction_window(&records, 0x1000, 3, EvidenceBudget::single(), |_| {
                anyhow::bail!("original bytes mismatch")
            });
        assert_eq!(partial.status, "partial");
        assert_eq!(
            partial.reason,
            Some("original_bytes_unavailable_or_mismatched")
        );
        assert!(rows.is_empty());
    }

    #[test]
    fn batched_instruction_evidence_stays_within_aggregate_budgets() {
        let records = instruction_records(21);
        let mut budget = EvidenceBudget::batch();
        let mut windows = Vec::new();
        for _ in 0..MAX_FUNCTIONS {
            let (window, _) =
                collect_instruction_window(&records, 0x1000, 20, budget, authored_byte_read);
            budget.consume(&window);
            windows.push(window);
        }
        assert!(
            windows[..6]
                .iter()
                .all(|window| window.status == "complete")
        );
        assert_eq!(windows[6].status, "truncated");
        assert_eq!(windows[6].returned_instructions, 8);
        assert_eq!(windows[7].status, "truncated");
        assert_eq!(windows[7].returned_instructions, 0);
        assert_eq!(windows[7].next_address, Some(0x1000));
        assert_eq!(
            windows
                .iter()
                .map(|window| window.returned_bytes)
                .sum::<usize>(),
            512
        );
        assert_eq!(
            windows
                .iter()
                .map(|window| window.returned_instructions)
                .sum::<usize>(),
            128
        );
    }

    #[test]
    fn native_preview_matches_current_for_a_system_v_double_result() -> Result<()> {
        let mut bytes = crate::strings::fixtures::elf64();
        // cvtsi2sd xmm0, edi; ret
        bytes[0x100..0x105].copy_from_slice(&[0xf2, 0x0f, 0x2a, 0xc7, 0xc3]);
        let entry = 0x400100;
        let limits = PreviewLimits::default();
        let mut preview = new_preview(
            "a".repeat(64),
            bytes.len() as u64,
            "transient",
            Some(entry),
            limits,
        );
        let image = Image::open_snapshot_bytes(Path::new("double.elf"), bytes.into())?;
        let mut callees = None;
        analyze_image(
            &image,
            limits,
            EvidenceBudget::single(),
            &mut callees,
            &mut preview,
        )?;
        let graph = analysis::analyze_function(
            &image,
            entry,
            Limits {
                max_instructions: limits.max_instructions,
                max_blocks: 64,
            },
        )?;
        let current = decompile::pipeline::run_with(
            &graph,
            &decompile::pipeline::Context::current(),
            callees.as_ref().unwrap(),
        )
        .decompilation;
        assert!(
            current.text().contains("return /*double*/"),
            "{}",
            current.text()
        );
        assert_eq!(
            preview
                .lines
                .iter()
                .map(|line| &line.line.text)
                .collect::<Vec<_>>(),
            current
                .lines
                .iter()
                .map(|line| &line.text)
                .collect::<Vec<_>>()
        );
        assert_eq!(preview.decompilation_status, Some(current.status));
        Ok(())
    }

    #[test]
    fn default_preview_omits_instruction_window() {
        let preview = new_preview(
            "a".repeat(64),
            0,
            "transient",
            Some(0x1000),
            PreviewLimits::default(),
        );
        let value = serde_json::to_value(preview).unwrap();
        assert!(value.get("instruction_evidence").is_none());
    }

    #[test]
    fn evidence_cursor_rejects_multi_address_request() {
        let limits = PreviewLimits {
            evidence_instructions: 1,
            evidence_address: Some(0x1004),
            ..PreviewLimits::default()
        };
        assert!(first_address(&[0x1000, 0x2000], limits).is_err());
        assert_eq!(first_address(&[0x1000], limits).unwrap(), 0x1000);
    }
}
