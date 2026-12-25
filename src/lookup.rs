//! Function lookup over a prepared or running native sweep, and a one-call
//! decompilation that composes the analyze, decompile, and read steps.
//!
//! Function starts, names taken from candidate evidence, and function bodies
//! are inferred. A body is the set of instructions the saved graph reached
//! from the entry, so two functions can both contain one address.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use crate::{
    analysis::{self, AnalysisStatus, Limits},
    artifact::{self, ArtifactKind},
    decomp_store::{self, DecompilationPage},
    decompile::{self, DecompilationStatus},
    discovery::{CandidateConfidence, CandidateEvidence},
    image::Image,
    native_view::ImageSource,
    store,
    sweep::{self, MAX_SWEEP_PAGE_ENTRIES, SweepEntry, SweepProgress, SweepResultStatus},
};

pub const MAX_FUNCTION_MATCHES: usize = 128;
pub const DEFAULT_BODY_PROBES: usize = 32;
pub const MAX_BODY_PROBES: usize = 128;
const MAX_NAME_QUERY_BYTES: usize = 512;
const MAX_EVIDENCE_ROWS: usize = 4;
const GRAPH_LOAD_LIMITS: Limits = Limits {
    max_instructions: 100_000,
    max_blocks: 10_000,
};
/// Limits that native sweeps analyze with. A partial sweep graph is reused by
/// the one-call decompilation only when no limit stopped its traversal.
const SWEEP_GRAPH_LIMITS: Limits = Limits {
    max_instructions: 8192,
    max_blocks: 2048,
};
pub(crate) const SEMANTIC_GRAPH_LIMITS: Limits = Limits {
    max_instructions: 65_536,
    max_blocks: 4_096,
};

/// Result state of one sweep candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FunctionStatus {
    Complete,
    Partial,
    Unsupported,
    Failed,
    /// The sweep has not published a result for this candidate yet.
    Pending,
}

impl std::str::FromStr for FunctionStatus {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "complete" => Ok(Self::Complete),
            "partial" => Ok(Self::Partial),
            "unsupported" => Ok(Self::Unsupported),
            "failed" => Ok(Self::Failed),
            "pending" => Ok(Self::Pending),
            _ => Err("expected complete, partial, unsupported, failed, or pending".to_owned()),
        }
    }
}

/// Filters for a lookup. All supplied filters must match.
#[derive(Debug, Clone, Default)]
pub struct FunctionQuery {
    /// Exact candidate name.
    pub name: Option<String>,
    /// Substring of the candidate name.
    pub name_contains: Option<String>,
    pub ignore_case: bool,
    /// Exact candidate start address.
    pub address: Option<u64>,
    /// Address anywhere inside a saved function body.
    pub containing: Option<u64>,
    pub status: Option<FunctionStatus>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AddressMatch {
    /// The address is the candidate's start.
    Entry,
    /// The address is inside an instruction the saved graph reached.
    Body,
}

#[derive(Debug, Serialize)]
pub struct FunctionMatch {
    /// Candidate ordinal. Pass it as `offset` to read the full sweep row.
    pub index: usize,
    pub address: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub confidence: CandidateConfidence,
    /// The first few evidence rows. The sweep page has all of them.
    pub evidence: Vec<CandidateEvidence>,
    pub evidence_truncated: bool,
    pub status: FunctionStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_status: Option<AnalysisStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_artifact_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decompilation_status: Option<DecompilationStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decompilation_artifact_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub address_match: Option<AddressMatch>,
    /// Start of the instruction that covers the queried address.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction_address: Option<u64>,
    /// Start of the basic block that covers the queried address.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_address: Option<u64>,
}

/// How far a body search went. Absence of a match is only as strong as this.
#[derive(Debug, Serialize)]
pub struct BodyProbe {
    /// Candidates that start at or below the address.
    pub candidates_at_or_below: usize,
    /// Saved graphs loaded and checked, nearest start first.
    pub graphs_examined: usize,
    pub probe_limit: usize,
    /// Nearby candidates without a published graph.
    pub candidates_without_graph: usize,
    pub unreadable_graphs: usize,
    /// True when every candidate at or below the address was considered.
    pub exhausted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LookupStatus {
    /// Every candidate has a published result and the search was exhaustive.
    Complete,
    /// Candidates are still pending, discovery was partial, or a body search
    /// stopped at its probe limit.
    Partial,
    /// Discovery failed and the sweep has no candidate: nothing was found
    /// because nothing could be analyzed, not because nothing matched.
    Failed,
    /// Discovery found the input unsupported and the sweep has no candidate.
    Unsupported,
}

impl LookupStatus {
    /// The status of a lookup in a sweep: failed or unsupported when its
    /// discovery produced no candidate for that reason, otherwise complete
    /// when `exhaustive` and every candidate is published after complete
    /// discovery, and partial when not.
    fn of(progress: &SweepProgress, exhaustive: bool) -> Self {
        use crate::discovery::DiscoveryStatus;
        match progress.discovery_status {
            DiscoveryStatus::Failed if progress.candidate_count == 0 => Self::Failed,
            DiscoveryStatus::Unsupported if progress.candidate_count == 0 => Self::Unsupported,
            DiscoveryStatus::Complete if exhaustive && progress.pending == 0 => Self::Complete,
            _ => Self::Partial,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct FunctionLookup {
    pub status: LookupStatus,
    pub binary_id: String,
    pub sweep_id: String,
    pub sweep: SweepSummary,
    pub offset: usize,
    pub total: usize,
    pub next_offset: Option<usize>,
    pub functions: Vec<FunctionMatch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body_probe: Option<BodyProbe>,
    pub note: &'static str,
}

/// Counts that say how much of the image a lookup could see.
#[derive(Debug, Clone, Serialize)]
pub struct SweepSummary {
    pub status: sweep::SweepStatus,
    pub discovery_status: crate::discovery::DiscoveryStatus,
    pub candidate_count: usize,
    pub pending: usize,
    pub complete: usize,
    pub partial: usize,
    pub unsupported: usize,
    pub failed: usize,
    pub unexplored_bytes: u64,
}

impl From<&SweepProgress> for SweepSummary {
    fn from(progress: &SweepProgress) -> Self {
        Self {
            status: progress.status,
            discovery_status: progress.discovery_status,
            candidate_count: progress.candidate_count,
            pending: progress.pending,
            complete: progress.complete,
            partial: progress.partial,
            unsupported: progress.unsupported,
            failed: progress.failed,
            unexplored_bytes: progress.unexplored_bytes,
        }
    }
}

fn entry_status(entry: &SweepEntry) -> FunctionStatus {
    match entry.result.as_ref().map(|result| result.status) {
        None => FunctionStatus::Pending,
        Some(SweepResultStatus::Complete) => FunctionStatus::Complete,
        Some(SweepResultStatus::Partial) => FunctionStatus::Partial,
        Some(SweepResultStatus::Unsupported) => FunctionStatus::Unsupported,
        Some(SweepResultStatus::Failed) => FunctionStatus::Failed,
    }
}

/// Visit every candidate of a sweep in candidate order.
fn visit_candidates(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    mut visit: impl FnMut(usize, SweepEntry),
) -> Result<()> {
    // One look at the manifest and the result files for every page.
    let pages = sweep::SweepPages::open(root, binary_id, sweep_id)?;
    let mut offset = Some(0);
    while let Some(at) = offset {
        let page = pages.page(at, MAX_SWEEP_PAGE_ENTRIES)?;
        for (index, entry) in page.entries.into_iter().enumerate() {
            visit(at + index, entry);
        }
        offset = page.next_offset;
    }
    Ok(())
}

/// Candidate names for a set of function start addresses.
pub(crate) fn candidate_names(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    addresses: &[u64],
) -> Result<HashMap<u64, String>> {
    let mut names = HashMap::new();
    if addresses.is_empty() {
        return Ok(names);
    }
    let addresses: HashSet<u64> = addresses.iter().copied().collect();
    visit_candidates(root, binary_id, sweep_id, |_, entry| {
        if let Some(name) = entry.candidate.name
            && addresses.contains(&entry.candidate.address)
        {
            names.insert(entry.candidate.address, name);
        }
    })?;
    Ok(names)
}

fn present(index: usize, entry: SweepEntry) -> FunctionMatch {
    let status = entry_status(&entry);
    let result = entry.result;
    let evidence_truncated = entry.candidate.evidence.len() > MAX_EVIDENCE_ROWS;
    FunctionMatch {
        index,
        address: entry.candidate.address,
        name: entry.candidate.name,
        confidence: entry.candidate.confidence,
        evidence: entry
            .candidate
            .evidence
            .into_iter()
            .take(MAX_EVIDENCE_ROWS)
            .collect(),
        evidence_truncated,
        status,
        graph_status: result.as_ref().and_then(|result| result.graph_status),
        graph_artifact_id: result
            .as_ref()
            .and_then(|result| result.graph_artifact_id.clone()),
        decompilation_status: result
            .as_ref()
            .and_then(|result| result.decompilation_status),
        decompilation_artifact_id: result
            .as_ref()
            .and_then(|result| result.decompilation_artifact_id.clone()),
        error: result.and_then(|result| result.error),
        address_match: None,
        instruction_address: None,
        block_address: None,
    }
}

/// Find the instruction of a saved graph that covers `address`.
pub(crate) fn body_hit(
    root: &Path,
    binary_id: &str,
    entry: u64,
    artifact_id: &str,
    address: u64,
) -> Result<Option<(u64, u64)>> {
    let (graph, _) = store::load_function_graph(
        root,
        binary_id,
        entry,
        Some(artifact_id),
        GRAPH_LOAD_LIMITS.max_instructions,
        GRAPH_LOAD_LIMITS.max_blocks,
    )?;
    Ok(body_instruction(&graph, address))
}

fn body_instruction(graph: &analysis::FunctionGraph, address: u64) -> Option<(u64, u64)> {
    for block in &graph.blocks {
        for instruction in &block.instructions {
            if address >= instruction.address
                && address - instruction.address < u64::from(instruction.size.max(1))
            {
                return Some((instruction.address, block.start));
            }
        }
    }
    None
}

/// Look up candidates of one sweep by name, address, or status.
///
/// `probe_limit` bounds how many saved graphs a `containing` search loads.
pub fn find_functions(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    query: &FunctionQuery,
    offset: usize,
    limit: usize,
    probe_limit: usize,
) -> Result<FunctionLookup> {
    ensure!(
        (1..=MAX_FUNCTION_MATCHES).contains(&limit),
        "function lookup limit must be 1..={MAX_FUNCTION_MATCHES}"
    );
    ensure!(
        (1..=MAX_BODY_PROBES).contains(&probe_limit),
        "probe_limit must be 1..={MAX_BODY_PROBES}"
    );
    for text in [&query.name, &query.name_contains].into_iter().flatten() {
        ensure!(
            !text.is_empty() && text.len() <= MAX_NAME_QUERY_BYTES,
            "name filters must be 1..={MAX_NAME_QUERY_BYTES} bytes"
        );
    }
    let progress = sweep::sweep_status_progress(root, binary_id, sweep_id)?;
    let unfiltered = query.name.is_none()
        && query.name_contains.is_none()
        && query.status.is_none()
        && query.address.is_none()
        && query.containing.is_none();
    if unfiltered {
        // Every candidate matches, in index order, so the page is the sweep
        // page at the same offset and the total is the candidate count. The
        // general path below reads every page of the sweep: the robustness
        // sweep measured 7 s of CPU per 32-row page at 127k candidates and
        // over 60 s at 500k to 700k (chrome.dll, Electron), for the same rows.
        let total = progress.candidate_count;
        ensure!(
            offset <= total,
            "function lookup offset exceeds total {total}"
        );
        let end = offset.saturating_add(limit).min(total);
        let functions = if offset < end {
            sweep::read_sweep_page(root, binary_id, sweep_id, offset, end - offset)?
                .entries
                .into_iter()
                .enumerate()
                .map(|(index, entry)| present(offset + index, entry))
                .collect()
        } else {
            Vec::new()
        };
        return Ok(FunctionLookup {
            status: LookupStatus::of(&progress, true),
            binary_id: binary_id.to_owned(),
            sweep_id: sweep_id.to_owned(),
            sweep: SweepSummary::from(&progress),
            offset,
            total,
            next_offset: (end < total).then_some(end),
            functions,
            body_probe: None,
            note: FUNCTION_LOOKUP_NOTE,
        });
    }
    let fold = |text: &str| {
        if query.ignore_case {
            text.to_lowercase()
        } else {
            text.to_owned()
        }
    };
    let exact = query.name.as_deref().map(fold);
    let part = query.name_contains.as_deref().map(fold);
    let mut matched: Vec<(usize, SweepEntry)> = Vec::new();
    visit_candidates(root, binary_id, sweep_id, |index, entry| {
        let candidate = &entry.candidate;
        if query
            .status
            .is_some_and(|status| status != entry_status(&entry))
            || query.address.is_some_and(|a| a != candidate.address)
            || query.containing.is_some_and(|a| candidate.address > a)
        {
            return;
        }
        if exact.is_some() || part.is_some() {
            let Some(name) = candidate.name.as_deref().map(fold) else {
                return;
            };
            if exact.as_ref().is_some_and(|wanted| &name != wanted)
                || part.as_ref().is_some_and(|wanted| !name.contains(wanted))
            {
                return;
            }
        }
        matched.push((index, entry));
    })?;

    let mut body_probe = None;
    let mut functions: Vec<FunctionMatch>;
    if let Some(address) = query.containing {
        // The nearest preceding start is the most likely owner. Check it first.
        matched.sort_by_key(|entry| std::cmp::Reverse(entry.1.candidate.address));
        let mut probe = BodyProbe {
            candidates_at_or_below: matched.len(),
            graphs_examined: 0,
            probe_limit,
            candidates_without_graph: 0,
            unreadable_graphs: 0,
            exhausted: true,
        };
        functions = Vec::new();
        for (index, entry) in matched {
            let start = entry.candidate.address;
            let graph_id = entry
                .result
                .as_ref()
                .and_then(|result| result.graph_artifact_id.clone());
            let Some(graph_id) = graph_id else {
                if start == address {
                    let mut row = present(index, entry);
                    row.address_match = Some(AddressMatch::Entry);
                    functions.push(row);
                } else {
                    probe.candidates_without_graph += 1;
                }
                continue;
            };
            if probe.graphs_examined == probe_limit {
                probe.exhausted = false;
                break;
            }
            probe.graphs_examined += 1;
            match body_hit(root, binary_id, start, &graph_id, address) {
                Ok(Some((instruction, block))) => {
                    let mut row = present(index, entry);
                    row.address_match = Some(if start == address {
                        AddressMatch::Entry
                    } else {
                        AddressMatch::Body
                    });
                    row.instruction_address = Some(instruction);
                    row.block_address = Some(block);
                    functions.push(row);
                }
                Ok(None) => {}
                Err(_) => probe.unreadable_graphs += 1,
            }
        }
        body_probe = Some(probe);
    } else {
        functions = matched
            .into_iter()
            .map(|(index, entry)| present(index, entry))
            .collect();
    }

    let total = functions.len();
    ensure!(
        offset <= total,
        "function lookup offset exceeds total {total}"
    );
    let end = offset.saturating_add(limit).min(total);
    let functions: Vec<_> = functions.into_iter().skip(offset).take(limit).collect();
    let exhaustive = body_probe.as_ref().is_none_or(|probe| {
        probe.exhausted && probe.candidates_without_graph == 0 && probe.unreadable_graphs == 0
    });
    Ok(FunctionLookup {
        status: LookupStatus::of(&progress, exhaustive),
        binary_id: binary_id.to_owned(),
        sweep_id: sweep_id.to_owned(),
        sweep: SweepSummary::from(&progress),
        offset,
        total,
        next_offset: (end < total).then_some(end),
        functions,
        body_probe,
        note: FUNCTION_LOOKUP_NOTE,
    })
}

const FUNCTION_LOOKUP_NOTE: &str = "Function starts, names, and bodies are inferred from sweep \
    candidates and saved graphs. An empty result means no published candidate matched. It does \
    not show that no function exists there. Check sweep.pending and body_probe.";

/// Pins and the first pseudocode page for one function start address.
#[derive(Debug, Serialize)]
pub struct QuickDecompilation {
    pub binary_id: String,
    pub address: u64,
    pub graph: QuickGraph,
    /// The decompilation pin, its coverage, and the first page of lines.
    pub decompilation: DecompilationPage,
    /// False when this call lifted and rendered the function.
    pub decompilation_cached: bool,
    pub next: &'static str,
}

#[derive(Debug, Serialize)]
pub struct QuickGraph {
    pub artifact_id: String,
    pub status: serde_json::Value,
    pub analyzer_version: String,
    pub instruction_count: usize,
    pub block_count: usize,
    /// False when this call disassembled the function.
    pub cached: bool,
    /// Why the graph is partial when the layout of a relocatable object
    /// left relocation sites of this function unapplied.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unapplied_relocations: Option<String>,
}

/// What a one-call decompilation returns when the image cannot be analyzed.
#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum QuickOutcome {
    Decompiled(Box<QuickDecompilation>),
    Unsupported {
        status: &'static str,
        binary_id: String,
        message: String,
    },
}

/// The image of a stored binary, or why it has none to analyze.
pub enum OpenedImage {
    Image(Box<Image>),
    Unsupported(String),
}

/// Open the native image a verified snapshot path denotes. Artifacts that are
/// not one thin ELF, PE, or Mach-O image or a view of one are an explicit
/// unsupported state, as in `analyze_function`. `source` resolves the
/// snapshot and the parents of a view.
pub fn open_image(
    snapshot: &Path,
    source: impl FnOnce(&Path) -> Result<ImageSource>,
) -> Result<OpenedImage> {
    let kind = artifact::kind(snapshot)?;
    match kind {
        ArtifactKind::Elf
        | ArtifactKind::Pe
        | ArtifactKind::Ne
        | ArtifactKind::PsxExe
        | ArtifactKind::Dol
        | ArtifactKind::Xbe
        // A COFF object is analyzed through its laid-out image (coff_obj).
        | ArtifactKind::CoffObject
        | ArtifactKind::MachOSliceView
        | ArtifactKind::MachOFilesetView
        | ArtifactKind::DyldCacheView
        | ArtifactKind::RawFirmwareView => {}
        ArtifactKind::MachO => {
            if artifact::is_universal_macho(snapshot)? {
                return Ok(OpenedImage::Unsupported(
                    "A universal Mach-O has no single image to analyze. Call \
                     select_macho_slice (CLI: macho-slice-select) and pass the returned view \
                     binary_id."
                        .to_owned(),
                ));
            }
        }
        other => {
            let name = serde_json::to_value(other)?;
            // The containers a one-call tool can open itself through its
            // `image` argument say so first.
            let one_call = match other {
                ArtifactKind::MachOFileset => Some(
                    "It is a kernel collection (Mach-O fileset): repeat this call with image set \
                     to a bundle id such as com.apple.kernel, or call select_fileset_image \
                     (kernelcache_select_kext by bundle id) and pass the returned binary_id.",
                ),
                ArtifactKind::DyldCache => Some(
                    "It is a dyld shared cache: repeat this call by path with image set to an \
                     install name, or call dyld_cache with action select and pass the returned \
                     binary_id.",
                ),
                ArtifactKind::Img4 => Some(
                    "It is an IMG4/IM4P container. For a kernelcache, repeat this call with \
                     image set to a bundle id such as com.apple.kernel; otherwise call \
                     decode_img4_payload and pass the decoded child's binary_id.",
                ),
                _ => None,
            };
            // Name the tool for the kind of input when there is one.
            let routed = crate::sweep::unsupported_input(snapshot);
            let message = match (one_call, routed) {
                (Some(next), Some(routed)) => format!(
                    "Native analysis needs an ELF, PE, or Mach-O image or a view of one. This \
                     artifact is {}. {next} Otherwise: {routed}",
                    name.as_str().unwrap_or("of another kind")
                ),
                (Some(next), None) => format!(
                    "Native analysis needs an ELF, PE, or Mach-O image or a view of one. This \
                     artifact is {}. {next}",
                    name.as_str().unwrap_or("of another kind")
                ),
                (None, Some(routed)) => format!(
                    "Native analysis needs an ELF, PE, or Mach-O image or a view of one: {routed}"
                ),
                (None, None) => format!(
                    "Native analysis needs an ELF, PE, or Mach-O image or a view of one. This \
                     artifact is {}. Inspect it with inspect_artifact and materialize a member \
                     (materialize_member, materialize_child) first, then pass the member's \
                     binary_id.",
                    name.as_str().unwrap_or("of another kind")
                ),
            };
            return Ok(OpenedImage::Unsupported(message));
        }
    }
    let source = source(snapshot);
    if let Err(error) = &source
        && let Some(reason) = crate::image::unsupported_object(error)
    {
        return Ok(OpenedImage::Unsupported(format!(
            "Native analysis needs an ELF, PE, or Mach-O image or a view of one: {reason}"
        )));
    }
    match source?.open() {
        Ok(image) if image.resource_only() => Ok(OpenedImage::Unsupported(
            crate::pe_resources::RESOURCE_ONLY_MESSAGE.to_owned(),
        )),
        Ok(mut image) => {
            image.buffer_stored_macho_reads();
            Ok(OpenedImage::Image(Box::new(image)))
        }
        Err(error) if crate::image::unsupported_native_layout(&error) => {
            Ok(OpenedImage::Unsupported(format!("{error:#}")))
        }
        Err(error) => Err(error),
    }
}

/// Open the image of a binary from a store without a snapshot cache.
pub fn open_image_in_store(root: &Path, binary_id: &str) -> Result<OpenedImage> {
    let snapshot = store::open_snapshot(root, binary_id)?;
    open_image(&snapshot, |path| ImageSource::resolve_in_store(root, path))
}

/// Map an observed Thumb-tagged Mach-O entry to its canonical graph address.
pub fn canonical_native_entry(image: &Image, address: u64) -> u64 {
    image
        .info
        .armv7_macho_entry
        .as_ref()
        .filter(|entry| entry.observed_entry == address)
        .map_or(address, |entry| entry.start)
}

pub fn armv7_macho_entry_issue(image: &Image, address: u64) -> Option<String> {
    if image.info.format != "macho" || image.info.architecture != "arm" {
        return None;
    }
    match image.armv7_macho_entry_window() {
        Some((start, _)) if address == start => None,
        Some((start, _)) => Some(format!(
            "ARMv7 Mach-O analysis is limited to the verified Thumb entry at 0x{start:x}."
        )),
        None => Some(
            "ARMv7 Mach-O analysis requires a clear Thumb entry verified by the loader and function-start records."
                .to_owned(),
        ),
    }
}

/// True when a traversal limit, not the code, ended a saved partial graph.
/// A larger budget would then reach more of the function. The warning text
/// is the only durable record: a block limit can stop the traversal while
/// the saved block count is still below that limit.
fn stopped_at_a_limit(
    root: &Path,
    binary_id: &str,
    address: u64,
    saved: &store::SavedFunction,
    limits: Limits,
) -> Result<bool> {
    if saved.instruction_count >= limits.max_instructions || saved.block_count >= limits.max_blocks
    {
        return Ok(true);
    }
    let page = store::read_function_page_artifact(
        root,
        binary_id,
        address,
        0,
        1,
        Some(&saved.artifact_id),
    )?;
    Ok(page.warnings_truncated
        || page
            .warnings
            .iter()
            .any(|warning| warning.contains("limit")))
}

/// A saved graph of `entry` this lookup can reuse: of `arm_mode` when set.
/// A graph whose mode the function index alone gave an assumed entry
/// (`uniform_index_mode`) is reused only by a lookup that asks for that
/// inference, so a lookup without it answers the same whether or not such
/// a graph was saved first.
fn reusable_graph(
    root: &Path,
    binary_id: &str,
    entry: u64,
    arm_mode: Option<crate::arm32::ArmMode>,
    uniform_index_mode: bool,
) -> Result<Option<store::SavedFunction>> {
    let cached = |limits| {
        store::cached_function_in_mode(root, binary_id, entry, limits, arm_mode, uniform_index_mode)
    };
    if let Some(saved) = cached(GRAPH_LOAD_LIMITS)? {
        return Ok(Some(saved));
    }
    // A partial sweep graph is reusable unless a smaller traversal limit cut it short.
    match cached(SWEEP_GRAPH_LIMITS)? {
        Some(saved) if !stopped_at_a_limit(root, binary_id, entry, &saved, SWEEP_GRAPH_LIMITS)? => {
            Ok(Some(saved))
        }
        _ => Ok(None),
    }
}

/// Check a single proposed owner without publishing graph or pseudocode.
pub(crate) fn probe_function_body<'a>(
    root: &Path,
    binary_id: &str,
    entry: u64,
    address: u64,
    arm_mode: Option<crate::arm32::ArmMode>,
    image: impl FnOnce() -> Result<Option<&'a Image>>,
) -> Result<bool> {
    if let Some(saved) = reusable_graph(root, binary_id, entry, arm_mode, false)? {
        return Ok(body_hit(root, binary_id, entry, &saved.artifact_id, address)?.is_some());
    }
    let Some(image) = image()?.filter(|image| analysis::supports(image)) else {
        return Ok(false);
    };
    let graph = analyze_probe(image, entry, arm_mode)?;
    Ok(body_instruction(&graph, address).is_some())
}

fn analyze_probe(
    image: &Image,
    entry: u64,
    arm_mode: Option<crate::arm32::ArmMode>,
) -> Result<analysis::FunctionGraph> {
    analysis::analyze_function_with_profile(
        image,
        entry,
        GRAPH_LOAD_LIMITS,
        analysis::AnalysisProfile::Current,
        arm_mode,
    )
}

/// A saved graph identifies its mode. For an unsaved graph the caller's
/// indexed mode can change between probes of the same address.
#[derive(PartialEq, Eq)]
pub(crate) enum ProbeSource {
    Saved(String),
    Image(Option<crate::arm32::ArmMode>),
}

/// The address ranges the recovered instructions of one proposed owner
/// cover, sorted and merged, with the saved graph they were read from.
pub(crate) struct BodySpans {
    pub source: ProbeSource,
    /// Half-open `(start, end)` ranges.
    pub spans: Vec<(u64, u64)>,
}

impl BodySpans {
    fn of(source: ProbeSource, graph: &analysis::FunctionGraph) -> Self {
        let mut spans: Vec<(u64, u64)> = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .map(|instruction| {
                (
                    instruction.address,
                    instruction
                        .address
                        .saturating_add(u64::from(instruction.size.max(1))),
                )
            })
            .collect();
        spans.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (start, end) in spans {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        Self {
            source,
            spans: merged,
        }
    }

    /// True when a recovered instruction covers `address`: the answer of
    /// [`probe_function_body`] for the same graph.
    pub fn covers(&self, address: u64) -> bool {
        let after = self.spans.partition_point(|(start, _)| *start <= address);
        after > 0 && address < self.spans[after - 1].1
    }
}

/// The graph or image mode a body probe would use for this entry.
pub(crate) fn probe_graph_source(
    root: &Path,
    binary_id: &str,
    entry: u64,
    arm_mode: Option<crate::arm32::ArmMode>,
) -> Result<ProbeSource> {
    Ok(
        match reusable_graph(root, binary_id, entry, arm_mode, false)? {
            Some(saved) => ProbeSource::Saved(saved.artifact_id),
            None => ProbeSource::Image(arm_mode),
        },
    )
}

/// The instruction coverage [`probe_function_body`] decides from, so one
/// analysis answers every address of the proposed owner. `source` is the
/// result of [`probe_graph_source`]. `None` when no graph is saved and the
/// image cannot be analyzed.
pub(crate) fn function_body_spans<'a>(
    root: &Path,
    binary_id: &str,
    entry: u64,
    source: ProbeSource,
    image: impl FnOnce() -> Result<Option<&'a Image>>,
) -> Result<Option<BodySpans>> {
    let graph = match &source {
        ProbeSource::Saved(artifact_id) => {
            store::load_function_graph(
                root,
                binary_id,
                entry,
                Some(artifact_id),
                GRAPH_LOAD_LIMITS.max_instructions,
                GRAPH_LOAD_LIMITS.max_blocks,
            )?
            .0
        }
        ProbeSource::Image(mode) => {
            let Some(image) = image()?.filter(|image| analysis::supports(image)) else {
                return Ok(None);
            };
            analyze_probe(image, entry, *mode)?
        }
    };
    Ok(Some(BodySpans::of(source, &graph)))
}

/// Analyze, decompile, and read the first pseudocode page for the function
/// that starts at `address`, reusing a saved graph and decompilation when
/// they exist. `open_image` is called only when no graph is cached.
pub fn decompile_at(
    root: &Path,
    binary_id: &str,
    address: u64,
    limit: usize,
    open_image: impl FnOnce() -> Result<OpenedImage>,
) -> Result<QuickOutcome> {
    let image = || {
        Ok(match open_image()? {
            OpenedImage::Image(image) => Ok(std::sync::Arc::from(image)),
            OpenedImage::Unsupported(message) => Err(message),
        })
    };
    Ok(decompile_at_keeping(root, binary_id, address, limit, image)?.0)
}

/// Save an image entry and confirm that the saved artifacts can be reached
/// through durable directory entries. Every acknowledgement rechecks names a
/// previous attempt might have published before a directory sync failed.
#[cfg(all(test, unix))]
pub(crate) fn decompile_entry_at_keeping(
    root: &Path,
    binary_id: &str,
    address: u64,
    limit: usize,
    open_image: impl FnOnce() -> Result<std::result::Result<std::sync::Arc<Image>, String>>,
) -> Result<(QuickOutcome, Option<decompile::pipeline::Output>)> {
    decompile_entry_at_keeping_in_mode(root, binary_id, address, limit, None, false, open_image)
}

/// [`decompile_entry_at_keeping`] with the ARM32 mode the function index
/// inferred for this start (see [`decompile_at_keeping_in_mode`]).
pub(crate) fn decompile_entry_at_keeping_in_mode(
    root: &Path,
    binary_id: &str,
    address: u64,
    limit: usize,
    inferred_arm_mode: Option<crate::arm32::ArmMode>,
    uniform_index_mode: bool,
    open_image: impl FnOnce() -> Result<std::result::Result<std::sync::Arc<Image>, String>>,
) -> Result<(QuickOutcome, Option<decompile::pipeline::Output>)> {
    let (outcome, output) = decompile_at_keeping_with_entry_sync(
        root,
        binary_id,
        address,
        limit,
        open_image,
        true,
        inferred_arm_mode,
        uniform_index_mode,
    )?;
    if cfg!(unix)
        && let QuickOutcome::Decompiled(saved) = &outcome
        && (saved.graph.cached || saved.decompilation_cached)
    {
        // A reused pack can live in a batch or be left by a writer that
        // failed before confirming its directory names.
        store::sync_function_names(root, binary_id, saved.address)?;
        sync_entry_ancestors(root, binary_id, saved.address, false)?;
    }
    Ok((outcome, output))
}

fn sync_entry_ancestors(
    root: &Path,
    binary_id: &str,
    address: u64,
    fresh_function: bool,
) -> Result<()> {
    let directory = store::function_dir(root, binary_id, address)?;
    let functions = directory
        .parent()
        .context("saved function has no parent directory")?;
    // A reused batch can supply both packs without a functions directory.
    if fresh_function || functions.try_exists()? {
        store::sync_store_path(root, functions)?;
    }
    store::sync_store_root_parent(root)
}

/// The function directory already exists. Its pack names will change during
/// publication, while the ancestor entries already have their final names.
fn publish_with_entry_ancestors<T>(
    root: &Path,
    binary_id: &str,
    address: u64,
    publish: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let sync = || sync_entry_ancestors(root, binary_id, address, true);
    #[cfg(test)]
    let record = store::SYNCED_DIRECTORIES.with(|paths| paths.borrow().is_some());
    std::thread::scope(|scope| {
        let worker = std::thread::Builder::new().spawn_scoped(scope, || {
            #[cfg(test)]
            if record {
                store::SYNCED_DIRECTORIES.with(|paths| *paths.borrow_mut() = Some(Vec::new()));
            }
            let result = sync();
            #[cfg(test)]
            let result = (
                result,
                store::SYNCED_DIRECTORIES.with(|paths| paths.borrow_mut().take()),
            );
            result
        });
        let published = publish();
        let Ok(worker) = worker else {
            let published = published?;
            sync()?;
            return Ok(published);
        };
        let synced = worker.join();
        let published = published?;
        let synced = synced.map_err(|_| anyhow::anyhow!("entry ancestry sync worker panicked"))?;
        #[cfg(test)]
        let synced = {
            let (result, recorded) = synced;
            if let Some(recorded) = recorded {
                store::SYNCED_DIRECTORIES.with(|paths| {
                    if let Some(paths) = paths.borrow_mut().as_mut() {
                        paths.extend(recorded);
                    }
                });
            }
            result
        };
        synced?;
        Ok(published)
    })
}

/// As [`decompile_at`], with the image shared with the caller (opened at
/// most once per call however many functions it analyses), and also the
/// pipeline output when this call ran the pipeline (no saved decompilation
/// could be reused), so a caller that needs the in-memory result does not
/// run the pipeline a second time.
pub fn decompile_at_keeping(
    root: &Path,
    binary_id: &str,
    address: u64,
    limit: usize,
    open_image: impl FnOnce() -> Result<std::result::Result<std::sync::Arc<Image>, String>>,
) -> Result<(QuickOutcome, Option<decompile::pipeline::Output>)> {
    decompile_at_keeping_with_entry_sync(
        root, binary_id, address, limit, open_image, false, None, false,
    )
}

/// [`decompile_at_keeping`] for an ARM32 function start whose mode the
/// function index inferred (a direct call's encoding from code of a known
/// mode, as a sweep passes its candidate's mode). The analysis still
/// refuses the start if observed evidence names the other mode, and the
/// graph records the mode as inferred, not observed.
///
/// `uniform_index_mode` says the mode came from the function index alone,
/// for an assumed entry with no mode evidence of its own: the graph is
/// then saved as a distinct artifact that only such a request reuses (see
/// [`reusable_graph`]).
pub(crate) fn decompile_at_keeping_in_mode(
    root: &Path,
    binary_id: &str,
    address: u64,
    limit: usize,
    inferred_arm_mode: Option<crate::arm32::ArmMode>,
    uniform_index_mode: bool,
    open_image: impl FnOnce() -> Result<std::result::Result<std::sync::Arc<Image>, String>>,
) -> Result<(QuickOutcome, Option<decompile::pipeline::Output>)> {
    decompile_at_keeping_with_entry_sync(
        root,
        binary_id,
        address,
        limit,
        open_image,
        false,
        inferred_arm_mode,
        uniform_index_mode,
    )
}

fn decompile_at_keeping_with_entry_sync(
    root: &Path,
    binary_id: &str,
    address: u64,
    limit: usize,
    open_image: impl FnOnce() -> Result<std::result::Result<std::sync::Arc<Image>, String>>,
    sync_entry: bool,
    inferred_arm_mode: Option<crate::arm32::ArmMode>,
    uniform_index_mode: bool,
) -> Result<(QuickOutcome, Option<decompile::pipeline::Output>)> {
    ensure!(
        !uniform_index_mode || inferred_arm_mode.is_some(),
        "a mode from the function index needs the mode"
    );
    ensure!(
        (1..=decomp_store::MAX_DECOMPILATION_PAGE_LINES).contains(&limit),
        "limit must be 1..={}",
        decomp_store::MAX_DECOMPILATION_PAGE_LINES
    );
    let limits = GRAPH_LOAD_LIMITS;
    let mut address = address;
    let mut reusable = reusable_graph(
        root,
        binary_id,
        address,
        inferred_arm_mode,
        uniform_index_mode,
    )?;
    let mut selected_image = None;
    let unsupported = |message: String| {
        Ok((
            QuickOutcome::Unsupported {
                status: "unsupported",
                binary_id: binary_id.to_owned(),
                message,
            },
            None,
        ))
    };
    if reusable.is_none() {
        let image = match open_image()? {
            Ok(image) => image,
            Err(message) => return unsupported(message),
        };
        if let Some(encryption) = image.encryption_at(address) {
            return unsupported(encryption.target_message(address));
        }
        let canonical = canonical_native_entry(&image, address);
        if let Some(message) = armv7_macho_entry_issue(&image, canonical) {
            return unsupported(message);
        }
        if !analysis::supports_entry(&image, canonical) {
            return unsupported(format!(
                "native analysis does not support {} {}",
                image.info.format, image.info.architecture
            ));
        }
        if canonical != address {
            address = canonical;
            reusable = reusable_graph(
                root,
                binary_id,
                address,
                inferred_arm_mode,
                uniform_index_mode,
            )?;
        }
        selected_image = Some(image);
    }
    let graph_cached = reusable.is_some();
    let mut kept = None;
    let (saved, decompiled, decompilation_cached) = match reusable {
        Some(saved) => {
            let graph_id = &saved.artifact_id;
            let (decompiled, cached) = match decompile::pipeline::cached_current_for_pin(
                root, binary_id, address, graph_id,
            )? {
                Some(decompiled) => (decompiled, true),
                None => {
                    let (graph, _) = store::load_function_graph(
                        root,
                        binary_id,
                        address,
                        Some(graph_id),
                        SEMANTIC_GRAPH_LIMITS.max_instructions,
                        SEMANTIC_GRAPH_LIMITS.max_blocks,
                    )?;
                    let output = render_graph(root, binary_id, graph)?;
                    let saved = decomp_store::save_output(root, binary_id, graph_id, &output)?;
                    kept = Some(output);
                    (saved, false)
                }
            };
            (saved, decompiled, cached)
        }
        None => {
            let image = selected_image.context("missing native image for a fresh analysis")?;
            // Without an index row, an interworking pointer to this start in
            // a relocated word is the inferred mode: T32 for bit 0 set, A32
            // for a word in data of a core that runs A32.
            let inferred_arm_mode =
                inferred_arm_mode.or_else(|| image.arm32_relocated_pointer_mode(address));
            let graph = analysis::analyze_function_with_profile(
                &image,
                address,
                limits,
                analysis::AnalysisProfile::Current,
                inferred_arm_mode,
            )?;
            drop(image);
            let (saved, decompiled, cached, output) = publish_graph_and_decompilation(
                root,
                binary_id,
                graph,
                sync_entry,
                uniform_index_mode,
            )?;
            kept = output;
            (saved, decompiled, cached)
        }
    };
    let page = decomp_store::read_decompilation_page(
        root,
        binary_id,
        address,
        &decompiled.artifact_id,
        0,
        limit,
    )?;
    let outcome = QuickOutcome::Decompiled(Box::new(QuickDecompilation {
        binary_id: binary_id.to_owned(),
        address,
        graph: QuickGraph {
            artifact_id: saved.artifact_id,
            status: saved.status,
            analyzer_version: saved.analyzer_version,
            instruction_count: saved.instruction_count,
            block_count: saved.block_count,
            cached: graph_cached,
            unapplied_relocations: saved.unapplied_relocations,
        },
        decompilation: page,
        decompilation_cached,
        next: "Pseudocode, the function boundary, and the graph are inferred. Page further \
               lines with read_decompilation using decompilation.artifact_id and \
               decompilation.next_offset. Read instructions with read_function using \
               graph.artifact_id. Check decompilation.status and \
               read_decompilation_diagnostics before trusting a partial result.",
    }));
    Ok((outcome, kept))
}

fn render_graph(
    root: &Path,
    binary_id: &str,
    graph: analysis::FunctionGraph,
) -> Result<decompile::pipeline::Output> {
    let context = decompile::pipeline::Context::current();
    let callees = decompile::callees::for_decompilation(root, binary_id, &graph)?;
    let output = decompile::pipeline::run_owned_with(graph, &context, callees.as_ref());
    // A cancelled run skipped stages, so its output cannot be saved.
    ensure!(
        !context.is_cancelled(),
        "decompilation was cancelled before it finished"
    );
    Ok(output)
}

fn publish_graph_and_decompilation(
    root: &Path,
    binary_id: &str,
    graph: analysis::FunctionGraph,
    sync_entry: bool,
    uniform_index_mode: bool,
) -> Result<(
    store::SavedFunction,
    decomp_store::SavedDecompilation,
    bool,
    Option<decompile::pipeline::Output>,
)> {
    let address = graph.entry;
    let profile = decompile::pipeline::current_profile_for_graph(root, binary_id, &graph);
    let staged = store::stage_function_unflushed_with(
        root,
        binary_id,
        &graph,
        analysis::AnalysisProfile::Current,
        uniform_index_mode,
    )?;
    let graph_id = staged.artifact_id().to_owned();
    drop(graph);
    let publish = || match decompile::pipeline::cached_current_for_graph(
        root, binary_id, address, &graph_id, profile,
    ) {
        Ok(None) => {
            let (graph, semantics) = staged.sync_with(|graph| {
                let graph = graph.load(
                    SEMANTIC_GRAPH_LIMITS.max_instructions,
                    SEMANTIC_GRAPH_LIMITS.max_blocks,
                )?;
                let output = render_graph(root, binary_id, graph)?;
                let staged = decomp_store::stage_output(root, binary_id, &graph_id, &output)?;
                anyhow::Ok((staged, output))
            })?;
            let (semantics, output) = match semantics {
                Ok((staged, output)) => (anyhow::Ok(staged), Some(output)),
                Err(error) => (Err(error), None),
            };
            let (saved, linked) = graph.publish_with(|| semantics?.publish_pack(root))?;
            Ok((saved, linked?.finish()?, false, output))
        }
        Ok(Some(cached)) => Ok((staged.sync()?.publish()?, cached, true, None)),
        Err(error) => {
            // Preserve the analyzed graph even if the semantic cache cannot be read.
            staged.sync()?.publish()?;
            Err(error)
        }
    };
    if sync_entry && cfg!(unix) {
        publish_with_entry_ancestors(root, binary_id, address, publish)
    } else {
        publish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        discovery::DiscoveryLimits,
        strings::{fixtures, import_fixture},
    };

    #[cfg(unix)]
    #[test]
    fn saved_entry_checks_function_names_and_ancestry_on_fresh_and_cached_paths() -> Result<()> {
        let scratch = fixtures::Scratch::new("durable-image-entry");
        let root = &scratch.0.join("store");
        crate::store::private_directory_builder(false).create(root)?;
        let binary = import_fixture(root, &fixtures::elf64_code(&[0xb8, 7, 0, 0, 0, 0xc3]));
        let image = std::sync::Arc::new(Image::open(&store::open_snapshot(root, &binary)?)?);
        let address = 0x1000;
        let directory = store::function_dir(root, &binary, address)?;
        let boundary = root.parent().unwrap().canonicalize()?;
        let expected: Vec<_> = directory
            .ancestors()
            .take_while(|path| *path != root.as_path())
            .map(Path::to_owned)
            .chain([root.clone(), boundary])
            .collect();
        let mut pins = None;
        for cached in [false, true] {
            store::SYNCED_DIRECTORIES.with(|paths| *paths.borrow_mut() = Some(Vec::new()));
            let outcome = decompile_entry_at_keeping(root, &binary, address, 8, || {
                ensure!(!cached, "a reused entry should not open the image");
                Ok(Ok(image.clone()))
            });
            let synced = store::SYNCED_DIRECTORIES.with(|paths| paths.borrow_mut().take().unwrap());
            let (QuickOutcome::Decompiled(saved), _) = outcome? else {
                anyhow::bail!("expected a saved image entry");
            };
            assert!(synced.ends_with(&expected), "{synced:?}");
            assert_eq!(saved.graph.cached, cached);
            assert_eq!(saved.decompilation_cached, cached);
            let current = (
                saved.graph.artifact_id,
                saved.decompilation.artifact.artifact_id,
            );
            if let Some(prior) = &pins {
                assert_eq!(prior, &current);
            }
            pins = Some(current);
        }
        Ok(())
    }

    #[test]
    fn cold_decompilation_preserves_its_graph_when_semantic_publication_fails() -> Result<()> {
        let reference = fixtures::Scratch::new("quick-reference");
        let target = fixtures::Scratch::new("quick-semantic-collision");
        let input = fixtures::elf64_code(&[0xb8, 7, 0, 0, 0, 0xc3]);
        let binary_id = import_fixture(&reference.0, &input);
        assert_eq!(import_fixture(&target.0, &input), binary_id);
        let address = 0x1000;
        let image = Image::open(&store::open_snapshot(&reference.0, &binary_id)?)?;
        let graph = analysis::analyze_function(&image, address, GRAPH_LOAD_LIMITS)?;
        let graph_id = store::save_function(&reference.0, &binary_id, &graph)?.artifact_id;
        let output = render_graph(&reference.0, &binary_id, graph)?;
        let expected = decomp_store::save_output(&reference.0, &binary_id, &graph_id, &output)?;

        // A destination that cannot be read (a directory in the pack's
        // place) is neither reused nor replaced. A damaged pack file is
        // replaced by the publication (`publish_pack`).
        let directory = store::function_dir(&target.0, &binary_id, address)?;
        crate::store::private_directory_builder(true).create(&directory)?;
        let collision = directory.join(format!("decompilation-{}.pack", expected.artifact_id));
        std::fs::create_dir(&collision)?;
        let decompile = || {
            decompile_at(&target.0, &binary_id, address, 8, || {
                open_image_in_store(&target.0, &binary_id)
            })
        };
        let error = decompile()
            .err()
            .expect("the occupied pack must be refused");
        let details = format!("{error:#}");
        assert!(details.contains("expected regular pack"), "{details}");
        assert!(
            details.contains(&collision.display().to_string()),
            "{details}"
        );
        assert!(collision.is_dir());
        let page = store::read_function_page_artifact(
            &target.0,
            &binary_id,
            address,
            0,
            1,
            Some(&graph_id),
        )?;
        assert_eq!(page.artifact_id, graph_id);
        assert!(
            decompile::pipeline::cached_current_for_pin(&target.0, &binary_id, address, &graph_id)?
                .is_none()
        );
        std::fs::remove_dir(collision)?;
        let QuickOutcome::Decompiled(result) = decompile()? else {
            anyhow::bail!("the repaired destination must allow a decompilation");
        };
        assert!(result.graph.cached);
        assert!(!result.decompilation_cached);
        assert_eq!(result.graph.artifact_id, graph_id);
        assert_eq!(
            result.decompilation.artifact.artifact_id,
            expected.artifact_id
        );
        Ok(())
    }

    struct Swept {
        _scratch: fixtures::Scratch,
        root: std::path::PathBuf,
        binary_id: String,
        sweep_id: String,
    }

    fn prepared(name: &str) -> Swept {
        let scratch = fixtures::Scratch::new(name);
        let root = scratch.0.clone();
        let binary_id = import_fixture(&root, &fixtures::elf64());
        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let progress = sweep::prepare_sweep(&root, &binary_id, limits).unwrap();
        Swept {
            _scratch: scratch,
            root,
            binary_id,
            sweep_id: progress.sweep_id,
        }
    }

    fn run_all(swept: &Swept) {
        loop {
            let progress =
                sweep::run_sweep_slice(&swept.root, &swept.binary_id, &swept.sweep_id, 8).unwrap();
            if progress.pending == 0 {
                break;
            }
        }
    }

    fn find(swept: &Swept, query: FunctionQuery) -> FunctionLookup {
        find_functions(
            &swept.root,
            &swept.binary_id,
            &swept.sweep_id,
            &query,
            0,
            16,
            DEFAULT_BODY_PROBES,
        )
        .unwrap()
    }

    /// A search through every candidate lists the sweep's result files once,
    /// not once for every page of candidates.
    #[test]
    fn a_search_of_every_candidate_lists_the_results_once() {
        // A chain of functions, each calling the next one 16 bytes on.
        const FUNCTIONS: usize = 300;
        let mut code = Vec::new();
        for index in 0..FUNCTIONS {
            let start = code.len();
            if index + 1 < FUNCTIONS {
                code.push(0xe8);
                code.extend_from_slice(&11_i32.to_le_bytes());
            }
            code.push(0xc3);
            code.resize(start + 16, 0xcc);
        }
        let scratch = fixtures::Scratch::new("lookup-result-pages");
        let root = scratch.0.clone();
        let binary_id = import_fixture(&root, &fixtures::elf64_code(&code));
        let prepared = sweep::prepare_sweep(&root, &binary_id, DiscoveryLimits::default()).unwrap();
        assert!(
            prepared.candidate_count > 2 * MAX_SWEEP_PAGE_ENTRIES,
            "{} candidates",
            prepared.candidate_count
        );
        while sweep::run_sweep_slice(&root, &binary_id, &prepared.sweep_id, 32)
            .unwrap()
            .pending
            != 0
        {}
        let last = 0x1000 + 16 * (FUNCTIONS as u64 - 1);
        let scans = || crate::sweep_results::INDEX_SCANS.with(std::cell::Cell::get);
        let before = scans();
        let found = find_functions(
            &root,
            &binary_id,
            &prepared.sweep_id,
            &FunctionQuery {
                address: Some(last),
                ..FunctionQuery::default()
            },
            0,
            16,
            DEFAULT_BODY_PROBES,
        )
        .unwrap();
        assert_eq!(found.total, 1);
        assert_eq!(found.functions[0].address, last);
        assert_eq!(scans() - before, 1, "result files listed once per search");
    }

    #[test]
    fn finds_by_name_address_and_status_before_and_after_the_sweep_runs() {
        let swept = prepared("lookup-names");
        // Prepared only: candidates exist, all results are pending.
        let pending = find(
            &swept,
            FunctionQuery {
                name: Some("main".to_owned()),
                ..FunctionQuery::default()
            },
        );
        assert_eq!(pending.status, LookupStatus::Partial);
        assert_eq!(pending.total, 1);
        assert_eq!(pending.functions[0].address, 0x400100);
        assert_eq!(pending.functions[0].status, FunctionStatus::Pending);
        assert!(pending.functions[0].graph_artifact_id.is_none());
        assert!(pending.sweep.pending > 0);
        let none_complete = find(
            &swept,
            FunctionQuery {
                status: Some(FunctionStatus::Complete),
                ..FunctionQuery::default()
            },
        );
        assert_eq!(none_complete.total, 0);

        run_all(&swept);
        let exact = find(
            &swept,
            FunctionQuery {
                name: Some("main".to_owned()),
                ..FunctionQuery::default()
            },
        );
        assert_eq!(exact.total, 1);
        let main = &exact.functions[0];
        assert_eq!(main.address, 0x400100);
        assert_eq!(main.name.as_deref(), Some("main"));
        assert_ne!(main.status, FunctionStatus::Pending);
        assert!(main.graph_artifact_id.is_some());
        assert!(main.decompilation_artifact_id.is_some());
        assert_eq!(exact.sweep.pending, 0);

        // Exact names do not match substrings. Case folding is opt-in.
        let upper = FunctionQuery {
            name: Some("MAIN".to_owned()),
            ..FunctionQuery::default()
        };
        assert_eq!(find(&swept, upper.clone()).total, 0);
        assert_eq!(
            find(
                &swept,
                FunctionQuery {
                    ignore_case: true,
                    ..upper
                }
            )
            .total,
            1
        );
        let part = find(
            &swept,
            FunctionQuery {
                name_contains: Some("ai".to_owned()),
                ..FunctionQuery::default()
            },
        );
        assert_eq!(part.total, 1);
        assert_eq!(part.functions[0].address, 0x400100);

        // 0x400110 starts `helper` (`xor eax, eax; ret`).
        let at = find(
            &swept,
            FunctionQuery {
                address: Some(0x400110),
                ..FunctionQuery::default()
            },
        );
        assert_eq!(at.total, 1);
        assert_eq!(at.functions[0].address, 0x400110);
        assert_eq!(
            find(
                &swept,
                FunctionQuery {
                    address: Some(0x400111),
                    ..FunctionQuery::default()
                }
            )
            .total,
            0
        );

        let all = find(&swept, FunctionQuery::default());
        assert_eq!(all.total, all.sweep.candidate_count);
        let mut by_status = 0;
        for status in ["complete", "partial", "unsupported", "failed", "pending"] {
            by_status += find(
                &swept,
                FunctionQuery {
                    status: Some(status.parse().unwrap()),
                    ..FunctionQuery::default()
                },
            )
            .total;
        }
        assert_eq!(by_status, all.total);
        assert!("done".parse::<FunctionStatus>().is_err());
    }

    #[test]
    fn finds_the_function_whose_body_contains_an_address() {
        let swept = prepared("lookup-body");
        run_all(&swept);
        // `main` is a 7 byte lea at 0x400100 and a ret at 0x400107.
        let inside = find(
            &swept,
            FunctionQuery {
                containing: Some(0x400107),
                ..FunctionQuery::default()
            },
        );
        assert_eq!(inside.total, 1, "{inside:#?}");
        let hit = &inside.functions[0];
        assert_eq!(hit.address, 0x400100);
        assert_eq!(hit.address_match, Some(AddressMatch::Body));
        assert_eq!(hit.instruction_address, Some(0x400107));
        assert_eq!(hit.block_address, Some(0x400100));
        let probe = inside.body_probe.as_ref().unwrap();
        assert!(probe.exhausted);
        assert!(probe.graphs_examined >= 1);

        // The middle of the lea resolves to the instruction start.
        let middle = find(
            &swept,
            FunctionQuery {
                containing: Some(0x400103),
                ..FunctionQuery::default()
            },
        );
        assert_eq!(middle.functions[0].instruction_address, Some(0x400100));
        let entry = find(
            &swept,
            FunctionQuery {
                containing: Some(0x400110),
                ..FunctionQuery::default()
            },
        );
        assert_eq!(entry.functions[0].address, 0x400110);
        assert_eq!(entry.functions[0].address_match, Some(AddressMatch::Entry));

        // 0x400108 follows main's ret and precedes helper. No graph covers it.
        let gap = find(
            &swept,
            FunctionQuery {
                containing: Some(0x400108),
                ..FunctionQuery::default()
            },
        );
        assert_eq!(gap.total, 0);
        assert!(gap.body_probe.as_ref().unwrap().exhausted);
        // Below every candidate nothing is probed.
        let below = find(
            &swept,
            FunctionQuery {
                containing: Some(0x1000),
                ..FunctionQuery::default()
            },
        );
        assert_eq!(below.total, 0);
        assert_eq!(below.body_probe.as_ref().unwrap().candidates_at_or_below, 0);

        // A probe limit of one checks only the nearest start and says so.
        let limited = find_functions(
            &swept.root,
            &swept.binary_id,
            &swept.sweep_id,
            &FunctionQuery {
                containing: Some(0x400112),
                ..FunctionQuery::default()
            },
            0,
            16,
            1,
        )
        .unwrap();
        let probe = limited.body_probe.as_ref().unwrap();
        assert_eq!(probe.graphs_examined, 1);
        assert_eq!(limited.functions[0].address, 0x400110);
        if probe.candidates_at_or_below > 1 {
            assert!(!probe.exhausted);
            assert_eq!(limited.status, LookupStatus::Partial);
        }
    }

    #[test]
    fn lookup_pages_and_rejects_invalid_bounds() {
        let swept = prepared("lookup-pages");
        let page = |offset, limit| {
            find_functions(
                &swept.root,
                &swept.binary_id,
                &swept.sweep_id,
                &FunctionQuery::default(),
                offset,
                limit,
                DEFAULT_BODY_PROBES,
            )
        };
        let first = page(0, 1).unwrap();
        assert!(first.total >= 2);
        assert_eq!(first.functions.len(), 1);
        assert_eq!(first.next_offset, Some(1));
        let mut seen = vec![first.functions[0].index];
        let mut offset = first.next_offset;
        while let Some(at) = offset {
            let next = page(at, 1).unwrap();
            seen.push(next.functions[0].index);
            offset = next.next_offset;
        }
        assert_eq!(seen, (0..first.total).collect::<Vec<_>>());
        assert!(page(0, 0).is_err());
        assert!(page(0, MAX_FUNCTION_MATCHES + 1).is_err());
        assert!(page(first.total + 1, 1).is_err());
        assert!(
            find_functions(
                &swept.root,
                &swept.binary_id,
                &"0".repeat(64),
                &FunctionQuery::default(),
                0,
                1,
                1
            )
            .is_err()
        );
    }

    #[test]
    fn one_call_decompilation_returns_pins_and_reuses_saved_artifacts() {
        assert!(decompile::profile::current().has_qualified_abi_header());
        let scratch = fixtures::Scratch::new("lookup-quick");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64());
        let open = || open_image_in_store(root, &binary_id);
        let QuickOutcome::Decompiled(first) =
            decompile_at(root, &binary_id, 0x400100, 16, open).unwrap()
        else {
            panic!("x86-64 ELF should be supported");
        };
        assert_eq!(first.address, 0x400100);
        assert!(!first.graph.cached);
        assert!(!first.decompilation_cached);
        // lea and ret.
        assert_eq!(first.graph.instruction_count, 2);
        assert_eq!(
            first.decompilation.artifact.graph_artifact_id,
            first.graph.artifact_id
        );
        assert_eq!(first.decompilation.offset, 0);
        assert!(!first.decompilation.lines.is_empty());
        assert_eq!(first.decompilation.artifact.line_count, {
            let page = decomp_store::read_decompilation_page(
                root,
                &binary_id,
                0x400100,
                &first.decompilation.artifact.artifact_id,
                0,
                128,
            )
            .unwrap();
            page.lines.len()
        });

        // The qualified-header profile must hit the same saved artifact on
        // subsequent pages; a missing flag in cached_current_for_pin would
        // silently rerender the function on every call.
        let QuickOutcome::Decompiled(second) = decompile_at(root, &binary_id, 0x400100, 1, || {
            anyhow::bail!("the image must not be reopened for cached artifacts")
        })
        .unwrap() else {
            panic!("cached result should decompile");
        };
        assert!(second.graph.cached);
        assert!(second.decompilation_cached);
        assert_eq!(second.graph.artifact_id, first.graph.artifact_id);
        assert_eq!(
            second.decompilation.artifact.artifact_id,
            first.decompilation.artifact.artifact_id
        );
        assert_eq!(second.decompilation.lines.len(), 1);
        if first.decompilation.artifact.line_count > 1 {
            assert_eq!(second.decompilation.next_offset, Some(1));
        }
        assert!(decompile_at(root, &binary_id, 0x400100, 0, open).is_err());

        // A function the sweep already published is reused with its pins.
        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let prepared = sweep::prepare_sweep(root, &binary_id, limits).unwrap();
        while sweep::run_sweep_slice(root, &binary_id, &prepared.sweep_id, 8)
            .unwrap()
            .pending
            > 0
        {}
        let swept = find_functions(
            root,
            &binary_id,
            &prepared.sweep_id,
            &FunctionQuery {
                address: Some(0x400110),
                ..FunctionQuery::default()
            },
            0,
            1,
            1,
        )
        .unwrap();
        let QuickOutcome::Decompiled(reused) = decompile_at(root, &binary_id, 0x400110, 8, || {
            anyhow::bail!("a swept function must not be analyzed again")
        })
        .unwrap() else {
            panic!("swept function should decompile");
        };
        assert!(reused.graph.cached);
        assert!(reused.decompilation_cached);
        assert_eq!(
            Some(&reused.graph.artifact_id),
            swept.functions[0].graph_artifact_id.as_ref()
        );
        assert_eq!(
            Some(&reused.decompilation.artifact.artifact_id),
            swept.functions[0].decompilation_artifact_id.as_ref()
        );
        // An address outside every executable mapping is an error, not a result.
        assert!(decompile_at(root, &binary_id, 0x10, 8, open).is_err());
    }

    fn sweep_all(root: &Path, binary_id: &str) -> String {
        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let prepared = sweep::prepare_sweep(root, binary_id, limits).unwrap();
        while sweep::run_sweep_slice(root, binary_id, &prepared.sweep_id, 8)
            .unwrap()
            .pending
            > 0
        {}
        prepared.sweep_id
    }

    /// Every candidate of a v132 plan, as a store made before v137 holds it.
    fn sweep_all_v132(root: &Path, binary_id: &str) -> String {
        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let prepared = sweep::prepare_v132_sweep(root, binary_id, limits).unwrap();
        while sweep::run_sweep_slice(root, binary_id, &prepared.sweep_id, 8)
            .unwrap()
            .pending
            > 0
        {}
        prepared.sweep_id
    }

    /// Every candidate of a v124 plan, as a store made before v138 holds it.
    fn sweep_all_v124(root: &Path, binary_id: &str) -> String {
        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let prepared = sweep::prepare_v124_sweep(root, binary_id, limits).unwrap();
        while sweep::run_sweep_slice(root, binary_id, &prepared.sweep_id, 8)
            .unwrap()
            .pending
            > 0
        {}
        prepared.sweep_id
    }

    fn swept_entry(root: &Path, binary_id: &str, sweep_id: &str) -> FunctionMatch {
        swept_at(root, binary_id, sweep_id, 0x1000)
    }

    fn swept_at(root: &Path, binary_id: &str, sweep_id: &str, address: u64) -> FunctionMatch {
        let query = FunctionQuery {
            address: Some(address),
            ..FunctionQuery::default()
        };
        find_functions(root, binary_id, sweep_id, &query, 0, 1, 1)
            .unwrap()
            .functions
            .remove(0)
    }

    // A stripped Cortex-A image. Return immediately at _start, leaving
    // the next word unreferenced. At that word A32 sees MOV and BX LR,
    // T32 sees BX LR (0x4770) or an unresolved BX R0 (0x4700).
    const ARM_SLOT: u64 = 0x100ac;

    fn arm32_slot(root: &Path, thumb: u16) -> String {
        let mut bytes = include_bytes!("../tests/fixtures/arm32_modes/cortex-a.elf").to_vec();
        let ret = 0xe12fff1e_u32.to_le_bytes();
        bytes[0xa8..0xac].copy_from_slice(&ret);
        bytes[0xac..0xb0].copy_from_slice(&(0xe3a00000 | u32::from(thumb)).to_le_bytes());
        bytes[0xb0..0xb4].copy_from_slice(&ret);
        import_fixture(root, &bytes)
    }

    #[test]
    fn arm32_mode_edit_preserves_the_old_sweep_and_selects_the_current_definition() -> Result<()> {
        use crate::{
            annotations::{Source, tools::Writer},
            arm32::ArmMode::{Arm, Thumb},
            function_definitions::{self, Requested},
            onecall::{self, Session, Subject},
        };

        for (original, current, thumb) in [
            (Thumb, Arm, 0x4770),
            (Arm, Thumb, 0x4770),
            (Thumb, Arm, 0x4700),
        ] {
            let scratch = fixtures::Scratch::new("lookup-arm-mode");
            let root = &scratch.0;
            let binary = arm32_slot(root, thumb);
            let open = |root: &Path| {
                Ok((
                    store::open_snapshot(root, &binary)?,
                    open_image_in_store(root, &binary)?,
                ))
            };
            let cache = onecall::IndexCache::default();
            let define = |root: &Path, mode| -> Result<()> {
                let opener = || open(root);
                let mut session = Session::new(root, &binary, &opener);
                session.cache = (root == scratch.0.as_path()).then_some(&cache);
                let edit = function_definitions::define(
                    &session,
                    &[Requested {
                        address: onecall::hex(ARM_SLOT | u64::from(mode == Thumb)),
                        name: None,
                    }],
                    false,
                    &Writer {
                        by: Source::User,
                        ..Default::default()
                    },
                )?;
                assert_eq!(edit["defined"], 1, "{edit}");
                Ok(())
            };
            let decompile = |root: &Path| {
                onecall::decompile(
                    &Session::new(root, &binary, &|| open(root)),
                    &Subject::Address(ARM_SLOT),
                    Default::default(),
                )
            };
            let mode_of = |pin: &str| -> Result<_> {
                Ok(
                    store::read_function_page_artifact(root, &binary, ARM_SLOT, 0, 1, Some(pin))?
                        .arm_mode,
                )
            };

            let probe = |mode| -> Result<()> {
                let opener = || open(root);
                for kept in [None, Some(&cache)] {
                    let mut session = Session::new(root, &binary, &opener);
                    session.cache = kept;
                    // A32 owns the return at +4. T32 returns at the first halfword.
                    let at = onecall::function_at(&session, ARM_SLOT + 4)?;
                    assert_eq!(
                        at["match"],
                        if mode == Arm { "body" } else { "unresolved" },
                        "{at}"
                    );
                }
                Ok(())
            };

            define(root, original)?;
            probe(original)?;
            let plan = sweep::prepare_sweep(root, &binary, DiscoveryLimits::default())?;
            define(root, current)?;
            // Neither mode has a saved graph yet. The source must change.
            probe(current)?;
            let id = &plan.sweep_id;
            let mut pending = plan.pending;
            while pending > 0 {
                let slice = sweep::run_sweep_slice(root, &binary, id, 8)?;
                assert!(slice.pending < pending);
                pending = slice.pending;
            }
            let old = swept_at(root, &binary, id, ARM_SLOT);
            let old_graph = old.graph_artifact_id.as_deref().unwrap();
            assert_eq!(mode_of(old_graph)?, Some(original));
            if thumb == 0x4700 {
                // Only the smaller sweep budget accepts this partial graph.
                assert_eq!(old.graph_status, Some(AnalysisStatus::Partial));
            }
            let read_old = || {
                decomp_store::read_decompilation_page(
                    root,
                    &binary,
                    ARM_SLOT,
                    old.decompilation_artifact_id.as_deref().unwrap(),
                    0,
                    128,
                )
            };
            let page = read_old()?;
            assert_eq!(page.artifact.graph_artifact_id, old_graph);
            assert!(page.next_offset.is_none());

            let cold = decompile(root)?;
            let graph = cold["graph"]["artifact_id"].as_str().unwrap();
            assert_eq!(mode_of(graph)?, Some(current));
            assert_eq!(cold["graph"]["cached"], false);
            let reference = fixtures::Scratch::new("lookup-arm-mode-reference");
            assert_eq!(arm32_slot(&reference.0, thumb), binary);
            define(&reference.0, current)?;
            let fresh = decompile(&reference.0)?;
            assert_eq!(graph, fresh["graph"]["artifact_id"].as_str().unwrap());
            assert_eq!(
                cold["decompilation"]["artifact_id"],
                fresh["decompilation"]["artifact_id"]
            );

            for (mode, pin) in [(current, graph), (original, old_graph)] {
                if mode == original {
                    define(root, original)?;
                }
                probe(mode)?;
                let warm = decompile(root)?;
                assert_eq!(warm["graph"]["cached"], true);
                assert_eq!(warm["graph"]["artifact_id"], pin);
                assert_eq!(warm["decompilation"]["graph_artifact_id"], pin);
                assert_eq!(warm["decompilation"]["cached"], true);
            }
            let pinned = swept_at(root, &binary, id, ARM_SLOT);
            assert_eq!(pinned.graph_artifact_id, old.graph_artifact_id);
            assert_eq!(
                pinned.decompilation_artifact_id,
                old.decompilation_artifact_id
            );
            assert_eq!(
                serde_json::to_value(read_old()?.lines)?,
                serde_json::to_value(page.lines)?
            );
        }
        Ok(())
    }

    #[test]
    fn arm32_mode_filters_hints_and_both_graph_stores_before_ranking() -> Result<()> {
        use crate::{
            analysis::AnalysisProfile::Current,
            arm32::ArmMode::{Arm, Thumb},
        };

        for batch in [false, true] {
            let scratch = fixtures::Scratch::new("lookup-arm-mode-hints");
            let root = &scratch.0;
            let binary = arm32_slot(root, 0x4770);
            let OpenedImage::Image(image) = open_image_in_store(root, &binary)? else {
                panic!("expected an ARM image");
            };
            let save = |mode| -> Result<String> {
                let graph = analysis::analyze_function_with_profile(
                    &image,
                    ARM_SLOT,
                    GRAPH_LOAD_LIMITS,
                    Current,
                    Some(mode),
                )?;
                if batch {
                    let (pin, staged) =
                        store::stage_function_batch(root, &binary, &graph, Current)?;
                    let mut writer = crate::batch_pack::BatchWriter::new(root, &binary)?;
                    writer.append(staged.unwrap())?;
                    writer.commit()?;
                    Ok(pin)
                } else {
                    Ok(store::save_function(root, &binary, &graph)?.artifact_id)
                }
            };
            let arm = save(Arm)?;
            let thumb = save(Thumb)?;
            let lookup = |mode| -> Result<String> {
                Ok(reusable_graph(root, &binary, ARM_SLOT, mode, false)?
                    .unwrap()
                    .artifact_id)
            };
            // The one-instruction Thumb result cannot seed the unrestricted
            // budget hint. That hint, once populated, cannot override Thumb.
            assert_eq!(lookup(Some(Thumb))?, thumb);
            assert_eq!(lookup(None)?, arm);
            assert_eq!(lookup(Some(Thumb))?, thumb);
            assert_eq!(lookup(Some(Arm))?, arm);
            assert_eq!(lookup(None)?, arm);
        }
        Ok(())
    }

    #[test]
    fn a_sweep_graph_cut_by_the_block_limit_is_not_reused() {
        let scratch = fixtures::Scratch::new("lookup-block-limit");
        let root = &scratch.0;
        // 1100 conditional branches make 2201 one-instruction blocks, more
        // than the sweep's 2048 block limit and far below the 10,000 blocks
        // a targeted analysis allows.
        let binary_id = import_fixture(root, &fixtures::elf64_code(&fixtures::branchy_code(1100)));
        let sweep_id = sweep_all(root, &binary_id);
        let swept = swept_entry(root, &binary_id, &sweep_id);
        assert_eq!(swept.graph_status, Some(AnalysisStatus::Partial));
        let sweep_graph = swept.graph_artifact_id.clone().unwrap();
        // The sweep stopped at its block limit with fewer blocks saved than
        // the limit, so the counts alone do not show the cut.
        let saved = store::cached_function(root, &binary_id, 0x1000, SWEEP_GRAPH_LIMITS)
            .unwrap()
            .unwrap();
        assert_eq!(saved.artifact_id, sweep_graph);
        assert!(saved.block_count < SWEEP_GRAPH_LIMITS.max_blocks);
        assert!(saved.instruction_count < SWEEP_GRAPH_LIMITS.max_instructions);
        assert!(stopped_at_a_limit(root, &binary_id, 0x1000, &saved, SWEEP_GRAPH_LIMITS).unwrap());

        let QuickOutcome::Decompiled(whole) = decompile_at(root, &binary_id, 0x1000, 4, || {
            open_image_in_store(root, &binary_id)
        })
        .unwrap() else {
            panic!("x86-64 ELF should be supported");
        };
        assert!(!whole.graph.cached);
        assert_ne!(whole.graph.artifact_id, sweep_graph);
        assert_eq!(whole.graph.status, "complete");
        assert_eq!(whole.graph.instruction_count, 2201);
        assert_eq!(whole.graph.block_count, 2201);
        // The complete graph is what later calls reuse.
        let QuickOutcome::Decompiled(again) = decompile_at(root, &binary_id, 0x1000, 4, || {
            anyhow::bail!("the complete graph must be reused")
        })
        .unwrap() else {
            panic!("cached result should decompile");
        };
        assert!(again.graph.cached);
        assert_eq!(again.graph.artifact_id, whole.graph.artifact_id);
    }

    #[test]
    fn a_partial_sweep_graph_that_no_limit_cut_is_reused() {
        let scratch = fixtures::Scratch::new("lookup-partial-reuse");
        let root = &scratch.0;
        // `call rax; ret`: an unresolved indirect call leaves the graph
        // partial under any budget, so the sweep's copy is the one to reuse.
        let binary_id = import_fixture(root, &fixtures::elf64_code(&[0xff, 0xd0, 0xc3]));
        let sweep_id = sweep_all(root, &binary_id);
        let swept = swept_entry(root, &binary_id, &sweep_id);
        assert_eq!(swept.graph_status, Some(AnalysisStatus::Partial));
        let QuickOutcome::Decompiled(reused) = decompile_at(root, &binary_id, 0x1000, 4, || {
            anyhow::bail!("a swept function must not be analyzed again")
        })
        .unwrap() else {
            panic!("swept function should decompile");
        };
        assert!(reused.graph.cached);
        assert_eq!(reused.graph.status, "partial");
        assert_eq!(
            Some(&reused.graph.artifact_id),
            swept.graph_artifact_id.as_ref()
        );
        assert_eq!(
            Some(&reused.decompilation.artifact.artifact_id),
            swept.decompilation_artifact_id.as_ref()
        );
    }

    /// A graph of an ELF x86-64 sweep v132 with an unresolved indirect jump
    /// is not the graph one-function commands make: they also recover the
    /// jump tables of unoptimized code, so the function is analyzed again
    /// (under its own analyzer id), and that graph is what later calls
    /// reuse.
    #[test]
    fn a_v132_swept_graph_with_an_unresolved_jump_is_analyzed_again() {
        let scratch = fixtures::Scratch::new("lookup-unresolved-jump");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64_code(&[0xff, 0xe0]));
        let sweep_id = sweep_all_v132(root, &binary_id);
        let swept = swept_entry(root, &binary_id, &sweep_id);
        assert_eq!(swept.graph_status, Some(AnalysisStatus::Partial));
        let QuickOutcome::Decompiled(fresh) = decompile_at(root, &binary_id, 0x1000, 4, || {
            open_image_in_store(root, &binary_id)
        })
        .unwrap() else {
            panic!("x86-64 ELF should be supported");
        };
        assert!(!fresh.graph.cached);
        assert_eq!(fresh.graph.status, "partial");
        assert_ne!(
            Some(&fresh.graph.artifact_id),
            swept.graph_artifact_id.as_ref()
        );
        assert!(
            fresh
                .graph
                .analyzer_version
                .ends_with("+reachable-disassembly-elf-unguarded-tables-v1")
        );
        let QuickOutcome::Decompiled(again) = decompile_at(root, &binary_id, 0x1000, 4, || {
            anyhow::bail!("the fresh graph must be reused")
        })
        .unwrap() else {
            panic!("cached result should decompile");
        };
        assert!(again.graph.cached);
        assert_eq!(again.graph.artifact_id, fresh.graph.artifact_id);
    }

    /// New ELF x86-64 sweeps (v137) analyze as one-function commands do:
    /// the sweep recovers the jump table of an unoptimized switch, its
    /// graph and pseudocode are those the one-function command makes in a
    /// store that holds no sweep, and that command reuses them.
    #[test]
    fn a_swept_unoptimized_switch_prints_as_the_one_function_command_prints_it() {
        let code = fixtures::elf64_code(&crate::analysis::unoptimized_dispatch_tests::code());
        let direct_scratch = fixtures::Scratch::new("lookup-o0-switch-direct");
        let direct_root = &direct_scratch.0;
        let direct_id = import_fixture(direct_root, &code);
        let QuickOutcome::Decompiled(direct) =
            decompile_at(direct_root, &direct_id, 0x1000, 128, || {
                open_image_in_store(direct_root, &direct_id)
            })
            .unwrap()
        else {
            panic!("x86-64 ELF should be supported");
        };
        assert_eq!(direct.graph.status, "complete");
        let text: Vec<&str> = direct
            .decompilation
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect();
        assert!(
            text.iter().any(|line| line.contains("switch (")),
            "{text:#?}"
        );
        assert!(
            !text.iter().any(|line| line.contains("__jump_indirect")),
            "{text:#?}"
        );

        let scratch = fixtures::Scratch::new("lookup-o0-switch-swept");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &code);
        assert_eq!(binary_id, direct_id);
        let sweep_id = sweep_all(root, &binary_id);
        let swept = swept_entry(root, &binary_id, &sweep_id);
        // The graph of the one-function command's analyzer, under the
        // sweep's limits (which are part of a graph's id).
        assert_eq!(swept.graph_status, Some(AnalysisStatus::Complete));
        let artifact = swept
            .decompilation_artifact_id
            .clone()
            .expect("the swept function has pseudocode");
        let page =
            decomp_store::read_decompilation_page(root, &binary_id, 0x1000, &artifact, 0, 128)
                .unwrap();
        assert_eq!(
            page.lines
                .iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>(),
            text
        );
        let QuickOutcome::Decompiled(reused) = decompile_at(root, &binary_id, 0x1000, 128, || {
            anyhow::bail!("a swept function must not be analyzed again")
        })
        .unwrap() else {
            panic!("swept function should decompile");
        };
        assert!(reused.graph.cached);
        assert_eq!(
            Some(&reused.graph.artifact_id),
            swept.graph_artifact_id.as_ref()
        );
        assert_eq!(reused.graph.analyzer_version, direct.graph.analyzer_version);
        assert_eq!(reused.decompilation.artifact.artifact_id, artifact);
    }

    /// `adjust_sample` in the switch regression fixture at `-O2` (`tests/fixtures/pe_clang_switch`).
    const PE_SWITCH: u64 = 0x1_8000_1000;

    /// New PE x64 sweeps (v185) analyze as one-function commands do: the
    /// sweep reads the masked table of a Clang switch, its graph and
    /// pseudocode are those the one-function command makes in a store that
    /// holds no sweep, and that command reuses them.
    #[test]
    fn a_swept_pe_masked_switch_prints_as_the_one_function_command_prints_it() {
        let code = crate::analysis::pe_dispatch_forms_tests::MASKED;
        let direct_scratch = fixtures::Scratch::new("lookup-pe-switch-direct");
        let direct_root = &direct_scratch.0;
        let direct_id = import_fixture(direct_root, code);
        let QuickOutcome::Decompiled(direct) =
            decompile_at(direct_root, &direct_id, PE_SWITCH, 128, || {
                open_image_in_store(direct_root, &direct_id)
            })
            .unwrap()
        else {
            panic!("PE x64 should be supported");
        };
        assert_eq!(direct.graph.status, "complete");
        assert!(
            direct
                .graph
                .analyzer_version
                .ends_with("+reachable-disassembly-pe-signed-dispatch-v1")
        );
        let text: Vec<&str> = direct
            .decompilation
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect();
        assert!(
            text.iter().any(|line| line.contains("switch (rcx & 7)")),
            "{text:#?}"
        );
        assert!(
            !text.iter().any(|line| line.contains("__jump_indirect")),
            "{text:#?}"
        );

        let scratch = fixtures::Scratch::new("lookup-pe-switch-swept");
        let root = &scratch.0;
        let binary_id = import_fixture(root, code);
        assert_eq!(binary_id, direct_id);
        let sweep_id = sweep_all(root, &binary_id);
        let swept = swept_at(root, &binary_id, &sweep_id, PE_SWITCH);
        assert_eq!(swept.graph_status, Some(AnalysisStatus::Complete));
        let artifact = swept
            .decompilation_artifact_id
            .clone()
            .expect("the swept function has pseudocode");
        let page =
            decomp_store::read_decompilation_page(root, &binary_id, PE_SWITCH, &artifact, 0, 128)
                .unwrap();
        assert_eq!(
            page.lines
                .iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>(),
            text
        );
        let QuickOutcome::Decompiled(reused) =
            decompile_at(root, &binary_id, PE_SWITCH, 128, || {
                anyhow::bail!("a swept function must not be analyzed again")
            })
            .unwrap()
        else {
            panic!("swept function should decompile");
        };
        assert!(reused.graph.cached);
        assert_eq!(
            Some(&reused.graph.artifact_id),
            swept.graph_artifact_id.as_ref()
        );
        assert_eq!(reused.graph.analyzer_version, direct.graph.analyzer_version);
        assert_eq!(reused.decompilation.artifact.artifact_id, artifact);
    }

    /// A graph of a PE x64 sweep v124 is not the graph one-function commands
    /// make, even where every indirect jump it met was resolved: they also
    /// settle the calls that do not return over the direct-call graph
    /// (`analysis::settles_pe_noreturn_closure`), and read the dispatch
    /// forms of `analysis::dispatch_forms` where v124 left a jump
    /// unresolved. The function is analyzed again under its own analyzer
    /// id, and that graph is what later calls reuse.
    #[test]
    fn a_v124_swept_graph_is_analyzed_again() {
        let scratch = fixtures::Scratch::new("lookup-pe-v124");
        let root = &scratch.0;
        let binary_id = import_fixture(root, crate::analysis::pe_dispatch_forms_tests::MASKED);
        let sweep_id = sweep_all_v124(root, &binary_id);
        // The new fixture links DllMainCRTStartup at RVA 0x1050. Pin the
        // entry bytes as well as the graph so a relink cannot retarget this test.
        let fixture = crate::analysis::pe_dispatch_forms_tests::MASKED;
        let pe = u32::from_le_bytes(fixture[0x3c..0x40].try_into().unwrap()) as usize;
        let entry_field = pe + 24 + 16;
        let rva = u32::from_le_bytes(fixture[entry_field..entry_field + 4].try_into().unwrap());
        assert_eq!(rva, 0x1050);
        assert_eq!(&fixture[0x450..0x456], &[0xb8, 1, 0, 0, 0, 0xc3]);
        let address = 0x1_8000_0000 + u64::from(rva);
        let entry = swept_at(root, &binary_id, &sweep_id, address);
        assert_eq!(entry.graph_status, Some(AnalysisStatus::Complete));
        let QuickOutcome::Decompiled(kept) = decompile_at(root, &binary_id, address, 16, || {
            open_image_in_store(root, &binary_id)
        })
        .unwrap() else {
            panic!("swept function should decompile");
        };
        assert!(!kept.graph.cached);
        assert_eq!(kept.graph.status, "complete");
        assert_ne!(
            Some(&kept.graph.artifact_id),
            entry.graph_artifact_id.as_ref()
        );
        let swept = swept_at(root, &binary_id, &sweep_id, PE_SWITCH);
        assert_eq!(swept.graph_status, Some(AnalysisStatus::Partial));
        let QuickOutcome::Decompiled(fresh) =
            decompile_at(root, &binary_id, PE_SWITCH, 128, || {
                open_image_in_store(root, &binary_id)
            })
            .unwrap()
        else {
            panic!("PE x64 should be supported");
        };
        assert!(!fresh.graph.cached);
        assert_eq!(fresh.graph.status, "complete");
        assert_ne!(
            Some(&fresh.graph.artifact_id),
            swept.graph_artifact_id.as_ref()
        );
        let QuickOutcome::Decompiled(again) =
            decompile_at(root, &binary_id, PE_SWITCH, 128, || {
                anyhow::bail!("the fresh graph must be reused")
            })
            .unwrap()
        else {
            panic!("cached result should decompile");
        };
        assert!(again.graph.cached);
        assert_eq!(again.graph.artifact_id, fresh.graph.artifact_id);
    }

    #[test]
    fn one_call_decompilation_reports_unsupported_inputs_explicitly() {
        let scratch = fixtures::Scratch::new("lookup-unsupported");
        let root = &scratch.0;
        let unsupported = |bytes: &[u8]| {
            let binary_id = import_fixture(root, bytes);
            match decompile_at(root, &binary_id, 0x1000, 4, || {
                open_image_in_store(root, &binary_id)
            })
            .unwrap()
            {
                QuickOutcome::Unsupported {
                    status, message, ..
                } => {
                    assert_eq!(status, "unsupported");
                    message
                }
                QuickOutcome::Decompiled(_) => panic!("input must be unsupported"),
            }
        };
        // A universal file has no single image until a slice is selected.
        assert!(unsupported(&fixtures::fat_macho()).contains("select_macho_slice"));
        // A malformed table is not a selectable universal file.
        let mut malformed = fixtures::fat_macho();
        malformed.truncate(8);
        let binary_id = import_fixture(root, &malformed);
        let snapshot = store::open_snapshot(root, &binary_id).unwrap();
        let Err(error) = open_image(&snapshot, |_| anyhow::bail!("native loader reached")) else {
            panic!("malformed universal table must reach the native loader");
        };
        assert_eq!(error.to_string(), "native loader reached");
        // A ZIP archive is not a native image.
        let zip = unsupported(b"PK\x05\x06\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0");
        assert!(zip.contains("ELF, PE, or Mach-O"), "{zip}");
    }
}
