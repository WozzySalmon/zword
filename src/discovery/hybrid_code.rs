//! Discovery in an ARM64X image: the AArch64 traversal stays inside the
//! ARM64 and ARM64EC rows of the image's code map, and the x64 rows are
//! traversed separately with the x86-64 decoder, seeded from the hybrid
//! metadata (the x64 runtime-function rows of the ARM64EC record, the
//! entry point of the x64 view), exports and guard-table entries in those
//! rows, and the start of each x64 row. Every candidate is labelled with
//! the code map row that holds it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::analysis::InstructionSet;
use crate::image::Image;
use crate::image::pe_hybrid::{HybridKind, PeHybrid};

use super::{
    AddressBits, CandidateConfidence, CandidateEvidence, CodeArchitectureEvidence, CodeChunks,
    DecodedSet, Discovery, DiscoveryLimitReached, ExecutableRange, MIN_DECODE_READ_BYTES,
    Traversal, attribute_extents, unexplored,
};

/// At most this many metadata reasons become discovery warnings.
const MAX_REASON_WARNINGS: usize = 16;

/// The ARM64X metadata discovery uses, when the policy asks for it.
pub(super) fn scope<'a>(
    image: &'a Image,
    enabled: bool,
    warnings: &mut Vec<String>,
) -> Option<&'a PeHybrid> {
    if !enabled || image.info.format != "pe" || image.info.architecture != "aarch64" {
        return None;
    }
    match image.pe_hybrid_status() {
        Ok(Some(hybrid)) if hybrid.kind == HybridKind::Arm64x => Some(hybrid),
        Ok(_) => None,
        Err(error) => {
            warnings.push(format!(
                "ARM64X metadata skipped; the image is decoded as AArch64 throughout: {error}"
            ));
            None
        }
    }
}

fn intersect(ranges: &[ExecutableRange], map: &[(u64, u64)]) -> Vec<ExecutableRange> {
    let mut out = Vec::new();
    for range in ranges {
        for &(start, end) in map {
            let (start, end) = (start.max(range.start), end.min(range.end));
            if start < end {
                out.push(ExecutableRange { start, end });
            }
        }
    }
    out.sort_unstable_by_key(|range| range.start);
    out
}

fn total(ranges: &[ExecutableRange]) -> u64 {
    ranges.iter().map(|range| range.end - range.start).sum()
}

/// Keep only the AArch64 rows in `ranges` and return the x64 rows. Bytes
/// the map gives no architecture are left out of both, with a warning.
pub(super) fn split_ranges(
    hybrid: &PeHybrid,
    ranges: &mut Vec<ExecutableRange>,
    warnings: &mut Vec<String>,
) -> Vec<ExecutableRange> {
    let all = std::mem::take(ranges);
    *ranges = intersect(&all, &hybrid.ranges_of(true));
    let x64 = intersect(&all, &hybrid.ranges_of(false));
    let undeclared = total(&all) - total(ranges) - total(&x64);
    if undeclared > 0 {
        warnings.push(format!(
            "the ARM64X code map declares no instruction set for {undeclared} executable bytes; they are not decoded"
        ));
    }
    for reason in hybrid.partial_reasons.iter().take(MAX_REASON_WARNINGS) {
        warnings.push(format!("ARM64X metadata: {reason}"));
    }
    if hybrid.partial_reasons.len() > MAX_REASON_WARNINGS {
        warnings.push(format!(
            "ARM64X metadata: {} more reasons",
            hybrid.partial_reasons.len() - MAX_REASON_WARNINGS
        ));
    }
    x64
}

/// Traverse the x64 rows, add their candidates to `discovery`, and label
/// every candidate with its code map row.
pub(super) fn discover_x64(
    image: &Image,
    hybrid: &PeHybrid,
    x64_ranges: &[ExecutableRange],
    executable: Option<&[ExecutableRange]>,
    discovery: &mut Discovery,
) {
    let limits = discovery.limits;
    let span = x64_ranges.first().map_or(0, |range| range.start)
        ..x64_ranges.last().map_or(0, |range| range.end);
    let remaining = limits
        .max_candidates
        .saturating_sub(discovery.candidates.len());
    let mut state = Traversal {
        image,
        isa: InstructionSet::X86,
        limits: super::DiscoveryLimits {
            max_candidates: remaining.max(1),
            ..limits
        },
        code_ranges: Some(x64_ranges),
        reuse_window: true,
        window: None,
        chunks: CodeChunks::default(),
        executable,
        candidates: BTreeMap::new(),
        decoded: DecodedSet::new(span.clone()),
        decoded_end: 0,
        pending: VecDeque::new(),
        queued: AddressBits::new(span),
        thumb_it_slots: BTreeSet::new(),
        arm_seeds: BTreeMap::new(),
        attempts: 0,
        decode_read_bytes: 0,
        decode_read_budget: x64_ranges
            .iter()
            .fold(MIN_DECODE_READ_BYTES, |total, range| {
                total.saturating_add(
                    usize::try_from(range.end - range.start)
                        .unwrap_or(usize::MAX)
                        .saturating_mul(8),
                )
            }),
        warnings: BTreeSet::new(),
        code_references: BTreeMap::new(),
        jump_references: BTreeMap::new(),
        objc_tail_stubs: None,
        macho_unwind_rows: crate::macho_unwind::RowOrder::Strict,
        arm32_elf_core: false,
        arm32_literal_pools: false,
        arm32_branches: Vec::new(),
        arm32_after_call: BTreeSet::new(),
        // The x64 ranges of ARM64X images keep the padding rule of v121.
        strict_padding: false,
        unwind_row_interiors: false,
        interior_prologues: 0,
        interior_rows: BTreeMap::new(),
        plt_sections: Vec::new(),
        power_frames: false,
        switch_code: BTreeSet::new(),
    };
    if remaining > 0 && !x64_ranges.is_empty() {
        seed(&mut state, image, hybrid, limits.max_candidates);
        state.traverse();
        for range in x64_ranges {
            if state
                .candidates
                .range(range.start..range.end)
                .next()
                .is_none()
                && !state.decoded.is_start(range.start)
            {
                state.candidate(
                    range.start,
                    CandidateConfidence::Speculative,
                    CandidateEvidence::ExecutableRangeStart,
                );
            }
        }
        state.traverse();
    }
    let mut x64: Vec<_> = state.candidates.into_values().collect();
    attribute_extents(&mut x64, x64_ranges, &state.decoded);
    discovery.decoded_instructions += state.decoded.len();
    discovery.decoded_bytes += state.decoded.bytes;
    discovery
        .unexplored_ranges
        .extend(unexplored(x64_ranges, &state.decoded));
    discovery
        .unexplored_ranges
        .sort_unstable_by_key(|range| range.start);
    discovery.candidates.extend(x64);
    discovery
        .candidates
        .sort_unstable_by_key(|candidate| candidate.address);
    for candidate in &mut discovery.candidates {
        candidate.code_architecture = hybrid
            .range_at(candidate.address)
            .map(|range| Box::new(CodeArchitectureEvidence::of(range)));
    }
    for warning in state.warnings {
        if warning == "candidate limit reached"
            && !discovery
                .limits_reached
                .contains(&DiscoveryLimitReached::Candidates)
        {
            discovery
                .limits_reached
                .push(DiscoveryLimitReached::Candidates);
        }
        discovery
            .warnings
            .push(format!("x64 code ranges: {warning}"));
    }
}

fn seed(state: &mut Traversal<'_>, image: &Image, hybrid: &PeHybrid, limit: usize) {
    // The x64 runtime-function rows the ARM64EC record names: the exception
    // directory of the x64 view.
    for row in &hybrid.extra_runtime_functions {
        state.candidate(
            row.start,
            CandidateConfidence::RuntimeTable,
            CandidateEvidence::PeExceptionDirectory {
                declared_size: Some(row.end - row.start),
                fragment: false,
            },
        );
    }
    if let Some(entry) = hybrid.x64_view.as_ref().and_then(|view| view.entry_point) {
        state.candidate(
            entry,
            CandidateConfidence::ImageEntry,
            CandidateEvidence::ImageEntry,
        );
    }
    // Exports and guard-table entries outside the x64 rows were seeded by
    // the AArch64 traversal; `candidate` drops them here.
    if let Ok((base, exports)) = image.pe_discovery_exports(limit) {
        for export in exports.records {
            let Some(address) = base.checked_add(u64::from(export.target_rva)) else {
                continue;
            };
            state.candidate(
                address,
                CandidateConfidence::SymbolTable,
                CandidateEvidence::PeExport {
                    ordinal: export.ordinal,
                    address_table_file_offset: export.address_table_file_offset,
                },
            );
            if let Some(candidate) = state.candidates.get_mut(&address)
                && candidate.name.is_none()
            {
                candidate.name = export.name.map(|name| name.text);
            }
        }
    }
    if let Ok((entries, _)) = image.pe_guard_cf_functions(limit) {
        for (address, table_entry_file_offset) in entries {
            state.candidate(
                address,
                CandidateConfidence::RuntimeTable,
                CandidateEvidence::PeControlFlowGuard {
                    table_entry_file_offset,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests;
