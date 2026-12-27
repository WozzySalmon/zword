//! Registers a direct callee hands back unchanged, read from the callee's
//! own code.
//!
//! A call under the image's convention leaves every register the
//! convention does not preserve unknown at its continuation. Compilers
//! that allocate registers across functions (MSVC with link-time code
//! generation, GCC's `-fipa-ra`) let a caller keep a value in such a
//! register over a call to a callee they know does not write it, and read
//! it after the call. Under the convention alone that read is unknown.
//!
//! The summary here is an inference from the callee's bytes: the callee is
//! analyzed on its own (sweep profile v45 rules, a small bound), lifted and
//! built into SSA, and a register counts as handed back only when every
//! normal return of the callee holds the value the register had at its
//! entry, and the callee has no exit whose continuation is not recovered
//! (a tail jump, an unresolved jump), no instruction the lifter does not
//! model, and no call that may change the register. A callee that is not
//! understood that completely gives no summary, and the caller keeps the
//! convention's assumption.
//!
//! A callee that calls nothing and is understood completely also defines
//! every register it writes: a caller that reads such a register after the
//! call (code the compiler outlined into a shared tail, as LLVM's machine
//! outliner does) reads the callee's output, not an unknown. A register the
//! callee reloads from its own stack frame is not counted: the SSA form does
//! not follow the stack, so the reload may be the caller's value restored.
//!
//! The summaries are recorded in the caller's graph as warnings with
//! [`CALLEE_PRESERVES_WARNING_PREFIX`] and [`CALLEE_WRITES_WARNING_PREFIX`],
//! for the decompiler to read (see [`keep_across_calls`] and
//! `decompile::call_results`). They are evidence, not gaps: a graph is not
//! partial for them.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::analysis::{AnalysisStatus, Limits};
use crate::decompile::hir::{Op, Terminator, VarId};
use crate::decompile::ssa_build::{self, BuildOptions};
use crate::ir::{
    CallConvention, ControlTarget, Effect, FunctionIr, LiftStatus, Location, RegisterSlice, Value,
};
use crate::ssa::Variable;

/// Prefix of the warning that lists, per direct callee, the registers
/// outside the image convention's preserved set that the callee hands back
/// unchanged.
pub const CALLEE_PRESERVES_WARNING_PREFIX: &str = "callee preserves: ";

/// Prefix of the warning that lists, per direct callee that calls nothing,
/// the registers and flags it leaves a value of its own in that this
/// function reads after a call (see [`Summary::written`]).
pub const CALLEE_WRITES_WARNING_PREFIX: &str = "callee writes: ";

/// Registers overwritten on a witnessed return despite the normal ABI.
pub const CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX: &str = "callee overwrites preserved: ";

const AARCH64_PRESERVED_GPRS: [&str; 10] = [
    "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28",
];

/// Bound of the callee analysis behind one summary: small functions are
/// the ones whose callers keep values in scratch registers over a call.
pub(crate) const SUMMARY_LIMITS: Limits = Limits {
    max_instructions: 512,
    max_blocks: 64,
};

/// Distinct callees summarized per function, in address order.
pub(crate) const MAX_SUMMARIZED_CALLEES: usize = 64;

/// The registers a summary is computed for: the general-purpose registers
/// the platform convention does not preserve, except the integer result
/// register (the call's result), and on AArch64 the intra-procedure-call
/// registers x16 and x17 (a linker veneer may change them), the platform
/// register x18 and the link register.
fn candidates(architecture: &str, format: &str) -> &'static [&'static str] {
    match (format, architecture) {
        ("pe", "x86_64") => &["rcx", "rdx", "r8", "r9", "r10", "r11"],
        ("elf" | "macho", "x86_64") => &["rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"],
        ("elf" | "macho" | "pe", "aarch64") => &[
            "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
            "x14", "x15",
        ],
        ("pe", crate::power::XENON_ARCHITECTURE) => &XENON_CANDIDATES,
        _ => &[],
    }
}

/// Of the Xbox 360, whose compiler keeps values in the registers a callee
/// it has seen does not use.
const XENON_CANDIDATES: [&str; 36] = [
    "ppc_r4", "ppc_r5", "ppc_r6", "ppc_r7", "ppc_r8", "ppc_r9", "ppc_r10", "ppc_r11", "ppc_f0",
    "ppc_f1", "ppc_f2", "ppc_f3", "ppc_f4", "ppc_f5", "ppc_f6", "ppc_f7", "ppc_f8", "ppc_f9",
    "ppc_f10", "ppc_f11", "ppc_f12", "ppc_f13", "ppc_v0", "ppc_v1", "ppc_v2", "ppc_v3", "ppc_v4",
    "ppc_v5", "ppc_v6", "ppc_v7", "ppc_v8", "ppc_v9", "ppc_v10", "ppc_v11", "ppc_v12", "ppc_v13",
];

/// The names under which an instruction's text may mention a register of
/// [`candidates`]: its whole-register and narrower names.
#[cfg(test)]
pub(crate) fn text_names(root: &str) -> Vec<String> {
    match root {
        "rcx" => ["rcx", "ecx", "cx", "cl", "ch"].map(str::to_owned).to_vec(),
        "rdx" => ["rdx", "edx", "dx", "dl", "dh"].map(str::to_owned).to_vec(),
        "rsi" => ["rsi", "esi", "si", "sil"].map(str::to_owned).to_vec(),
        "rdi" => ["rdi", "edi", "di", "dil"].map(str::to_owned).to_vec(),
        x86 if x86.starts_with('r') => ["", "d", "w", "b"]
            .iter()
            .map(|suffix| format!("{x86}{suffix}"))
            .collect(),
        arm => match arm.strip_prefix('x') {
            Some(number) => vec![arm.to_owned(), format!("w{number}")],
            None => vec![arm.to_owned()],
        },
    }
}

/// What a callee does to the registers of its caller, as far as its code
/// shows it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Summary {
    /// Registers of [`candidates`] every normal return hands back with the
    /// value they had at entry.
    pub kept: Vec<&'static str>,
    /// For a callee that calls nothing: the registers and flags every
    /// normal return holds a value the callee's own code defined in. A
    /// caller that reads one after the call reads the callee's output.
    pub written: Vec<String>,
    /// Observed nonstandard writes and whether every normal return defines one.
    pub preserved_writes: Vec<(&'static str, bool)>,
}

/// Summaries one capture keeps, for one image at a time.
const MAX_CACHED_SUMMARIES: usize = 1 << 16;
/// Fingerprint bytes one capture keeps; the cache starts over beyond it, so
/// that callees of hostile size cannot grow it without bound.
const MAX_CACHED_BYTES: usize = 16 << 20;
/// Bytes at a callee's start read for the cache's image key.
const CHECKED_BYTES: usize = 64;

/// The bytes a summary was computed from: every instruction of the callee
/// graph, as runs of consecutive addresses. A cached summary is reused only
/// when the image still holds exactly these bytes there.
///
/// An image that reads a paged verified capture cannot come to hold other
/// bytes (see [`crate::image::Image::verified_capture_id`]): its summaries
/// are cached under the capture's identity with an empty fingerprint, and
/// the cache does not keep a second copy of the callees' code.
type Fingerprint = Vec<(u64, Vec<u8>)>;

#[derive(Default)]
pub(crate) struct Cache {
    image: u64,
    /// The verified capture the summaries were computed from, for an image
    /// that reads one.
    capture: Option<u64>,
    /// By callee and the depth of nested callees its summary looked into.
    summaries: std::collections::HashMap<(u64, u32), (Arc<Fingerprint>, Held)>,
    /// Fingerprint bytes held in `summaries`.
    bytes: usize,
}

/// The fingerprint of every summary of a verified capture.
fn no_fingerprint() -> Arc<Fingerprint> {
    static EMPTY: std::sync::OnceLock<Arc<Fingerprint>> = std::sync::OnceLock::new();
    Arc::clone(EMPTY.get_or_init(Arc::default))
}

impl Cache {
    /// The summary held for `target` at `depth`: kept for that depth, or for
    /// every depth.
    #[cfg(test)]
    fn held(&self, target: u64, depth: u32) -> Option<(Arc<Fingerprint>, Summary)> {
        self.summaries
            .get(&(target, depth))
            .or_else(|| self.summaries.get(&(target, ANY_DEPTH)))
            .map(|(fingerprint, held)| (Arc::clone(fingerprint), held.summary()))
    }

    /// Keep `summary` of `target`, within [`MAX_CACHED_SUMMARIES`] and
    /// [`MAX_CACHED_BYTES`]: the cache starts over when either would be
    /// exceeded, and a fingerprint larger than the byte bound is not kept.
    fn remember(&mut self, target: (u64, u32), fingerprint: Arc<Fingerprint>, summary: Summary) {
        let size = fingerprint_bytes(&fingerprint);
        if size > MAX_CACHED_BYTES {
            return;
        }
        if let Some((old, _)) = self.summaries.remove(&target) {
            self.bytes -= fingerprint_bytes(&old);
        }
        if self.summaries.len() >= MAX_CACHED_SUMMARIES || self.bytes + size > MAX_CACHED_BYTES {
            self.summaries.clear();
            self.bytes = 0;
        }
        self.summaries
            .insert(target, (fingerprint, Held::from(summary)));
        self.bytes += size;
    }
}

/// A [`Summary`] as the cache holds it: each list at its length. A cache
/// keeps thousands, and a list's spare length and capacity would take a
/// third of the room of each.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Held {
    kept: Box<[&'static str]>,
    written: Box<[String]>,
    preserved_writes: Box<[(&'static str, bool)]>,
}

impl From<Summary> for Held {
    fn from(summary: Summary) -> Self {
        Self {
            kept: summary.kept.into_boxed_slice(),
            written: summary.written.into_boxed_slice(),
            preserved_writes: summary.preserved_writes.into_boxed_slice(),
        }
    }
}

impl Held {
    fn summary(&self) -> Summary {
        Summary {
            kept: self.kept.to_vec(),
            written: self.written.to_vec(),
            preserved_writes: self.preserved_writes.to_vec(),
        }
    }
}

fn fingerprint_bytes(fingerprint: &Fingerprint) -> usize {
    fingerprint
        .iter()
        .map(|(_, bytes)| bytes.len() + std::mem::size_of::<(u64, Vec<u8>)>())
        .sum()
}

/// What identifies an image for the cache: its layout, entry bytes and
/// decoder policy. Every handle a sweep opens on one binary
/// shares the key. Two binaries can share a key (a patched copy has
/// its layout and usually its entry bytes): a summary is therefore reused
/// only after every byte of the callee code it was computed from is read
/// again and found equal ([`Fingerprint`]).
pub(crate) fn image_key(image: &crate::image::Image) -> u64 {
    image.callee_summary_key(|| image_key_uncached(image))
}

/// [`image_key`], worked out from the image.
fn image_key_uncached(image: &crate::image::Image) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    if let Some(entry) = image.info.entry {
        image
            .read_code(entry, CHECKED_BYTES)
            .unwrap_or_default()
            .hash(&mut hasher);
    }
    image.info.format.hash(&mut hasher);
    image.info.architecture.hash(&mut hasher);
    image.info.entry.hash(&mut hasher);
    for segment in &image.info.segments {
        (
            segment.address,
            segment.memory_size,
            segment.file_offset,
            segment.file_size,
            segment.executable,
        )
            .hash(&mut hasher);
    }
    // The same instruction bytes may decode differently. Separate both
    // sources of x1 decoding from the original unextended layout key.
    if image.uses_arm64e_x1_decoder() {
        let policy = if image.is_arm64e_x1() {
            "arm64e.x1"
        } else {
            "fileset-arm64e-x1-v2"
        };
        policy.hash(&mut hasher);
    }
    hasher.finish()
}

/// Whether `image` holds the bytes of `fingerprint`.
fn still_holds(image: &crate::image::Image, fingerprint: &Fingerprint) -> bool {
    fingerprint.iter().all(|(address, bytes)| {
        image
            .read_code(*address, bytes.len())
            .is_ok_and(|read| read == *bytes)
    })
}

/// How many levels of direct callees below a summarized callee are
/// summarized in turn, so that a callee that only calls functions which
/// hand registers back (an MSVC constructor calling member constructors)
/// hands them back too.
pub(crate) const NESTED_DEPTH: u32 = 2;
/// The depth a cached summary is kept under when it is the same at every
/// depth (its callee has no nested direct callee to look into), so that it
/// answers for all of them.
const ANY_DEPTH: u32 = u32::MAX;
/// The cache depth bit of a summary read from the callee's own `Current`
/// graph ([`crate::analysis::callee_keeps`]), which answers only for that
/// setting.
const KEEPS_DEPTH: u32 = 1 << 30;
/// The cache depth bit of a summary under `callee_keeps` whose code was
/// lifted with barriers modeled, which answers only for that setting.
const SYSTEM_DEPTH: u32 = 1 << 29;
/// The cache depth bit of a summary under `callee_keeps` that reads calls
/// through rebased slots and indirect jumps whose destinations are all
/// recovered (`callee_keeps::Setting::auth_slots`), which answers only for
/// that setting.
const AUTH_DEPTH: u32 = 1 << 28;
/// The cache depth bit of a summary under `callee_keeps` whose callee graph
/// reads a dynamic linker's dispatch tables
/// (`callee_keeps::Setting::dylinker_tables`), which answers only for that
/// setting.
const DYLINKER_DEPTH: u32 = 1 << 27;
/// Only a summary built with the new register branch proofs can answer
/// for that profile. This also separates depth-independent summaries.
const BRANCH_PROOFS_DEPTH: u32 = 1 << 26;
/// Distinct direct callees of one summarized callee summarized in turn.
const MAX_NESTED_CALLEES: usize = 4;
/// Instructions of a callee whose own callees are summarized in turn: the
/// callees that hand registers back through further calls are short
/// wrappers and constructors, and summarizing the callees of every callee
/// would cost more than all the rest of a sweep's callee summaries.
const MAX_NESTING_INSTRUCTIONS: usize = 32;

/// The [`Summary`] of `target`, or an empty one when the callee is not
/// understood completely. The summary depends on the image's bytes and
/// decoder policy. Handles of one capture reuse it for later callers of
/// the same callee.
/// `key` is the image's [`image_key`].
pub(crate) fn summarize(image: &crate::image::Image, key: u64, target: u64) -> Summary {
    summarize_at(image, key, target, NESTED_DEPTH).0
}

/// [`summarize`] looking `depth` levels into nested direct callees, with the
/// bytes the summary rests on when it may be cached. The cache is keyed by
/// the depth too: a summary that looked less deep must not answer for one
/// that may look deeper, or graphs would depend on analysis order.
fn summarize_at(
    image: &crate::image::Image,
    key: u64,
    target: u64,
    depth: u32,
) -> (Summary, Option<Arc<Fingerprint>>) {
    let capture = image.verified_capture_id();
    // A summary of the callee's own graph answers only under
    // `callee_keeps`, and one of the earlier traversal only outside it; a
    // summary lifted with barriers modeled only where they are.
    let setting_bits = match crate::analysis::callee_keeps::setting() {
        None => 0,
        Some(setting) if setting.profile == crate::analysis::AnalysisProfile::Current => {
            KEEPS_DEPTH | SYSTEM_DEPTH | AUTH_DEPTH | DYLINKER_DEPTH | BRANCH_PROOFS_DEPTH
        }
        Some(setting) if setting.dylinker_tables => {
            KEEPS_DEPTH | SYSTEM_DEPTH | AUTH_DEPTH | DYLINKER_DEPTH
        }
        Some(setting) if setting.auth_slots => KEEPS_DEPTH | SYSTEM_DEPTH | AUTH_DEPTH,
        Some(setting) if setting.system_summaries => KEEPS_DEPTH | SYSTEM_DEPTH,
        Some(_) => KEEPS_DEPTH,
    };
    let (key_depth, any_depth_key) = (depth | setting_bits, ANY_DEPTH & !setting_bits);
    let cached = (|| {
        let mut cache = image
            .callee_summaries()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.image != key || cache.capture != capture {
            cache.image = key;
            cache.capture = capture;
            cache.summaries.clear();
            cache.bytes = 0;
        }
        let entry = cache
            .summaries
            .get(&(target, key_depth))
            .or_else(|| cache.summaries.get(&(target, any_depth_key)))?;
        // The bytes of a verified capture cannot have changed.
        if capture.is_some() || still_holds(image, &entry.0) {
            Some((entry.1.summary(), Arc::clone(&entry.0)))
        } else {
            crate::io_stats::count(crate::io_stats::Event::SummaryStale);
            None
        }
    })();
    if let Some((summary, fingerprint)) = cached {
        crate::io_stats::count(crate::io_stats::Event::SummaryHit);
        return (summary, Some(fingerprint));
    }
    let (summary, fingerprint, any_depth) = summarize_uncached_at(image, key, target, depth);
    let fingerprint = fingerprint.map(|fingerprint| {
        if fingerprint.is_empty() {
            no_fingerprint()
        } else {
            Arc::new(fingerprint)
        }
    });
    crate::io_stats::count(if fingerprint.is_some() {
        crate::io_stats::Event::SummaryMiss
    } else {
        crate::io_stats::Event::SummaryUncached
    });
    // A capture's summaries are reused without reading the callee again, so
    // none is kept once a read of the capture failed: the analysis above may
    // have seen an unreadable callee as an empty or shorter one.
    if let Some(fingerprint) = &fingerprint
        && image.capture_failure().is_none()
    {
        let mut cache = image
            .callee_summaries()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.image == key && cache.capture == capture {
            let depth = if any_depth { any_depth_key } else { key_depth };
            cache.remember((target, depth), Arc::clone(fingerprint), summary.clone());
        }
    }
    (summary, fingerprint)
}

/// The summary of `target` and, when it may be cached, the bytes it was
/// computed from. A summary that also rests on bytes other than the
/// callee's instructions (a jump table's entries), or on an analysis that
/// failed, is not cached.
#[cfg(test)]
fn summarize_uncached(image: &crate::image::Image, target: u64) -> (Summary, Option<Fingerprint>) {
    let (summary, fingerprint, _) = summarize_uncached_at(image, image_key(image), target, 0);
    (summary, fingerprint)
}

/// [`summarize_uncached`] with nested direct callees summarized `depth`
/// levels deep: a call of the callee to a function whose own summary hands
/// a register back keeps that register across the call. The fingerprint
/// then covers the nested callees' bytes as well.
///
/// The flag is set when the summary is the same at every depth: the callee
/// has no nested direct callee its summary could look into.
fn summarize_uncached_at(
    image: &crate::image::Image,
    key: u64,
    target: u64,
    depth: u32,
) -> (Summary, Option<Fingerprint>, bool) {
    let candidates = candidates(&image.info.architecture, &image.info.format);
    if candidates.is_empty() {
        return (Summary::default(), Some(Vec::new()), true);
    }
    // Under `callee_keeps` the callee's own graph under the caller's
    // profile, where a call that does not return ends its path, when that
    // graph is complete; the earlier traversal otherwise.
    let setting = crate::analysis::callee_keeps::setting()
        .filter(|_| image.info.format == "macho" && image.info.architecture == "aarch64");
    let own = setting
        .and_then(|setting| {
            let _summarizing = crate::analysis::callee_keeps::summarizing();
            crate::analysis::analyze_function_with_profile(
                image,
                target,
                SUMMARY_LIMITS,
                setting.profile,
                None,
            )
            .ok()
        })
        .filter(|graph| graph.status == AnalysisStatus::Complete);
    let returning_only = own.is_some();
    let graph = match own {
        Some(graph) => graph,
        None => {
            let Ok(graph) = crate::analysis::analyze_function_with_profile(
                image,
                target,
                SUMMARY_LIMITS,
                crate::analysis::AnalysisProfile::PreFunctionBounds,
                None,
            ) else {
                return (Summary::default(), None, true);
            };
            graph
        }
    };
    let mut fingerprint = fingerprint(&graph, image.verified_capture_id().is_none());
    let check_preserved = image.info.format == "macho" && image.info.architecture == "aarch64";
    // Both lifts must interpret the same words as the callee traversal.
    let arm64e_x1 = image.uses_arm64e_x1_decoder();
    if graph.status != AnalysisStatus::Complete {
        let summary = Summary {
            preserved_writes: if check_preserved {
                return_suffix_writes(&graph, arm64e_x1)
            } else {
                Vec::new()
            },
            ..Summary::default()
        };
        return (summary, fingerprint, true);
    }
    // Model barriers where the setting says so.
    let native = crate::decompile::profile::native().ir_schema;
    let schema = if setting.is_some_and(|setting| setting.system_summaries) {
        native.max(crate::ir::AARCH64_SYSTEM_IR_SCHEMA_VERSION)
    } else if image.info.architecture == crate::power::XENON_ARCHITECTURE {
        crate::ir::POWER_FLOAT_IR_SCHEMA_VERSION
    } else {
        native
    };
    let mut ir = crate::ir::lift_function_for_schema_x1(&graph, schema, arm64e_x1);
    // Blocks no path from which reaches a return, for a graph whose calls
    // that do not return end their paths.
    let ends = if returning_only {
        ending_blocks(&ir)
    } else {
        vec![false; ir.blocks.len()]
    };
    // Under `callee_keeps::Setting::auth_slots` (Mach-O arm64 `Current`,
    // sweeps from v168) a callee whose every indirect jump is a `BR` the
    // graph followed to the one address an ADRP and an ADD form (a
    // `register branch:` record) goes on within the callee; a callee with
    // any other indirect jump (a jump table) still has no summary.
    let register_jumps =
        setting.is_some_and(|setting| setting.auth_slots) && register_jumps_only(&graph);
    let summarize_ir = |ir: &FunctionIr, candidates, check_preserved| {
        summarize_ir_with(ir, candidates, check_preserved, &ends, register_jumps)
    };
    if graph.instruction_count <= MAX_NESTING_INSTRUCTIONS {
        let mut nested: Vec<(u64, Vec<String>)> = Vec::new();
        let mut callees = std::collections::BTreeSet::new();
        for instruction in ir
            .blocks
            .iter()
            .zip(&ends)
            .filter(|(_, ends)| !**ends)
            .flat_map(|(block, _)| &block.instructions)
        {
            if let [
                Effect::AbiCall {
                    target: ControlTarget::Direct { address },
                    ..
                },
            ] = instruction.effects.as_slice()
                && *address != target
                && image.is_executable_address(*address)
            {
                callees.insert(*address);
            }
        }
        // Without a nested callee to look into, every depth summarizes
        // alike.
        if callees.is_empty() || callees.len() > MAX_NESTED_CALLEES {
            return (
                summarize_ir(&ir, candidates, check_preserved),
                fingerprint,
                true,
            );
        }
        if depth > 0 {
            for callee in callees {
                let (summary, bytes) = summarize_at(image, key, callee, depth - 1);
                match (&mut fingerprint, bytes) {
                    (Some(own), Some(bytes)) => own.extend(bytes.iter().cloned()),
                    _ => fingerprint = None,
                }
                if !summary.kept.is_empty() {
                    nested.push((
                        callee,
                        summary.kept.iter().map(|root| (*root).to_owned()).collect(),
                    ));
                }
            }
            keep_across_calls(&mut ir, &nested);
            return (
                summarize_ir(&ir, candidates, check_preserved),
                fingerprint,
                false,
            );
        }
        return (
            summarize_ir(&ir, candidates, check_preserved),
            fingerprint,
            false,
        );
    }
    (
        summarize_ir(&ir, candidates, check_preserved),
        fingerprint,
        true,
    )
}

/// An incomplete callee can still show a possible overwrite: a normal
/// return has a decoded suffix that writes the register and does not
/// restore it afterwards. Never name an output from this local witness.
fn return_suffix_writes(
    graph: &crate::analysis::FunctionGraph,
    arm64e_x1: bool,
) -> Vec<(&'static str, bool)> {
    let mut observed = [false; AARCH64_PRESERVED_GPRS.len()];
    for block in &graph.blocks {
        let Some((last, suffix)) = block.instructions.split_last() else {
            continue;
        };
        if last.flow != "return" {
            continue;
        }
        let mut decided = [false; AARCH64_PRESERVED_GPRS.len()];
        for record in suffix.iter().rev().take(24) {
            if record.flow != "next" {
                break;
            }
            let lifted = crate::ir::lift_aarch64_record_with_x1(
                graph,
                record,
                // The schema current() had before row 80 (sweep v121): the
                // summaries, recorded as callee answers in every profile's
                // artifacts, keep their bytes. An instruction only schema 60
                // lifts ends the scan here, which is the conservative answer.
                crate::ir::X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
                arm64e_x1,
            );
            if lifted.status != LiftStatus::Exact {
                break;
            }
            for effect in lifted.effects.iter().rev() {
                let Effect::Write {
                    destination: Location::Register { slice },
                    value,
                    ..
                } = effect
                else {
                    continue;
                };
                let Some(index) = AARCH64_PRESERVED_GPRS
                    .iter()
                    .position(|&root| root == slice.root)
                else {
                    continue;
                };
                if std::mem::replace(&mut decided[index], true) {
                    continue;
                }
                observed[index] |= is_local_register_value(value, &slice.root);
            }
        }
    }
    AARCH64_PRESERVED_GPRS
        .into_iter()
        .zip(observed)
        .filter_map(|(root, changed)| changed.then_some((root, false)))
        .collect()
}

/// An exact register expression from the decoded suffix, excluding reads
/// of memory or the register's own prior value.
fn is_local_register_value(value: &Value, destination: &str) -> bool {
    match value {
        Value::Constant { .. } => true,
        Value::Read { location } => matches!(
            location.as_ref(),
            Location::Register { slice } if slice.root != destination
        ),
        Value::Binary { left, right, .. } => {
            is_local_register_value(left, destination)
                && is_local_register_value(right, destination)
        }
        Value::Extend { value, .. } => is_local_register_value(value, destination),
        _ => false,
    }
}

/// The instruction bytes of `graph` as runs of consecutive addresses; none
/// when the graph also rests on table data or holds an instruction without
/// its bytes. Without `keep` the same graphs have a fingerprint, and it is
/// empty: the caller's image cannot change.
fn fingerprint(graph: &crate::analysis::FunctionGraph, keep: bool) -> Option<Fingerprint> {
    let mut instructions: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut any = false;
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        if record.jump_table.is_some() {
            return None;
        }
        let bytes = record.bytes.as_slice();
        if bytes.len() != record.size as usize || bytes.is_empty() {
            return None;
        }
        any = true;
        if keep {
            instructions.push((record.address, bytes.to_vec()));
        }
    }
    if !keep {
        return any.then(Vec::new);
    }
    instructions.sort_by_key(|(address, _)| *address);
    instructions.dedup_by_key(|(address, _)| *address);
    let mut runs: Fingerprint = Vec::new();
    for (address, bytes) in instructions {
        match runs.last_mut() {
            Some((start, run))
                if start.checked_add(run.len() as u64) == Some(address)
                    && run.len() + bytes.len() <= 64 * 1024 =>
            {
                run.extend(bytes);
            }
            _ => runs.push((address, bytes)),
        }
    }
    if runs.is_empty() {
        return None;
    }
    Some(runs)
}

/// [`summarize`] over a lifted callee.
#[cfg(test)]
pub(crate) fn summarize_ir(
    ir: &FunctionIr,
    candidates: &[&'static str],
    check_preserved: bool,
) -> Summary {
    summarize_ir_with(
        ir,
        candidates,
        check_preserved,
        &vec![false; ir.blocks.len()],
        false,
    )
}

/// Whether every indirect jump of `graph` is a `BR` the analysis followed
/// to the address its register provably holds (a `register branch:`
/// warning names it).
fn register_jumps_only(graph: &crate::analysis::FunctionGraph) -> bool {
    let followed: std::collections::BTreeSet<u64> = graph
        .warnings
        .iter()
        .filter_map(|warning| {
            let rest = warning
                .strip_prefix(crate::analysis::REGISTER_BRANCH_WARNING_PREFIX)?
                .strip_prefix("jump at 0x")?;
            u64::from_str_radix(rest.split(' ').next()?, 16).ok()
        })
        .collect();
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|record| record.flow == "indirect_branch")
        .all(|record| followed.contains(&record.address))
}

/// The blocks of `ir` no path from which reaches a return: a block that
/// ends in a call or a trap (BRK, UDF, HLT) with no successor (the
/// analysis proved the call does not return), or whose successors are all
/// such blocks, to a greatest fixed point. A successor outside the blocks
/// may return.
pub(crate) fn ending_blocks(ir: &FunctionIr) -> Vec<bool> {
    let index: BTreeMap<u64, usize> = ir
        .blocks
        .iter()
        .enumerate()
        .map(|(position, block)| (block.start, position))
        .collect();
    let ends_itself = |block: &crate::ir::IrBlock| {
        block.successors.is_empty()
            && block.instructions.last().is_some_and(|last| {
                last.effects.iter().any(|effect| {
                    matches!(
                        effect,
                        Effect::AbiCall { .. } | Effect::Call { .. } | Effect::Aarch64Trap { .. }
                    )
                }) && !last.effects.iter().any(|effect| {
                    matches!(
                        effect,
                        Effect::Return { .. } | Effect::RegisterReturn { .. }
                    )
                })
            })
    };
    let mut ends = vec![true; ir.blocks.len()];
    loop {
        let mut changed = false;
        for (position, block) in ir.blocks.iter().enumerate() {
            if !ends[position] {
                continue;
            }
            let still = if block.successors.is_empty() {
                ends_itself(block)
            } else {
                block
                    .successors
                    .iter()
                    .all(|successor| index.get(successor).is_some_and(|&next| ends[next]))
            };
            if !still {
                ends[position] = false;
                changed = true;
            }
        }
        if !changed {
            return ends;
        }
    }
}

/// [`summarize_ir`] where the blocks `ends` marks reach no return: what
/// their instructions do, a call included, changes nothing a return hands
/// back.
pub(crate) fn summarize_ir_with(
    ir: &FunctionIr,
    candidates: &[&'static str],
    check_preserved: bool,
    ends: &[bool],
    register_jumps: bool,
) -> Summary {
    let mut conventions: Vec<CallConvention> = Vec::new();
    for instruction in ir
        .blocks
        .iter()
        .zip(ends.iter().copied().chain(std::iter::repeat(false)))
        .filter(|(_, ends)| !ends)
        .flat_map(|(block, _)| &block.instructions)
    {
        for effect in &instruction.effects {
            match effect {
                Effect::AbiCall { convention, .. } => conventions.push(*convention),
                Effect::Opaque { .. } | Effect::Call { .. } | Effect::BoundedOpaque { .. } => {
                    return Summary::default();
                }
                _ => {}
            }
        }
        let call = instruction
            .effects
            .iter()
            .any(|effect| matches!(effect, Effect::AbiCall { .. }));
        if instruction.status != LiftStatus::Exact && !call {
            return Summary::default();
        }
    }
    let options = BuildOptions {
        observe_all_exits: true,
        ..BuildOptions::default()
    };
    let Ok(build) = ssa_build::build(ir, &options) else {
        return Summary::default();
    };
    summarize_returns(
        &build.function,
        candidates,
        &conventions,
        check_preserved,
        register_jumps,
    )
}

fn summarize_returns(
    function: &crate::decompile::hir::Function,
    candidates: &[&'static str],
    conventions: &[CallConvention],
    check_preserved: bool,
    recovered_jumps: bool,
) -> Summary {
    let mut returns = 0usize;
    // SSA variable IDs index function.vars directly. Intersect the evidence
    // at every return, including all observations of the same variable.
    #[derive(Clone, Copy)]
    struct Returned {
        seen: bool,
        kept: bool,
        defined: bool,
    }
    let initial = Returned {
        seen: false,
        kept: true,
        defined: conventions.is_empty(),
    };
    let mut returned = vec![initial; function.vars.len()];
    let mut preserved_returns = [0; AARCH64_PRESERVED_GPRS.len()];
    let check_preserved = check_preserved && conventions.is_empty();
    for block in &function.blocks {
        match &block.term {
            Terminator::Return { values, .. } => {
                returns += 1;
                for &(loc, value) in values {
                    let var = loc.var();
                    let state = &mut returned[usize::from(var)];
                    state.seen = true;
                    let op = &function.value(value).op;
                    let entry = matches!(op, Op::LiveIn(of) if *of == var);
                    state.kept &= entry;
                    state.defined = state.defined && !entry && defines(function, value);
                    if check_preserved
                        && !entry
                        && let Variable::Register { root } =
                            &function.vars[usize::from(var)].variable
                        && let Some(index) =
                            AARCH64_PRESERVED_GPRS.iter().position(|&name| name == root)
                        && defines_preserved(function, value, var)
                    {
                        preserved_returns[index] += 1;
                    }
                }
                // A tracked register a return does not list is not known
                // to be handed back there.
                for state in &mut returned {
                    state.kept &= state.seen;
                    state.defined &= state.seen;
                    state.seen = false;
                }
            }
            Terminator::Jump(_)
            | Terminator::Branch { .. }
            | Terminator::Switch { .. }
            | Terminator::NoReturn => {}
            Terminator::IndirectJump { targets, .. } if recovered_jumps && !targets.is_empty() => {}
            Terminator::TailCall { .. }
            | Terminator::IndirectJump { .. }
            | Terminator::Unrecovered { .. } => return Summary::default(),
        }
    }
    if returns == 0 {
        return Summary::default();
    }
    let kept_registers = candidates
        .iter()
        .copied()
        .filter(|root| {
            let tracked = function.vars.iter().position(
                |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
            );
            match tracked {
                Some(index) => returned[index].kept,
                // Untracked: no instruction names it, and no call may
                // change it.
                None => conventions
                    .iter()
                    .all(|convention| convention.preserves_register(root)),
            }
        })
        .collect();
    let written = if conventions.is_empty() {
        function
            .vars
            .iter()
            .enumerate()
            .filter(|(index, _)| returned[*index].defined)
            .filter_map(|(_, var)| match &var.variable {
                Variable::Register { root } if root != "sp" && root != "rsp" => Some(root.clone()),
                Variable::Flags => Some("flags".to_owned()),
                Variable::Nzcv => Some("nzcv".to_owned()),
                _ => None,
            })
            .collect()
    } else {
        Vec::new()
    };
    Summary {
        kept: kept_registers,
        written,
        preserved_writes: AARCH64_PRESERVED_GPRS
            .into_iter()
            .zip(preserved_returns)
            .filter_map(|(root, count)| (count != 0).then_some((root, count == returns)))
            .collect(),
    }
}

/// Prove the returned value comes from modeled register computations
/// independent of the entry value. A reload, including a wrapped load or
/// one through a frame pointer, may restore the ABI-preserved register.
fn defines_preserved(
    function: &crate::decompile::hir::Function,
    value: crate::decompile::hir::ValueId,
    register: VarId,
) -> bool {
    let mut pending = vec![value];
    let mut seen = std::collections::BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        let op = &function.value(id).op;
        match op {
            Op::Const(_) => {}
            Op::LiveIn(var) if *var != register => {}
            Op::Phi { .. }
            | Op::Bin(..)
            | Op::Cmp { .. }
            | Op::Not(_)
            | Op::Neg(_)
            | Op::Ext { .. }
            | Op::Extract { .. }
            | Op::Insert { .. }
            | Op::Select { .. }
            | Op::Flags { .. }
            | Op::FlagBit { .. }
            | Op::Cond { .. } => op.for_each_operand(|operand| pending.push(operand)),
            _ => return false,
        }
    }
    true
}

/// Whether `value`, held at a return, is one the callee's own code defined:
/// not unknown, not a call's result, and not a reload from the callee's
/// stack frame. A reload (`push rcx; ...; pop rcx`, `ldp x19, x20, [sp]`)
/// may restore the caller's value or load something else; the SSA form
/// does not tell which, so such a register is neither kept nor written.
/// Phis are followed to every input.
fn defines(
    function: &crate::decompile::hir::Function,
    value: crate::decompile::hir::ValueId,
) -> bool {
    let mut pending = vec![value];
    let mut seen = std::collections::BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        match &function.value(id).op {
            Op::Unknown { .. } | Op::CallResult { .. } => return false,
            Op::Load { addr, .. } if stack_based(function, *addr) => return false,
            Op::Phi { inputs, .. } => pending.extend(inputs.iter().map(|&(_, input)| input)),
            _ => {}
        }
    }
    true
}

/// Whether the address `value` is the entry stack pointer, a stack slot, or
/// either plus or minus constants.
fn stack_based(
    function: &crate::decompile::hir::Function,
    value: crate::decompile::hir::ValueId,
) -> bool {
    use crate::ir::BinaryOp;
    let mut current = value;
    for _ in 0..64 {
        match &function.value(current).op {
            Op::SlotAddr(_) => return true,
            Op::LiveIn(var) => {
                return function.vars.get(usize::from(*var)).is_some_and(|info| {
                    matches!(&info.variable, Variable::Register { root } if root == "rsp" || root == "sp")
                });
            }
            Op::Bin(op @ (BinaryOp::Add | BinaryOp::Subtract), left, right) => {
                let constant = |id| matches!(function.value(id).op, Op::Const(_));
                current = if constant(*right) {
                    *left
                } else if *op == BinaryOp::Add && constant(*left) {
                    *right
                } else {
                    return false;
                };
            }
            _ => return false,
        }
    }
    false
}

/// Bytes of one summary warning at most: the store keeps warnings of up to
/// 512 bytes (`store::MAX_WARNING_BYTES`), and a graph whose warning is
/// longer cannot be stored at all.
pub(crate) const MAX_SUMMARY_WARNING_BYTES: usize = 480;

/// The texts of the summary warnings: `prefix`, then per callee its address
/// and the registers listed, split over as many warnings as keep each
/// within [`MAX_SUMMARY_WARNING_BYTES`]; none when no callee lists one.
pub(crate) fn warnings(prefix: &str, summaries: &BTreeMap<u64, Vec<String>>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    for (target, registers) in summaries
        .iter()
        .filter(|(_, registers)| !registers.is_empty())
    {
        let part = format!("0x{target:x} {}", registers.join(" "));
        if prefix.len() + part.len() > MAX_SUMMARY_WARNING_BYTES {
            // No register list is this long (at most 15 names); skip it
            // rather than store a warning the store refuses.
            continue;
        }
        if !current.is_empty() && current.len() + 2 + part.len() > MAX_SUMMARY_WARNING_BYTES {
            out.push(std::mem::take(&mut current));
        }
        if current.is_empty() {
            current.push_str(prefix);
        } else {
            current.push_str("; ");
        }
        current.push_str(&part);
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// The summaries a [`warning`] lists. Malformed parts are skipped.
pub fn parse_warning(prefix: &str, warning: &str) -> Vec<(u64, Vec<String>)> {
    let Some(rest) = warning.strip_prefix(prefix) else {
        return Vec::new();
    };
    rest.split("; ")
        .filter_map(|part| {
            let mut words = part.split(' ');
            let target = u64::from_str_radix(words.next()?.strip_prefix("0x")?, 16).ok()?;
            let kept: Vec<String> = words
                .filter(|word| !word.is_empty())
                .map(str::to_owned)
                .collect();
            (!kept.is_empty()).then_some((target, kept))
        })
        .collect()
}

fn whole_register(root: &str) -> Option<RegisterSlice> {
    let bits = if crate::power_ir::is_vector_root(root) {
        128
    } else if root.starts_with('r') || root.starts_with('x') || root.starts_with("ppc_") {
        64
    } else {
        return None;
    };
    Some(RegisterSlice {
        root: root.into(),
        low_bit: 0,
        bits,
    })
}

/// A write that leaves a register as it was before the instruction.
fn keeps(effect: &Effect) -> bool {
    match effect {
        Effect::Write {
            destination: Location::Register { slice },
            value: Value::Read { location },
            zero_extend_upper: false,
        } => matches!(location.as_ref(), Location::Register { slice: read } if read == slice),
        _ => false,
    }
}

/// The convention of a call instruction whose effects are a call followed
/// only by what [`keep_across_calls`] adds: the registers the callee hands
/// back.
pub(crate) fn kept_call(effects: &[Effect]) -> Option<CallConvention> {
    match effects {
        // A 32-bit x86 call whose callee removes its arguments, or the
        // stack probe: the stack pointer it returns with (IR schema 49,
        // `crate::x86_32_abi`).
        [
            Effect::AbiCall {
                convention: convention @ CallConvention::I386(_),
                ..
            },
            adjustment,
        ] if crate::x86_32_abi::is_stack_adjustment(adjustment) => Some(*convention),
        [Effect::AbiCall { convention, .. }, kept @ ..] if !kept.is_empty() => {
            kept.iter().all(keeps).then_some(*convention)
        }
        _ => None,
    }
}

/// The registers a [`kept_call`] instruction hands back, or sets as the
/// call's convention says (the stack pointer of a 32-bit call).
pub(crate) fn kept_registers(effects: &[Effect]) -> Vec<&str> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Write {
                destination: Location::Register { slice },
                ..
            } if keeps(effect) || crate::x86_32_abi::is_stack_adjustment(effect) => {
                Some(slice.root.as_str())
            }
            _ => None,
        })
        .collect()
}

/// Add to every direct call of `ir` to a callee of `kept` a write of each
/// register the callee hands back with its value from before the call.
/// Returns how many calls changed.
pub(crate) fn keep_across_calls(ir: &mut FunctionIr, kept: &[(u64, Vec<String>)]) -> u32 {
    let mut changed = 0;
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        let [Effect::AbiCall { target, .. }] = instruction.effects.as_slice() else {
            continue;
        };
        let mut added = Vec::new();
        if let ControlTarget::Direct { address } = target
            && let Some((_, registers)) = kept.iter().find(|(callee, _)| callee == address)
        {
            for root in registers {
                if let Some(slice) = whole_register(root) {
                    added.push(Effect::Write {
                        destination: Location::Register {
                            slice: slice.clone(),
                        },
                        value: Value::Read {
                            location: Box::new(Location::Register { slice }),
                        },
                        zero_extend_upper: false,
                    });
                }
            }
        }
        if !added.is_empty() {
            instruction.effects.extend(added);
            changed += 1;
        }
    }
    changed
}

/// Add to every direct call of `ir` under `convention` whose callee
/// `keeps_all` accepts a write of each register of `roots` with its value
/// from before the call, beside those [`keep_across_calls`] added. The
/// callee is one whose code shows that it hands every one of them back (the
/// Microsoft x64 stack probe, `decompile::pe_stack_probe`). Returns how
/// many calls changed.
pub(crate) fn keep_registers_across(
    ir: &mut FunctionIr,
    convention: CallConvention,
    roots: &[&str],
    mut keeps_all: impl FnMut(u64) -> bool,
) -> u32 {
    let mut changed = 0;
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        let [
            Effect::AbiCall {
                target: ControlTarget::Direct { address },
                convention: called,
                ..
            },
            kept @ ..,
        ] = instruction.effects.as_slice()
        else {
            continue;
        };
        if *called != convention || !kept.iter().all(keeps) || !keeps_all(*address) {
            continue;
        }
        let present = kept_registers(&instruction.effects)
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let mut added = Vec::new();
        for root in roots {
            if present.iter().any(|known| known == root) {
                continue;
            }
            if let Some(slice) = whole_register(root) {
                added.push(Effect::Write {
                    destination: Location::Register {
                        slice: slice.clone(),
                    },
                    value: Value::Read {
                        location: Box::new(Location::Register { slice }),
                    },
                    zero_extend_upper: false,
                });
            }
        }
        if !added.is_empty() {
            instruction.effects.extend(added);
            changed += 1;
        }
    }
    changed
}

#[cfg(test)]
#[path = "callee_effects_tests.rs"]
mod tests;

#[test]
fn mixed_fileset_callee_proofs_follow_the_view_decoder() -> anyhow::Result<()> {
    use crate::decompile::callee_reads::{ClosedBody, analyze, analyze_closed};
    use crate::image::Image;
    use crate::image::fileset_starts::tests::cssc_kernel;
    use crate::native_view::ImageSource;
    use crate::strings::fixtures::{Scratch, write};

    let scratch = Scratch::new("mixed-callee");
    let (mut bytes, entry) = cssc_kernel(0xc000_000c);
    // UMAX W9, W1, W2; RET. The summary sees the write to X9 and both
    // argument readers see the reads of X1 and X2.
    bytes[0x4000..0x4004].copy_from_slice(&0x1ac2_6429_u32.to_le_bytes());
    let parent = write(&scratch.0, &bytes);
    let original = ImageSource::Fileset {
        parent: parent.clone(),
        ordinal: 0,
    }
    .open()?;
    let mixed = ImageSource::FilesetX1 {
        parent: parent.clone(),
        ordinal: 0,
    }
    .open()?;
    assert_eq!(
        original.info.architecture_variant,
        mixed.info.architecture_variant
    );
    assert_eq!(original.read_code(entry, 8)?, mixed.read_code(entry, 8)?);
    assert_ne!(image_key(&original), image_key(&mixed));

    // The observed subtype differs in a separate copy of the parent,
    // with the callee at the same address and the same bytes.
    bytes[0x1008..0x100c].copy_from_slice(&0xc000_000c_u32.to_le_bytes());
    let observed_parent = write(&scratch.0, &bytes);
    assert_ne!(parent, observed_parent);
    let observed = ImageSource::Fileset {
        parent: observed_parent,
        ordinal: 0,
    }
    .open()?;
    assert!(observed.is_arm64e_x1());
    assert_eq!(original.read_code(entry, 8)?, observed.read_code(entry, 8)?);
    assert_ne!(image_key(&observed), image_key(&original));
    assert_ne!(image_key(&observed), image_key(&mixed));

    // Fileset handles normally have independent caches. Transfer a real
    // cached answer to exercise key rejection in both directions when
    // the instruction fingerprint alone would admit it.
    let transfer = |from: &Image, to: &Image| {
        let cache = std::mem::take(&mut *from.callee_summaries().lock().unwrap());
        let (fingerprint, _) = cache.held(entry, NESTED_DEPTH).expect("cached summary");
        assert!(!fingerprint.is_empty());
        assert!(still_holds(to, &fingerprint));
        *to.callee_summaries().lock().unwrap() = cache;
    };

    let abi = CallConvention::Aapcs64;
    let original_summary = summarize(&original, image_key(&original), entry);
    assert_eq!(original_summary, Summary::default());
    assert!(!analyze(&original, entry, abi).is_some_and(|body| body.exact));
    assert!(analyze_closed(&original, entry, abi).is_none());
    for image in [&observed, &mixed] {
        transfer(&original, image);
        let summary = summarize(image, image_key(image), entry);
        assert!(summary.written.iter().any(|name| name == "x9"));
        assert!(!summary.kept.contains(&"x9"));
        let body = analyze(image, entry, abi).expect("fully decoded UMAX and RET");
        assert!(body.exact);
        assert_eq!(body.direct, 0b110);
        assert_eq!(
            analyze_closed(image, entry, abi),
            Some(ClosedBody::Body(body))
        );
        assert_eq!(summarize(image, image_key(image), entry), summary);
        transfer(image, &original);
        assert_eq!(
            summarize(&original, image_key(&original), entry),
            original_summary
        );
    }
    Ok(())
}
