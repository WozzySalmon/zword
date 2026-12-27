use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use base64::{
    Engine,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use sha2_fast::{Digest as FastDigest, Sha256 as FastSha256};

use crate::analysis::{AnalysisStatus, BoundaryConfidence};
use crate::batch_pack;
use crate::decompile::pipeline::{Output, SsaDocument};
use crate::decompile::profile::{self, ProfileId, SemanticProfile};
use crate::decompile::{
    ConfidenceSummary, Coverage, DECOMPILATION_SCHEMA_VERSION, Decompilation, DecompilationStatus,
    SourceLine, Unknown,
};
use crate::decompile::{go_recovery, hir, macho_cleanup};
use crate::io_stats::{self, Op};
use crate::ir::ARM32_CONTROL_IR_SCHEMA_VERSION;
use crate::ir::ARM32_IR_SCHEMA_VERSION;
use crate::ir::ARM32_PARALLEL_IR_SCHEMA_VERSION;
use crate::ir::ARM32_TRANSFERS_IR_SCHEMA_VERSION;
use crate::ir::ARM32_WIDE_IR_SCHEMA_VERSION;
use crate::ir::I386_SEGMENT_IR_SCHEMA_VERSION;
use crate::ir::THUMB_IT_IR_SCHEMA_VERSION;
use crate::ir::{
    AARCH64_ARITHMETIC_IR_SCHEMA_VERSION, AARCH64_MULTI_VECTOR_IR_SCHEMA_VERSION,
    AARCH64_PACKED_FP_IR_SCHEMA_VERSION, AARCH64_ROUNDING_IR_SCHEMA_VERSION,
    AARCH64_SCALAR_FP_IR_SCHEMA_VERSION, AARCH64_VECTOR_IR_SCHEMA_VERSION,
    BITFIELD_IR_SCHEMA_VERSION, FunctionIr, GO_CALL_IR_SCHEMA_VERSION,
    I386_GO_CALL_IR_SCHEMA_VERSION, I386_INTEGER_IR_SCHEMA_VERSION, I386_IR_SCHEMA_VERSION,
    IR_SCHEMA_VERSION, LEGACY_IR_SCHEMA_VERSION, PACKED_INTEGER_IR_SCHEMA_VERSION,
    PE_IMPORT_IR_SCHEMA_VERSION, PREVIOUS_IR_SCHEMA_VERSION, RETURN_IR_SCHEMA_VERSION,
    VECTOR_IR_SCHEMA_VERSION, WIDE_INTEGER_IR_SCHEMA_VERSION, supports_schema,
};
use crate::line_codec;
use crate::semantic_pack;
use crate::ssa::{FunctionSsa, SSA_SCHEMA_VERSION, SsaStatus};

const STORE_VERSION: u32 = 1;
// Bump when semantic generation changes without a schema or package version change.
pub const SEMANTIC_PROFILE: ProfileId = 35;

pub(crate) const fn semantic_profile_for_ir(ir_version: u32) -> ProfileId {
    match ir_version {
        LEGACY_IR_SCHEMA_VERSION => 10,
        PREVIOUS_IR_SCHEMA_VERSION => 11,
        BITFIELD_IR_SCHEMA_VERSION => 12,
        RETURN_IR_SCHEMA_VERSION => 13,
        VECTOR_IR_SCHEMA_VERSION => 14,
        WIDE_INTEGER_IR_SCHEMA_VERSION => 15,
        GO_CALL_IR_SCHEMA_VERSION => 16,
        PE_IMPORT_IR_SCHEMA_VERSION => 17,
        AARCH64_VECTOR_IR_SCHEMA_VERSION => 18,
        AARCH64_MULTI_VECTOR_IR_SCHEMA_VERSION => 19,
        PACKED_INTEGER_IR_SCHEMA_VERSION => 20,
        I386_IR_SCHEMA_VERSION => 21,
        I386_INTEGER_IR_SCHEMA_VERSION => 22,
        I386_GO_CALL_IR_SCHEMA_VERSION => 23,
        I386_SEGMENT_IR_SCHEMA_VERSION => 24,
        ARM32_IR_SCHEMA_VERSION => 25,
        ARM32_CONTROL_IR_SCHEMA_VERSION => 26,
        THUMB_IT_IR_SCHEMA_VERSION => 27,
        ARM32_TRANSFERS_IR_SCHEMA_VERSION => 28,
        ARM32_WIDE_IR_SCHEMA_VERSION => 29,
        ARM32_PARALLEL_IR_SCHEMA_VERSION => 30,
        AARCH64_SCALAR_FP_IR_SCHEMA_VERSION => 31,
        AARCH64_ROUNDING_IR_SCHEMA_VERSION => 32,
        AARCH64_ARITHMETIC_IR_SCHEMA_VERSION => 33,
        AARCH64_PACKED_FP_IR_SCHEMA_VERSION => 34,
        _ => SEMANTIC_PROFILE,
    }
}
const ANALYZER_VERSION: &str = identity_version!();
pub const MAX_DECOMPILATION_PAGE_LINES: usize = 128;
const MAX_CHUNK_BYTES: usize = 256 * 1024;
const MAX_MANIFEST_BYTES: usize = 2 * 1024 * 1024;
static PACK_MANIFESTS: semantic_pack::ManifestCache<Manifest> =
    semantic_pack::ManifestCache::new(MAX_MANIFEST_BYTES);
static LINE_CHUNKS: semantic_pack::ManifestCache<Vec<CachedLine>> =
    semantic_pack::ManifestCache::new(2 * 1024 * 1024);
const MAX_BLOB_BYTES: u64 = 256 * 1024 * 1024;
const MAX_GO_RECOVERY_DOCUMENT_BYTES: u64 = 256 * 1024;
const MAX_MACHO_CLEANUP_DOCUMENT_BYTES: u64 = 2 * 1024 * 1024;
pub const MAX_SEMANTIC_PAGE_BYTES: usize = 64 * 1024;
/// The write buffer of a document that is only digested.
const DIGEST_BUFFER_BYTES: usize = 8 * 1024;
pub const DEFAULT_SEMANTIC_PAGE_BYTES: usize = 16 * 1024;
// Part of the on-disk format, independent of the limit on caller requests.
const DOCUMENT_STORAGE_PAGE_BYTES: usize = 64 * 1024;
const LEGACY_DOCUMENT_CACHE_SIZE: usize = 16;
type DocumentPageDigests = Arc<[[u8; 32]]>;
static LEGACY_DOCUMENT_PAGES: Mutex<VecDeque<(String, u64, DocumentPageDigests)>> =
    Mutex::new(VecDeque::new());
const MAX_LINES: usize = 32_768;
/// The most bytes of callee answers one pack may store.
const MAX_CALLEE_LOG_BYTES: u64 = 4 * 1024 * 1024;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticBlob {
    /// Empty for a derived document: the manifest's `documents_sha256`
    /// covers it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sha256: String,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    page_hashes: Vec<String>,
    /// The document is not stored. A reader derives it again from the
    /// pinned graph under the manifest's profile and checks it against
    /// `sha256` and `bytes`. Only native profiles write this field, so the
    /// manifests of legacy profiles keep their bytes and IDs.
    #[serde(default, skip_serializing_if = "is_false")]
    derived: bool,
    #[serde(skip)]
    pack_offset: u64,
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// The sink of one pack payload: a pack file, or a batch container entry
/// that files each part under a column.
pub(crate) trait PackSink: Write {
    fn write_column(&mut self, column: u8, bytes: &[u8]) -> io::Result<()> {
        let _ = column;
        self.write_all(bytes)
    }

    fn write_owned_column(&mut self, column: u8, bytes: Vec<u8>) -> io::Result<()> {
        self.write_column(column, &bytes)
    }
}

impl<W: Write> PackSink for BufWriter<W> {}

impl PackSink for batch_pack::EntryEncoder {
    fn write_column(&mut self, column: u8, bytes: &[u8]) -> io::Result<()> {
        batch_pack::EntryEncoder::write_column(self, column, bytes)
    }

    fn write_owned_column(&mut self, column: u8, bytes: Vec<u8>) -> io::Result<()> {
        batch_pack::EntryEncoder::write_owned_column(self, column, bytes)
    }
}

impl<S: PackSink + ?Sized> PackSink for &mut S {
    fn write_column(&mut self, column: u8, bytes: &[u8]) -> io::Result<()> {
        (**self).write_column(column, bytes)
    }

    fn write_owned_column(&mut self, column: u8, bytes: Vec<u8>) -> io::Result<()> {
        (**self).write_owned_column(column, bytes)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct LineChunk {
    offset: usize,
    line_count: usize,
    blob: SemanticBlob,
}

struct CachedLine {
    source: SourceLine,
    encoded_bytes: OnceLock<usize>,
}

impl CachedLine {
    fn encoded_bytes(&self) -> Result<usize> {
        if let Some(&bytes) = self.encoded_bytes.get() {
            return Ok(bytes);
        }
        let mut counter = LimitedWriter::new(io::sink(), u64::MAX);
        serde_json::to_writer(&mut counter, &self.source)?;
        Ok(*self.encoded_bytes.get_or_init(|| counter.bytes as usize))
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    store_version: u32,
    analyzer_version: String,
    #[serde(default, with = "profile::id_serde")]
    semantic_profile: ProfileId,
    binary_id: String,
    address: u64,
    graph_artifact_id: String,
    schema_version: u32,
    ir_schema_version: u32,
    ssa_schema_version: u32,
    status: DecompilationStatus,
    ir_status: AnalysisStatus,
    ssa_status: SsaStatus,
    boundary_confidence: BoundaryConfidence,
    coverage: Coverage,
    line_count: usize,
    unknown_count: usize,
    omitted_unknowns: usize,
    /// The IR document. Absent under storage layout v140
    /// ([`IR_UNRECORDED_LAYOUT`]), which records none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ir: Option<SemanticBlob>,
    ssa: SemanticBlob,
    diagnostics: SemanticBlob,
    chunks: Vec<LineChunk>,
    // Blobs and fields of the native pipeline. All are optional and absent
    // from legacy manifests, whose bytes and artifact IDs do not change.
    // Present blobs follow the line chunks in the pack, in this order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hir: Option<SemanticBlob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origins: Option<SemanticBlob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    types: Option<SemanticBlob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    names: Option<SemanticBlob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summary: Option<SemanticBlob>,
    /// Content-addressed inputs outside the function, by role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dependencies: Option<std::collections::BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    confidence: Option<ConfidenceSummary>,
    /// The SHA-256 of the derived documents' bytes, concatenated in slot
    /// order (IR, `ssa` slot, HIR). Their blobs record only their sizes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    documents_sha256: Option<String>,
    /// How the line chunks are encoded: absent for JSON arrays of lines,
    /// 1 for the compact encoding of `line_codec`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    line_encoding: Option<u32>,
    /// Independently authenticated from the ordinary function documents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    go_recovery: Option<SemanticBlob>,
    /// Independently authenticated machine effects of detached Mach-O cleanup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    macho_cleanup: Option<SemanticBlob>,
    /// The names and prototypes the pipeline run received from its callee
    /// source, in the encoding of [`CalleeLog`], stored after every other
    /// blob. Derived documents are derived with these answers, so they need
    /// nothing outside the pinned graph and this pack. `documents_sha256`
    /// covers these bytes, then the derived documents; the blob records its
    /// size only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    callees: Option<SemanticBlob>,
    /// The types known prototypes gave (`decompile::library_types`), with
    /// their sources. Absent from profiles without library types, whose
    /// manifests keep their bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    library_types: Option<crate::decompile::library_types::LibraryTypes>,
    /// The storage layout of the pack, when it is not the one every earlier
    /// manifest has: [`IR_UNRECORDED_LAYOUT`] records no IR document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    layout: Option<u32>,
}

/// Storage layout v140: sweep output of a plan made under the
/// current-signature-reads key (`SemanticProfile::has_current_signature_reads`,
/// new plans from 0.2.2) records no IR document, neither its bytes nor its
/// size nor its share of `documents_sha256`. Serializing the IR as JSON only
/// to digest it took about 4% of a sweep. The IR of such an artifact is
/// derived on request from the same run that derives its recorded documents,
/// and served once those verify (see [`derive_document`]). Every earlier
/// manifest keeps its IR document, its bytes and its artifact ID.
const IR_UNRECORDED_LAYOUT: u32 = 140;

/// Whether sweep output of `semantic_profile` records its IR document (see
/// [`IR_UNRECORDED_LAYOUT`]).
fn records_ir(semantic_profile: ProfileId) -> bool {
    !profile::profile(semantic_profile).is_some_and(|profile| profile.has_current_signature_reads())
}

/// What a manifest records about the document in its `ssa` slot.
struct SsaHeader {
    entry: u64,
    source_schema_version: u32,
    schema_version: u32,
    status: SsaStatus,
}

#[derive(Debug, Clone, Serialize)]
pub struct SavedDecompilation {
    pub binary_id: String,
    pub address: u64,
    pub artifact_id: String,
    pub graph_artifact_id: String,
    pub store_version: u32,
    pub analyzer_version: String,
    pub schema_version: u32,
    pub ir_schema_version: u32,
    pub ssa_schema_version: u32,
    pub status: DecompilationStatus,
    pub ir_status: AnalysisStatus,
    pub ssa_status: SsaStatus,
    pub boundary_confidence: BoundaryConfidence,
    pub coverage: Coverage,
    pub line_count: usize,
    pub unknown_count: usize,
    pub omitted_unknowns: usize,
    /// What the output assumes: the second status axis of the native
    /// pipeline. Absent from legacy artifacts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<ConfidenceSummary>,
    /// Whether this artifact records a separate Go panic recovery document.
    #[serde(skip_serializing_if = "is_false")]
    pub go_recovery_available: bool,
    /// Whether this artifact records a separate Mach-O cleanup document.
    #[serde(skip_serializing_if = "is_false")]
    pub macho_cleanup_available: bool,
    /// Each printed library type and its source (`library_types`); all of
    /// them are inferred.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library_types: Option<crate::decompile::library_types::LibraryTypes>,
}

#[derive(Debug, Serialize)]
pub struct DecompilationPage {
    #[serde(flatten)]
    pub artifact: SavedDecompilation,
    pub offset: usize,
    pub lines: Vec<SourceLine>,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct DiagnosticPage {
    pub binary_id: String,
    pub address: u64,
    pub artifact_id: String,
    pub offset: usize,
    pub unknown_count: usize,
    pub omitted_unknowns: usize,
    pub unknowns: Vec<Unknown>,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticDocument {
    Ir,
    Ssa,
    /// HIR after the native pipeline's passes, when the artifact has one.
    Hir,
    /// IR and SSA for the authenticated detached Go recovery epilogue.
    GoRecovery,
    /// Machine effects of detached cleanup paths from a Mach-O exception table.
    MachoCleanup,
}

impl std::str::FromStr for SemanticDocument {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "ir" => Ok(Self::Ir),
            "ssa" => Ok(Self::Ssa),
            "hir" => Ok(Self::Hir),
            "go_recovery" => Ok(Self::GoRecovery),
            "macho_cleanup" => Ok(Self::MachoCleanup),
            _ => Err("document must be ir, ssa, hir, go_recovery or macho_cleanup"),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct SemanticDocumentPage {
    pub binary_id: String,
    pub address: u64,
    pub artifact_id: String,
    pub document: SemanticDocument,
    /// The document's schema; for the HIR document, the semantic profile id
    /// (`ProfileId`), written as `profile::id_serde` writes every persisted
    /// id: a schema, and an id below 2^64, as the number a `u64` wrote.
    #[serde(with = "profile::id_serde")]
    pub schema_version: u128,
    pub document_sha256: String,
    pub document_bytes: u64,
    pub offset: u64,
    pub page_bytes: usize,
    pub data_base64: String,
    pub next_offset: Option<u64>,
}

impl Manifest {
    /// The blobs the pack stores, in pack order. Derived documents are not
    /// stored.
    fn blobs(&self) -> impl Iterator<Item = &SemanticBlob> {
        self.ir
            .iter()
            .chain([&self.ssa, &self.diagnostics])
            .chain(self.chunks.iter().map(|chunk| &chunk.blob))
            .chain(self.optional_blobs())
            .filter(|blob| !blob.derived)
            .chain(&self.callees)
    }

    /// The stored blobs that carry their own digest: all but the callee
    /// answers, which `documents_sha256` covers.
    fn hashed_blobs(&self) -> impl Iterator<Item = &SemanticBlob> {
        self.blobs().filter(|blob| !blob.sha256.is_empty())
    }

    /// The derived documents with their kind, in slot order: the order of
    /// the bytes `documents_sha256` covers.
    fn derived_documents(&self) -> impl Iterator<Item = (SemanticDocument, &SemanticBlob)> {
        [
            (SemanticDocument::Ir, self.ir.as_ref()),
            (SemanticDocument::Ssa, Some(&self.ssa)),
            (SemanticDocument::Hir, self.hir.as_ref()),
        ]
        .into_iter()
        .filter_map(|(kind, blob)| blob.filter(|blob| blob.derived).map(|blob| (kind, blob)))
    }

    fn optional_blobs(&self) -> impl Iterator<Item = &SemanticBlob> {
        [
            &self.hir,
            &self.origins,
            &self.types,
            &self.names,
            &self.summary,
            &self.go_recovery,
            &self.macho_cleanup,
        ]
        .into_iter()
        .flatten()
    }

    fn index_pack(&mut self, payload_bytes: u64) -> Result<()> {
        let mut offset = 0u64;
        for blob in self
            .ir
            .iter_mut()
            .chain([&mut self.ssa, &mut self.diagnostics])
            .chain(self.chunks.iter_mut().map(|chunk| &mut chunk.blob))
            .chain(
                [
                    &mut self.hir,
                    &mut self.origins,
                    &mut self.types,
                    &mut self.names,
                    &mut self.summary,
                    &mut self.go_recovery,
                    &mut self.macho_cleanup,
                ]
                .into_iter()
                .flatten(),
            )
            .filter(|blob| !blob.derived)
            .chain(&mut self.callees)
        {
            blob.pack_offset = offset;
            offset = offset
                .checked_add(blob.bytes)
                .context("semantic pack range overflow")?;
        }
        ensure!(
            offset == payload_bytes,
            "semantic pack payload size does not match the manifest"
        );
        Ok(())
    }

    fn matches_profile(&self, profile: &SemanticProfile) -> bool {
        let schemas = (self.ssa_schema_version, self.schema_version);
        supports_schema(profile.ir_schema)
            && profile.valid_ldg_profile()
            && self.analyzer_version == ANALYZER_VERSION
            && self.semantic_profile == profile.id
            && self.ir_schema_version == profile.document_ir_schema()
            // A native profile's names and prototypes of callees come from
            // the name rules the digest names.
            && (profile.is_legacy()
                || self
                    .dependencies
                    .as_ref()
                    .and_then(|dependencies| dependencies.get(CALLEE_SOURCES))
                    .map(String::as_str)
                    == Some(crate::decompile::callees::source_digest_for_profile(profile.id)))
            && (schemas == (profile.ssa_schema, profile.decompilation_schema)
                // A native profile's resource fallback is the legacy SSA
                // and renderer under the native profile's identifier.
                || (!profile.is_legacy()
                    && schemas == (SSA_SCHEMA_VERSION, if profile.has_call_site_evidence() {
                        profile::CALL_SITE_DECOMPILATION_SCHEMA_VERSION
                    } else {
                        DECOMPILATION_SCHEMA_VERSION
                    })))
    }

    fn summary(&self, artifact_id: &str) -> SavedDecompilation {
        SavedDecompilation {
            binary_id: self.binary_id.clone(),
            address: self.address,
            artifact_id: artifact_id.to_owned(),
            graph_artifact_id: self.graph_artifact_id.clone(),
            store_version: self.store_version,
            analyzer_version: self.analyzer_version.clone(),
            schema_version: self.schema_version,
            ir_schema_version: self.ir_schema_version,
            ssa_schema_version: self.ssa_schema_version,
            status: self.status,
            ir_status: self.ir_status,
            ssa_status: self.ssa_status,
            boundary_confidence: self.boundary_confidence,
            coverage: self.coverage.clone(),
            line_count: self.line_count,
            unknown_count: self.unknown_count,
            omitted_unknowns: self.omitted_unknowns,
            confidence: self.confidence.clone(),
            go_recovery_available: self.go_recovery.is_some(),
            macho_cleanup_available: self.macho_cleanup.is_some(),
            library_types: self.library_types.clone(),
        }
    }
}

pub fn save_decompilation(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    ir: &FunctionIr,
    ssa: &FunctionSsa,
    decomp: &Decompilation,
) -> Result<SavedDecompilation> {
    let published = stage_decompilation(root, binary_id, graph_artifact_id, ir, ssa, decomp)?
        .publish_pack(root)?;
    sync_directory(&published.directory)?;
    published.finish()
}

pub(crate) struct StagedDecompilation {
    temporary: TempFile,
    publication: PublishedDecompilation,
}

pub(crate) struct PublishedDecompilation {
    directory: PathBuf,
    artifact_id: String,
    manifest_digest: sha2::digest::Output<Sha256>,
    manifest: Manifest,
}

impl StagedDecompilation {
    pub(crate) fn publish_pack(self, root: &Path) -> Result<PublishedDecompilation> {
        let Self {
            temporary,
            publication,
        } = self;
        let destination = pack_path(&publication.directory, &publication.artifact_id);
        match io_stats::timed(Op::Link, || fs::hard_link(&temporary.0, &destination)) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                let intact = || -> Result<()> {
                    let (mut storage, existing) = read_manifest(
                        root,
                        &publication.manifest.binary_id,
                        publication.manifest.address,
                        &publication.artifact_id,
                    )?;
                    verify_blobs(&mut storage, &existing)
                };
                match intact() {
                    Ok(()) => {}
                    Err(error) if is_transient(&error) => return Err(error),
                    // The pack at this ID is damaged. The staged pack has the
                    // same ID and was written from the result: it replaces it.
                    Err(damage) => {
                        let replacement = temporary_path(&publication.directory)?;
                        fs::hard_link(&temporary.0, &replacement)?;
                        let replacement = TempFile(replacement);
                        batch_pack::replace_busy(
                            || fs::rename(&replacement.0, &destination),
                            || intact().is_ok(),
                            batch_pack::REPLACE_BUSY_ATTEMPTS,
                            batch_pack::REPLACE_BUSY_PAUSE,
                        )
                        .map_err(anyhow::Error::from)
                        .with_context(|| {
                            format!(
                                "replacing the damaged pack {} ({damage:#})",
                                destination.display()
                            )
                        })?;
                        record_repair(
                            &destination,
                            Some(&publication.artifact_id),
                            format!("replaced a damaged pack: {damage:#}"),
                        );
                    }
                }
            }
            Err(error) => {
                return Err(error).with_context(|| format!("publishing {}", destination.display()));
            }
        }
        #[cfg(windows)]
        {
            let file = File::open(&destination)?;
            crate::windows_path_trust::windows_profile::verify_private_file(&file)?;
        }
        Ok(publication)
    }
}

impl PublishedDecompilation {
    /// Complete publication after syncing the function directory.
    pub(crate) fn finish(self) -> Result<SavedDecompilation> {
        let profile = manifest_profile(&self.manifest);
        if self.manifest.matches_profile(profile) {
            // The lookup hint can be rebuilt if its name is lost in a system crash.
            let path = cache_path(&self.directory, &self.manifest.graph_artifact_id, profile);
            publish_cache_entry(&self.directory, &path, &self.manifest_digest)?;
        }
        Ok(self.manifest.summary(&self.artifact_id))
    }
}

/// The profile a manifest claims. A legacy manifest is matched through its
/// IR schema, exactly as before the profile table existed.
fn manifest_profile(manifest: &Manifest) -> &'static SemanticProfile {
    match profile::profile(manifest.semantic_profile) {
        Some(profile) if !profile.is_legacy() => profile,
        _ => profile::legacy_for_ir(manifest.ir_schema_version),
    }
}

/// Save the semantic artifacts of one pipeline run.
pub fn save_output(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
) -> Result<SavedDecompilation> {
    if let (true, SsaDocument::Legacy(ssa)) = (output.profile.is_legacy(), &output.ssa) {
        validate_ldg_output(output)?;
        ensure!(
            output.go_recovery.is_none(),
            "Go recovery document does not match the semantic profile"
        );
        ensure!(
            output.macho_cleanup.is_none(),
            "Mach-O cleanup document does not match the semantic profile"
        );
        return save_decompilation(
            root,
            binary_id,
            graph_artifact_id,
            &output.ir,
            ssa,
            &output.decompilation,
        );
    }
    let published = stage_output(root, binary_id, graph_artifact_id, output)?.publish_pack(root)?;
    sync_directory(&published.directory)?;
    published.finish()
}

/// Save the semantic artifacts of one pipeline run of a sweep: a native
/// profile records the IR, SSA-slot, and HIR documents by digest only and
/// stores its lines in the compact encoding (see [`derives_documents`]).
pub(crate) fn save_output_for_sweep(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
    callees: Option<&CalleeLog>,
) -> Result<SavedDecompilation> {
    if output.profile.is_legacy() {
        return save_output(root, binary_id, graph_artifact_id, output);
    }
    let published = stage_output_for_sweep(root, binary_id, graph_artifact_id, output, callees)?
        .publish_pack(root)?;
    sync_directory(&published.directory)?;
    published.finish()
}

/// Stage the semantic artifacts of one pipeline run without publishing them.
pub(crate) fn stage_output(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
) -> Result<StagedDecompilation> {
    stage_output_as(root, binary_id, graph_artifact_id, output, false, None)
}

/// [`stage_output`] for a sweep, as [`save_output_for_sweep`] stores it.
/// `callees` holds the answers the pipeline run received from its callee
/// source; a native profile stores them so that its documents are derived
/// from the pinned graph alone.
pub(crate) fn stage_output_for_sweep(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
    callees: Option<&CalleeLog>,
) -> Result<StagedDecompilation> {
    stage_output_as(root, binary_id, graph_artifact_id, output, true, callees)
}

fn stage_output_as(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
    sweep: bool,
    callees: Option<&CalleeLog>,
) -> Result<StagedDecompilation> {
    validate_ldg_output(output)?;
    if let (true, SsaDocument::Legacy(ssa)) = (output.profile.is_legacy(), &output.ssa) {
        ensure!(
            output.macho_cleanup.is_none(),
            "Mach-O cleanup document does not match the semantic profile"
        );
        return stage_decompilation(
            root,
            binary_id,
            graph_artifact_id,
            &output.ir,
            ssa,
            &output.decompilation,
        );
    }
    with_output_parts(output, sweep, callees, |parts| match parts {
        OutputParts::Legacy(parts) => stage_parts(root, binary_id, graph_artifact_id, parts),
        OutputParts::Provenance(parts) => stage_parts(root, binary_id, graph_artifact_id, parts),
        OutputParts::Pruned(parts) => stage_parts(root, binary_id, graph_artifact_id, parts),
    })
}

/// The documents a pipeline run stores, by the kind of its `ssa` slot.
enum OutputParts<'p, 'a> {
    Legacy(&'p SemanticParts<'a, FunctionSsa>),
    /// A profile that runs the emitter stores the provenance document in
    /// place of the SSA values, which the pinned graph reproduces.
    Provenance(&'p SemanticParts<'a, Option<Box<crate::decompile::provenance::Provenance>>>),
    Pruned(&'p SemanticParts<'a, crate::decompile::pipeline::PrunedSsa>),
}

/// `sweep` selects the storage of sweep output: a native profile then
/// derives its documents (see [`derives_documents`]).
fn with_output_parts<T>(
    output: &Output,
    sweep: bool,
    callees: Option<&CalleeLog>,
    f: impl FnOnce(OutputParts<'_, '_>) -> T,
) -> T {
    let header = SsaHeader {
        entry: output.ssa.entry(),
        source_schema_version: output.ssa.source_schema_version(),
        schema_version: output.ssa.schema_version(),
        status: output.ssa.status(),
    };
    let (ir, decomp, hir) = (&output.ir, &output.decompilation, output.hir.as_ref());
    let semantic_profile = output.profile.id;
    let go_recovery = output.go_recovery.as_deref();
    let macho_cleanup = output.macho_cleanup.as_deref();
    let derive = sweep && derives_documents(semantic_profile);
    match &output.ssa {
        SsaDocument::Legacy(ssa) => f(OutputParts::Legacy(&SemanticParts {
            semantic_profile: if output.profile.is_legacy() {
                semantic_profile_for_ir(ir.schema_version)
            } else {
                semantic_profile
            },
            ir,
            ssa_document: ssa,
            ssa: header,
            decomp,
            hir: if output.profile.is_legacy() {
                None
            } else {
                hir
            },
            go_recovery,
            macho_cleanup,
            derive: derive && !output.profile.is_legacy(),
            callees,
        })),
        SsaDocument::Pruned(_) if output.provenance.is_some() => {
            f(OutputParts::Provenance(&SemanticParts {
                semantic_profile,
                ir,
                ssa_document: &output.provenance,
                ssa: header,
                decomp,
                hir,
                go_recovery,
                macho_cleanup,
                derive,
                callees,
            }))
        }
        SsaDocument::Pruned(ssa) => f(OutputParts::Pruned(&SemanticParts {
            semantic_profile,
            ir,
            ssa_document: ssa.as_ref(),
            ssa: header,
            decomp,
            hir,
            go_recovery,
            macho_cleanup,
            derive,
            callees,
        })),
    }
}

pub(crate) fn stage_decompilation(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    ir: &FunctionIr,
    ssa: &FunctionSsa,
    decomp: &Decompilation,
) -> Result<StagedDecompilation> {
    let header = SsaHeader {
        entry: ssa.entry,
        source_schema_version: ssa.source_schema_version,
        schema_version: ssa.schema_version,
        status: ssa.status,
    };
    let parts = SemanticParts {
        semantic_profile: semantic_profile_for_ir(ir.schema_version),
        ir,
        ssa_document: ssa,
        ssa: header,
        decomp,
        hir: None,
        go_recovery: None,
        macho_cleanup: None,
        derive: false,
        callees: None,
    };
    stage_parts(root, binary_id, graph_artifact_id, &parts)
}

/// The documents of one semantic pack. `ssa_document` fills the manifest's
/// `ssa` slot. Stored HIR and detached semantic documents follow the line chunks.
pub(crate) struct SemanticParts<'a, S: Serialize + ?Sized> {
    semantic_profile: ProfileId,
    ir: &'a FunctionIr,
    ssa_document: &'a S,
    ssa: SsaHeader,
    decomp: &'a Decompilation,
    hir: Option<&'a hir::Function>,
    go_recovery: Option<&'a go_recovery::GoRecoveryDocument>,
    macho_cleanup: Option<&'a macho_cleanup::MachoCleanupDocument>,
    /// Record the IR, SSA-slot, and HIR documents by digest and size only and
    /// store the lines in the compact encoding. Set for the native profiles
    /// of sweep output; artifacts saved one at a time store everything.
    derive: bool,
    /// The callee answers of the run, stored with derived documents.
    callees: Option<&'a CalleeLog>,
}

/// Write one semantic pack file.
fn stage_parts<S: Serialize + ?Sized>(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    parts: &SemanticParts<'_, S>,
) -> Result<StagedDecompilation> {
    validate_semantic_inputs(graph_artifact_id, parts)?;
    let directory = function_dir(root, binary_id, parts.decomp.entry)?;
    // Not through a link planted in place of `functions` or of this
    // function's directory in a received store.
    io_stats::timed(Op::Mkdir, || {
        crate::store::ensure_store_directory(root, &directory)
    })?;
    let (temporary, file) = temporary_file(&directory)?;
    let mut pack = BufWriter::with_capacity(MAX_SEMANTIC_PAGE_BYTES, file);
    let encoded = encode_decompilation(&mut pack, binary_id, graph_artifact_id, parts)?;
    // This process rendered the artifact, so its ID authenticates the pack.
    crate::store::trust::attest(&encoded.artifact_id);
    semantic_pack::append_manifest(&mut pack, encoded.payload_bytes, &encoded.manifest_bytes)?;
    let file = pack.into_inner().map_err(|error| error.into_error())?;
    io_stats::timed(Op::FileSync, || file.sync_all())?;
    drop(file);
    Ok(StagedDecompilation {
        temporary,
        publication: PublishedDecompilation {
            directory,
            artifact_id: encoded.artifact_id,
            manifest_digest: encoded.manifest_digest,
            manifest: encoded.manifest,
        },
    })
}

/// Encode the semantic artifacts of one pipeline run of a sweep for a batch
/// container. The bytes, and so the artifact ID, are those
/// [`stage_output_for_sweep`] writes.
#[cfg(test)]
pub(crate) fn stage_output_batch(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
    callees: Option<&CalleeLog>,
) -> Result<(SavedDecompilation, Option<batch_pack::Staged>)> {
    stage_output_in_batch(root, binary_id, graph_artifact_id, output, callees, true)
}

pub(crate) fn stage_output_in_batch(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
    callees: Option<&CalleeLog>,
    check_published: bool,
) -> Result<(SavedDecompilation, Option<batch_pack::Staged>)> {
    validate_ldg_output(output)?;
    with_output_parts(output, true, callees, |parts| match parts {
        OutputParts::Legacy(parts) => {
            stage_parts_batch(root, binary_id, graph_artifact_id, parts, check_published)
        }
        OutputParts::Provenance(parts) => {
            stage_parts_batch(root, binary_id, graph_artifact_id, parts, check_published)
        }
        OutputParts::Pruned(parts) => {
            stage_parts_batch(root, binary_id, graph_artifact_id, parts, check_published)
        }
    })
}

fn stage_parts_batch<S: Serialize + ?Sized>(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    parts: &SemanticParts<'_, S>,
    check_published: bool,
) -> Result<(SavedDecompilation, Option<batch_pack::Staged>)> {
    validate_semantic_inputs(graph_artifact_id, parts)?;
    let entry = parts.decomp.entry;
    let directory = check_published
        .then(|| function_dir(root, binary_id, entry))
        .transpose()?;
    let mut encoder = batch_pack::EntryEncoder::new();
    let mut encoded = encode_decompilation(&mut encoder, binary_id, graph_artifact_id, parts)?;
    crate::store::trust::attest(&encoded.artifact_id);
    // The manifest is encoded and not read again: its library types move
    // to the summary instead of being copied.
    let library_types = encoded.manifest.library_types.take();
    let mut summary = encoded.manifest.summary(&encoded.artifact_id);
    summary.library_types = library_types;
    // An artifact file with this ID is read before any container. Publish
    // nothing that a damaged file would shadow.
    if let Some(directory) = directory
        && let Some((mut storage, existing)) =
            read_function_dir_manifest(root, &directory, binary_id, entry, &encoded.artifact_id)?
    {
        verify_blobs(&mut storage, &existing)?;
        return Ok((summary, None));
    }
    let staged = encoder.finish_hashed(
        entry,
        batch_pack::Kind::Semantic,
        encoded.manifest_bytes,
        encoded.manifest_digest.into(),
    )?;
    Ok((summary, Some(staged)))
}

/// Old sweeps could derive documents by reopening the image. The ELF i386
/// incoming-word layer always records answers, including an empty log for
/// a negative result. Never substitute current image metadata for that log.
fn require_recorded_answers(profile: ProfileId, derived: bool, recorded: bool) -> Result<()> {
    ensure!(
        !derived
            || recorded
            || !profile::profile(profile).is_some_and(|p| p.has_elf_i386_stack_words()),
        "derived ELF i386 stack documents require recorded callee answers"
    );
    // Unlike old sweeps, a new fileset tag overlay is never reconstructed
    // with current names from a reopened image, even for an empty log.
    ensure!(
        !derived || recorded || !profile::fileset_ldg_overlay(profile),
        "derived fileset allocation-tag documents require recorded callee answers"
    );
    Ok(())
}

// Older profiles cannot supply an IR document for this tag overlay.
// The profile still holds the historical per-instruction lift policy.
fn require_fileset_ldg_schema(id: ProfileId, ir_schema: u32) -> Result<()> {
    ensure!(
        !profile::fileset_ldg_overlay(id)
            || ir_schema == crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION,
        "a fileset allocation-tag overlay requires an IR 60 document"
    );
    Ok(())
}

/// The public Output may have been edited. Validate before staging a
/// standalone or batched pack, without reopening a graph which the same
/// batch may still be staging.
fn validate_ldg_output(output: &Output) -> Result<()> {
    ensure!(output.profile.valid_ldg_profile(), "invalid LDG profile");
    if !profile::fileset_ldg_overlay(output.profile.id) {
        return Ok(());
    }
    let mut found = false;
    for insn in output
        .ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
    {
        if insn
            .effects
            .iter()
            .any(|e| matches!(e, crate::ir::Effect::Aarch64LoadTag { .. }))
        {
            ensure!(
                crate::ir::aarch64_ldg_partial(insn),
                "invalid allocation-tag effect"
            );
            found = true;
        }
    }
    ensure!(
        found,
        "fileset allocation-tag overlay has no matching effect"
    );
    Ok(())
}

fn validate_semantic_inputs<S: Serialize + ?Sized>(
    graph_artifact_id: &str,
    parts: &SemanticParts<'_, S>,
) -> Result<()> {
    let SemanticParts {
        ir, ssa, decomp, ..
    } = parts;
    validate_digest(graph_artifact_id)?;
    require_fileset_ldg_schema(parts.semantic_profile, ir.schema_version)?;
    require_recorded_answers(
        parts.semantic_profile,
        parts.derive,
        parts.callees.is_some(),
    )?;
    ensure!(
        ir.entry == ssa.entry
            && ir.entry == decomp.entry
            && decomp.ir_schema_version == ir.schema_version
            && ssa.source_schema_version == ir.schema_version
            && decomp.ssa_schema_version == ssa.schema_version,
        "semantic artifact inputs describe different functions or schema versions"
    );
    if let Some(document) = parts.go_recovery {
        ensure!(
            profile::has_go_recovery_profile(parts.semantic_profile)
                && document.owner_entry == ir.entry
                && document.schema_version == go_recovery::SCHEMA_VERSION
                && document.status == AnalysisStatus::Partial,
            "Go recovery document does not match the function or semantic profile"
        );
    }
    if let Some(document) = parts.macho_cleanup {
        ensure!(
            profile::macho_cleanup_schema(parts.semantic_profile) == Some(document.schema_version)
                && document.owner_entry == ir.entry
                && document.status == AnalysisStatus::Partial,
            "Mach-O cleanup document does not match the function or semantic profile"
        );
    }
    ensure!(
        decomp.lines.len() <= MAX_LINES,
        "pseudocode exceeds the storage limit of {MAX_LINES} lines"
    );
    Ok(())
}

struct EncodedDecompilation {
    manifest: Manifest,
    manifest_bytes: Vec<u8>,
    manifest_digest: sha2::digest::Output<Sha256>,
    artifact_id: String,
    payload_bytes: u64,
}

/// True when sweep output of a profile stores what an agent reads and
/// derives the rest: the IR, SSA-slot, and HIR documents are recorded by
/// digest only and the line chunks use the compact encoding. Every native
/// profile does; no legacy profile does, so legacy artifacts keep their
/// bytes and IDs.
fn derives_documents(semantic_profile: ProfileId) -> bool {
    profile::profile(semantic_profile).is_some_and(|profile| !profile.is_legacy())
}

/// Write the semantic blobs to `pack` and build the manifest that indexes them.
fn encode_decompilation<S: Serialize + ?Sized>(
    mut pack: &mut impl PackSink,
    binary_id: &str,
    graph_artifact_id: &str,
    parts: &SemanticParts<'_, S>,
) -> Result<EncodedDecompilation> {
    let SemanticParts {
        semantic_profile,
        ir,
        ssa_document,
        ssa,
        decomp,
        hir,
        go_recovery,
        macho_cleanup,
        derive,
        callees,
    } = parts;
    let semantic_profile = *semantic_profile;
    let derive = *derive;
    // One digest covers the callee answers the run received and the
    // derived documents, in slot order.
    let mut documents = derive.then(DerivedDocuments::new);
    let callee_bytes = match (callees, &mut documents) {
        (Some(callees), Some(documents)) => {
            let bytes = callees.encode(decomp.entry)?;
            documents.add_callees(&bytes);
            Some(bytes)
        }
        _ => None,
    };
    let ir_recorded = !derive || records_ir(semantic_profile);
    let (ir_blob, ssa_blob) = if let Some(documents) = &mut documents {
        let ir_blob = if ir_recorded {
            Some(documents.write(ir)?)
        } else {
            None
        };
        (ir_blob, documents.write(ssa_document)?)
    } else {
        (
            Some(write_json_blob(&mut pack, ir)?),
            write_json_blob(&mut pack, ssa_document)?,
        )
    };
    let diagnostics = encode_json_blob(&mut pack, &decomp.unknowns, MAX_CHUNK_BYTES as u64, false)?;
    let mut chunks = Vec::new();
    if derive && compact_chunks_are_line_limited(&decomp.lines) {
        // No chunk can reach the byte limit, so the sizing pass below would
        // cut only at the line limit: the same chunks, without its JSON.
        for (index, lines) in decomp
            .lines
            .chunks(MAX_DECOMPILATION_PAGE_LINES)
            .enumerate()
        {
            save_compact_chunk(
                &mut pack,
                lines,
                &mut chunks,
                index * MAX_DECOMPILATION_PAGE_LINES,
            )?;
        }
    } else {
        // The JSON chunk of the legacy encoding; the compact encoding stores
        // the lines themselves and only measures their JSON.
        let mut encoded = Vec::new();
        let mut encoded_len = 0;
        let mut line_bytes = Vec::new();
        let mut offset = 0;
        let mut line_count = 0;
        // Chunks are cut by the size of their JSON lines in either encoding, so
        // a page served from any chunk fits the page byte limit.
        let mut save = |pack: &mut _, encoded: &mut Vec<u8>, offset, line_count| {
            if derive {
                save_compact_chunk(
                    pack,
                    &decomp.lines[offset..offset + line_count],
                    &mut chunks,
                    offset,
                )
            } else {
                save_chunk(pack, encoded, &mut chunks, offset, line_count)
            }
        };
        for line in &decomp.lines {
            let line_len = if derive {
                let mut counter = LimitedWriter::new(io::sink(), (MAX_CHUNK_BYTES - 2) as u64);
                serde_json::to_writer(&mut counter, line)
                    .context("encoding pseudocode line within storage limit")?;
                counter.bytes as usize
            } else {
                line_bytes.clear();
                serde_json::to_writer(
                    LimitedWriter::new(&mut line_bytes, (MAX_CHUNK_BYTES - 2) as u64),
                    line,
                )
                .context("encoding pseudocode line within storage limit")?;
                line_bytes.len()
            };
            if encoded_len + line_len + 2 > MAX_CHUNK_BYTES
                || line_count == MAX_DECOMPILATION_PAGE_LINES
            {
                save(&mut pack, &mut encoded, offset, line_count)?;
                offset += line_count;
                line_count = 0;
                encoded_len = 0;
            }
            encoded_len += 1 + line_len;
            if !derive {
                encoded.push(if line_count == 0 { b'[' } else { b',' });
                encoded.extend_from_slice(&line_bytes);
            }
            line_count += 1;
        }
        if line_count > 0 {
            save(&mut pack, &mut encoded, offset, line_count)?;
        }
    }
    let hir_blob = match (hir, &mut documents) {
        (Some(hir), Some(documents)) => Some(documents.write(hir)?),
        (Some(hir), None) => Some(write_json_blob(&mut pack, hir)?),
        (None, _) => None,
    };
    let go_recovery_blob = go_recovery
        .map(|document| encode_json_blob(&mut pack, document, MAX_GO_RECOVERY_DOCUMENT_BYTES, true))
        .transpose()
        .context("storing the bounded Go recovery document")?;
    let macho_cleanup_blob = macho_cleanup
        .map(|document| {
            encode_json_blob(&mut pack, document, MAX_MACHO_CLEANUP_DOCUMENT_BYTES, true)
        })
        .transpose()
        .context("storing the bounded Mach-O cleanup document")?;
    let callees_blob = match callee_bytes {
        Some(bytes) => {
            let length = bytes.len() as u64;
            pack.write_owned_column(batch_pack::COLUMN_EXTRA, bytes)?;
            Some(SemanticBlob {
                sha256: String::new(),
                bytes: length,
                page_hashes: Vec::new(),
                derived: false,
                pack_offset: 0,
            })
        }
        None => None,
    };
    let documents_sha256 = documents.map(DerivedDocuments::finish);
    let manifest = Manifest {
        store_version: STORE_VERSION,
        analyzer_version: ANALYZER_VERSION.to_owned(),
        semantic_profile,
        binary_id: binary_id.to_owned(),
        address: decomp.entry,
        graph_artifact_id: graph_artifact_id.to_owned(),
        schema_version: decomp.schema_version,
        ir_schema_version: ir.schema_version,
        ssa_schema_version: ssa.schema_version,
        status: decomp.status,
        ir_status: ir.status,
        ssa_status: ssa.status,
        boundary_confidence: decomp.boundary_confidence,
        coverage: decomp.coverage.clone(),
        line_count: decomp.lines.len(),
        unknown_count: decomp.unknowns.len(),
        omitted_unknowns: decomp.omitted_unknowns,
        ir: ir_blob,
        ssa: ssa_blob,
        diagnostics,
        chunks,
        hir: hir_blob,
        origins: None,
        types: None,
        names: None,
        summary: None,
        dependencies: native_dependencies(semantic_profile),
        confidence: decomp.confidence.clone(),
        documents_sha256,
        line_encoding: derive.then_some(line_codec::LINE_ENCODING),
        go_recovery: go_recovery_blob,
        macho_cleanup: macho_cleanup_blob,
        callees: callees_blob,
        library_types: decomp.library_types.clone(),
        layout: (!ir_recorded).then_some(IR_UNRECORDED_LAYOUT),
    };
    let mut manifest_bytes = Vec::new();
    serde_json::to_writer(
        LimitedWriter::new(&mut manifest_bytes, MAX_MANIFEST_BYTES as u64),
        &manifest,
    )?;
    let manifest_digest = Sha256::digest(&manifest_bytes);
    let artifact_id = format!("{manifest_digest:x}");
    let payload_bytes = manifest.blobs().map(|blob| blob.bytes).sum();
    Ok(EncodedDecompilation {
        manifest,
        manifest_bytes,
        manifest_digest,
        artifact_id,
        payload_bytes,
    })
}

/// Open the semantic result the legacy profile of the current IR schema
/// indexed for a pinned graph. A damaged cache entry is reported as an
/// error. New artifacts are generated under `profile::current()`: look
/// those up with `cached_decompilation_for_profile`.
pub fn cached_decompilation(
    root: &Path,
    binary_id: &str,
    address: u64,
    graph_artifact_id: &str,
) -> Result<Option<SavedDecompilation>> {
    cached_decompilation_for_schema(
        root,
        binary_id,
        address,
        graph_artifact_id,
        IR_SCHEMA_VERSION,
    )
}

pub(crate) fn cached_decompilation_for_schema(
    root: &Path,
    binary_id: &str,
    address: u64,
    graph_artifact_id: &str,
    ir_version: u32,
) -> Result<Option<SavedDecompilation>> {
    cached_decompilation_for_profile(
        root,
        binary_id,
        address,
        graph_artifact_id,
        profile::legacy_for_ir(ir_version),
    )
}

/// Open the semantic result a profile indexed for a pinned graph.
pub fn cached_decompilation_for_profile(
    root: &Path,
    binary_id: &str,
    address: u64,
    graph_artifact_id: &str,
    profile: &SemanticProfile,
) -> Result<Option<SavedDecompilation>> {
    validate_digest(graph_artifact_id)?;
    // Reject the caller's profile before a lookup could mistake a good
    // cache hint for a damaged one.
    if !profile.valid_ldg_profile() {
        return Ok(None);
    }
    let directory = function_dir(root, binary_id, address)?;
    let index_path = cache_path(&directory, graph_artifact_id, profile);
    let batch = || cached_batch_decompilation(root, binary_id, address, graph_artifact_id, profile);
    let artifact_id = match read_cache_entry(root, &index_path) {
        Ok(Some(artifact_id)) => artifact_id,
        Ok(None) => return batch(),
        Err(error) if error.is::<crate::store::trust::UnsafeLocalCache>() => return batch(),
        Err(error) => {
            repair_cache_hint(&index_path, None, error)?;
            return batch();
        }
    };
    // Under the recompute policy a hint of a store this installation did
    // not produce is no result: the caller renders from the input again.
    if !crate::store::trust::admits(root, &artifact_id) {
        return Ok(None);
    }
    let verified = (|| {
        let (mut storage, manifest) = read_manifest(root, binary_id, address, &artifact_id)?;
        ensure!(
            manifest.graph_artifact_id == graph_artifact_id && manifest.matches_profile(profile),
            "cached decompilation does not match the requested graph or semantic profile"
        );
        verify_blobs(&mut storage, &manifest)?;
        Ok(manifest.summary(&artifact_id))
    })();
    match verified {
        Ok(summary) => Ok(Some(summary)),
        Err(error) if error.is::<crate::store::trust::UnsafeLocalCache>() => batch(),
        Err(error) => {
            repair_cache_hint(&index_path, Some(&artifact_id), error)?;
            batch()
        }
    }
}

/// [`cached_decompilation_for_profile`] for a function whose directory of
/// per-function files is missing (`store::function_dir_missing`): no
/// lookup hint can be read there, so the result is the one among the batch
/// containers, found without looking for the hint.
pub(crate) fn cached_batch_decompilation_for_profile(
    root: &Path,
    binary_id: &str,
    address: u64,
    graph_artifact_id: &str,
    profile: &SemanticProfile,
) -> Result<Option<SavedDecompilation>> {
    validate_digest(graph_artifact_id)?;
    cached_batch_decompilation(root, binary_id, address, graph_artifact_id, profile)
}

/// A lookup hint whose pack could not be served: what was dropped and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CacheRepair {
    /// The hint that was removed, or the pack that was replaced.
    pub path: PathBuf,
    /// The artifact it named, when it could be read.
    pub artifact_id: Option<String>,
    pub reason: String,
}

const MAX_RECORDED_REPAIRS: usize = 64;
static CACHE_REPAIRS: Mutex<Vec<CacheRepair>> = Mutex::new(Vec::new());

/// The cache entries this process repaired since the last call, the last
/// 64 at most. A caller that reports a result also reports these.
pub fn take_cache_repairs() -> Vec<CacheRepair> {
    CACHE_REPAIRS
        .lock()
        .map(|mut repairs| std::mem::take(&mut *repairs))
        .unwrap_or_default()
}

/// An error that says nothing about the stored bytes: the file could not
/// be opened or read just now (a sharing violation, an interrupted read).
/// A missing file, invalid data and every check of the content are not.
fn is_transient(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.downcast_ref::<io::Error>().is_some_and(|error| {
            !matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
            )
        })
    })
}

/// A hint that names a missing, damaged or unrelated artifact is a cache
/// miss, not a lasting failure: drop every form of the hint so that the
/// caller renders again and publishes a fresh one. Publishing over a
/// damaged pack replaces it ([`StagedDecompilation::publish_pack`]). A
/// transient error is returned unchanged and nothing is removed.
fn repair_cache_hint(
    index_path: &Path,
    artifact_id: Option<&str>,
    error: anyhow::Error,
) -> Result<()> {
    if is_transient(&error) {
        return Err(error);
    }
    #[allow(unused_mut)]
    let mut names = vec![index_path.to_owned(), index_path.with_extension("link")];
    #[cfg(windows)]
    names.push(index_path.with_extension("packref"));
    for name in names {
        match fs::remove_file(&name) {
            Ok(()) => {}
            Err(removal) if removal.kind() == io::ErrorKind::NotFound => {}
            Err(removal) => {
                return Err(error.context(format!(
                    "the damaged cache entry {} could not be removed: {removal}",
                    name.display()
                )));
            }
        }
    }
    record_repair(
        index_path,
        artifact_id,
        format!("dropped a lookup hint: {error:#}"),
    );
    Ok(())
}

/// Keep the latest repairs: a log nobody takes holds the last 64.
fn record_repair(path: &Path, artifact_id: Option<&str>, reason: String) {
    if let Ok(mut repairs) = CACHE_REPAIRS.lock() {
        if repairs.len() >= MAX_RECORDED_REPAIRS {
            repairs.remove(0);
        }
        repairs.push(CacheRepair {
            path: path.to_owned(),
            artifact_id: artifact_id.map(str::to_owned),
            reason,
        });
    }
}

/// Find a verified semantic pack for this graph and profile among the batch
/// containers. Sweep output carries no per-function lookup hint.
fn cached_batch_decompilation(
    root: &Path,
    binary_id: &str,
    address: u64,
    graph_artifact_id: &str,
    profile: &SemanticProfile,
) -> Result<Option<SavedDecompilation>> {
    let directory = batch_pack::directory(root, binary_id)?;
    for located in batch_pack::find(&directory, address, batch_pack::Kind::Semantic, None)? {
        // An unreadable or unrelated entry is skipped: the caller can render again.
        let Ok((mut storage, manifest, artifact_id)) =
            open_batch_manifest(&located, binary_id, address, false)
        else {
            continue;
        };
        if manifest.graph_artifact_id == graph_artifact_id
            && manifest.matches_profile(profile)
            && crate::store::trust::admits(root, &artifact_id)
            && verify_blobs(&mut storage, &manifest).is_ok()
        {
            return Ok(Some(manifest.summary(&artifact_id)));
        }
    }
    Ok(None)
}

fn open_batch_manifest(
    located: &batch_pack::Located,
    binary_id: &str,
    address: u64,
    paged: bool,
) -> Result<(BlobStorage, Arc<Manifest>, String)> {
    let payload_bytes = located.payload_bytes();
    ensure!(
        !located.is_derived(),
        "a decompilation pack is never derived"
    );
    let (bytes, payload) = located.open(MAX_MANIFEST_BYTES as u64, paged)?;
    let artifact_id = format!("{:x}", Sha256::digest(&bytes));
    let manifest = PACK_MANIFESTS.get_or_decode(&artifact_id, payload_bytes, bytes, |bytes| {
        let mut manifest = decode_manifest(bytes, &artifact_id, binary_id, address)?;
        manifest.index_pack(payload_bytes)?;
        Ok(manifest)
    })?;
    validate_manifest_identity(&manifest, binary_id, address)?;
    Ok((BlobStorage::Batch(Box::new(payload)), manifest, artifact_id))
}

fn cache_path(directory: &Path, graph_artifact_id: &str, profile: &SemanticProfile) -> PathBuf {
    let (id, ir_version) = (profile.id, profile.document_ir_schema());
    let (ssa_version, schema_version) = (profile.ssa_schema, profile.decompilation_schema);
    // A native profile's output also depends on the callee name rules: the
    // name carries the first 16 hex digits of their digest.
    let callees = if profile.is_legacy() {
        String::new()
    } else {
        let digest = crate::decompile::callees::source_digest_for_profile(profile.id);
        let hex = digest.strip_prefix("sha256:").unwrap_or(digest);
        format!("-{}", &hex[..hex.len().min(16)])
    };
    directory.join(format!(
        "semantic-cache-{STORE_VERSION}-{ANALYZER_VERSION}-{id}-{ir_version}-{ssa_version}-{schema_version}-{graph_artifact_id}{callees}.ref"
    ))
}

/// The dependency role of the callee name rules' digest.
const CALLEE_SOURCES: &str = "callee_sources";

/// Content-addressed inputs outside the function that a profile's output
/// depends on: for a native profile, the callee name rules.
fn native_dependencies(
    semantic_profile: ProfileId,
) -> Option<std::collections::BTreeMap<String, String>> {
    profile::profile(semantic_profile)
        .filter(|profile| !profile.is_legacy())
        .map(|profile| {
            std::collections::BTreeMap::from([(
                CALLEE_SOURCES.to_owned(),
                crate::decompile::callees::source_digest_for_profile(profile.id).to_owned(),
            )])
        })
}

fn read_cache_entry(root: &Path, path: &Path) -> Result<Option<String>> {
    match File::open(path) {
        Ok(pointer) => {
            crate::store::trust::admit_local_cached_file(root, path, &pointer)?;
            let mut artifact_id = String::with_capacity(64);
            pointer.take(65).read_to_string(&mut artifact_id)?;
            return Ok(Some(artifact_id));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).with_context(|| format!("opening {}", path.display())),
    }
    let link = path.with_extension("link");
    match fs::read_link(&link) {
        Ok(target) => {
            #[cfg(windows)]
            if crate::store::trust::origin(root) == crate::store::trust::Origin::Local {
                return Err(crate::store::trust::UnsafeLocalCache.into());
            }
            // Read the link as metadata. Only the canonical, verified pack path
            // constructed from the extracted ID is ever opened.
            let encoded = target
                .to_str()
                .and_then(|name| name.strip_prefix("id-"))
                .filter(|encoded| encoded.len() == 43)
                .context("invalid semantic cache link target")?;
            let mut digest = sha2::digest::Output::<Sha256>::default();
            let decoded = URL_SAFE_NO_PAD.decode_slice(encoded, &mut digest)?;
            ensure!(
                decoded == digest.len(),
                "invalid semantic cache digest size"
            );
            Ok(Some(format!("{digest:x}")))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            #[cfg(windows)]
            return read_windows_pack_hint(Some(root), &path.with_extension("packref"));
            #[cfg(not(windows))]
            return Ok(None);
        }
        Err(error) => Err(error).with_context(|| format!("reading {}", link.display())),
    }
}

fn publish_cache_entry(
    directory: &Path,
    path: &Path,
    digest: &sha2::digest::Output<Sha256>,
) -> Result<()> {
    #[cfg(unix)]
    if !path.try_exists()? {
        // Keep writing regular hints at addresses that already have one.
        let link = path.with_extension("link");
        // The compact digest fits inline on common Unix filesystems.
        // Readers never follow the link.
        let target = format!("id-{}", URL_SAFE_NO_PAD.encode(digest));
        match io_stats::timed(Op::Symlink, || std::os::unix::fs::symlink(&target, &link)) {
            Ok(()) => return Ok(()),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                if fs::read_link(&link).is_ok_and(|current| current == Path::new(&target)) {
                    return Ok(());
                }
                let temporary = temporary_path(directory)?;
                std::os::unix::fs::symlink(&target, &temporary)?;
                let temporary = TempFile(temporary);
                fs::rename(&temporary.0, &link)?;
                return Ok(());
            }
            // Filesystems without symlink support can use the regular hint.
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied
                ) => {}
            Err(error) => {
                return Err(error).with_context(|| format!("creating {}", link.display()));
            }
        }
    }
    #[cfg(windows)]
    if !path.try_exists()?
        && path
            .with_extension("link")
            .symlink_metadata()
            .is_err_and(|error| error.kind() == io::ErrorKind::NotFound)
        && publish_windows_pack_hint(directory, &path.with_extension("packref"), digest)?
    {
        return Ok(());
    }
    let (temporary, mut file) = temporary_file(directory)?;
    file.write_all(format!("{digest:x}").as_bytes())?;
    io_stats::timed(Op::FileSync, || file.sync_all())?;
    drop(file);
    io_stats::timed(Op::Rename, || fs::rename(&temporary.0, path))?;
    Ok(())
}

#[cfg(windows)]
fn read_windows_pack_hint(root: Option<&Path>, path: &Path) -> Result<Option<String>> {
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    let mut file = match fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("opening {}", path.display())),
    };
    if let Some(root) = root {
        crate::store::trust::admit_local_cached_file(root, path, &file)?;
    }
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file() && !crate::store::is_redirect(&metadata),
        "invalid semantic pack hint {}",
        path.display()
    );
    // The alias supplies only the ID. The caller opens the canonical pack and
    // checks its manifest, requested profile, and payload as for a regular hint.
    let (_, bytes) = semantic_pack::read_manifest(&mut file, MAX_MANIFEST_BYTES as u64)
        .with_context(|| format!("reading {}", path.display()))?;
    let artifact_id = format!("{:x}", Sha256::digest(bytes));
    let directory = path.parent().context("missing pack hint directory")?;
    let canonical = pack_path(directory, &artifact_id);
    // Keep the established fallback to a loose manifest at the same ID.
    match fs::symlink_metadata(&canonical) {
        Ok(metadata) => ensure!(
            metadata.is_file() && !crate::store::is_redirect(&metadata),
            "semantic pack hint SHA-256 {artifact_id} has no regular canonical pack"
        ),
        Err(error) if error.kind() == io::ErrorKind::NotFound => ensure!(
            content_path(directory, "decompilation", &artifact_id).try_exists()?,
            "semantic pack hint SHA-256 {artifact_id} has no canonical artifact"
        ),
        Err(error) => {
            return Err(error).with_context(|| format!("opening {}", canonical.display()));
        }
    }
    Ok(Some(artifact_id))
}

#[cfg(windows)]
fn publish_windows_pack_hint(
    directory: &Path,
    hint: &Path,
    digest: &sha2::digest::Output<Sha256>,
) -> Result<bool> {
    let artifact_id = format!("{digest:x}");
    let pack = pack_path(directory, &artifact_id);
    // The pack has already been flushed. Publishing another name needs no
    // additional payload write, and a missing hint can be rebuilt.
    match io_stats::timed(Op::Link, || fs::hard_link(&pack, hint)) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            if read_windows_pack_hint(None, hint)
                .is_ok_and(|current| current.as_ref() == Some(&artifact_id))
            {
                return Ok(true);
            }
            let path = temporary_path(directory)?;
            fs::hard_link(&pack, &path)?;
            let temporary = TempFile(path);
            fs::rename(&temporary.0, hint)?;
            Ok(true)
        }
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(error).with_context(|| format!("creating {}", hint.display())),
    }
}

fn verify_blobs(storage: &mut BlobStorage, manifest: &Manifest) -> Result<()> {
    let mut scratch = [0u8; 64 * 1024];
    for blob in manifest.hashed_blobs() {
        let mut source = storage.seek_blob(blob, 0)?;
        let mut hasher = FastSha256::new();
        let mut remaining = blob.bytes;
        while remaining > 0 {
            let bytes = remaining.min(scratch.len() as u64) as usize;
            source.read_exact(&mut scratch[..bytes])?;
            hasher.update(&scratch[..bytes]);
            remaining -= bytes as u64;
        }
        let digest: String = hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        ensure!(
            digest == blob.sha256,
            "SHA-256 verification failed for semantic blob {}",
            blob.sha256
        );
    }
    Ok(())
}

/// The semantic profile a stored decompilation was made under.
pub(crate) fn stored_semantic_profile(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
) -> Result<ProfileId> {
    Ok(read_manifest(root, binary_id, address, artifact_id)?
        .1
        .semantic_profile)
}

pub fn read_decompilation_page(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    offset: usize,
    limit: usize,
) -> Result<DecompilationPage> {
    read_decompilation_page_with_tokens(root, binary_id, address, artifact_id, offset, limit, true)
}

/// Read a verified page and optionally omit token spans from the returned lines.
/// The full stored representation still determines each page boundary.
pub fn read_decompilation_page_with_tokens(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    offset: usize,
    limit: usize,
    include_tokens: bool,
) -> Result<DecompilationPage> {
    ensure!(
        (1..=MAX_DECOMPILATION_PAGE_LINES).contains(&limit),
        "line page limit must be between 1 and {MAX_DECOMPILATION_PAGE_LINES}"
    );
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    ensure!(
        offset <= manifest.line_count,
        "line offset is beyond the end of the artifact"
    );

    let mut lines = Vec::with_capacity(limit.min(manifest.line_count - offset));
    let mut encoded_bytes = 2;
    let chunk_index = manifest
        .chunks
        .partition_point(|chunk| chunk.offset + chunk.line_count <= offset);
    'chunks: for chunk in &manifest.chunks[chunk_index..] {
        let decoded = storage.read_line_chunk(&chunk.blob, manifest.line_encoding)?;
        ensure!(
            decoded.len() == chunk.line_count,
            "pseudocode chunk has an unexpected line count"
        );
        for line in decoded.iter().skip(offset.saturating_sub(chunk.offset)) {
            if lines.len() == limit {
                break 'chunks;
            }
            let line_bytes = line.encoded_bytes()? + usize::from(!lines.is_empty());
            if encoded_bytes + line_bytes > MAX_CHUNK_BYTES {
                break 'chunks;
            }
            encoded_bytes += line_bytes;
            let source = &line.source;
            lines.push(if include_tokens {
                source.clone()
            } else {
                SourceLine {
                    text: source.text.clone(),
                    source: source.source.clone(),
                    call_sites: source.call_sites.clone(),
                    stack_accesses: source.stack_accesses.clone(),
                    tokens: Vec::new(),
                }
            });
        }
        if lines.len() == limit {
            break;
        }
    }
    let end = offset + lines.len();
    ensure!(
        end > offset || end == manifest.line_count,
        "pseudocode line exceeds page byte limit"
    );
    Ok(DecompilationPage {
        artifact: manifest.summary(artifact_id),
        offset,
        lines,
        next_offset: (end < manifest.line_count).then_some(end),
    })
}

/// Stream text for a whole export from one verified manifest and one read of
/// each verified chunk. The caller's graph pin must match before any text is
/// handed to the export. Paging's JSON size accounting belongs to the
/// interactive page reader.
pub(crate) fn visit_pseudocode_lines(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    graph_artifact_id: Option<&str>,
    visit: impl FnMut(&str) -> Result<()>,
) -> Result<SavedDecompilation> {
    let (storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    visit_verified_lines(storage, &manifest, artifact_id, graph_artifact_id, visit)
}

pub(crate) fn visit_capsule_lines(
    located: &batch_pack::Located,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    graph_artifact_id: Option<&str>,
    visit: impl FnMut(&str) -> Result<()>,
) -> Result<SavedDecompilation> {
    let (storage, manifest, pin) = open_batch_manifest(located, binary_id, address, false)?;
    ensure!(pin == artifact_id, "capsule semantic pin does not match");
    visit_verified_lines(storage, &manifest, artifact_id, graph_artifact_id, visit)
}

fn visit_verified_lines(
    mut storage: BlobStorage,
    manifest: &Manifest,
    artifact_id: &str,
    graph_artifact_id: Option<&str>,
    mut visit: impl FnMut(&str) -> Result<()>,
) -> Result<SavedDecompilation> {
    ensure!(
        graph_artifact_id == Some(manifest.graph_artifact_id.as_str()),
        "decompilation graph does not match the sweep result"
    );
    for chunk in &manifest.chunks {
        let decoded = storage.read_line_chunk(&chunk.blob, manifest.line_encoding)?;
        ensure!(
            decoded.len() == chunk.line_count,
            "pseudocode chunk has an unexpected line count"
        );
        for line in decoded.iter() {
            visit(&line.source.text)?;
        }
    }
    Ok(manifest.summary(artifact_id))
}

enum BlobStorage {
    Pack(File),
    Loose {
        root: PathBuf,
        directory: PathBuf,
    },
    /// A pack held in a batch container.
    Batch(Box<batch_pack::PayloadReader>),
}

impl BlobStorage {
    fn seek_blob<'a>(&'a mut self, blob: &SemanticBlob, position: u64) -> Result<BlobFile<'a>> {
        ensure!(
            position <= blob.bytes,
            "semantic blob position is past its end"
        );
        // A stored offset is never added to anything unchecked.
        let packed = blob
            .pack_offset
            .checked_add(position)
            .context("semantic blob offset overflows")?;
        let (mut file, offset) = match self {
            Self::Pack(file) => (BlobFile::Pack(file), packed),
            Self::Batch(reader) => (BlobFile::Batch(reader), packed),
            Self::Loose { root, directory } => {
                let path = content_path(directory, "semantic", &blob.sha256);
                let metadata = fs::symlink_metadata(&path)
                    .with_context(|| format!("opening {}", path.display()))?;
                ensure!(
                    metadata.file_type().is_file() && metadata.len() == blob.bytes,
                    "unexpected file or size for {}",
                    path.display()
                );
                let file = File::open(&path)?;
                crate::store::trust::admit_local_cached_file(root, &path, &file)?;
                (BlobFile::Loose(file), position)
            }
        };
        file.seek_to(offset)?;
        Ok(file)
    }

    fn read_blob_json<T: DeserializeOwned>(&mut self, blob: &SemanticBlob) -> Result<T> {
        let bytes = self.read_blob(blob)?;
        decode_hashed_json(&bytes, &blob.sha256)
    }

    fn read_line_chunk(
        &mut self,
        blob: &SemanticBlob,
        encoding: Option<u32>,
    ) -> Result<Arc<Vec<CachedLine>>> {
        let bytes = self.read_blob(blob)?;
        decode_line_chunk(blob, encoding, bytes)
    }

    fn read_blob(&mut self, blob: &SemanticBlob) -> Result<Vec<u8>> {
        // The size comes from the manifest. Memory grows with the bytes
        // actually read, so a manifest that claims 256 MiB over a small
        // file costs what the file holds, not what it claims.
        const FIRST_READ: u64 = 1024 * 1024;
        let mut bytes = Vec::with_capacity(blob.bytes.min(FIRST_READ) as usize);
        self.seek_blob(blob, 0)?
            .take(blob.bytes)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 == blob.bytes,
            "semantic blob is shorter than its manifest says"
        );
        Ok(bytes)
    }
}

/// Decode the verified bytes of one line chunk, through the shared cache.
/// The cache key names the encoding as well as the digest: the same bytes
/// read under another encoding are decoded under that one, never answered
/// with lines an earlier read decoded from them as JSON.
fn decode_line_chunk(
    blob: &SemanticBlob,
    encoding: Option<u32>,
    bytes: Vec<u8>,
) -> Result<Arc<Vec<CachedLine>>> {
    let key = match encoding {
        None => std::borrow::Cow::Borrowed(blob.sha256.as_str()),
        Some(encoding) => std::borrow::Cow::Owned(format!("{}/{encoding}", blob.sha256)),
    };
    LINE_CHUNKS.get_or_decode(&key, blob.bytes, bytes, |bytes| {
        let lines: Vec<SourceLine> = match encoding {
            None => decode_hashed_json(bytes, &blob.sha256)?,
            Some(_) => {
                ensure!(
                    format!("{:x}", Sha256::digest(bytes)) == blob.sha256,
                    "SHA-256 verification failed for pseudocode chunk {}",
                    blob.sha256
                );
                line_codec::decode(bytes, MAX_DECOMPILATION_PAGE_LINES)?
            }
        };
        Ok(lines
            .into_iter()
            .map(|source| CachedLine {
                source,
                encoded_bytes: OnceLock::new(),
            })
            .collect())
    })
}

enum BlobFile<'a> {
    Pack(&'a mut File),
    Loose(File),
    Batch(&'a mut batch_pack::PayloadReader),
}

impl BlobFile<'_> {
    fn seek_to(&mut self, offset: u64) -> io::Result<u64> {
        match self {
            Self::Pack(file) => file.seek(SeekFrom::Start(offset)),
            Self::Loose(file) => file.seek(SeekFrom::Start(offset)),
            Self::Batch(reader) => reader.seek(SeekFrom::Start(offset)),
        }
    }
}

impl Read for BlobFile<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Pack(file) => file.read(bytes),
            Self::Loose(file) => file.read(bytes),
            Self::Batch(reader) => reader.read(bytes),
        }
    }
}

fn read_manifest(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
) -> Result<(BlobStorage, Arc<Manifest>)> {
    validate_digest(artifact_id)?;
    // Every pinned read of a semantic artifact comes through here.
    crate::store::trust::require(root, artifact_id, "decompilation")?;
    let directory = function_dir(root, binary_id, address)?;
    // An artifact's own files are read first. Sweep output has none and is
    // read from the batch container that holds it.
    if let Some(found) =
        read_function_dir_manifest(root, &directory, binary_id, address, artifact_id)?
    {
        return Ok(found);
    }
    let packs = batch_pack::directory(root, binary_id)?;
    let located = batch_pack::find(
        &packs,
        address,
        batch_pack::Kind::Semantic,
        Some(artifact_id),
    )?
    .into_iter()
    .next()
    // The error an absent artifact has always had: its file was not found.
    .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))
    .with_context(|| {
        format!(
            "opening {}",
            content_path(&directory, "decompilation", artifact_id).display()
        )
    })?;
    let (storage, manifest, found) = open_batch_manifest(&located, binary_id, address, true)?;
    ensure!(
        found == artifact_id,
        "batch container manifest failed SHA-256 verification"
    );
    Ok((storage, manifest))
}

/// Open the pack file or the loose manifest of one artifact, if either exists.
fn read_function_dir_manifest(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
) -> Result<Option<(BlobStorage, Arc<Manifest>)>> {
    let path = pack_path(directory, artifact_id);
    match fs::symlink_metadata(&path) {
        Ok(metadata) => {
            ensure!(
                metadata.file_type().is_file(),
                "expected regular pack {}",
                path.display()
            );
            let mut file =
                File::open(&path).with_context(|| format!("opening {}", path.display()))?;
            crate::store::trust::admit_local_cached_file(root, &path, &file)?;
            let (payload_bytes, bytes) =
                semantic_pack::read_manifest(&mut file, MAX_MANIFEST_BYTES as u64)
                    .with_context(|| format!("reading {}", path.display()))?;
            let manifest =
                PACK_MANIFESTS.get_or_decode(artifact_id, payload_bytes, bytes, |bytes| {
                    let mut manifest = decode_manifest(bytes, artifact_id, binary_id, address)?;
                    manifest.index_pack(payload_bytes)?;
                    Ok(manifest)
                })?;
            validate_manifest_identity(&manifest, binary_id, address)?;
            Ok(Some((BlobStorage::Pack(file), manifest)))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let path = content_path(directory, "decompilation", artifact_id);
            let file = match File::open(&path) {
                Ok(file) => file,
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(error) => {
                    return Err(error).with_context(|| format!("opening {}", path.display()));
                }
            };
            crate::store::trust::admit_local_cached_file(root, &path, &file)?;
            let mut bytes = Vec::new();
            file.take(MAX_MANIFEST_BYTES as u64 + 1)
                .read_to_end(&mut bytes)?;
            ensure!(
                bytes.len() <= MAX_MANIFEST_BYTES,
                "unexpected size for {}",
                path.display()
            );
            Ok(Some((
                BlobStorage::Loose {
                    root: root.to_owned(),
                    directory: directory.to_owned(),
                },
                Arc::new(decode_manifest(&bytes, artifact_id, binary_id, address)?),
            )))
        }
        Err(error) => Err(error).with_context(|| format!("opening {}", path.display())),
    }
}

fn validate_manifest_identity(manifest: &Manifest, binary_id: &str, address: u64) -> Result<()> {
    ensure!(
        manifest.store_version == STORE_VERSION
            && manifest.binary_id == binary_id
            && manifest.address == address,
        "decompilation manifest does not match the requested binary, address, or storage version"
    );
    Ok(())
}

fn decode_manifest(
    bytes: &[u8],
    artifact_id: &str,
    binary_id: &str,
    address: u64,
) -> Result<Manifest> {
    let manifest: Manifest = decode_hashed_json(bytes, artifact_id)?;
    validate_manifest_identity(&manifest, binary_id, address)?;
    validate_digest(&manifest.graph_artifact_id)?;
    require_fileset_ldg_schema(manifest.semantic_profile, manifest.ir_schema_version)?;
    // Derived documents carry no digest of their own; one digest of the
    // manifest covers them, and only then.
    let derived = manifest.derived_documents().count();
    require_recorded_answers(
        manifest.semantic_profile,
        derived != 0,
        manifest.callees.is_some(),
    )?;
    ensure!(
        (derived > 0) == manifest.documents_sha256.is_some(),
        "derived documents and their digest must appear together"
    );
    if let Some(digest) = &manifest.documents_sha256 {
        validate_digest(digest)?;
    }
    // Only layout v140 leaves the IR document out, and only for sweep
    // output of the profiles that take it, whose documents are derived.
    match manifest.layout {
        None => ensure!(manifest.ir.is_some(), "the manifest records no IR document"),
        Some(IR_UNRECORDED_LAYOUT) => ensure!(
            manifest.ir.is_none()
                && manifest.documents_sha256.is_some()
                && !records_ir(manifest.semantic_profile),
            "invalid storage layout v140 manifest"
        ),
        Some(layout) => anyhow::bail!("unsupported semantic pack layout {layout}"),
    }
    for blob in manifest
        .ir
        .iter()
        .chain([&manifest.ssa, &manifest.diagnostics])
        .chain(manifest.optional_blobs())
    {
        if blob.derived {
            ensure!(blob.sha256.is_empty(), "a derived document has a digest");
        } else {
            validate_digest(&blob.sha256)?;
        }
        ensure!(
            blob.bytes > 0 && blob.bytes <= MAX_BLOB_BYTES,
            "invalid semantic blob size"
        );
        if !blob.page_hashes.is_empty() {
            ensure!(
                blob.page_hashes.len() as u64
                    == blob.bytes.div_ceil(DOCUMENT_STORAGE_PAGE_BYTES as u64)
                    && !blob.derived,
                "invalid semantic blob page index"
            );
        }
    }
    // Only documents are derived; diagnostics and pseudocode are stored.
    ensure!(
        !manifest.diagnostics.derived
            && manifest.chunks.iter().all(|chunk| !chunk.blob.derived)
            && [
                &manifest.origins,
                &manifest.types,
                &manifest.names,
                &manifest.summary
            ]
            .into_iter()
            .flatten()
            .all(|blob| !blob.derived),
        "a stored semantic blob is marked derived"
    );
    ensure!(
        manifest
            .line_encoding
            .is_none_or(|encoding| encoding == line_codec::LINE_ENCODING),
        "unsupported pseudocode line encoding"
    );
    if let Some(blob) = &manifest.go_recovery {
        ensure!(
            profile::has_go_recovery_profile(manifest.semantic_profile)
                && !blob.derived
                && (1..=MAX_GO_RECOVERY_DOCUMENT_BYTES).contains(&blob.bytes)
                && !blob.page_hashes.is_empty(),
            "invalid Go recovery document blob or semantic profile"
        );
        for digest in &blob.page_hashes {
            validate_digest(digest)?;
        }
    }
    if let Some(blob) = &manifest.macho_cleanup {
        ensure!(
            profile::has_macho_cleanup_profile(manifest.semantic_profile)
                && !blob.derived
                && (1..=MAX_MACHO_CLEANUP_DOCUMENT_BYTES).contains(&blob.bytes)
                && !blob.page_hashes.is_empty(),
            "invalid Mach-O cleanup document blob or semantic profile"
        );
        for digest in &blob.page_hashes {
            validate_digest(digest)?;
        }
    }
    // Callee answers belong to derived documents, whose digest covers them.
    if let Some(callees) = &manifest.callees {
        ensure!(
            manifest.documents_sha256.is_some()
                && callees.sha256.is_empty()
                && callees.page_hashes.is_empty()
                && !callees.derived
                && (1..=MAX_CALLEE_LOG_BYTES).contains(&callees.bytes),
            "invalid callee answer blob"
        );
    }
    ensure!(
        manifest.diagnostics.bytes <= MAX_CHUNK_BYTES as u64,
        "invalid diagnostic blob size"
    );
    ensure!(
        manifest.line_count <= MAX_LINES,
        "invalid pseudocode line count"
    );
    let mut line_count = 0;
    for chunk in &manifest.chunks {
        validate_digest(&chunk.blob.sha256)?;
        ensure!(
            chunk.offset == line_count
                && (1..=MAX_DECOMPILATION_PAGE_LINES).contains(&chunk.line_count)
                && (1..=MAX_CHUNK_BYTES as u64).contains(&chunk.blob.bytes),
            "invalid pseudocode chunk index"
        );
        line_count += chunk.line_count;
    }
    ensure!(
        line_count == manifest.line_count,
        "pseudocode line count does not match its index"
    );
    Ok(manifest)
}

/// Read exact bytes from a pinned semantic JSON document. New documents verify
/// only the intersecting storage pages. Older documents have one whole-file
/// digest. The first read streams the document, then caches its verified index.
pub fn read_semantic_document_page(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    document: SemanticDocument,
    offset: u64,
    limit: usize,
) -> Result<SemanticDocumentPage> {
    ensure!(
        (1..=MAX_SEMANTIC_PAGE_BYTES).contains(&limit),
        "semantic document limit must be between 1 and {MAX_SEMANTIC_PAGE_BYTES} bytes"
    );
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    if matches!(document, SemanticDocument::Ir) && manifest.ir.is_none() {
        // Storage layout v140 records no IR: it comes from the run that
        // derives the recorded documents, once they verify.
        let (whole, document_sha256) =
            derive_document(root, artifact_id, &mut storage, &manifest, document, false)?;
        let document_bytes = whole.len() as u64;
        ensure!(
            offset <= document_bytes,
            "semantic document offset is beyond the artifact"
        );
        let end = offset.saturating_add(limit as u64).min(document_bytes);
        let buffer = &whole[offset as usize..end as usize];
        return Ok(SemanticDocumentPage {
            binary_id: manifest.binary_id.clone(),
            address,
            artifact_id: artifact_id.to_owned(),
            document,
            schema_version: u128::from(manifest.ir_schema_version),
            document_sha256,
            document_bytes,
            offset,
            page_bytes: buffer.len(),
            data_base64: STANDARD.encode(buffer),
            next_offset: (end < document_bytes).then_some(end),
        });
    }
    let (blob, schema_version) = match document {
        SemanticDocument::Ir => (
            manifest
                .ir
                .as_ref()
                .context("this decompilation artifact has no IR document")?,
            u128::from(manifest.ir_schema_version),
        ),
        SemanticDocument::Ssa => (&manifest.ssa, u128::from(manifest.ssa_schema_version)),
        SemanticDocument::Hir => (
            manifest
                .hir
                .as_ref()
                .context("this decompilation artifact has no HIR document")?,
            manifest.semantic_profile,
        ),
        SemanticDocument::GoRecovery => (
            manifest
                .go_recovery
                .as_ref()
                .context("this decompilation artifact has no Go recovery document")?,
            u128::from(go_recovery::SCHEMA_VERSION),
        ),
        SemanticDocument::MachoCleanup => (
            manifest
                .macho_cleanup
                .as_ref()
                .context("this decompilation artifact has no Mach-O cleanup document")?,
            u128::from(
                profile::macho_cleanup_schema(manifest.semantic_profile)
                    .context("unsupported Mach-O cleanup document profile")?,
            ),
        ),
    };
    ensure!(
        offset <= blob.bytes,
        "semantic document offset is beyond the artifact"
    );
    let end = offset.saturating_add(limit as u64).min(blob.bytes);
    let (buffer, document_sha256) = if blob.derived {
        let (whole, digest) =
            derive_document(root, artifact_id, &mut storage, &manifest, document, false)?;
        (whole[offset as usize..end as usize].to_vec(), digest)
    } else {
        (
            read_blob_range(&mut storage, blob, offset, end)?,
            blob.sha256.clone(),
        )
    };
    Ok(SemanticDocumentPage {
        binary_id: manifest.binary_id.clone(),
        address,
        artifact_id: artifact_id.to_owned(),
        document,
        schema_version,
        document_sha256,
        document_bytes: blob.bytes,
        offset,
        page_bytes: buffer.len(),
        data_base64: STANDARD.encode(&buffer),
        next_offset: (end < blob.bytes).then_some(end),
    })
}

/// Read the native emitter's verified origin table for optional control-flow
/// evidence. A size cap keeps one pseudocode page from loading an unbounded
/// semantic document. Legacy and non-emitter profiles have no such table.
pub(crate) fn read_provenance_for_evidence(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    max_bytes: u64,
) -> Result<Option<crate::decompile::provenance::Provenance>> {
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    let Some(profile) = profile::profile(manifest.semantic_profile) else {
        return Ok(None);
    };
    if !profile.passes.contains(profile::PassSet::EMIT)
        || manifest.ssa_schema_version != profile.ssa_schema
        || manifest.ssa.bytes > max_bytes
    {
        return Ok(None);
    }
    let bytes = if manifest.ssa.derived {
        derive_document(
            root,
            artifact_id,
            &mut storage,
            &manifest,
            SemanticDocument::Ssa,
            false,
        )?
        .0
        .to_vec()
    } else {
        let bytes = storage.read_blob(&manifest.ssa)?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes)) == manifest.ssa.sha256,
            "SHA-256 verification failed for saved provenance"
        );
        bytes
    };
    // A native profile may fall back before emission and store ordinary SSA
    // under the same slot. Its verified JSON then has no origin table.
    let Ok(provenance) =
        serde_json::from_slice::<Option<Box<crate::decompile::provenance::Provenance>>>(&bytes)
    else {
        return Ok(None);
    };
    if let Some(provenance) = provenance.as_ref() {
        ensure!(
            provenance.entry == address && provenance.schema_version == manifest.ssa_schema_version,
            "provenance does not match the pinned decompilation"
        );
    }
    Ok(provenance.map(|provenance| *provenance))
}

/// Semantic profiles whose output may still change in place before the
/// first release (see CHANGELOG): a newer build cannot reproduce the
/// derived documents an earlier build of them recorded.
const UNFROZEN_PROFILES: [ProfileId; 5] = [
    profile::NATIVE_HIR_PROFILE,
    profile::AARCH64_PAC_LR_PROFILE,
    profile::MIPS_I_PROFILE,
    profile::MIPS_O32_PROFILE,
    profile::R5900_QUADWORD_MEMORY_PROFILE,
];

/// An artifact of a semantic profile that is not yet frozen, written by an
/// earlier build of it: its derived IR, SSA and HIR documents cannot be
/// reproduced by this build. Reported with status `stale`; sweeping or
/// decompiling the function again rewrites it. Its printed text and stored
/// documents are still served.
#[derive(Debug)]
pub struct StaleArtifact {
    pub semantic_profile: ProfileId,
    pub reason: String,
}

impl std::fmt::Display for StaleArtifact {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "stale artifact: {}; semantic profile {} is not yet frozen and this artifact was \
             written by an earlier build, so this build cannot derive its IR, SSA or HIR \
             documents: run the sweep (or decompile) again to rewrite it",
            self.reason, self.semantic_profile
        )
    }
}

impl std::error::Error for StaleArtifact {}

/// `error` as `StaleArtifact` when the artifact's profile (or its base row,
/// for twin ids like call-site-evidence and readable twins) is not frozen,
/// otherwise unchanged: for a frozen profile a mismatch is a defect.
fn stale_unless_frozen(semantic_profile: ProfileId, error: anyhow::Error) -> anyhow::Error {
    if UNFROZEN_PROFILES.contains(&semantic_profile)
        || UNFROZEN_PROFILES.contains(&profile::base_profile_id(semantic_profile))
    {
        StaleArtifact {
            semantic_profile,
            reason: format!("{error:#}"),
        }
        .into()
    } else {
        error
    }
}

/// Derived documents kept for paged reads of the same artifact: the store
/// root, verified manifest ID, document kind, document SHA-256 and bytes.
/// Layout 140 omits IR from the documents digest. Different graphs can
/// produce identical provenance and callee answers but different IR.
/// The manifest ID also binds the graph and semantic profile.
type DerivedDocument = (PathBuf, String, SemanticDocument, String, Arc<Vec<u8>>);
static DERIVED_DOCUMENTS: Mutex<VecDeque<DerivedDocument>> = Mutex::new(VecDeque::new());
const MAX_DERIVED_DOCUMENTS: usize = 6;
const MAX_CACHED_DERIVED_BYTES: usize = 32 * 1024 * 1024;

/// Drop the derived documents kept in memory.
pub(crate) fn clear_derived_documents() {
    if let Ok(mut cache) = DERIVED_DOCUMENTS.lock() {
        cache.clear();
    }
}

/// Run the pipeline of the manifest's profile on its pinned graph again and
/// return one derived document with its SHA-256. The callee names and
/// prototypes are the answers the pack recorded, so nothing outside the
/// pinned graph and this pack is read; a pack without them (written before
/// they were recorded) asks the binary's tables. Every derived document of
/// the run is checked against its recorded size, and the recorded answers
/// and the documents together against `documents_sha256`. A mismatch means
/// the store or the pipeline changed since the artifact was written; it is
/// reported, never served.
fn derive_document(
    root: &Path,
    artifact_id: &str,
    storage: &mut BlobStorage,
    manifest: &Manifest,
    document: SemanticDocument,
    fresh: bool,
) -> Result<(Arc<Vec<u8>>, String)> {
    let digest = manifest
        .documents_sha256
        .as_deref()
        .context("the artifact records no derived documents")?;
    require_recorded_answers(manifest.semantic_profile, true, manifest.callees.is_some())?;
    let same = |entry: &DerivedDocument| {
        entry.0 == root && entry.1 == artifact_id && entry.2 as u8 == document as u8
    };
    let cached = DERIVED_DOCUMENTS.lock().ok().and_then(|cache| {
        cache
            .iter()
            .find(|entry| same(entry))
            .map(|(_, _, _, sha, bytes)| (Arc::clone(bytes), sha.clone()))
    });
    if let Some(hit) = cached.filter(|_| !fresh) {
        return Ok(hit);
    }
    let profile = profile::profile(manifest.semantic_profile)
        .filter(|profile| !profile.is_legacy())
        .context("a derived document needs the native profile that recorded it")?;
    let (graph, _) = crate::store::load_function_graph(
        root,
        &manifest.binary_id,
        manifest.address,
        Some(&manifest.graph_artifact_id),
        1 << 20,
        1 << 16,
    )
    .context("loading the pinned graph to derive a semantic document")?;
    let mut hasher = Sha256::new();
    // The stored detached documents are independent of the ordinary IR,
    // SSA and HIR. Rebuild only those documents with the recorded answers,
    // under every twin offset and lazy layer of the recorded profile: the
    // ordinary documents were written under all of them.
    let ordinary = profile::ordinary_with_layers(profile);
    let context = crate::decompile::pipeline::Context::for_profile(ordinary);
    let output = match &manifest.callees {
        Some(blob) => {
            let bytes = storage.read_blob(blob)?;
            hasher.update(&bytes);
            let log = match CalleeLog::decode_for_profile(
                &bytes,
                manifest.address,
                manifest.semantic_profile,
                &graph.architecture,
                &graph.format,
            ) {
                Ok(log) => log,
                Err(error) if callee_log::other_version(&bytes) => {
                    return Err(stale_unless_frozen(
                        manifest.semantic_profile,
                        error.context("decoding the recorded callee answers"),
                    ));
                }
                Err(error) => return Err(error.context("decoding the recorded callee answers")),
            };
            ensure!(
                !crate::decompile::calls::CalleeSource::elf_i386_stack_entry(
                    &log,
                    manifest.address
                ) || (graph.entry == manifest.address && profile::elf_i386_stack_candidate(&graph)),
                "ELF i386 stack answer requires an eligible pinned graph"
            );
            crate::decompile::pipeline::run_owned_with(graph, &context, &log)
        }
        None => {
            let callees = crate::decompile::callees::for_binary(root, &manifest.binary_id, None);
            crate::decompile::pipeline::run_owned_with(graph, &context, callees.as_ref())
        }
    };
    if profile::fileset_ldg_overlay(manifest.semantic_profile) {
        // Layout v140 does not hash the IR. Check that the pinned graph
        // still selects the overlay before paging its derived documents.
        ensure!(
            output.profile.id == manifest.semantic_profile
                && output.ir.schema_version == manifest.ir_schema_version,
            "fileset allocation-tag replay did not reproduce its pinned profile"
        );
    }
    fn bytes_of<S: Serialize + ?Sized>(
        parts: &SemanticParts<'_, S>,
        document: SemanticDocument,
    ) -> Result<Vec<u8>> {
        Ok(match document {
            SemanticDocument::Ir => serde_json::to_vec(parts.ir)?,
            SemanticDocument::Ssa => serde_json::to_vec(parts.ssa_document)?,
            SemanticDocument::Hir => serde_json::to_vec(
                parts
                    .hir
                    .context("the derived run produced no HIR document")?,
            )?,
            SemanticDocument::GoRecovery => anyhow::bail!("Go recovery is a stored document"),
            SemanticDocument::MachoCleanup => anyhow::bail!("Mach-O cleanup is a stored document"),
        })
    }
    let mut documents = Vec::new();
    for (kind, blob) in manifest.derived_documents() {
        let bytes = with_output_parts(&output, true, None, |parts| match parts {
            OutputParts::Legacy(parts) => bytes_of(parts, kind),
            OutputParts::Provenance(parts) => bytes_of(parts, kind),
            OutputParts::Pruned(parts) => bytes_of(parts, kind),
        })?;
        if bytes.len() as u64 != blob.bytes {
            return Err(stale_unless_frozen(
                manifest.semantic_profile,
                anyhow::anyhow!(
                    "the derived {} document has {} bytes where {} are recorded: the store \
                     or the decompiler changed since the artifact was written",
                    document_name(kind),
                    bytes.len(),
                    blob.bytes
                ),
            ));
        }
        hasher.update(&bytes);
        documents.push((kind, bytes));
    }
    if format!("{:x}", hasher.finalize()) != digest {
        return Err(stale_unless_frozen(
            manifest.semantic_profile,
            anyhow::anyhow!(
                "the documents derived from graph {} do not match their recorded SHA-256 \
                 {digest}: the store or the decompiler changed since the artifact was written",
                manifest.graph_artifact_id
            ),
        ));
    }
    if manifest.ir.is_none() {
        // Layout v140: the IR of the run whose recorded documents, derived
        // from it, have just verified.
        let bytes = with_output_parts(&output, true, None, |parts| match parts {
            OutputParts::Legacy(parts) => bytes_of(parts, SemanticDocument::Ir),
            OutputParts::Provenance(parts) => bytes_of(parts, SemanticDocument::Ir),
            OutputParts::Pruned(parts) => bytes_of(parts, SemanticDocument::Ir),
        })?;
        documents.push((SemanticDocument::Ir, bytes));
    }
    let mut found = None;
    if let Ok(mut cache) = DERIVED_DOCUMENTS.lock() {
        for (kind, bytes) in documents {
            let sha = format!("{:x}", Sha256::digest(&bytes));
            let bytes = Arc::new(bytes);
            if kind as u8 == document as u8 {
                found = Some((Arc::clone(&bytes), sha.clone()));
            }
            if bytes.len() > MAX_CACHED_DERIVED_BYTES {
                continue;
            }
            // Bounded by count and by the bytes held together.
            while cache.len() >= MAX_DERIVED_DOCUMENTS
                || cache.iter().map(|entry| entry.4.len()).sum::<usize>() + bytes.len()
                    > MAX_CACHED_DERIVED_BYTES
            {
                cache.pop_front();
            }
            cache.push_back((root.to_owned(), artifact_id.to_owned(), kind, sha, bytes));
        }
    }
    found.context("the requested document is not derived")
}

fn document_name(document: SemanticDocument) -> &'static str {
    match document {
        SemanticDocument::Ir => "IR",
        SemanticDocument::Ssa => "SSA",
        SemanticDocument::Hir => "HIR",
        SemanticDocument::GoRecovery => "Go recovery",
        SemanticDocument::MachoCleanup => "Mach-O cleanup",
    }
}

fn read_blob_range(
    storage: &mut BlobStorage,
    blob: &SemanticBlob,
    offset: u64,
    end: u64,
) -> Result<Vec<u8>> {
    let mut result = Vec::with_capacity((end - offset) as usize);
    if end == offset {
        storage.seek_blob(blob, offset)?;
        return Ok(result);
    }
    let page_size = DOCUMENT_STORAGE_PAGE_BYTES as u64;
    let relevant_start = offset / page_size;
    let relevant_end = end.div_ceil(page_size);
    let legacy_pages = if blob.page_hashes.is_empty() {
        legacy_page_digests(blob)
    } else {
        None
    };
    let indexed = !blob.page_hashes.is_empty() || legacy_pages.is_some();
    let mut whole_digest = Sha256::new();
    let mut measured_pages = Vec::new();
    let pages = if indexed {
        relevant_start..relevant_end
    } else {
        0..blob.bytes.div_ceil(page_size)
    };
    let mut file = storage.seek_blob(blob, pages.start * page_size)?;
    let mut scratch = vec![0; DOCUMENT_STORAGE_PAGE_BYTES];
    for page in pages {
        let page_start = page * page_size;
        let page_end = (page_start + page_size).min(blob.bytes);
        let bytes = &mut scratch[..(page_end - page_start) as usize];
        file.read_exact(bytes)?;
        let digest = Sha256::digest(&*bytes);
        if let Some(legacy_pages) = &legacy_pages {
            ensure!(
                digest[..] == legacy_pages[page as usize],
                "SHA-256 verification failed for semantic document page {page}"
            );
        } else if indexed {
            ensure!(
                format!("{digest:x}") == blob.page_hashes[page as usize],
                "SHA-256 verification failed for semantic document page {page}"
            );
        } else {
            whole_digest.update(&*bytes);
            measured_pages.push(digest.into());
        }
        let from = offset.max(page_start);
        let to = end.min(page_end);
        if from < to {
            result.extend_from_slice(
                &bytes[(from - page_start) as usize..(to - page_start) as usize],
            );
        }
    }
    if !indexed {
        ensure!(
            format!("{:x}", whole_digest.finalize()) == blob.sha256,
            "SHA-256 verification failed for semantic document"
        );
        remember_legacy_pages(blob, measured_pages.into());
    }
    Ok(result)
}

fn legacy_page_digests(blob: &SemanticBlob) -> Option<DocumentPageDigests> {
    let mut entries = LEGACY_DOCUMENT_PAGES.lock().ok()?;
    let index = entries
        .iter()
        .position(|(key, bytes, _)| *key == blob.sha256 && *bytes == blob.bytes)?;
    let entry = entries.remove(index)?;
    let result = Arc::clone(&entry.2);
    entries.push_front(entry);
    Some(result)
}

fn remember_legacy_pages(blob: &SemanticBlob, pages: DocumentPageDigests) {
    if let Ok(mut entries) = LEGACY_DOCUMENT_PAGES.lock() {
        if entries
            .iter()
            .any(|(key, bytes, _)| *key == blob.sha256 && *bytes == blob.bytes)
        {
            return;
        }
        if entries.len() >= LEGACY_DOCUMENT_CACHE_SIZE {
            entries.pop_back();
        }
        entries.push_front((blob.sha256.clone(), blob.bytes, pages));
    }
}

pub fn read_decompilation_diagnostics(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
) -> Result<Vec<Unknown>> {
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    read_diagnostics(&mut storage, &manifest)
}

pub fn read_diagnostic_page(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    offset: usize,
    limit: usize,
) -> Result<DiagnosticPage> {
    ensure!(
        (1..=MAX_DECOMPILATION_PAGE_LINES).contains(&limit),
        "diagnostic limit must be between 1 and {MAX_DECOMPILATION_PAGE_LINES}"
    );
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    ensure!(
        offset <= manifest.unknown_count,
        "diagnostic offset is beyond the artifact"
    );
    let end = offset.saturating_add(limit).min(manifest.unknown_count);
    let unknowns = read_diagnostics(&mut storage, &manifest)?
        .into_iter()
        .skip(offset)
        .take(end - offset)
        .collect();
    Ok(DiagnosticPage {
        binary_id: manifest.binary_id.clone(),
        address,
        artifact_id: artifact_id.to_owned(),
        offset,
        unknown_count: manifest.unknown_count,
        omitted_unknowns: manifest.omitted_unknowns,
        unknowns,
        next_offset: (end < manifest.unknown_count).then_some(end),
    })
}

fn read_diagnostics(storage: &mut BlobStorage, manifest: &Manifest) -> Result<Vec<Unknown>> {
    let unknowns: Vec<Unknown> = storage.read_blob_json(&manifest.diagnostics)?;
    ensure!(
        unknowns.len() == manifest.unknown_count,
        "unexpected decompilation diagnostic count"
    );
    Ok(unknowns)
}

/// Return a pinned decompilation as the bytes of its own pack file: the
/// semantic blobs, the manifest, and the footer. The result is the same for
/// an artifact stored in a pack file and for one stored in a batch
/// container, so it can compare stores that use different layouts.
pub fn export_decompilation_pack(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    max_bytes: u64,
) -> Result<Vec<u8>> {
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    ensure!(
        !matches!(storage, BlobStorage::Loose { .. }),
        "stored decompilation predates semantic packs"
    );
    let encoded = serde_json::to_vec(&*manifest)?;
    ensure!(
        format!("{:x}", Sha256::digest(&encoded)) == artifact_id,
        "SHA-256 verification failed for semantic manifest {artifact_id}"
    );
    let payload_bytes: u64 = manifest.blobs().map(|blob| blob.bytes).sum();
    ensure!(
        payload_bytes.saturating_add(encoded.len() as u64) <= max_bytes,
        "stored decompilation pack exceeds {max_bytes} bytes"
    );
    let mut pack = Vec::new();
    for blob in manifest.blobs() {
        let start = pack.len();
        pack.resize(start + blob.bytes as usize, 0);
        storage.seek_blob(blob, 0)?.read_exact(&mut pack[start..])?;
        // The callee answers carry no digest of their own; deriving the
        // documents checks them against `documents_sha256` below.
        ensure!(
            blob.sha256.is_empty()
                || format!("{:x}", Sha256::digest(&pack[start..])) == blob.sha256,
            "SHA-256 verification failed for semantic blob {}",
            blob.sha256
        );
    }
    if manifest.callees.is_some() {
        let (document, _) = manifest
            .derived_documents()
            .next()
            .context("recorded callee answers without a derived document")?;
        // Derived afresh: the stored answers this export returns are checked.
        derive_document(root, artifact_id, &mut storage, &manifest, document, true)?;
    }
    semantic_pack::append_manifest(&mut pack, payload_bytes, &encoded)?;
    Ok(pack)
}

fn function_dir(root: &Path, binary_id: &str, address: u64) -> Result<PathBuf> {
    validate_digest(binary_id)?;
    crate::store::function_dir(root, binary_id, address)
}

fn validate_digest(digest: &str) -> Result<()> {
    ensure!(
        digest.len() == 64
            && digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "artifact identifiers must be lowercase hexadecimal SHA-256 digests"
    );
    Ok(())
}

fn content_path(directory: &Path, prefix: &str, digest: &str) -> PathBuf {
    directory.join(format!("{prefix}-{digest}.json"))
}

fn pack_path(directory: &Path, digest: &str) -> PathBuf {
    directory.join(format!("decompilation-{digest}.pack"))
}

fn decode_hashed_json<T: DeserializeOwned>(bytes: &[u8], digest: &str) -> Result<T> {
    ensure!(
        format!("{:x}", Sha256::digest(bytes)) == digest,
        "SHA-256 verification failed for semantic JSON {digest}"
    );
    serde_json::from_slice(bytes).with_context(|| format!("decoding semantic JSON {digest}"))
}

fn save_chunk(
    pack: &mut impl Write,
    bytes: &mut Vec<u8>,
    chunks: &mut Vec<LineChunk>,
    offset: usize,
    line_count: usize,
) -> Result<()> {
    bytes.push(b']');
    ensure!(
        bytes.len() <= MAX_CHUNK_BYTES,
        "serialized artifact exceeds storage limit"
    );
    pack.write_all(bytes)?;
    let blob = SemanticBlob {
        sha256: format!("{:x}", Sha256::digest(bytes.as_slice())),
        bytes: bytes.len() as u64,
        page_hashes: Vec::new(),
        derived: false,
        pack_offset: 0,
    };
    chunks.push(LineChunk {
        offset,
        line_count,
        blob,
    });
    bytes.clear();
    Ok(())
}

fn write_json_blob<T: Serialize>(pack: &mut impl Write, value: &T) -> Result<SemanticBlob> {
    encode_json_blob(pack, value, MAX_BLOB_BYTES, true)
}

/// Hash derived documents in slot order while keeping each length bounded.
struct DerivedDocuments {
    writer: BufWriter<LimitedWriter<DigestingDocument>>,
}

impl DerivedDocuments {
    fn new() -> Self {
        Self {
            writer: BufWriter::with_capacity(
                DIGEST_BUFFER_BYTES,
                LimitedWriter::new(DigestingDocument(Sha256::new()), MAX_BLOB_BYTES),
            ),
        }
    }

    fn add_callees(&mut self, encoded: &[u8]) {
        self.writer.get_mut().inner.0.update(encoded);
    }

    fn write<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<SemanticBlob> {
        serde_json::to_writer(&mut self.writer, value)?;
        // Count and hash all buffered bytes before resetting the next document's limit.
        self.writer.flush()?;
        let bytes = std::mem::take(&mut self.writer.get_mut().bytes);
        ensure!(bytes > 0, "a derived document is empty");
        Ok(SemanticBlob {
            sha256: String::new(),
            bytes,
            page_hashes: Vec::new(),
            derived: true,
            pack_offset: 0,
        })
    }

    fn finish(self) -> String {
        let (limited, buffer) = self.writer.into_parts();
        debug_assert!(buffer.is_ok_and(|bytes| bytes.is_empty()));
        let DigestingDocument(hash) = limited.inner;
        format!("{:x}", hash.finalize())
    }
}

struct DigestingDocument(Sha256);

impl Write for DigestingDocument {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A number of bytes the JSON of `line` cannot exceed.
fn line_json_bound(line: &SourceLine) -> usize {
    // Field names, punctuation and the two source-span integers together
    // take at most 128 bytes per line: 130 with all three lists, and each
    // list then holds a record with more room to spare than that. JSON can
    // escape a string byte into at most six. Each stack record fits 160,
    // each call record 128 and its bytes, and each numeric token tuple 96
    // bytes, including its comma in the array.
    const LINE_OVERHEAD: usize = 128;
    const STACK_ACCESS_BYTES: usize = 160;
    const CALL_SITE_BYTES: usize = 128;
    const TOKEN_BYTES: usize = 96;
    let SourceLine {
        text,
        source,
        call_sites,
        stack_accesses,
        tokens,
    } = line;
    let source_bytes = source.as_ref().map_or(
        0,
        |crate::decompile::SourceSpan {
             address: _,
             size: _,
             bytes,
         }| bytes.len(),
    );
    LINE_OVERHEAD
        .saturating_add(text.len().saturating_add(source_bytes).saturating_mul(6))
        .saturating_add(stack_accesses.len().saturating_mul(STACK_ACCESS_BYTES))
        .saturating_add(tokens.len().saturating_mul(TOKEN_BYTES))
        .saturating_add(call_sites.iter().fold(0usize, |total, site| {
            total.saturating_add(CALL_SITE_BYTES + site.source.bytes.len().saturating_mul(6))
        }))
}

/// Prove that the JSON sizing pass would cut every compact chunk only at
/// the line limit. A failed bound leaves all byte cuts to that same pass.
fn compact_chunks_are_line_limited(lines: &[SourceLine]) -> bool {
    for chunk in lines.chunks(MAX_DECOMPILATION_PAGE_LINES) {
        let mut bytes = 1usize;
        for line in chunk {
            // The JSON sizing loop charges one delimiter per line and a
            // closing bracket when deciding whether another line fits.
            bytes = bytes.saturating_add(line_json_bound(line).saturating_add(1));
            if bytes > MAX_CHUNK_BYTES {
                return false;
            }
        }
    }
    true
}

/// Store lines in the compact encoding, each part under its column.
fn save_compact_chunk(
    pack: &mut impl PackSink,
    lines: &[SourceLine],
    chunks: &mut Vec<LineChunk>,
    offset: usize,
) -> Result<()> {
    let parts = line_codec::encode(lines)?;
    let mut hasher = Sha256::new();
    let mut bytes = 0_u64;
    for (part, column) in parts.into_iter().zip(line_codec::COLUMNS) {
        hasher.update(&part);
        bytes += part.len() as u64;
        pack.write_owned_column(column, part)?;
    }
    ensure!(
        bytes <= MAX_CHUNK_BYTES as u64,
        "serialized artifact exceeds storage limit"
    );
    chunks.push(LineChunk {
        offset,
        line_count: lines.len(),
        blob: SemanticBlob {
            sha256: format!("{:x}", hasher.finalize()),
            bytes,
            page_hashes: Vec::new(),
            derived: false,
            pack_offset: 0,
        },
    });
    Ok(())
}

#[derive(Default)]
struct PageHashes {
    hashes: Vec<String>,
    page_digest: Sha256,
    used: usize,
}

impl PageHashes {
    fn finish_page(&mut self) {
        let digest = std::mem::take(&mut self.page_digest).finalize();
        self.hashes.push(format!("{digest:x}"));
        self.used = 0;
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            let count = input.len().min(DOCUMENT_STORAGE_PAGE_BYTES - self.used);
            self.page_digest.update(&input[..count]);
            self.used += count;
            input = &input[count..];
            if self.used == DOCUMENT_STORAGE_PAGE_BYTES {
                self.finish_page();
            }
        }
    }
}

struct LimitedWriter<W> {
    inner: W,
    bytes: u64,
    limit: u64,
}

impl<W: Write> LimitedWriter<W> {
    fn new(inner: W, limit: u64) -> Self {
        Self {
            inner,
            bytes: 0,
            limit,
        }
    }
}

impl<W: Write> Write for LimitedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() as u64 > self.limit - self.bytes {
            return Err(io::Error::other(
                "serialized artifact exceeds storage limit",
            ));
        }
        let written = self.inner.write(bytes)?;
        self.bytes += written as u64;
        Ok(written)
    }

    /// The serializer writes every token through this: one limit check
    /// per call instead of one per partial write.
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.len() as u64 > self.limit - self.bytes {
            return Err(io::Error::other(
                "serialized artifact exceeds storage limit",
            ));
        }
        self.inner.write_all(bytes)?;
        self.bytes += bytes.len() as u64;
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct HashingWriter<W> {
    target: W,
    hasher: Sha256,
    index: Option<PageHashes>,
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.target.write(bytes)?;
        let written_bytes = &bytes[..written];
        self.hasher.update(written_bytes);
        if let Some(index) = &mut self.index {
            index.update(written_bytes);
        }
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.target.flush()
    }
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = io_stats::timed(Op::Remove, || fs::remove_file(&self.0));
    }
}

fn temporary_path(directory: &Path) -> Result<PathBuf> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    Ok(directory.join(format!(
        ".semantics-{}-{now}-{serial}.tmp",
        std::process::id()
    )))
}

fn temporary_file(directory: &Path) -> Result<(TempFile, File)> {
    let path = temporary_path(directory)?;
    #[cfg(windows)]
    let file = io_stats::timed(Op::Create, || {
        crate::windows_path_trust::windows_profile::create_private_generated_file(&path)
    })?;
    #[cfg(not(windows))]
    let file = io_stats::timed(Op::Create, || {
        crate::store::private_file_options().open(&path)
    })?;
    Ok((TempFile(path), file))
}

fn encode_json_blob<T: Serialize>(
    pack: &mut impl Write,
    value: &T,
    limit: u64,
    index_pages: bool,
) -> Result<SemanticBlob> {
    let output = HashingWriter {
        target: LimitedWriter::new(pack, limit),
        hasher: Sha256::new(),
        index: index_pages.then(PageHashes::default),
    };
    let capacity = if index_pages {
        MAX_SEMANTIC_PAGE_BYTES
    } else {
        8 * 1024
    };
    // Batch serializer fragments before counting bytes or updating the digests.
    let mut writer = BufWriter::with_capacity(capacity, output);
    serde_json::to_writer(&mut writer, value)?;
    let output = writer.into_inner().map_err(|error| error.into_error())?;
    let page_hashes = output.index.map_or_else(Vec::new, |mut index| {
        if index.used > 0 {
            index.finish_page();
        }
        index.hashes
    });
    Ok(SemanticBlob {
        sha256: format!("{:x}", output.hasher.finalize()),
        bytes: output.target.bytes,
        page_hashes,
        derived: false,
        pack_offset: 0,
    })
}

#[cfg(unix)]
fn sync_directory(directory: &Path) -> Result<()> {
    io_stats::timed(Op::DirSync, || {
        File::open(directory).and_then(|directory| directory.sync_all())
    })?;
    Ok(())
}

#[cfg(not(unix))]
fn sync_directory(_directory: &Path) -> Result<()> {
    Ok(())
}

mod literal_answers;
mod literal_wire;

/// The answers one pipeline run received from its callee source.
///
/// Call recovery asks for the names and prototypes of callees through
/// [`CalleeSource`]. A sweep answers from the tables of the pinned binary,
/// which a reader of a stored artifact may no longer have: the input and its
/// snapshot can be gone. The sweep therefore records every answer that named
/// something, and a reader that derives a document replays them. The
/// pipeline is deterministic, so the replayed run asks the same questions; a
/// question the log does not hold was answered with nothing.
///
/// Encoding (LEB128 varints, strings as length and UTF-8 bytes):
///
/// ```text
/// version          4 through 8, 10 through 12
/// stack checks     v5 and v6: count and slot address deltas
///                  v7, v8, v10 through v12: zero count
/// literal answers  v6 through v8, v10 through v12: see literal_wire
/// function names   count; per name: address as a zigzag delta from the
///                  previous one (the first from the function entry), name
/// slot names       the same, for pointer slots
/// starts           count; per start: address delta, what starts there
///                  (0 a function, 1 a Go function, 2 a split-off fragment)
/// objc selectors   as the names, for Objective-C selector-reference slots
/// objc classes     as the names, for Objective-C class-reference slots
/// address protos   count; per prototype: address delta, parameters,
///                  variadic, database row
/// slot protos      the same, for pointer slots
/// import protos    count; per prototype: library, name presence and name,
///                  ordinal presence and ordinal, parameters, variadic, row
/// argument reads   count; per function: address delta, mask of the
///                  argument registers it reads
/// ```
///
/// Optional sections follow (see `Extension`). The last section written is
/// the last with a positive answer. Earlier empty sections keep their
/// position so logs from earlier profiles retain their original encoding.
mod callee_log {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::num::NonZeroU32;
    use std::sync::Arc;

    use anyhow::{Context, Result, bail, ensure};

    use super::literal_answers::{self, LiteralAnswers, LiteralRecorder};
    use super::literal_wire;
    use crate::decompile::calls::{
        Callee, CalleeSource, MsvcX64Helper, ObjcArcRegister, Pe32ImportThunk, Prototype, Start,
    };
    use crate::decompile::library_types::BodySignature;
    use crate::decompile::pair_results::SecondResult;
    use crate::decompile::return_uses::UnreadResult;
    use crate::decompile::stack_arguments::{StackReads, StackWidths};
    use crate::decompile::unwind_parts::{OwnerRow, UnwindEntry};
    use crate::ir::CallConvention;

    /// Version 2 added the starts (`CalleeSource::start`), version 3 the
    /// Objective-C selector and class references
    /// (`CalleeSource::objc_selector`, `CalleeSource::objc_class_ref`),
    /// version 4 the argument reads (`CalleeSource::argument_reads`),
    /// followed by an optional section of inferred names
    /// (`CalleeSource::inferred_name`), present only when not empty. An
    /// older log lacks answers its run did not ask for and is refused; a
    /// log of another version comes from another build (`other_version`),
    /// whose artifact the reader reports as stale.
    const VERSION: u8 = 4;
    // Logs that actually answer the new query use version 5. Historical
    // logs retain version 4 and their exact byte representation.
    const DARWIN_STACK_CHECK_VERSION: u8 = 5;
    // The same sparse body for five distinct image and ABI combinations.
    // Mach-O and ELF can select the same AArch64 profile id. The tag also
    // distinguishes the six x86-64 positions from the eight on AArch64.
    // Earlier profiles and runs with no literal answers keep v4/v5.
    const LITERAL_VERSION: u8 = 6;
    const ELF_X64_LITERAL_VERSION: u8 = 7;
    const ELF_AARCH64_LITERAL_VERSION: u8 = 8;
    // Version 9 remains unknown.
    const PE_X64_LITERAL_VERSION: u8 = 10;
    // Same graph and profile as v10, with at least one compact retry.
    const PE_X64_RETRY_VERSION: u8 = 11;
    // Scalar Mach-O x64 uses the full sparse body, without ARM64 stack checks.
    const MACHO_X64_LITERAL_VERSION: u8 = 12;

    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    pub(super) enum LiteralVersion {
        #[default]
        MachoAarch64 = LITERAL_VERSION,
        ElfX64 = ELF_X64_LITERAL_VERSION,
        ElfAarch64 = ELF_AARCH64_LITERAL_VERSION,
        PeX64 = PE_X64_LITERAL_VERSION,
        PeX64Retry = PE_X64_RETRY_VERSION,
        MachoX64 = MACHO_X64_LITERAL_VERSION,
    }

    impl LiteralVersion {
        fn from_byte(version: u8) -> Option<Self> {
            match version {
                LITERAL_VERSION => Some(Self::MachoAarch64),
                ELF_X64_LITERAL_VERSION => Some(Self::ElfX64),
                ELF_AARCH64_LITERAL_VERSION => Some(Self::ElfAarch64),
                PE_X64_LITERAL_VERSION => Some(Self::PeX64),
                PE_X64_RETRY_VERSION => Some(Self::PeX64Retry),
                MACHO_X64_LITERAL_VERSION => Some(Self::MachoX64),
                _ => None,
            }
        }

        fn check_stack_count(self, count: usize) -> Result<()> {
            if count != 0 {
                match self {
                    Self::MachoAarch64 => {}
                    Self::MachoX64 => {
                        bail!("Mach-O x64 literal answers cannot include Darwin stack checks")
                    }
                    Self::ElfX64 | Self::ElfAarch64 => {
                        bail!("ELF literal answers cannot include Darwin stack checks")
                    }
                    Self::PeX64 | Self::PeX64Retry => {
                        bail!("PE literal answers cannot include Darwin stack checks")
                    }
                }
            }
            Ok(())
        }
    }

    /// Whether `bytes` is a callee log of another version than this
    /// build's.
    pub(crate) fn other_version(bytes: &[u8]) -> bool {
        bytes.first().is_some_and(|&version| {
            !matches!(version, VERSION | DARWIN_STACK_CHECK_VERSION)
                && LiteralVersion::from_byte(version).is_none()
        })
    }
    /// The longest name or library one entry may hold.
    pub(super) const MAX_STRING_BYTES: u64 = 64 * 1024;

    type ImportKey = (String, Option<String>, Option<u16>);

    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    pub(crate) struct CalleeLog {
        darwin_stack_checks: BTreeMap<u64, ()>,
        /// Set only for a nonempty literal section.
        literal_version: LiteralVersion,
        literals: Option<Box<LiteralAnswers>>,
        literal_error: Option<&'static str>,
        names: BTreeMap<u64, String>,
        slot_names: BTreeMap<u64, String>,
        starts: BTreeMap<u64, Start>,
        objc_selectors: BTreeMap<u64, String>,
        objc_classes: BTreeMap<u64, String>,
        address_prototypes: BTreeMap<u64, Prototype>,
        slot_prototypes: BTreeMap<u64, Prototype>,
        import_prototypes: BTreeMap<ImportKey, Prototype>,
        argument_reads: BTreeMap<u64, u32>,
        /// `CalleeSource::inferred_name` answers. Encoded after the argument
        /// reads only when there is one, so a log without any keeps its
        /// encoding byte for byte.
        inferred_names: BTreeMap<u64, String>,
        /// The answers of callee-names v7 (`CalleeSource::defined_name`,
        /// `name_evidence`, `data_slot_name`, `delay_thunk`,
        /// `delay_target`): encoded after the inferred names, which are
        /// then written even when empty, only when there is one, so a log
        /// without any keeps its encoding byte for byte.
        extension: Extension,
    }

    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    struct Extension {
        defined_names: BTreeMap<u64, String>,
        name_evidence: BTreeMap<u64, String>,
        data_slot_names: BTreeMap<u64, String>,
        /// Entry to (tail merge, row).
        delay_thunks: BTreeMap<u64, (u64, u64)>,
        /// Row to (tail merge, import name).
        delay_targets: BTreeMap<u64, (u64, String)>,
        objc_arc_registers: BTreeMap<u64, ObjcArcRegister>,
        /// Control Flow Guard dispatches a semantic row 81 run was told of
        /// (`CalleeSource::guard_dispatch_start` as 0, `guard_dispatch_slot`
        /// as 1): encoded after the ARC section, which is then written even
        /// when empty, only when there is one.
        guard_dispatch: BTreeMap<u64, u8>,
        /// `CalleeSource::resource_note` answers, by query (semantic row
        /// 82). Encoded after the ARC registers, which are then written
        /// even when empty, only when there is one.
        resource_notes: BTreeMap<u64, String>,
        /// `CalleeSource::body_signature` answers (the callee-types layer),
        /// by callee entry, as JSON. Encoded after the resource notes, which
        /// are then written even when empty, only when there is one.
        body_signatures: BTreeMap<u64, String>,
        /// `CalleeSource::unread_result` answers (the return-types layer),
        /// by function entry, as JSON. Encoded after the callee signatures,
        /// which are then written even when empty, only when there is one.
        unread_results: BTreeMap<u64, String>,
        /// `CalleeSource::pe32_import_thunk` answers (semantic row 84), by
        /// thunk: the slot, the library, then the name and the ordinal, each
        /// with a presence flag. Encoded after the unread results, which
        /// are then written even when empty, only when there is one.
        pe32_thunks: BTreeMap<u64, Pe32ImportThunk>,
        /// `CalleeSource::msvc_x64_helper` answers (the use-types layer),
        /// by address, each as its code (`MsvcX64Helper::code`). Encoded
        /// after the PE32 thunks, which are then written even when empty,
        /// only when there is one.
        msvc_x64_helpers: BTreeMap<u64, MsvcX64Helper>,
        /// `CalleeSource::second_result` answers (the pair-results layer),
        /// by function entry, as JSON. Encoded after the run-time routines,
        /// which are then written even when empty, only when there is one.
        second_results: BTreeMap<u64, String>,
        /// `CalleeSource::closed_argument_reads` answers (the valid-C
        /// layer), by callee entry. Encoded after the second results, which
        /// are then written even when empty, only when there is one.
        closed_argument_reads: BTreeMap<u64, u32>,
        /// The `true` answers of `CalleeSource::called_start` (the
        /// called-starts layer), by address: bit 0 for Thumb and bit 1 for
        /// A32. Encoded after the closed argument reads.
        called_starts: BTreeMap<u64, u8>,
        /// `CalleeSource::unwind_entry` answers (the unwind-parts layer),
        /// by function entry, as JSON, then `CalleeSource::unwind_owner`
        /// answers, by address, as JSON: one section after the called
        /// starts, which are then written even when empty, only when there
        /// is one answer of either.
        unwind_entries: BTreeMap<u64, String>,
        unwind_owners: BTreeMap<u64, String>,
        /// The `true` answers of `CalleeSource::exported_entry` (the
        /// call-boundaries layer), by entry, then the
        /// `CalleeSource::stack_argument_reads` answers, by address, as the
        /// register mask and the stack slot mask: one section after the
        /// unwind answers, which are then written even when empty, only when
        /// there is one answer of either.
        exported_entries: BTreeMap<u64, ()>,
        stack_reads: BTreeMap<u64, (u32, u32)>,
        /// The `CalleeSource::float_argument_reads` answers (the
        /// floats-and-saves layer), by address, then the
        /// `CalleeSource::saved_vector_registers` answers, by entry: one
        /// section after the call-boundaries answers, which are then written
        /// even when empty, only when there is one answer of either.
        float_reads: BTreeMap<u64, u8>,
        vector_saves: BTreeMap<u64, u16>,
        /// The same-answers layer's answers: the `true` answers of
        /// `CalleeSource::returns_void`, by address or slot (`VOID_ADDRESS`
        /// for a callee asked by address, `VOID_SLOT` by slot), then the
        /// `CalleeSource::string_at` answers, by address, as a wide flag and
        /// the text, the `CalleeSource::data_name` answers, by address, the
        /// `CalleeSource::unread_result_handed_on` answers, by entry, as
        /// JSON, then the `true` answer of
        /// `CalleeSource::arm32_vfp_arguments` as one flag byte: one section
        /// after the floats-and-saves answers, which are then written even
        /// when empty, only when there is one answer of any.
        void_returns: BTreeMap<u64, u8>,
        strings: BTreeMap<u64, (String, bool)>,
        data_names: BTreeMap<u64, String>,
        handed_on: BTreeMap<u64, String>,
        vfp_arguments: bool,
        /// Only recorded with a positive VFP answer under bit 116.
        /// Flags 0 and 1 keep their previous meaning on every profile.
        arm32_output_layout: bool,
        /// Positive ARM32 tail-entry evidence from reachable discovery.
        /// The mode bits are the same as in the direct-call section.
        arm32_tail_entries: BTreeMap<u64, u8>,
        /// Byte extents of incoming x86-64 stack reads, when queried.
        stack_widths: BTreeMap<u64, StackWidths>,
        /// Nonzero `CalleeSource::call_pointers` answers by entry (bit 123).
        call_pointers: BTreeMap<u64, u16>,
        /// Nonzero `CalleeSource::call_widths` answers by entry (bit 124).
        call_widths: BTreeMap<u64, u16>,
        /// Nonzero SysV x86-64 string slot masks by entry (bit 113).
        string_slots: BTreeMap<u64, u8>,
        /// A positive ELF i386 stack-entry answer for this graph only.
        /// Unasked and negative answers both replay as false and append
        /// nothing, preserving earlier logs byte for byte.
        elf_i386_entry: Option<NonZeroU32>,
        /// Nonempty `CalleeSource::caller_structs` answers by entry (bit
        /// 107). Written after the ELF i386 entry, which is then written as
        /// zero when there is none.
        caller_structs: BTreeMap<u64, crate::decompile::calls::CallerStructs>,
        /// Nonzero `CalleeSource::caller_widths` answers by entry (bit 95).
        /// Written after the structure answers, which are then written
        /// even when empty.
        caller_widths: BTreeMap<u64, u16>,
        /// Nonempty `CalleeSource::forwarded_pointers` answers by entry (bit
        /// 96). Written after the caller widths, which are then written even
        /// when empty.
        forwarded_pointers: BTreeMap<u64, crate::decompile::calls::CallerStructs>,
        /// `CalleeSource::itanium_name` answers (bit 98), by the kind and
        /// key of the table name (`TableName::parts`): the printed name
        /// asked about and the decoded spelling. Written after the
        /// forwarded pointers, which are then written even when empty.
        ///
        /// One table name can be asked about by more than one printed
        /// form: `name` prints the table's printed name and
        /// `function_start` its `c_identifier`, which is another text for
        /// a printed name that ends in `::`. Each form asked about is an
        /// answer of its own, in the order of the forms, so that a replay
        /// answers every question of the run as the source did.
        itanium_names: BTreeMap<(u8, u64), Vec<(String, String)>>,
        /// `CalleeSource::mips_gp` answer (R5900/MIPS `$gp` constant base).
        /// Written after the Itanium names, which are then written even when
        /// empty, so logs without console answers keep their encoding.
        mips_gp: Option<u64>,
        /// `CalleeSource::power_small_data` answer (GameCube/Wii DOL `r13`
        /// and `r2` small-data bases). Written last, after `mips_gp` when
        /// there is one, under tag 2 with a presence byte (bit 0: `r13`,
        /// bit 1: `r2`), only when either base is known.
        power_small_data: (Option<u64>, Option<u64>),
    }

    /// `Extension::void_returns`: the callee was asked by its address.
    const VOID_ADDRESS: u8 = 1;
    /// `Extension::void_returns`: the callee was asked by its slot.
    const VOID_SLOT: u8 = 2;

    impl Extension {
        fn is_empty(&self) -> bool {
            self.defined_names.is_empty()
                && self.name_evidence.is_empty()
                && self.data_slot_names.is_empty()
                && self.delay_thunks.is_empty()
                && self.delay_targets.is_empty()
                && self.objc_arc_registers.is_empty()
                && self.guard_dispatch.is_empty()
                && self.resource_notes.is_empty()
                && self.body_signatures.is_empty()
                && self.unread_results.is_empty()
                && self.pe32_thunks.is_empty()
                && self.msvc_x64_helpers.is_empty()
                && self.second_results.is_empty()
                && self.closed_argument_reads.is_empty()
                && self.called_starts.is_empty()
                && self.unwind_entries.is_empty()
                && self.unwind_owners.is_empty()
                && self.exported_entries.is_empty()
                && self.stack_reads.is_empty()
                && self.float_reads.is_empty()
                && self.vector_saves.is_empty()
                && self.void_returns.is_empty()
                && self.strings.is_empty()
                && self.data_names.is_empty()
                && self.handed_on.is_empty()
                && !self.vfp_arguments
                && self.arm32_tail_entries.is_empty()
                && self.stack_widths.is_empty()
                && self.call_pointers.is_empty()
                && self.call_widths.is_empty()
                && self.string_slots.is_empty()
                && self.elf_i386_entry.is_none()
                && self.caller_structs.is_empty()
                && self.caller_widths.is_empty()
                && self.forwarded_pointers.is_empty()
                && self.itanium_names.is_empty()
                && self.mips_gp.is_none()
                && self.power_small_data == (None, None)
        }

        fn encode(&self, out: &mut Vec<u8>, entry: u64) {
            push_names(out, &self.defined_names, entry);
            push_names(out, &self.name_evidence, entry);
            push_names(out, &self.data_slot_names, entry);
            push_varint(out, self.delay_thunks.len() as u64);
            let mut previous = entry;
            for (&thunk, &(merge, row)) in &self.delay_thunks {
                push_varint(out, zigzag(thunk.wrapping_sub(previous) as i64));
                push_varint(out, zigzag(merge.wrapping_sub(entry) as i64));
                push_varint(out, zigzag(row.wrapping_sub(entry) as i64));
                previous = thunk;
            }
            push_varint(out, self.delay_targets.len() as u64);
            let mut previous = entry;
            for (&row, (merge, name)) in &self.delay_targets {
                push_varint(out, zigzag(row.wrapping_sub(previous) as i64));
                push_varint(out, zigzag(merge.wrapping_sub(entry) as i64));
                push_str(out, name);
                previous = row;
            }
            let has_small_data = self.power_small_data != (None, None);
            let consoles = self.mips_gp.is_some() || has_small_data;
            let itanium = !self.itanium_names.is_empty() || consoles;
            let forwarded = !self.forwarded_pointers.is_empty() || itanium;
            let caller_widths = !self.caller_widths.is_empty() || forwarded;
            let structs = !self.caller_structs.is_empty() || caller_widths;
            let slots = !self.string_slots.is_empty() || self.elf_i386_entry.is_some() || structs;
            let call_widths = !self.call_widths.is_empty() || slots;
            let pointers = !self.call_pointers.is_empty() || call_widths;
            let widths = !self.stack_widths.is_empty() || pointers;
            let same = !self.void_returns.is_empty()
                || !self.strings.is_empty()
                || !self.data_names.is_empty()
                || !self.handed_on.is_empty()
                || self.vfp_arguments
                || !self.arm32_tail_entries.is_empty()
                || widths;
            let floats = !self.float_reads.is_empty() || !self.vector_saves.is_empty() || same;
            let boundaries =
                !self.exported_entries.is_empty() || !self.stack_reads.is_empty() || floats;
            let unwind =
                !self.unwind_entries.is_empty() || !self.unwind_owners.is_empty() || boundaries;
            let called = !self.called_starts.is_empty() || unwind;
            let closed = !self.closed_argument_reads.is_empty() || called;
            let second = !self.second_results.is_empty() || closed;
            let helpers = !self.msvc_x64_helpers.is_empty() || second;
            let thunks = !self.pe32_thunks.is_empty() || helpers;
            let later = !self.unread_results.is_empty() || thunks;
            if !self.objc_arc_registers.is_empty()
                || !self.guard_dispatch.is_empty()
                || !self.resource_notes.is_empty()
                || !self.body_signatures.is_empty()
                || later
            {
                push_varint(out, self.objc_arc_registers.len() as u64);
                let mut previous = entry;
                for (&target, &answer) in &self.objc_arc_registers {
                    push_varint(out, zigzag(target.wrapping_sub(previous) as i64));
                    out.push(answer.index | (u8::from(answer.retain) << 7));
                    previous = target;
                }
            }
            if !self.guard_dispatch.is_empty()
                || !self.resource_notes.is_empty()
                || !self.body_signatures.is_empty()
                || later
            {
                push_varint(out, self.guard_dispatch.len() as u64);
                let mut previous = entry;
                for (&address, &kind) in &self.guard_dispatch {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    out.push(kind);
                    previous = address;
                }
            }
            if !self.resource_notes.is_empty() || !self.body_signatures.is_empty() || later {
                push_names(out, &self.resource_notes, 0);
            }
            if !self.body_signatures.is_empty() || later {
                push_names(out, &self.body_signatures, entry);
            }
            if later {
                push_names(out, &self.unread_results, entry);
            }
            if thunks {
                push_varint(out, self.pe32_thunks.len() as u64);
                let mut previous = entry;
                for (&thunk, answer) in &self.pe32_thunks {
                    push_varint(out, zigzag(thunk.wrapping_sub(previous) as i64));
                    push_varint(out, zigzag(answer.slot.wrapping_sub(entry) as i64));
                    push_str(out, &answer.library);
                    match &answer.name {
                        Some(name) => {
                            out.push(1);
                            push_str(out, name);
                        }
                        None => out.push(0),
                    }
                    match answer.ordinal {
                        Some(ordinal) => {
                            out.push(1);
                            push_varint(out, u64::from(ordinal));
                        }
                        None => out.push(0),
                    }
                    previous = thunk;
                }
            }
            if helpers {
                push_varint(out, self.msvc_x64_helpers.len() as u64);
                let mut previous = entry;
                for (&address, &helper) in &self.msvc_x64_helpers {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    out.push(helper.code());
                    previous = address;
                }
            }
            if second {
                push_names(out, &self.second_results, entry);
            }
            if closed {
                push_varint(out, self.closed_argument_reads.len() as u64);
                let mut previous = entry;
                for (&address, &mask) in &self.closed_argument_reads {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    push_varint(out, u64::from(mask));
                    previous = address;
                }
            }
            if called {
                push_arm32_starts(out, entry, &self.called_starts);
            }
            if unwind {
                push_names(out, &self.unwind_entries, entry);
                push_names(out, &self.unwind_owners, entry);
            }
            if boundaries {
                push_varint(out, self.exported_entries.len() as u64);
                let mut previous = entry;
                for &address in self.exported_entries.keys() {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    previous = address;
                }
                push_varint(out, self.stack_reads.len() as u64);
                let mut previous = entry;
                for (&address, &(registers, slots)) in &self.stack_reads {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    push_varint(out, u64::from(registers));
                    push_varint(out, u64::from(slots));
                    previous = address;
                }
            }
            if floats {
                push_varint(out, self.float_reads.len() as u64);
                let mut previous = entry;
                for (&address, &mask) in &self.float_reads {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    push_varint(out, u64::from(mask));
                    previous = address;
                }
                push_varint(out, self.vector_saves.len() as u64);
                let mut previous = entry;
                for (&address, &mask) in &self.vector_saves {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    push_varint(out, u64::from(mask));
                    previous = address;
                }
            }
            if same {
                push_varint(out, self.void_returns.len() as u64);
                let mut previous = entry;
                for (&address, &kinds) in &self.void_returns {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    out.push(kinds);
                    previous = address;
                }
                push_varint(out, self.strings.len() as u64);
                let mut previous = entry;
                for (&address, (text, wide)) in &self.strings {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    out.push(u8::from(*wide));
                    push_str(out, text);
                    previous = address;
                }
                push_names(out, &self.data_names, entry);
                push_names(out, &self.handed_on, entry);
                out.push(u8::from(self.vfp_arguments) | (u8::from(self.arm32_output_layout) << 1));
            }
            if !self.arm32_tail_entries.is_empty() || widths {
                push_arm32_starts(out, entry, &self.arm32_tail_entries);
            }
            if widths {
                push_varint(out, self.stack_widths.len() as u64);
                let mut previous = entry;
                for (&address, widths) in &self.stack_widths {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    out.push(u8::from(widths.exact));
                    out.extend_from_slice(&widths.bytes);
                    previous = address;
                }
            }
            if pointers {
                push_masks(out, entry, &self.call_pointers);
            }
            if call_widths {
                push_masks(out, entry, &self.call_widths);
            }
            if slots {
                push_masks(out, entry, &self.string_slots);
            }
            if let Some(address) = self.elf_i386_entry {
                push_varint(out, u64::from(address.get()));
            } else if structs {
                push_varint(out, 0);
            }
            if structs {
                push_parameter_rows(out, entry, &self.caller_structs);
            }
            if caller_widths {
                push_masks(out, entry, &self.caller_widths);
            }
            if forwarded {
                push_parameter_rows(out, entry, &self.forwarded_pointers);
            }
            if itanium {
                let count: usize = self.itanium_names.values().map(Vec::len).sum();
                push_varint(out, count as u64);
                for (&(kind, key), forms) in &self.itanium_names {
                    for (shown, spelled) in forms {
                        out.push(kind);
                        push_varint(out, zigzag(key.wrapping_sub(entry) as i64));
                        push_str(out, shown);
                        push_str(out, spelled);
                    }
                }
            }
            if let Some(gp) = self.mips_gp {
                out.push(1);
                push_varint(out, gp);
            }
            if has_small_data {
                let (r13, r2) = self.power_small_data;
                out.push(2);
                out.push(u8::from(r13.is_some()) | (u8::from(r2.is_some()) << 1));
                for base in [r13, r2].into_iter().flatten() {
                    push_varint(out, base);
                }
            }
        }

        fn decode(input: &mut Reader<'_>, entry: u64, positions: u32) -> Result<Self> {
            let defined_names = read_keyed(input, entry, Reader::string)?;
            let name_evidence = read_keyed(input, entry, Reader::string)?;
            let data_slot_names = read_keyed(input, entry, Reader::string)?;
            let delay_thunks = read_keyed(input, entry, |input| {
                let merge = entry.wrapping_add(unzigzag(input.varint()?) as u64);
                let row = entry.wrapping_add(unzigzag(input.varint()?) as u64);
                Ok((merge, row))
            })?;
            let delay_targets = read_keyed(input, entry, |input| {
                let merge = entry.wrapping_add(unzigzag(input.varint()?) as u64);
                Ok((merge, input.string()?))
            })?;
            let objc_arc_registers = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let byte = input.byte()?;
                    let index = byte & 0x7f;
                    ensure!(
                        matches!(index, 0..=15 | 19..=28),
                        "callee answer has an invalid Objective-C ARC register"
                    );
                    Ok(ObjcArcRegister {
                        index,
                        retain: byte & 0x80 != 0,
                    })
                })?;
                // Empty only when resource notes follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty ARC section"
                );
                answers
            };
            let guard_dispatch = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let kind = input.byte()?;
                    ensure!(
                        kind <= 1,
                        "callee answer has an invalid guard dispatch kind"
                    );
                    Ok(kind)
                })?;
                // Empty only when resource notes follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty guard dispatch section"
                );
                answers
            };
            let resource_notes = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let notes = read_keyed(input, 0, Reader::string)?;
                // Empty only when callee signatures follow: one encoding.
                ensure!(
                    !notes.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty resource section"
                );
                notes
            };
            let body_signatures = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let signatures = read_keyed(input, entry, |input| {
                    let json = input.string()?;
                    serde_json::from_str::<BodySignature>(&json)
                        .context("callee answer has an invalid callee signature")?;
                    Ok(json)
                })?;
                // Empty only when unread results follow: one encoding.
                ensure!(
                    !signatures.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty callee signature section"
                );
                signatures
            };
            let unread_results = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let json = input.string()?;
                    serde_json::from_str::<UnreadResult>(&json)
                        .context("callee answer has an invalid unread result")?;
                    Ok(json)
                })?;
                // Empty only when a later section follows: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty unread result section"
                );
                answers
            };
            let pe32_thunks = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let slot = entry.wrapping_add(unzigzag(input.varint()?) as u64);
                    let library = input.string()?;
                    let name = input.option(Reader::string)?;
                    let ordinal = input.option(|input| {
                        u16::try_from(input.varint()?).context("import ordinal is too large")
                    })?;
                    Ok(Pe32ImportThunk {
                        slot,
                        library,
                        name,
                        ordinal,
                    })
                })?;
                // Empty only when the run-time routines follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty PE32 thunk section"
                );
                answers
            };
            let msvc_x64_helpers = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let code = input.byte()?;
                    MsvcX64Helper::of_code(code)
                        .context("callee answer has an unknown run-time routine")
                })?;
                // Empty only when second results follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty run-time routine section"
                );
                answers
            };
            let second_results = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let json = input.string()?;
                    serde_json::from_str::<SecondResult>(&json)
                        .context("callee answer has an invalid second result")?;
                    Ok(json)
                })?;
                // Empty only when closed argument reads follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty second result section"
                );
                answers
            };
            let closed_argument_reads = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    u32::try_from(input.varint()?).context("argument read mask is too large")
                })?;
                // Empty only when called starts follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty closed argument read section"
                );
                answers
            };
            let called_starts = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let modes = input.byte()?;
                    ensure!(
                        (1..=3).contains(&modes),
                        "callee answer has an invalid called-start set"
                    );
                    Ok(modes)
                })?;
                // Empty only when unwind answers follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty called-start section"
                );
                answers
            };
            let (unwind_entries, unwind_owners) = if input.0.is_empty() {
                (BTreeMap::new(), BTreeMap::new())
            } else {
                let entries = read_keyed(input, entry, |input| {
                    let json = input.string()?;
                    serde_json::from_str::<UnwindEntry>(&json)
                        .context("callee answer has an invalid unwind entry")?;
                    Ok(json)
                })?;
                let owners = read_keyed(input, entry, |input| {
                    let json = input.string()?;
                    serde_json::from_str::<OwnerRow>(&json)
                        .context("callee answer has an invalid unwind owner")?;
                    Ok(json)
                })?;
                // Empty only when call-boundaries answers follow: one
                // encoding.
                ensure!(
                    !entries.is_empty() || !owners.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty unwind section"
                );
                (entries, owners)
            };
            let (exported_entries, stack_reads) = if input.0.is_empty() {
                (BTreeMap::new(), BTreeMap::new())
            } else {
                let exported = read_keyed(input, entry, |_| Ok(()))?;
                let reads = read_keyed(input, entry, |input| {
                    let registers = u32::try_from(input.varint()?)
                        .context("argument read mask is too large")?;
                    let slots =
                        u32::try_from(input.varint()?).context("stack read mask is too large")?;
                    Ok((registers, slots))
                })?;
                // Empty only when floats-and-saves answers follow: one
                // encoding.
                ensure!(
                    !exported.is_empty() || !reads.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty call-boundaries section"
                );
                (exported, reads)
            };
            let (float_reads, vector_saves) = if input.0.is_empty() {
                (BTreeMap::new(), BTreeMap::new())
            } else {
                let reads = read_keyed(input, entry, |input| {
                    u8::try_from(input.varint()?).context("float read mask is too large")
                })?;
                let saves = read_keyed(input, entry, |input| {
                    u16::try_from(input.varint()?).context("vector save mask is too large")
                })?;
                // Empty only when same-answers answers follow: one
                // encoding.
                ensure!(
                    !reads.is_empty() || !saves.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty floats-and-saves section"
                );
                (reads, saves)
            };
            let (void_returns, strings, data_names, handed_on, vfp_arguments, arm32_output_layout) =
                if input.0.is_empty() {
                    (
                        BTreeMap::new(),
                        BTreeMap::new(),
                        BTreeMap::new(),
                        BTreeMap::new(),
                        false,
                        false,
                    )
                } else {
                    let voids = read_keyed(input, entry, |input| {
                        let kinds = input.byte()?;
                        ensure!(
                            (1..=VOID_ADDRESS | VOID_SLOT).contains(&kinds),
                            "callee answer has an invalid void-result set"
                        );
                        Ok(kinds)
                    })?;
                    let strings = read_keyed(input, entry, |input| {
                        let wide = match input.byte()? {
                            0 => false,
                            1 => true,
                            _ => bail!("callee answer has an invalid string width"),
                        };
                        Ok((input.string()?, wide))
                    })?;
                    let names = read_keyed(input, entry, Reader::string)?;
                    let handed_on = read_keyed(input, entry, |input| {
                        let json = input.string()?;
                        serde_json::from_str::<UnreadResult>(&json)
                            .context("callee answer has an invalid handed-on unread result")?;
                        Ok(json)
                    })?;
                    let (vfp, layout) = match input.byte()? {
                        0 => (false, false),
                        1 => (true, false),
                        // Four positions require a matching ARM32 ELF graph.
                        // The selected profile is checked below as well.
                        3 if positions == 4 => (true, true),
                        _ => bail!("callee answer has an invalid VFP argument flag"),
                    };
                    ensure!(
                        !voids.is_empty()
                            || !strings.is_empty()
                            || !names.is_empty()
                            || !handed_on.is_empty()
                            || vfp
                            || !input.0.is_empty(),
                        "callee answers have an empty same-answers section"
                    );
                    (voids, strings, names, handed_on, vfp, layout)
                };
            let arm32_tail_entries = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let entries = read_keyed(input, entry, |input| {
                    let modes = input.byte()?;
                    ensure!(
                        (1..=3).contains(&modes),
                        "callee answer has an invalid ARM32 tail-entry mode"
                    );
                    Ok(modes)
                })?;
                ensure!(
                    !entries.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty ARM32 tail-entry section"
                );
                entries
            };
            let stack_widths = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let entries = read_keyed(input, entry, |input| {
                    let exact = match input.byte()? {
                        0 => false,
                        1 => true,
                        _ => bail!("callee answer has an invalid stack-width flag"),
                    };
                    let mut widths = StackWidths {
                        exact,
                        ..StackWidths::default()
                    };
                    for width in &mut widths.bytes {
                        *width = input.byte()?;
                        ensure!(*width <= 8, "callee stack read exceeds one slot");
                    }
                    Ok(widths)
                })?;
                ensure!(
                    !entries.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty stack-width section"
                );
                entries
            };
            let call_pointers = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let entries = read_keyed(input, entry, |input| {
                    let mask =
                        u16::try_from(input.varint()?).context("pointer mask is too large")?;
                    let pointers = mask & 0xff;
                    let bytes = mask >> 8;
                    ensure!(
                        (1..1 << positions).contains(&pointers) && bytes & !pointers == 0,
                        "callee answer has an invalid pointer mask"
                    );
                    Ok(mask)
                })?;
                ensure!(
                    !entries.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty call-pointer section"
                );
                entries
            };
            let call_widths = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let entries = read_keyed(input, entry, |input| {
                    let mask = u16::try_from(input.varint()?).context("width mask is too large")?;
                    ensure!(
                        (1..1 << (2 * positions)).contains(&u32::from(mask)),
                        "callee answer has an invalid width mask"
                    );
                    Ok(mask)
                })?;
                ensure!(
                    !entries.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty call-width section"
                );
                entries
            };
            let string_slots = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let entries = read_keyed(input, entry, |input| {
                    let mask = input.byte()?;
                    ensure!(
                        (1..=0x3f).contains(&mask),
                        "callee answer has an invalid string-slot mask"
                    );
                    Ok(mask)
                })?;
                ensure!(
                    !entries.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty string-slot section"
                );
                entries
            };
            let elf_i386_entry = if input.0.is_empty() {
                None
            } else {
                let address = u32::try_from(input.varint()?).context("invalid ELF i386 entry")?;
                // Zero only stands in for no entry before later answers.
                ensure!(
                    address != 0 || !input.0.is_empty(),
                    "invalid ELF i386 entry"
                );
                NonZeroU32::new(address)
            };
            let caller_structs = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let entries = read_parameter_rows(input, entry, positions, "structure")?;
                ensure!(
                    !entries.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty structure section"
                );
                entries
            };
            let caller_widths = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let entries = read_keyed(input, entry, |input| {
                    let mask =
                        u16::try_from(input.varint()?).context("caller width mask is too large")?;
                    ensure!(
                        (1..1 << (2 * positions.min(4))).contains(&u32::from(mask)),
                        "callee answer has an invalid caller width mask"
                    );
                    Ok(mask)
                })?;
                ensure!(
                    !entries.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty caller-width section"
                );
                entries
            };
            let forwarded_pointers = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let entries = read_parameter_rows(input, entry, positions, "pointer")?;
                ensure!(
                    !entries.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty forwarded-pointer section"
                );
                entries
            };
            let mut itanium_names: BTreeMap<(u8, u64), Vec<(String, String)>> = BTreeMap::new();
            if !input.0.is_empty() {
                let count = input.count()?;
                ensure!(
                    count != 0 || !input.0.is_empty(),
                    "callee answers have an empty Itanium-name section"
                );
                for _ in 0..count {
                    let kind = input.byte()?;
                    ensure!(kind < 4, "callee answer names an unknown table");
                    let key = entry.wrapping_add(unzigzag(input.varint()?) as u64);
                    let shown = input.string()?;
                    // By table name, then by the form asked about.
                    let last = itanium_names.last_key_value();
                    ensure!(
                        last.is_none_or(|(&name, forms)| {
                            let form = forms.last().map(|(asked, _)| asked.as_str());
                            (name, form) < ((kind, key), Some(shown.as_str()))
                        }),
                        "callee answers are not in table-name order"
                    );
                    let spelled = input.string()?;
                    ensure!(
                        !spelled.is_empty(),
                        "callee answers spell a name as the empty text"
                    );
                    let forms = itanium_names.entry((kind, key)).or_default();
                    forms.push((shown, spelled));
                }
            }
            // Tagged console answers, in tag order: 1 = `mips_gp`, 2 = the
            // PowerPC small-data bases.
            let mut mips_gp = None;
            let mut power_small_data = (None, None);
            let mut last_tag = 0;
            while !input.0.is_empty() {
                let tag = input.byte()?;
                ensure!(
                    tag > last_tag,
                    "callee answer has an invalid or repeated tag"
                );
                last_tag = tag;
                match tag {
                    1 => mips_gp = Some(input.varint()?),
                    2 => {
                        let present = input.byte()?;
                        ensure!(
                            matches!(present, 1..=3),
                            "callee answer has invalid small-data bases"
                        );
                        let r13 = if present & 1 != 0 {
                            Some(input.varint()?)
                        } else {
                            None
                        };
                        let r2 = if present & 2 != 0 {
                            Some(input.varint()?)
                        } else {
                            None
                        };
                        power_small_data = (r13, r2);
                    }
                    _ => anyhow::bail!("callee answer has an unknown tag {tag}"),
                }
            }
            let extension = Self {
                defined_names,
                name_evidence,
                data_slot_names,
                delay_thunks,
                delay_targets,
                objc_arc_registers,
                guard_dispatch,
                resource_notes,
                body_signatures,
                unread_results,
                pe32_thunks,
                msvc_x64_helpers,
                second_results,
                closed_argument_reads,
                called_starts,
                unwind_entries,
                unwind_owners,
                exported_entries,
                stack_reads,
                float_reads,
                vector_saves,
                void_returns,
                strings,
                data_names,
                handed_on,
                vfp_arguments,
                arm32_output_layout,
                arm32_tail_entries,
                stack_widths,
                call_pointers,
                call_widths,
                string_slots,
                elf_i386_entry,
                caller_structs,
                caller_widths,
                forwarded_pointers,
                itanium_names,
                mips_gp,
                power_small_data,
            };
            ensure!(
                !extension.is_empty(),
                "callee answers have an empty section"
            );
            Ok(extension)
        }
    }

    /// Answers that name a prototype row and parameter for each position:
    /// the positions as a mask, then the row and the parameter of each.
    fn push_parameter_rows(
        out: &mut Vec<u8>,
        entry: u64,
        answers: &BTreeMap<u64, crate::decompile::calls::CallerStructs>,
    ) {
        push_varint(out, answers.len() as u64);
        let mut previous = entry;
        for (&address, answer) in answers {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            let mask = answer
                .0
                .iter()
                .enumerate()
                .filter(|(_, known)| known.is_some())
                .fold(0u8, |mask, (i, _)| mask | 1 << i);
            out.push(mask);
            for &(row, param) in answer.0.iter().flatten() {
                push_varint(out, u64::from(row));
                out.push(param);
            }
            previous = address;
        }
    }

    /// The answers [`push_parameter_rows`] writes; `what` names their kind
    /// in an error.
    fn read_parameter_rows(
        input: &mut Reader<'_>,
        entry: u64,
        positions: u32,
        what: &str,
    ) -> Result<BTreeMap<u64, crate::decompile::calls::CallerStructs>> {
        read_keyed(input, entry, |input| {
            let mask = input.byte()?;
            ensure!(
                (1..1u32 << positions.min(6)).contains(&u32::from(mask)),
                "callee answer has an invalid {what} mask"
            );
            let mut answer = crate::decompile::calls::CallerStructs::default();
            for (i, known) in answer.0.iter_mut().enumerate() {
                if mask & 1 << i == 0 {
                    continue;
                }
                let row = u32::try_from(input.varint()?).context("invalid prototype row")?;
                let param = input.byte()?;
                ensure!(param < 6, "callee answer has an invalid {what} parameter");
                *known = Some((row, param));
            }
            Ok(answer)
        })
    }

    fn push_masks<M: Copy + Into<u64>>(out: &mut Vec<u8>, entry: u64, masks: &BTreeMap<u64, M>) {
        push_varint(out, masks.len() as u64);
        let mut previous = entry;
        for (&address, &mask) in masks {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            push_varint(out, mask.into());
            previous = address;
        }
    }

    fn push_arm32_starts(out: &mut Vec<u8>, entry: u64, starts: &BTreeMap<u64, u8>) {
        push_varint(out, starts.len() as u64);
        let mut previous = entry;
        for (&address, &modes) in starts {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            out.push(modes);
            previous = address;
        }
    }

    pub(super) fn push_varint(out: &mut Vec<u8>, mut value: u64) {
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    fn push_str(out: &mut Vec<u8>, text: &str) {
        push_varint(out, text.len() as u64);
        out.extend_from_slice(text.as_bytes());
    }

    fn push_prototype(out: &mut Vec<u8>, prototype: &Prototype) {
        out.push(prototype.parameters);
        out.push(u8::from(prototype.variadic));
        push_varint(out, u64::from(prototype.row));
    }

    /// The bit of a called-start answer for the instruction set `mode`.
    fn called_start_bit(mode: crate::arm32::ArmMode) -> u8 {
        match mode {
            crate::arm32::ArmMode::Thumb => 1,
            crate::arm32::ArmMode::Arm => 2,
        }
    }

    fn start_code(start: Start) -> u8 {
        match start {
            Start::Function => 0,
            Start::Go => 1,
            Start::Fragment => 2,
        }
    }

    fn push_starts(out: &mut Vec<u8>, starts: &BTreeMap<u64, Start>, base: u64) {
        push_varint(out, starts.len() as u64);
        let mut previous = base;
        for (&address, &start) in starts {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            out.push(start_code(start));
            previous = address;
        }
    }

    pub(super) fn zigzag(value: i64) -> u64 {
        ((value << 1) ^ (value >> 63)) as u64
    }

    pub(super) fn unzigzag(value: u64) -> i64 {
        ((value >> 1) as i64) ^ -((value & 1) as i64)
    }

    pub(super) struct Reader<'a>(pub(super) &'a [u8]);

    impl<'a> Reader<'a> {
        pub(super) fn take(&mut self, count: u64) -> Result<&'a [u8]> {
            ensure!(self.0.len() as u64 >= count, "callee answers are truncated");
            let (head, tail) = self.0.split_at(count as usize);
            self.0 = tail;
            Ok(head)
        }

        pub(super) fn byte(&mut self) -> Result<u8> {
            Ok(self.take(1)?[0])
        }

        pub(super) fn varint(&mut self) -> Result<u64> {
            let mut value = 0_u64;
            for shift in (0..64).step_by(7) {
                let byte = self.byte()?;
                let bits = u64::from(byte & 0x7f);
                ensure!(shift < 63 || bits <= 1, "callee answer varint overflows");
                value |= bits << shift;
                if byte & 0x80 == 0 {
                    ensure!(
                        byte != 0 || shift == 0,
                        "callee answer varint is not minimal"
                    );
                    return Ok(value);
                }
            }
            bail!("callee answer varint is too long")
        }

        /// A count of entries, each of which takes at least one byte.
        pub(super) fn count(&mut self) -> Result<usize> {
            let count = self.varint()?;
            ensure!(
                count <= self.0.len() as u64,
                "callee answers declare too many entries"
            );
            Ok(count as usize)
        }

        pub(super) fn string(&mut self) -> Result<String> {
            let length = self.varint()?;
            ensure!(length <= MAX_STRING_BYTES, "callee answer name is too long");
            String::from_utf8(self.take(length)?.to_vec()).context("callee answer is not UTF-8")
        }

        fn prototype(&mut self) -> Result<Prototype> {
            let parameters = self.byte()?;
            let variadic = match self.byte()? {
                0 => false,
                1 => true,
                _ => bail!("callee answer has an invalid variadic flag"),
            };
            let row = u32::try_from(self.varint()?).context("prototype row is too large")?;
            Ok(Prototype {
                parameters,
                variadic,
                row,
            })
        }

        fn start(&mut self) -> Result<Start> {
            Ok(match self.byte()? {
                0 => Start::Function,
                1 => Start::Go,
                2 => Start::Fragment,
                _ => bail!("callee answer has an invalid start kind"),
            })
        }

        pub(super) fn option<T>(
            &mut self,
            read: impl FnOnce(&mut Self) -> Result<T>,
        ) -> Result<Option<T>> {
            match self.byte()? {
                0 => Ok(None),
                1 => read(self).map(Some),
                _ => bail!("callee answer has an invalid presence flag"),
            }
        }
    }

    fn push_names(out: &mut Vec<u8>, names: &BTreeMap<u64, String>, base: u64) {
        push_varint(out, names.len() as u64);
        let mut previous = base;
        for (&address, name) in names {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            push_str(out, name);
            previous = address;
        }
    }

    fn push_prototypes(out: &mut Vec<u8>, prototypes: &BTreeMap<u64, Prototype>, base: u64) {
        push_varint(out, prototypes.len() as u64);
        let mut previous = base;
        for (&address, prototype) in prototypes {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            push_prototype(out, prototype);
            previous = address;
        }
    }

    /// Entries keyed by address, in strictly increasing order, so that every
    /// log has exactly one encoding.
    fn read_keyed<'a, T>(
        input: &mut Reader<'a>,
        base: u64,
        mut read: impl FnMut(&mut Reader<'a>) -> Result<T>,
    ) -> Result<BTreeMap<u64, T>> {
        let count = input.count()?;
        let mut entries = BTreeMap::new();
        let mut previous = base;
        for index in 0..count {
            let address = previous.wrapping_add(unzigzag(input.varint()?) as u64);
            ensure!(
                index == 0 || address > previous,
                "callee answers are not in address order"
            );
            entries.insert(address, read(input)?);
            previous = address;
        }
        Ok(entries)
    }

    impl CalleeLog {
        fn check_elf_i386_entry(&self, entry: u64) -> Result<()> {
            if let Some(address) = self.extension.elf_i386_entry {
                ensure!(
                    entry == u64::from(address.get())
                        && self.starts.get(&entry) == Some(&Start::Function),
                    "ELF i386 stack answer must name the graph's own function start"
                );
            }
            Ok(())
        }

        pub(crate) fn encode(&self, entry: u64) -> Result<Vec<u8>> {
            self.check_elf_i386_entry(entry)?;
            if let Some(error) = self.literal_error {
                bail!("{error}");
            }
            let mut omitted = 0;
            let mut out = if self.darwin_stack_checks.is_empty() && self.literals.is_none() {
                vec![VERSION]
            } else {
                let mut answers = vec![if self.literals.is_some() {
                    self.literal_version
                        .check_stack_count(self.darwin_stack_checks.len())?;
                    self.literal_version as u8
                } else {
                    DARWIN_STACK_CHECK_VERSION
                }];
                push_varint(&mut answers, self.darwin_stack_checks.len() as u64);
                let mut previous = entry;
                for &slot in self.darwin_stack_checks.keys() {
                    push_varint(&mut answers, zigzag(slot.wrapping_sub(previous) as i64));
                    previous = slot;
                }
                if let Some(literals) = &self.literals {
                    omitted = literal_wire::encode(
                        &mut answers,
                        entry,
                        literals,
                        self.literal_version == LiteralVersion::PeX64Retry,
                    )?;
                }
                answers
            };
            push_names(&mut out, &self.names, entry);
            push_names(&mut out, &self.slot_names, entry);
            push_starts(&mut out, &self.starts, entry);
            push_names(&mut out, &self.objc_selectors, entry);
            push_names(&mut out, &self.objc_classes, entry);
            push_prototypes(&mut out, &self.address_prototypes, entry);
            push_prototypes(&mut out, &self.slot_prototypes, entry);
            push_varint(&mut out, self.import_prototypes.len() as u64);
            for ((library, name, ordinal), prototype) in &self.import_prototypes {
                push_str(&mut out, library);
                match name {
                    Some(name) => {
                        out.push(1);
                        push_str(&mut out, name);
                    }
                    None => out.push(0),
                }
                match ordinal {
                    Some(ordinal) => {
                        out.push(1);
                        push_varint(&mut out, u64::from(*ordinal));
                    }
                    None => out.push(0),
                }
                push_prototype(&mut out, prototype);
            }
            push_varint(&mut out, self.argument_reads.len() as u64);
            let mut previous = entry;
            for (&address, &mask) in &self.argument_reads {
                push_varint(&mut out, zigzag(address.wrapping_sub(previous) as i64));
                push_varint(&mut out, u64::from(mask));
                previous = address;
            }
            if !self.inferred_names.is_empty() || !self.extension.is_empty() {
                push_names(&mut out, &self.inferred_names, entry);
            }
            if !self.extension.is_empty() {
                self.extension.encode(&mut out, entry);
            }
            ensure!(
                out.len() as u64 + omitted <= super::MAX_CALLEE_LOG_BYTES,
                "serialized artifact exceeds storage limit"
            );
            Ok(out)
        }

        /// Historical logs allow the six integer registers of SysV x86-64.
        /// Only a matching ARM profile and graph can select another limit.
        pub(super) fn decode_for_profile(
            bytes: &[u8],
            entry: u64,
            profile: crate::decompile::profile::ProfileId,
            architecture: &str,
            format: &str,
        ) -> Result<Self> {
            use crate::decompile::profile::{
                AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET, ARM_CALL_ARGUMENT_OFFSETS,
                ARM32_CALL_ARGUMENTS_PROFILE_OFFSET,
            };
            if let Some(version) = bytes.first().copied().and_then(LiteralVersion::from_byte) {
                let selected = literal_answers::version(profile, architecture, format);
                ensure!(
                    selected == Some(version)
                        || (version == LiteralVersion::PeX64Retry
                            && selected == Some(LiteralVersion::PeX64)
                            && crate::decompile::profile::profile(profile)
                                .is_some_and(|p| p.has_readable_structure())),
                    match version {
                        LiteralVersion::MachoAarch64 => {
                            "literal answers require the Mach-O AArch64 argument profile"
                        }
                        LiteralVersion::MachoX64 => {
                            "literal answers require the Mach-O x64 scalar profile"
                        }
                        LiteralVersion::ElfX64 | LiteralVersion::ElfAarch64 => {
                            "ELF literal answers require the matching graph and profile"
                        }
                        LiteralVersion::PeX64 | LiteralVersion::PeX64Retry => {
                            "PE literal answers require the matching graph and profile"
                        }
                    }
                );
            }
            let positions = match (profile & ARM_CALL_ARGUMENT_OFFSETS, architecture, format) {
                (ARM32_CALL_ARGUMENTS_PROFILE_OFFSET, "arm", "elf") => 4,
                (AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET, arch, "elf" | "macho")
                    if crate::aarch64::is_aarch64(arch) =>
                {
                    8
                }
                _ => 6,
            };
            let log = Self::decode_with_positions(bytes, entry, positions)?;
            ensure!(
                !log.extension.arm32_output_layout
                    || crate::decompile::profile::profile(profile)
                        .is_some_and(crate::decompile::callees::arm32_output_profile),
                "ARM32 output layout requires the matching hard-float argument profile"
            );
            ensure!(
                log.extension.string_slots.is_empty()
                    || (profile & crate::decompile::profile::STRING_SLOTS_PROFILE_OFFSET != 0
                        && architecture == "x86_64"
                        && format == "elf"),
                "string slot answers require the ELF x86-64 string slot profile"
            );
            ensure!(
                log.extension.elf_i386_entry.is_none()
                    || (architecture == "i386"
                        && format == "elf"
                        && crate::decompile::profile::profile(profile)
                            .is_some_and(|p| p.has_elf_i386_stack_words())),
                "ELF i386 stack answers require the matching graph and profile"
            );
            ensure!(
                log.extension.caller_structs.is_empty()
                    || (architecture == "x86_64"
                        && format == "elf"
                        && crate::decompile::profile::profile(profile)
                            .is_some_and(|p| p.has_caller_structs())),
                "structure answers require the ELF x86-64 caller-structure profile"
            );
            ensure!(
                log.extension.caller_widths.is_empty()
                    || (architecture == "arm"
                        && format == "elf"
                        && crate::decompile::profile::profile(profile)
                            .is_some_and(|p| p.has_arm32_caller_widths())),
                "caller width answers require the ARM32 ELF caller-width profile"
            );
            ensure!(
                log.extension.forwarded_pointers.is_empty()
                    || (architecture == "x86_64"
                        && format == "elf"
                        && crate::decompile::profile::profile(profile)
                            .is_some_and(|p| p.has_forwarded_pointers())),
                "forwarded pointer answers require the ELF x86-64 forwarded-pointer profile"
            );
            ensure!(
                log.extension.itanium_names.is_empty()
                    || (architecture == "x86_64"
                        && format == "elf"
                        && crate::decompile::profile::profile(profile)
                            .is_some_and(|p| p.has_itanium_names())),
                "Itanium name answers require the ELF x86-64 Itanium-names profile"
            );
            Ok(log)
        }

        #[cfg(test)]
        pub(crate) fn decode(bytes: &[u8], entry: u64) -> Result<Self> {
            Self::decode_with_positions(bytes, entry, 6)
        }

        fn decode_with_positions(bytes: &[u8], entry: u64, positions: u32) -> Result<Self> {
            let mut input = Reader(bytes);
            let version = input.byte()?;
            let literal_version = LiteralVersion::from_byte(version);
            // The complete log includes the version and the stack-check
            // slots consumed before the literal section.
            ensure!(
                literal_version.is_none() || bytes.len() as u64 <= super::MAX_CALLEE_LOG_BYTES,
                "serialized artifact exceeds storage limit"
            );
            let darwin_stack_checks = match (version, literal_version) {
                (VERSION, _) => BTreeMap::new(),
                (DARWIN_STACK_CHECK_VERSION | LITERAL_VERSION, _) => {
                    let slots = read_keyed(&mut input, entry, |_| Ok(()))?;
                    ensure!(
                        version == LITERAL_VERSION || !slots.is_empty(),
                        "empty Darwin stack-check answers"
                    );
                    slots
                }
                (_, Some(tag)) => {
                    tag.check_stack_count(usize::from(input.byte()?))?;
                    BTreeMap::new()
                }
                _ => bail!("unsupported callee answer version"),
            };
            let literals = if let Some(version) = literal_version {
                let (answers, omitted) =
                    literal_wire::decode(&mut input, entry, version == LiteralVersion::PeX64Retry)?;
                ensure!(
                    bytes.len() as u64 + omitted <= super::MAX_CALLEE_LOG_BYTES,
                    "serialized artifact exceeds storage limit"
                );
                Some(Box::new(answers))
            } else {
                None
            };
            let names = read_keyed(&mut input, entry, Reader::string)?;
            let slot_names = read_keyed(&mut input, entry, Reader::string)?;
            let starts = read_keyed(&mut input, entry, Reader::start)?;
            let objc_selectors = read_keyed(&mut input, entry, Reader::string)?;
            let objc_classes = read_keyed(&mut input, entry, Reader::string)?;
            let address_prototypes = read_keyed(&mut input, entry, Reader::prototype)?;
            let slot_prototypes = read_keyed(&mut input, entry, Reader::prototype)?;
            let count = input.count()?;
            let mut import_prototypes = BTreeMap::new();
            let mut previous: Option<ImportKey> = None;
            for _ in 0..count {
                let library = input.string()?;
                let name = input.option(Reader::string)?;
                let ordinal = input.option(|input| {
                    u16::try_from(input.varint()?).context("import ordinal is too large")
                })?;
                let key = (library, name, ordinal);
                ensure!(
                    previous.as_ref().is_none_or(|previous| *previous < key),
                    "callee answers are not in import order"
                );
                previous = Some(key.clone());
                import_prototypes.insert(key, input.prototype()?);
            }
            let argument_reads = read_keyed(&mut input, entry, |input| {
                u32::try_from(input.varint()?).context("argument read mask is too large")
            })?;
            let inferred_names = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let names = read_keyed(&mut input, entry, Reader::string)?;
                // Present only when not empty or followed by the extension:
                // one encoding per log.
                ensure!(
                    !names.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty section"
                );
                names
            };
            let extension = if input.0.is_empty() {
                Extension::default()
            } else {
                Extension::decode(&mut input, entry, positions)?
            };
            ensure!(input.0.is_empty(), "callee answers have trailing bytes");
            let log = Self {
                darwin_stack_checks,
                literal_version: literal_version.unwrap_or_default(),
                literals,
                literal_error: None,
                names,
                slot_names,
                starts,
                objc_selectors,
                objc_classes,
                address_prototypes,
                slot_prototypes,
                import_prototypes,
                argument_reads,
                inferred_names,
                extension,
            };
            log.check_elf_i386_entry(entry)?;
            Ok(log)
        }
    }

    /// Replays the recorded answers. A question the log does not hold was
    /// answered with nothing when the log was recorded.
    impl CalleeSource for CalleeLog {
        fn constant_literals(&self) -> Option<&dyn crate::decompile::literals::LiteralSource> {
            Some(self.literals.as_deref()?)
        }

        fn function_start(&self, address: u64) -> Option<(String, bool)> {
            self.literals.as_ref()?.functions.get(&address).cloned()
        }

        fn address_name(&self, address: u64) -> Option<crate::decompile::names::AddressName> {
            self.literals.as_ref()?.addresses.get(&address).cloned()
        }

        fn darwin_stack_check_slot(&self, slot: u64) -> bool {
            self.darwin_stack_checks.contains_key(&slot)
        }

        fn name(&self, address: u64) -> Option<String> {
            self.names.get(&address).cloned()
        }

        fn slot_name(&self, slot: u64) -> Option<String> {
            self.slot_names.get(&slot).cloned()
        }

        fn inferred_name(&self, address: u64) -> Option<String> {
            self.inferred_names.get(&address).cloned()
        }

        fn defined_name(&self, address: u64) -> Option<String> {
            self.extension.defined_names.get(&address).cloned()
        }

        fn name_evidence(&self, address: u64) -> Option<String> {
            self.extension.name_evidence.get(&address).cloned()
        }

        fn data_slot_name(&self, slot: u64) -> Option<String> {
            self.extension.data_slot_names.get(&slot).cloned()
        }

        fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
            self.extension.delay_thunks.get(&entry).copied()
        }

        fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
            self.extension
                .delay_targets
                .get(&row)
                .filter(|(recorded, _)| *recorded == merge)
                .map(|(_, name)| name.clone())
        }

        fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
            self.extension.objc_arc_registers.get(&address).copied()
        }

        fn guard_dispatch_start(&self, address: u64) -> bool {
            self.extension.guard_dispatch.get(&address) == Some(&0)
        }

        fn guard_dispatch_slot(&self, slot: u64) -> bool {
            self.extension.guard_dispatch.get(&slot) == Some(&1)
        }

        fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
            self.extension.pe32_thunks.get(&address).cloned()
        }

        fn msvc_x64_helper(&self, address: u64) -> Option<MsvcX64Helper> {
            self.extension.msvc_x64_helpers.get(&address).copied()
        }

        /// The recorded answer alone: not derived from the recorded name,
        /// which the source that answered may have overridden.
        fn start(&self, address: u64) -> Option<Start> {
            self.starts.get(&address).copied()
        }

        fn elf_i386_stack_entry(&self, entry: u64) -> bool {
            self.extension
                .elf_i386_entry
                .is_some_and(|address| u64::from(address.get()) == entry)
        }

        fn objc_selector(&self, slot: u64) -> Option<String> {
            self.objc_selectors.get(&slot).cloned()
        }

        fn objc_class_ref(&self, slot: u64) -> Option<String> {
            self.objc_classes.get(&slot).cloned()
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            match *callee {
                Callee::Import {
                    library,
                    name,
                    ordinal,
                } => self
                    .import_prototypes
                    .get(&(library.to_owned(), name.map(str::to_owned), ordinal))
                    .copied(),
                Callee::Address(address) => self.address_prototypes.get(&address).copied(),
                Callee::Slot(slot) => self.slot_prototypes.get(&slot).copied(),
            }
        }

        fn argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u32> {
            self.argument_reads.get(&address).copied()
        }

        fn closed_argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u32> {
            self.extension.closed_argument_reads.get(&address).copied()
        }

        fn call_pointers(&self, address: u64) -> u16 {
            self.extension
                .call_pointers
                .get(&address)
                .copied()
                .unwrap_or(0)
        }

        fn call_widths(&self, address: u64) -> u16 {
            let widths = &self.extension.call_widths;
            widths.get(&address).copied().unwrap_or(0)
        }

        fn string_slots(&self, address: u64) -> u8 {
            self.extension
                .string_slots
                .get(&address)
                .copied()
                .unwrap_or(0)
        }

        fn caller_structs(&self, address: u64) -> crate::decompile::calls::CallerStructs {
            let structs = &self.extension.caller_structs;
            structs.get(&address).copied().unwrap_or_default()
        }

        fn forwarded_pointers(&self, address: u64) -> crate::decompile::calls::CallerStructs {
            let pointers = &self.extension.forwarded_pointers;
            pointers.get(&address).copied().unwrap_or_default()
        }

        fn itanium_name(
            &self,
            which: crate::decompile::calls::TableName,
            shown: &str,
        ) -> Option<String> {
            let forms = self.extension.itanium_names.get(&which.parts())?;
            forms
                .iter()
                .find(|(asked, _)| asked == shown)
                .map(|(_, spelled)| spelled.clone())
        }

        fn caller_widths(&self, address: u64) -> u16 {
            let widths = &self.extension.caller_widths;
            widths.get(&address).copied().unwrap_or(0)
        }

        fn called_start(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
            self.extension
                .called_starts
                .get(&address)
                .is_some_and(|&modes| modes & called_start_bit(mode) != 0)
        }

        fn discovered_arm32_tail_entry(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
            self.extension
                .arm32_tail_entries
                .get(&address)
                .is_some_and(|&modes| modes & called_start_bit(mode) != 0)
        }

        fn resource_note(&self, query: u64) -> Option<String> {
            self.extension.resource_notes.get(&query).cloned()
        }

        /// A log is recorded under one profile: the answer is that run's.
        fn body_signature(
            &self,
            address: u64,
            _profile: &'static crate::decompile::profile::SemanticProfile,
        ) -> Option<Arc<BodySignature>> {
            let json = self.extension.body_signatures.get(&address)?;
            serde_json::from_str(json).ok().map(Arc::new)
        }

        fn unread_result(&self, address: u64) -> Option<Arc<UnreadResult>> {
            let json = self.extension.unread_results.get(&address)?;
            serde_json::from_str(json).ok().map(Arc::new)
        }

        fn second_result(
            &self,
            address: u64,
            view: crate::decompile::pair_results::SecondResultView,
        ) -> Option<Arc<SecondResult>> {
            let json = self.extension.second_results.get(&address)?;
            crate::decompile::pair_results::visible_second_result(
                serde_json::from_str(json).ok().map(Arc::new),
                view,
            )
        }

        fn unwind_entry(&self, entry: u64) -> Option<Arc<UnwindEntry>> {
            let json = self.extension.unwind_entries.get(&entry)?;
            serde_json::from_str(json).ok().map(Arc::new)
        }

        fn unwind_owner(&self, address: u64) -> Option<OwnerRow> {
            let json = self.extension.unwind_owners.get(&address)?;
            serde_json::from_str(json).ok()
        }

        fn exported_entry(&self, entry: u64) -> bool {
            self.extension.exported_entries.contains_key(&entry)
        }

        fn stack_argument_reads(
            &self,
            address: u64,
            _convention: CallConvention,
        ) -> Option<StackReads> {
            let &(registers, slots) = self.extension.stack_reads.get(&address)?;
            Some(StackReads { registers, slots })
        }

        fn stack_argument_widths(
            &self,
            address: u64,
            _convention: CallConvention,
        ) -> Option<StackWidths> {
            self.extension.stack_widths.get(&address).copied()
        }

        fn float_argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u8> {
            self.extension.float_reads.get(&address).copied()
        }

        fn saved_vector_registers(&self, entry: u64) -> Option<u16> {
            self.extension.vector_saves.get(&entry).copied()
        }

        fn returns_void(&self, callee: &Callee<'_>) -> bool {
            let (key, bit) = match *callee {
                Callee::Address(address) => (address, VOID_ADDRESS),
                Callee::Slot(slot) => (slot, VOID_SLOT),
                Callee::Import { .. } => return false,
            };
            self.extension
                .void_returns
                .get(&key)
                .is_some_and(|&kinds| kinds & bit != 0)
        }

        fn string_at(&self, address: u64) -> Option<(String, bool)> {
            self.extension.strings.get(&address).cloned()
        }

        fn data_name(&self, address: u64) -> Option<String> {
            self.extension.data_names.get(&address).cloned()
        }

        fn unread_result_handed_on(&self, address: u64) -> Option<Arc<UnreadResult>> {
            let json = self.extension.handed_on.get(&address)?;
            serde_json::from_str(json).ok().map(Arc::new)
        }

        fn arm32_vfp_arguments(&self) -> bool {
            self.extension.vfp_arguments
        }

        fn arm32_output_layout(&self) -> bool {
            self.extension.arm32_output_layout
        }

        fn mips_gp(&self) -> Option<u64> {
            self.extension.mips_gp
        }

        fn power_small_data(&self) -> (Option<u64>, Option<u64>) {
            self.extension.power_small_data
        }
    }

    /// A callee source that records the answers of another.
    pub(crate) struct Recording<'a> {
        inner: &'a dyn CalleeSource,
        log: RefCell<CalleeLog>,
        literals: Option<(LiteralVersion, LiteralRecorder<'a>)>,
        /// Whether `CalleeSource::returns_void`, `CalleeSource::string_at`,
        /// `CalleeSource::data_name`, `CalleeSource::unread_result_handed_on`
        /// and `CalleeSource::arm32_vfp_arguments` are passed on and
        /// recorded (the same-answers layer). Before it a recorded run was
        /// told no to each, and keeps that text.
        same_answers: bool,
        arm32_output: bool,
        elf_i386_stack_words: bool,
    }

    impl<'a> Recording<'a> {
        pub(crate) fn new(inner: &'a dyn CalleeSource) -> Self {
            Self {
                inner,
                log: RefCell::default(),
                literals: None,
                same_answers: false,
                arm32_output: false,
                elf_i386_stack_words: false,
            }
        }

        /// The recording a run under `profile` asks: under the
        /// same-answers layer it passes on every question a one-function
        /// command asks its source, so the recorded run makes that
        /// command's text.
        pub(crate) fn for_profile(
            inner: &'a dyn CalleeSource,
            profile: &crate::decompile::profile::SemanticProfile,
        ) -> Self {
            Self {
                same_answers: profile.has_same_callee_answers(),
                arm32_output: crate::decompile::callees::arm32_output_profile(profile),
                elf_i386_stack_words: profile.has_elf_i386_stack_words(),
                ..Self::new(inner)
            }
        }

        /// A sweep records literal answers only under the selected profile
        /// and image format that introduced them.
        pub(crate) fn for_graph(
            inner: &'a dyn CalleeSource,
            profile: &crate::decompile::profile::SemanticProfile,
            graph: &crate::analysis::FunctionGraph,
        ) -> Self {
            let mut recording = Self::for_profile(inner, profile);
            if let Some(version) =
                literal_answers::version(profile.id, &graph.architecture, &graph.format)
                && let Some(source) = inner.constant_literals()
            {
                // Only the readable-structure layer issues layered retries.
                // Keep v10 if this run needs no compact answers.
                let version =
                    if version == LiteralVersion::PeX64 && profile.has_readable_structure() {
                        LiteralVersion::PeX64Retry
                    } else {
                        version
                    };
                recording.literals = Some((version, LiteralRecorder::new(source)));
            }
            recording
        }

        pub(crate) fn into_log(self) -> CalleeLog {
            let mut log = self.log.into_inner();
            if let Some((version, source)) = self.literals {
                (log.literals, log.literal_error) = source.finish();
                if let Some(answers) = &mut log.literals {
                    log.literal_version =
                        if version == LiteralVersion::PeX64Retry && !answers.compact_pe_retries() {
                            LiteralVersion::PeX64
                        } else {
                            version
                        };
                }
            }
            log
        }
    }

    /// Records the unread-result answer `unread` for `address`. A plain
    /// question (`plain`) leaves an answer the log already holds with the
    /// parts a later profile bit reads (`UnreadResult::reached_calls`): a
    /// run that asks both questions about one entry records the fuller
    /// answer whatever their order, and the replay gives it to both; the
    /// readers of the plain question read none of those parts. A profile
    /// before semantic bit 91 asks only the plain question, so its log
    /// keeps its bytes.
    fn record_unread(
        answers: &mut BTreeMap<u64, String>,
        address: u64,
        unread: &UnreadResult,
        plain: bool,
    ) {
        // Neither does a question without the calls a floating-point
        // register reaches (`UnreadView::without_float_calls`) replace an
        // answer that holds them.
        let floats = |reached: &crate::decompile::return_uses::ReachedCalls| {
            reached.float || reached.float_read || !reached.float_callees.is_empty()
        };
        if answers.get(&address).is_some_and(|held| {
            serde_json::from_str::<UnreadResult>(held).is_ok_and(|held| {
                (plain && !held.reached_calls.is_empty())
                    || (floats(&held.reached_calls) && !floats(&unread.reached_calls))
            })
        }) {
            return;
        }
        if let Ok(json) = serde_json::to_string(unread) {
            answers.insert(address, json);
        }
    }

    impl CalleeSource for Recording<'_> {
        fn constant_literals(&self) -> Option<&dyn crate::decompile::literals::LiteralSource> {
            match &self.literals {
                Some((_, source)) => Some(source),
                None => self.inner.constant_literals(),
            }
        }

        fn function_start(&self, address: u64) -> Option<(String, bool)> {
            let answer = self.inner.function_start(address)?;
            if let Some((_, source)) = &self.literals {
                source.function_start(address, &answer);
            }
            Some(answer)
        }

        fn address_name(&self, address: u64) -> Option<crate::decompile::names::AddressName> {
            let answer = self.inner.address_name(address)?;
            if let Some((_, source)) = &self.literals {
                source.address_name(address, &answer);
            }
            Some(answer)
        }

        fn mips_gp(&self) -> Option<u64> {
            let answer = self.inner.mips_gp();
            if let Some(gp) = answer {
                self.log.borrow_mut().extension.mips_gp = Some(gp);
            }
            answer
        }

        fn power_small_data(&self) -> (Option<u64>, Option<u64>) {
            let answer = self.inner.power_small_data();
            if answer != (None, None) {
                self.log.borrow_mut().extension.power_small_data = answer;
            }
            answer
        }

        fn guard_dispatch_start(&self, address: u64) -> bool {
            let answer = self.inner.guard_dispatch_start(address);
            if answer {
                self.log
                    .borrow_mut()
                    .extension
                    .guard_dispatch
                    .insert(address, 0);
            }
            answer
        }

        fn guard_dispatch_slot(&self, slot: u64) -> bool {
            let answer = self.inner.guard_dispatch_slot(slot);
            if answer {
                self.log
                    .borrow_mut()
                    .extension
                    .guard_dispatch
                    .insert(slot, 1);
            }
            answer
        }

        fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
            let answer = self.inner.pe32_import_thunk(address);
            if let Some(thunk) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .pe32_thunks
                    .insert(address, thunk.clone());
            }
            answer
        }

        fn msvc_x64_helper(&self, address: u64) -> Option<MsvcX64Helper> {
            let answer = self.inner.msvc_x64_helper(address);
            if let Some(helper) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .msvc_x64_helpers
                    .insert(address, helper);
            }
            answer
        }

        fn darwin_stack_check_slot(&self, slot: u64) -> bool {
            let proven = self.inner.darwin_stack_check_slot(slot);
            if proven {
                self.log.borrow_mut().darwin_stack_checks.insert(slot, ());
            }
            proven
        }

        fn name(&self, address: u64) -> Option<String> {
            let answer = self.inner.name(address);
            if let Some(name) = &answer {
                self.log.borrow_mut().names.insert(address, name.clone());
            }
            answer
        }

        fn slot_name(&self, slot: u64) -> Option<String> {
            let answer = self.inner.slot_name(slot);
            if let Some(name) = &answer {
                self.log.borrow_mut().slot_names.insert(slot, name.clone());
            }
            answer
        }

        fn inferred_name(&self, address: u64) -> Option<String> {
            let answer = self.inner.inferred_name(address);
            if let Some(name) = &answer {
                self.log
                    .borrow_mut()
                    .inferred_names
                    .insert(address, name.clone());
            }
            answer
        }

        fn defined_name(&self, address: u64) -> Option<String> {
            let answer = self.inner.defined_name(address);
            if let Some(name) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .defined_names
                    .insert(address, name.clone());
            }
            answer
        }

        fn name_evidence(&self, address: u64) -> Option<String> {
            let answer = self.inner.name_evidence(address);
            if let Some(evidence) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .name_evidence
                    .insert(address, evidence.clone());
            }
            answer
        }

        fn data_slot_name(&self, slot: u64) -> Option<String> {
            let answer = self.inner.data_slot_name(slot);
            if let Some(name) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .data_slot_names
                    .insert(slot, name.clone());
            }
            answer
        }

        fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
            let answer = self.inner.delay_thunk(entry);
            if let Some(thunk) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .delay_thunks
                    .insert(entry, thunk);
            }
            answer
        }

        fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
            let answer = self.inner.delay_target(merge, row);
            if let Some(name) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .delay_targets
                    .insert(row, (merge, name.clone()));
            }
            answer
        }

        fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
            let answer = self.inner.objc_arc_register(address);
            if let Some(answer) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .objc_arc_registers
                    .insert(address, answer);
            }
            answer
        }

        fn elf_i386_stack_entry(&self, entry: u64) -> bool {
            let Some(address) = u32::try_from(entry).ok().and_then(NonZeroU32::new) else {
                return false;
            };
            if !self.elf_i386_stack_words
                || !self.inner.elf_i386_stack_entry(entry)
                || self.start(entry) != Some(Start::Function)
            {
                return false;
            }
            self.log.borrow_mut().extension.elf_i386_entry = Some(address);
            true
        }

        fn start(&self, address: u64) -> Option<Start> {
            let answer = self.inner.start(address);
            if let Some(start) = answer {
                self.log.borrow_mut().starts.insert(address, start);
            }
            answer
        }

        fn objc_selector(&self, slot: u64) -> Option<String> {
            let answer = self.inner.objc_selector(slot);
            if let Some(selector) = &answer {
                self.log
                    .borrow_mut()
                    .objc_selectors
                    .insert(slot, selector.clone());
            }
            answer
        }

        fn objc_class_ref(&self, slot: u64) -> Option<String> {
            let answer = self.inner.objc_class_ref(slot);
            if let Some(class) = &answer {
                self.log
                    .borrow_mut()
                    .objc_classes
                    .insert(slot, class.clone());
            }
            answer
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            let answer = self.inner.prototype(callee);
            if let Some(prototype) = answer {
                let mut log = self.log.borrow_mut();
                match *callee {
                    Callee::Import {
                        library,
                        name,
                        ordinal,
                    } => {
                        log.import_prototypes.insert(
                            (library.to_owned(), name.map(str::to_owned), ordinal),
                            prototype,
                        );
                    }
                    Callee::Address(address) => {
                        log.address_prototypes.insert(address, prototype);
                    }
                    Callee::Slot(slot) => {
                        log.slot_prototypes.insert(slot, prototype);
                    }
                }
            }
            answer
        }

        fn argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
            let answer = self.inner.argument_reads(address, convention);
            if let Some(mask) = answer {
                self.log.borrow_mut().argument_reads.insert(address, mask);
            }
            answer
        }

        fn closed_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
            let answer = self.inner.closed_argument_reads(address, convention);
            if let Some(mask) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .closed_argument_reads
                    .insert(address, mask);
            }
            answer
        }

        fn call_pointers(&self, address: u64) -> u16 {
            let mask = self.inner.call_pointers(address);
            if mask != 0 {
                self.log
                    .borrow_mut()
                    .extension
                    .call_pointers
                    .insert(address, mask);
            }
            mask
        }

        fn string_slots(&self, address: u64) -> u8 {
            let mask = self.inner.string_slots(address);
            if mask != 0 {
                self.log
                    .borrow_mut()
                    .extension
                    .string_slots
                    .insert(address, mask);
            }
            mask
        }

        fn call_widths(&self, address: u64) -> u16 {
            let mask = self.inner.call_widths(address);
            if mask != 0 {
                let mut log = self.log.borrow_mut();
                log.extension.call_widths.insert(address, mask);
            }
            mask
        }

        fn caller_structs(&self, address: u64) -> crate::decompile::calls::CallerStructs {
            let answer = self.inner.caller_structs(address);
            if !answer.is_empty() {
                let mut log = self.log.borrow_mut();
                log.extension.caller_structs.insert(address, answer);
            }
            answer
        }

        fn forwarded_pointers(&self, address: u64) -> crate::decompile::calls::CallerStructs {
            let answer = self.inner.forwarded_pointers(address);
            if !answer.is_empty() {
                let mut log = self.log.borrow_mut();
                log.extension.forwarded_pointers.insert(address, answer);
            }
            answer
        }

        fn itanium_name(
            &self,
            which: crate::decompile::calls::TableName,
            shown: &str,
        ) -> Option<String> {
            let answer = self.inner.itanium_name(which, shown);
            if let Some(spelled) = &answer {
                let mut log = self.log.borrow_mut();
                let forms = log
                    .extension
                    .itanium_names
                    .entry(which.parts())
                    .or_default();
                // Keyed by the form asked about too: the answer for one
                // printed form of a name is not the answer for another.
                match forms.binary_search_by(|(asked, _)| asked.as_str().cmp(shown)) {
                    Ok(at) => forms[at].1.clone_from(spelled),
                    Err(at) => forms.insert(at, (shown.to_owned(), spelled.clone())),
                }
            }
            answer
        }

        fn imported_name(&self, slot: u64, symbol: &str) -> Option<String> {
            // Only the layer's own source answers, and it asks
            // `itanium_name`, which is recorded.
            self.inner.imported_name(slot, symbol)
        }

        fn stub_name(&self, address: u64) -> Option<String> {
            // As `imported_name`: the layer's source asks `itanium_name`.
            self.inner.stub_name(address)
        }

        fn itanium_questions(&self) -> crate::decompile::calls::ItaniumQuestions<'_> {
            // Which names are asked about is no answer: every answer
            // comes by `itanium_name`, which is recorded, and a log
            // alone is asked about every name.
            self.inner.itanium_questions()
        }

        fn caller_widths(&self, address: u64) -> u16 {
            let mask = self.inner.caller_widths(address);
            if mask != 0 {
                let mut log = self.log.borrow_mut();
                log.extension.caller_widths.insert(address, mask);
            }
            mask
        }

        fn called_start(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
            let answer = self.inner.called_start(address, mode);
            if answer {
                *self
                    .log
                    .borrow_mut()
                    .extension
                    .called_starts
                    .entry(address)
                    .or_default() |= called_start_bit(mode);
            }
            answer
        }

        fn discovered_arm32_tail_entry(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
            let answer = self.inner.discovered_arm32_tail_entry(address, mode);
            if answer {
                *self
                    .log
                    .borrow_mut()
                    .extension
                    .arm32_tail_entries
                    .entry(address)
                    .or_default() |= called_start_bit(mode);
            }
            answer
        }

        fn resource_note(&self, query: u64) -> Option<String> {
            let answer = self.inner.resource_note(query);
            if let Some(note) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .resource_notes
                    .insert(query, note.clone());
            }
            answer
        }

        /// The callee's own signature, as its text gave it to this run.
        fn body_signature(
            &self,
            address: u64,
            profile: &'static crate::decompile::profile::SemanticProfile,
        ) -> Option<Arc<BodySignature>> {
            let answer = self.inner.body_signature(address, profile);
            if let Some(signature) = &answer
                && let Ok(json) = serde_json::to_string(&**signature)
            {
                self.log
                    .borrow_mut()
                    .extension
                    .body_signatures
                    .insert(address, json);
            }
            answer
        }

        /// The callers' evidence, as this run's caller index gave it.
        fn unread_result(&self, address: u64) -> Option<Arc<UnreadResult>> {
            let answer = self.inner.unread_result(address);
            if let Some(unread) = &answer {
                record_unread(
                    &mut self.log.borrow_mut().extension.unread_results,
                    address,
                    unread,
                    true,
                );
            }
            answer
        }

        /// The callers' evidence with the parts a profile from semantic
        /// bit 91 on reads. The log holds one answer for the entry, the
        /// fuller one when a run asks both questions (`record_unread`),
        /// and a replay gives it back to either.
        fn unread_result_viewed(
            &self,
            address: u64,
            view: crate::decompile::return_uses::UnreadView,
        ) -> Option<Arc<UnreadResult>> {
            let answer = self.inner.unread_result_viewed(address, view);
            if let Some(unread) = &answer {
                record_unread(
                    &mut self.log.borrow_mut().extension.unread_results,
                    address,
                    unread,
                    false,
                );
            }
            answer
        }

        /// The callers' second-register evidence, as this run's indexes
        /// gave it (an answer an earlier profile does not see is not
        /// recorded, so its log keeps its bytes).
        fn second_result(
            &self,
            address: u64,
            view: crate::decompile::pair_results::SecondResultView,
        ) -> Option<Arc<SecondResult>> {
            let answer = self.inner.second_result(address, view);
            if let Some(second) = &answer
                && let Ok(json) = serde_json::to_string(&**second)
            {
                self.log
                    .borrow_mut()
                    .extension
                    .second_results
                    .insert(address, json);
            }
            answer
        }

        fn unwind_entry(&self, entry: u64) -> Option<Arc<UnwindEntry>> {
            self.unwind_entry_for(entry, false)
        }

        fn unwind_entry_for(&self, entry: u64, x64_evidence: bool) -> Option<Arc<UnwindEntry>> {
            self.unwind_entry_with(entry, x64_evidence, false)
        }

        fn unwind_entry_with(
            &self,
            entry: u64,
            x64_evidence: bool,
            branch_owner: bool,
        ) -> Option<Arc<UnwindEntry>> {
            let answer = if branch_owner {
                self.inner.unwind_entry_with(entry, x64_evidence, true)
            } else {
                self.inner.unwind_entry_for(entry, x64_evidence)
            };
            if let Some(found) = &answer
                && let Ok(json) = serde_json::to_string(&**found)
            {
                self.log
                    .borrow_mut()
                    .extension
                    .unwind_entries
                    .insert(entry, json);
            }
            answer
        }

        fn unwind_owner(&self, address: u64) -> Option<OwnerRow> {
            let answer = self.inner.unwind_owner(address);
            if let Some(found) = &answer
                && let Ok(json) = serde_json::to_string(found)
            {
                self.log
                    .borrow_mut()
                    .extension
                    .unwind_owners
                    .insert(address, json);
            }
            answer
        }

        fn exported_entry(&self, entry: u64) -> bool {
            let answer = self.inner.exported_entry(entry);
            if answer {
                self.log
                    .borrow_mut()
                    .extension
                    .exported_entries
                    .insert(entry, ());
            }
            answer
        }

        fn stack_argument_reads(
            &self,
            address: u64,
            convention: CallConvention,
        ) -> Option<StackReads> {
            self.stack_argument_reads_for(address, convention, false)
        }

        fn stack_argument_reads_for(
            &self,
            address: u64,
            convention: CallConvention,
            cover_stores: bool,
        ) -> Option<StackReads> {
            let answer = self
                .inner
                .stack_argument_reads_for(address, convention, cover_stores);
            if let Some(reads) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .stack_reads
                    .insert(address, (reads.registers, reads.slots));
            }
            answer
        }

        fn stack_argument_widths(
            &self,
            address: u64,
            convention: CallConvention,
        ) -> Option<StackWidths> {
            let widths = self.inner.stack_argument_widths(address, convention)?;
            self.log
                .borrow_mut()
                .extension
                .stack_widths
                .insert(address, widths);
            Some(widths)
        }

        fn float_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u8> {
            let answer = self.inner.float_argument_reads(address, convention);
            if let Some(mask) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .float_reads
                    .insert(address, mask);
            }
            answer
        }

        fn saved_vector_registers(&self, entry: u64) -> Option<u16> {
            let answer = self.inner.saved_vector_registers(entry);
            if let Some(mask) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .vector_saves
                    .insert(entry, mask);
            }
            answer
        }

        /// Under the same-answers layer only. A named import is never
        /// asked (`calls::forget_void_results` asks by address), and no
        /// source answers it, so it is not passed on.
        fn returns_void(&self, callee: &Callee<'_>) -> bool {
            if !self.same_answers {
                return false;
            }
            let bit = match *callee {
                Callee::Address(_) => VOID_ADDRESS,
                Callee::Slot(_) => VOID_SLOT,
                Callee::Import { .. } => return false,
            };
            let answer = self.inner.returns_void(callee);
            if answer && let Callee::Address(key) | Callee::Slot(key) = *callee {
                *self
                    .log
                    .borrow_mut()
                    .extension
                    .void_returns
                    .entry(key)
                    .or_default() |= bit;
            }
            answer
        }

        /// Under the same-answers layer only: the string a call argument
        /// points at, which call recovery prints beside it and counts a
        /// format's arguments from.
        fn string_at(&self, address: u64) -> Option<(String, bool)> {
            if !self.same_answers {
                return None;
            }
            let answer = self.inner.string_at(address);
            if let Some(found) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .strings
                    .insert(address, found.clone());
            }
            answer
        }

        /// Under the same-answers layer only: the data object a call
        /// argument points at, printed beside it.
        fn data_name(&self, address: u64) -> Option<String> {
            if !self.same_answers {
                return None;
            }
            let answer = self.inner.data_name(address);
            if let Some(name) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .data_names
                    .insert(address, name.clone());
            }
            answer
        }

        /// Under the same-answers layer only: a result the callers ignore
        /// even where a caller hands it on to callers that ignore it (the
        /// source-structure layer).
        fn unread_result_handed_on(&self, address: u64) -> Option<Arc<UnreadResult>> {
            if !self.same_answers {
                return None;
            }
            let answer = self.inner.unread_result_handed_on(address);
            if let Some(unread) = &answer {
                record_unread(
                    &mut self.log.borrow_mut().extension.handed_on,
                    address,
                    unread,
                    true,
                );
            }
            answer
        }

        /// As `unread_result_handed_on`, with the parts a profile from
        /// semantic bit 91 on reads (see `unread_result_viewed`).
        fn unread_result_handed_on_viewed(
            &self,
            address: u64,
            view: crate::decompile::return_uses::UnreadView,
        ) -> Option<Arc<UnreadResult>> {
            if !self.same_answers {
                return None;
            }
            let answer = self.inner.unread_result_handed_on_viewed(address, view);
            if let Some(unread) = &answer {
                record_unread(
                    &mut self.log.borrow_mut().extension.handed_on,
                    address,
                    unread,
                    false,
                );
            }
            answer
        }

        /// Under the same-answers layer only: the image declares the
        /// hard-float AAPCS32 (semantic row 85).
        fn arm32_vfp_arguments(&self) -> bool {
            if !self.same_answers {
                return false;
            }
            let answer = self.inner.arm32_vfp_arguments();
            if answer {
                self.log.borrow_mut().extension.vfp_arguments = true;
            }
            answer
        }

        fn arm32_output_layout(&self) -> bool {
            if !self.arm32_output
                || !self.log.borrow().extension.vfp_arguments
                || !self.inner.arm32_output_layout()
            {
                return false;
            }
            self.log.borrow_mut().extension.arm32_output_layout = true;
            true
        }

        /// Passed on and not recorded: a landing pad's routine is text
        /// after the body, as an exception continuation's is, and no
        /// stored document derived again from the log (the body's IR, SSA
        /// and HIR) depends on it.
        fn landing_pad_graph(&self, pad: u64) -> Option<Arc<crate::analysis::FunctionGraph>> {
            self.inner.landing_pad_graph(pad)
        }
    }

    #[test]
    fn elf_literal_logs_require_the_selected_row_and_register_layout() -> Result<()> {
        use crate::decompile::profile::{
            self, AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET as A64,
            ARM32_CALL_ARGUMENTS_PROFILE_OFFSET as A32, PE_RESOURCE_CALLS_PROFILE,
            SSA_PROVENANCE_PROFILE_OFFSET, SYSTEM_FLOAT_VALUES_PROFILE,
        };

        const ENTRY: u64 = 0x1000;
        let intel = crate::analysis::test_x64_graph(&[0xc3], ENTRY, ENTRY);
        let mut arm = crate::ir::arm64e_x1_tests::graph(0xd503_201f, ENTRY, "next");
        let macho = profile::for_graph(profile::current(), &arm).id;
        arm.format = "elf".to_owned();
        let x64 = profile::for_graph(profile::current(), &intel).id;
        let a64 = profile::for_graph(profile::current(), &arm).id;
        let decode = |bytes: &[u8], id, arch: &str| {
            CalleeLog::decode_for_profile(bytes, ENTRY, id, arch, "elf")
        };
        let mut log = CalleeLog::default();
        log.literals
            .get_or_insert_with(Default::default)
            .symbols
            .insert(0x2000, (0x2000, "counter".to_owned()));
        let mut darwin = log.clone();
        darwin.darwin_stack_checks.insert(ENTRY + 8, ());
        let mut with_slot = darwin.encode(ENTRY)?;
        assert_eq!(
            CalleeLog::decode_for_profile(&with_slot, ENTRY, macho, "aarch64", "macho")?,
            darwin
        );
        assert!(other_version(&[9]));
        for (tag, version, id, arch) in [
            (7, LiteralVersion::ElfX64, x64, "x86_64"),
            (8, LiteralVersion::ElfAarch64, a64, "aarch64"),
        ] {
            darwin.literal_version = version;
            assert!(darwin.encode(ENTRY).is_err());
            with_slot[0] = tag;
            assert!(decode(&with_slot, id, arch).is_err());
            log.literal_version = version;
            let bytes = log.encode(ENTRY)?;
            assert_eq!(&bytes[..2], &[tag, 0]);
            assert!(!other_version(&bytes));
            assert_eq!(decode(&bytes, id, arch)?, log);
            for wrong in [
                id ^ SYSTEM_FLOAT_VALUES_PROFILE ^ PE_RESOURCE_CALLS_PROFILE,
                id ^ SSA_PROVENANCE_PROFILE_OFFSET,
                id ^ A32,
                id ^ A64,
                id ^ A32 ^ A64,
            ] {
                assert!(decode(&bytes, wrong, arch).is_err(), "{arch} {wrong:#x}");
            }
        }

        // Position six fits either layout. Test the eighth pointer and width separately.
        log.literal_version = LiteralVersion::ElfAarch64;
        for (pointers, widths, fits_x64) in [
            (0x2020, 0x0800, true),
            (0x8080, 1, false),
            (1, 0x8000, false),
        ] {
            log.extension.call_pointers.insert(ENTRY, pointers);
            log.extension.call_widths.insert(ENTRY, widths);
            let mut bytes = log.encode(ENTRY)?;
            assert_eq!(decode(&bytes, a64, "aarch64")?, log);
            bytes[0] = 7;
            assert_eq!(decode(&bytes, x64, "x86_64").is_ok(), fits_x64);
        }
        Ok(())
    }

    #[test]
    fn macho_x64_literal_tag_requires_the_scalar_row_and_six_positions() -> Result<()> {
        use crate::decompile::profile::{
            self, AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET as A64,
            ARM32_CALL_ARGUMENTS_PROFILE_OFFSET as A32, SCALAR_FLOATS_PROFILE_OFFSET,
        };

        const ENTRY: u64 = 0x1000;
        let mut graph =
            crate::analysis::test_x64_graph(&[0xf2, 0x0f, 0x59, 0xc1, 0xc3], ENTRY, ENTRY);
        let elf = profile::for_graph(profile::current(), &graph);
        graph.format = "macho".to_owned();
        let selected = profile::for_graph(profile::current(), &graph);
        let id = selected.id;
        let read =
            |raw: &[u8], id| CalleeLog::decode_for_profile(raw, ENTRY, id, "x86_64", "macho");
        let mut log = CalleeLog {
            literal_version: LiteralVersion::MachoX64,
            ..CalleeLog::default()
        };
        log.literals
            .get_or_insert_with(Default::default)
            .reads
            .insert((0x2000, 32), 7);
        let bytes = log.encode(ENTRY)?;
        assert!(!other_version(&bytes));
        assert_eq!(read(&bytes, id)?, log);
        for wrong in [
            id ^ profile::SYSTEM_FLOAT_VALUES_PROFILE ^ profile::PE_RESOURCE_CALLS_PROFILE,
            id ^ SCALAR_FLOATS_PROFILE_OFFSET,
            profile::without_constant_literals(selected).id,
            id | A32,
            id | A64,
            id | A32 | A64,
            elf.id,
            profile::with_unwind_owners(selected).id,
            profile::with_string_slots(selected).id,
            profile::with_plt_arguments(selected).id,
            profile::with_elf_i386_stack_words(selected).id,
            profile::with_pe_zeroed_arguments(selected).id,
        ] {
            assert!(read(&bytes, wrong).is_err(), "{wrong:#x}");
        }
        for (arch, format) in [
            ("aarch64", "macho"),
            ("i386", "macho"),
            ("x86_64", "elf"),
            ("x86_64", "pe"),
        ] {
            assert!(CalleeLog::decode_for_profile(&bytes, ENTRY, id, arch, format).is_err());
        }
        for tag in [6, 7, 8, 9, 10, 11] {
            let mut wrong = bytes.clone();
            wrong[0] = tag;
            assert!(read(&wrong, id).is_err());
            assert_eq!(other_version(&wrong), tag == 9);
        }
        let mut darwin = log.clone();
        darwin.darwin_stack_checks.insert(ENTRY, ());
        assert!(darwin.encode(ENTRY).is_err());
        darwin.literal_version = LiteralVersion::MachoAarch64;
        let mut with_slot = darwin.encode(ENTRY)?;
        with_slot[0] = 12;
        assert!(read(&with_slot, id).is_err());

        for (pointers, widths, fits) in [
            (0x2020, 0x800, true),
            (0x4040, 1, false),
            (1, 0x1000, false),
        ] {
            log.extension.call_pointers.insert(ENTRY, pointers);
            log.extension.call_widths.insert(ENTRY, widths);
            assert_eq!(read(&log.encode(ENTRY)?, id).is_ok(), fits);
        }
        Ok(())
    }

    #[test]
    fn pe_x64_records_literal_answers_for_leaf_and_call_graphs() -> Result<()> {
        use crate::decompile::{
            literals::{StringWindow, WindowAnswer},
            profile,
        };

        const ENTRY: u64 = 0x1000;
        let window = StringWindow {
            bytes: b"A\0\0\0".to_vec(),
            previous: Some(0),
            pure: false,
            wide: true,
        };
        let mut image = CalleeLog {
            literal_version: LiteralVersion::PeX64,
            ..CalleeLog::default()
        };
        let answers = image.literals.get_or_insert_with(Default::default);
        answers
            .windows
            .insert((0x2000, true, 16), WindowAnswer::Bytes(window.clone()));
        answers
            .symbols
            .insert(0x3000, (0x3000, "counter".to_owned()));
        let ask = |source: &dyn CalleeSource| {
            let view = source.constant_literals().unwrap();
            assert_eq!(view.layer_string_window(0x2000, 16).as_ref(), Some(&window));
            assert_eq!(
                view.data_symbol(0x3000),
                Some((0x3000, "counter".to_owned()))
            );
        };
        for (code, row) in [
            (&[0xc3][..], 39),
            (&[0xc5, 0xf9, 0x7e, 0xc0, 0xc3], 69),
            (&[0xf3, 0x0f, 0xe6, 0xc8, 0xc3], 74),
            (&[0xe8, 0x10, 0, 0, 0, 0xc3], 81),
        ] {
            let mut graph = crate::analysis::test_x64_graph(code, ENTRY, ENTRY);
            graph.format = "pe".to_owned();
            let old = profile::for_graph(profile::before_ssa_provenance(), &graph);
            let selected = profile::for_graph(profile::current(), &graph);
            assert_eq!(profile::base_profile_id(selected.id), row);
            assert_eq!(selected.id ^ old.id, profile::SSA_PROVENANCE_PROFILE_OFFSET);
            let previous = Recording::for_graph(&image, old, &graph);
            ask(&previous);
            let legacy = previous.into_log().encode(ENTRY)?;
            assert_eq!(legacy, [4, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            let empty = Recording::for_graph(&image, selected, &graph);
            assert_eq!(empty.constant_literals().unwrap().data_symbol(0), None);
            assert_eq!(empty.into_log().encode(ENTRY)?, legacy);
            let recording = Recording::for_graph(&image, selected, &graph);
            ask(&recording);
            let bytes = recording.into_log().encode(ENTRY)?;
            assert_eq!(&bytes[..2], &[10, 0]);
            assert!(!other_version(&bytes));
            let read =
                |raw: &[u8], id| CalleeLog::decode_for_profile(raw, ENTRY, id, "x86_64", "pe");
            let replay = read(&bytes, selected.id)?;
            assert_eq!(replay, image);
            ask(&replay);
            assert_eq!(replay.encode(ENTRY)?, bytes);
            assert!(read(&bytes, old.id).is_err());
            assert_eq!(read(&legacy, selected.id)?.encode(ENTRY)?, legacy);
        }
        Ok(())
    }

    #[test]
    fn pe_literal_retries_keep_the_exact_read_budget_and_log_limit() -> Result<()> {
        use crate::decompile::{
            literals::{
                self, StringWindow,
                WindowAnswer::{Bytes, RejectedFullRead},
            },
            profile,
            rules::tests::Sketch,
        };

        const ENTRY: u64 = 0x1000;
        let mut graph = crate::analysis::test_x64_graph(&[0xc3], ENTRY, ENTRY);
        graph.format = "pe".to_owned();
        let selected = profile::for_graph(profile::current(), &graph);
        let decode =
            |bytes: &[u8]| CalleeLog::decode_for_profile(bytes, ENTRY, selected.id, "x86_64", "pe");
        let mut image = CalleeLog {
            literal_version: LiteralVersion::PeX64,
            ..CalleeLog::default()
        };
        let answers = image.literals.get_or_insert_with(Default::default);
        let mut sketch = Sketch::new();
        let mut values = Vec::new();
        // Thirty failed retries leave 392 bytes. After the next first read
        // the retry gets only 135 bytes. The final constant stays unexamined.
        for i in 1..=32 {
            let address = i * 0x2000;
            values.push(sketch.k(u128::from(address), 64));
            if i <= 31 {
                for max in [256, if i == 31 { 135 } else { 4098 }] {
                    answers.windows.insert(
                        (address, true, max),
                        Bytes(StringWindow {
                            bytes: vec![0; usize::from(max)],
                            previous: Some(0),
                            pure: false,
                            wide: true,
                        }),
                    );
                }
            }
        }
        sketch.returns(0, &values);
        let function = sketch.finish();
        let recording = Recording::for_graph(&image, selected, &graph);
        let fresh = literals::resolve_with(&function, &recording, true);
        assert_eq!(fresh.stats.examined, 31);
        assert_eq!(fresh.stats.bytes_read, literals::MAX_BYTES as u32 + 1);
        assert!(fresh.stats.limited);
        let raw = image.encode(ENTRY)?;
        assert_eq!(raw[0], 10);
        assert_eq!(decode(&raw)?.encode(ENTRY)?, raw);
        let plain = profile::without_readable_structure(selected);
        let read_plain =
            |bytes: &[u8]| CalleeLog::decode_for_profile(bytes, ENTRY, plain.id, "x86_64", "pe");
        assert_eq!(read_plain(&raw)?.encode(ENTRY)?, raw);
        let unlayered = Recording::for_graph(&image, plain, &graph);
        assert_eq!(
            literals::resolve_with(&function, &unlayered, true).stats,
            fresh.stats
        );
        assert_eq!(unlayered.into_log().encode(ENTRY)?, raw);
        let mut log = recording.into_log();
        let mut bytes = log.encode(ENTRY)?;
        let omitted = 30 * (4098 + 2 + 1);
        assert_eq!(bytes.len() + omitted, raw.len());
        assert_eq!(&bytes[..2], &[11, 0]);
        assert!(!other_version(&bytes));
        assert!(read_plain(&bytes).is_err());
        let replay = decode(&bytes)?;
        assert_eq!(replay.encode(ENTRY)?, bytes);
        assert_eq!(
            literals::resolve_with(&function, &replay, true).stats,
            fresh.stats
        );
        let saved = replay.constant_literals().unwrap();
        assert_eq!(saved.layer_string_window(0x2000, 4098), None);
        assert_eq!(
            saved.layer_literal_retry(0x2000, 4098),
            Some(RejectedFullRead)
        );
        assert_eq!(saved.layer_literal_retry(0x2000, 4097), None);
        assert_eq!(
            saved.layer_string_window(0x2000, 256),
            image
                .constant_literals()
                .unwrap()
                .layer_string_window(0x2000, 256)
        );
        let repeated = Recording::for_graph(&replay, selected, &graph);
        assert_eq!(
            literals::resolve_with(&function, &repeated, true).stats,
            fresh.stats
        );
        assert_eq!(repeated.into_log().encode(ENTRY)?, bytes);
        assert!(
            CalleeLog::decode_for_profile(&bytes, ENTRY, selected.id, "x86_64", "elf").is_err()
        );
        assert!(
            CalleeLog::decode_for_profile(
                &bytes,
                ENTRY,
                selected.id ^ profile::SSA_PROVENANCE_PROFILE_OFFSET,
                "x86_64",
                "pe"
            )
            .is_err()
        );
        bytes[1] = 1;
        assert!(decode(&bytes).is_err());
        bytes[1] = 0;
        bytes[0] = 10;
        assert!(decode(&bytes).is_err());

        // Fill the ordinary body to the v10 limit, including omitted bytes.
        // Each name has a one-byte address delta and three-byte length.
        let limit = super::MAX_CALLEE_LOG_BYTES as usize - omitted;
        let block = MAX_STRING_BYTES as usize;
        let mut remaining = limit - log.encode(ENTRY)?.len();
        let mut address = ENTRY;
        while remaining > block {
            log.names.insert(address, "n".repeat(block - 4));
            address += 1;
            remaining -= block;
        }
        assert!(remaining - 4 >= 1 << 14);
        log.names.insert(address, "n".repeat(remaining - 4));
        let mut full = log.encode(ENTRY)?;
        assert_eq!(full.len(), limit);
        assert_eq!(decode(&full)?, log);
        log.names.get_mut(&address).unwrap().push('n');
        full.push(0);
        for error in [log.encode(ENTRY).unwrap_err(), decode(&full).unwrap_err()] {
            assert_eq!(
                error.to_string(),
                "serialized artifact exceeds storage limit"
            );
        }
        Ok(())
    }

    #[test]
    fn pe_bounded_literal_windows_replay_the_exact_requests() -> Result<()> {
        use crate::decompile::{
            literals::{self, LiteralSource, Shape, StringWindow, WindowAnswer},
            profile,
            rules::tests::Sketch,
        };

        const ENTRY: u64 = 0x1000;
        const STEP: u64 = 0x2000;
        const TARGET: u64 = 32 * STEP;
        struct Image<'a> {
            left: usize,
            tail: &'a [u8],
            requests: RefCell<Vec<usize>>,
        }
        impl CalleeSource for Image<'_> {
            fn constant_literals(&self) -> Option<&dyn LiteralSource> {
                Some(self)
            }
        }
        impl LiteralSource for Image<'_> {
            fn string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
                // 29 full failed probes and a 3000-byte retry leave 1490.
                // The next probe costs 257 + the shorter retry + 1.
                let bytes = match address / STEP {
                    1..=29 => vec![0; max],
                    30 => vec![0; max.min(3000)],
                    31 => vec![0; max.min(1490 - 258 - self.left)],
                    32 => {
                        self.requests.borrow_mut().push(max);
                        self.tail[..max.min(self.tail.len())].to_vec()
                    }
                    _ => return None,
                };
                Some(StringWindow {
                    bytes,
                    previous: Some(0),
                    wide: true,
                    pure: false,
                })
            }

            fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
                (address == TARGET).then(|| (address, "fallback_name".to_owned()))
            }
        }

        let mut graph = crate::analysis::test_x64_graph(&[0xc3], ENTRY, ENTRY);
        graph.format = "pe".to_owned();
        let selected = profile::for_graph(profile::current(), &graph);
        let mut sketch = Sketch::new();
        let values: Vec<_> = (1_u64..=33)
            .map(|i| sketch.k(u128::from(i * STEP), 64))
            .collect();
        sketch.returns(0, &values);
        let function = sketch.finish();
        let narrow = [vec![b'x'; 256], vec![0]].concat();
        let wide = [[b'x', 0].repeat(128), vec![0, 0]].concat();
        let cases: &[(usize, &[usize], &[u8])] = &[
            (257, &[256], &narrow),
            (258, &[256, 0], &narrow),
            (392, &[256, 134], &narrow),
            (514, &[256, 256], &narrow),
            (515, &[256, 257], &narrow),
            (515, &[256, 257], &wide),
            (516, &[256, 258], &wide),
        ];
        for active in [selected, profile::without_readable_structure(selected)] {
            assert!(active.has_ssa_provenance());
            let layered = active.has_readable_structure();
            let resolve = |source: &dyn CalleeSource| {
                literals::resolve_layered(&function, source, layered, None, Some(active))
            };
            for &(left, requests, tail) in cases {
                let image = Image {
                    left,
                    tail,
                    requests: RefCell::default(),
                };
                let recording = Recording::for_graph(&image, active, &graph);
                let fresh = resolve(&recording);
                assert_eq!(image.requests.borrow().as_slice(), requests);
                assert_eq!(fresh.stats.bytes_read as usize, literals::MAX_BYTES);
                assert_eq!(fresh.stats.examined, 32);
                assert!(fresh.stats.limited);
                let shown = fresh.get(values[31]).unwrap();
                if left == 258 + tail.len() {
                    assert_eq!(shown.shape, Shape::String);
                    assert_eq!(shown.text.contains("L\""), tail == wide.as_slice());
                } else {
                    assert_eq!(shown.shape, Shape::Name);
                    assert!(shown.text.contains("fallback_name"));
                }

                let bytes = recording.into_log().encode(ENTRY)?;
                assert_eq!(bytes[0], if layered { 11 } else { 10 });
                let replay =
                    CalleeLog::decode_for_profile(&bytes, ENTRY, active.id, "x86_64", "pe")?;
                assert_eq!(replay.encode(ENTRY)?, bytes);
                let windows = &replay.literals.as_ref().unwrap().windows;
                assert_eq!(
                    windows[&(STEP, layered, 4098)] == WindowAnswer::RejectedFullRead,
                    layered
                );
                // Repeating 256 charges twice but occupies just one key.
                let count = if matches!(left, 257 | 514) { 1 } else { 2 };
                assert_eq!(windows.len(), 2 * 31 + count);
                for &max in requests {
                    let answer = &windows[&(TARGET, layered, max as u16)];
                    assert!(
                        matches!(answer, WindowAnswer::Bytes(w) if w.wide && w.bytes.len() == max)
                    );
                }
                let repeated = Recording::for_graph(&replay, active, &graph);
                let second = resolve(&repeated);
                assert_eq!(second.stats, fresh.stats);
                assert_eq!(second.get(values[31]), Some(shown));
                assert_eq!(repeated.into_log().encode(ENTRY)?, bytes);
            }
        }
        Ok(())
    }

    #[test]
    fn pe_literal_tag_checks_the_selected_row_and_x64_wire_layout() -> Result<()> {
        use crate::decompile::profile::{
            self, AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET as A64,
            ARM32_CALL_ARGUMENTS_PROFILE_OFFSET as A32, SSA_PROVENANCE_PROFILE_OFFSET as SSA,
        };

        const ENTRY: u64 = 0x1000;
        let id = profile::with_constant_literals(profile::native()).id | SSA;
        let layers = id ^ profile::base_profile_id(id);
        let read =
            |bytes: &[u8], id| CalleeLog::decode_for_profile(bytes, ENTRY, id, "x86_64", "pe");
        let mut log = CalleeLog {
            literal_version: LiteralVersion::PeX64,
            ..CalleeLog::default()
        };
        log.literals
            .get_or_insert_with(Default::default)
            .symbols
            .insert(0x2000, (0x2000, "counter".to_owned()));
        let bytes = log.encode(ENTRY)?;
        for row in [39, 69, 73, 74, 81, 82] {
            let valid = layers | row;
            assert_eq!(read(&bytes, valid)?, log);
            for wrong in [
                valid ^ SSA,
                row | SSA,
                valid | A32,
                valid | A64,
                valid | A32 | A64,
            ] {
                assert!(read(&bytes, wrong).is_err(), "{wrong:#x}");
            }
        }
        for row in [36, 40, 72, 75, 79, 80, 83, 84, 85] {
            assert!(read(&bytes, layers | row).is_err(), "row {row}");
        }
        for (arch, format) in [
            ("aarch64", "pe"),
            ("i386", "pe"),
            ("x86_64", "elf"),
            ("x86_64", "macho"),
        ] {
            assert!(CalleeLog::decode_for_profile(&bytes, ENTRY, id, arch, format).is_err());
        }
        for tag in [6, 7, 8, 9] {
            let mut wrong = bytes.clone();
            wrong[0] = tag;
            assert!(read(&wrong, id).is_err());
            assert_eq!(other_version(&wrong), tag == 9);
        }
        let mut darwin = log.clone();
        darwin.darwin_stack_checks.insert(ENTRY, ());
        assert!(darwin.encode(ENTRY).is_err());
        darwin.literal_version = LiteralVersion::MachoAarch64;
        let mut with_slot = darwin.encode(ENTRY)?;
        with_slot[0] = 10;
        assert!(read(&with_slot, id).is_err());

        // The x64 wire layout allows six positions, including for PE.
        // Check the first out-of-range pointer and width independently.
        for (pointers, widths, fits) in [
            (0x2020, 0x800, true),
            (0x4040, 1, false),
            (1, 0x1000, false),
        ] {
            log.extension.call_pointers.insert(ENTRY, pointers);
            log.extension.call_widths.insert(ENTRY, widths);
            assert_eq!(read(&log.encode(ENTRY)?, id).is_ok(), fits);
            let mut legacy = log.clone();
            legacy.literals = None;
            let bytes = legacy.encode(ENTRY)?;
            assert_eq!(bytes[0], 4);
            assert_eq!(read(&bytes, id ^ SSA).is_ok(), fits);
        }
        Ok(())
    }

    #[test]
    fn the_v6_size_limit_includes_the_stack_check_prefix() -> Result<()> {
        use crate::decompile::profile;

        let graph = crate::ir::arm64e_x1_tests::graph(0xd503_201f, 0x1000, "next");
        let selected = profile::for_graph(profile::current(), &graph);
        let decode = |bytes: &[u8]| {
            CalleeLog::decode_for_profile(
                bytes,
                graph.entry,
                selected.id,
                &graph.architecture,
                &graph.format,
            )
        };
        let mut log = CalleeLog::default();
        log.literals
            .get_or_insert_with(Default::default)
            .reads
            .insert((0x2000, 32), 0);
        // Fill the ordinary name section to the exact limit. The last
        // name's length has the same varint width at half and full size.
        let limit = super::MAX_CALLEE_LOG_BYTES as usize;
        let count = super::MAX_CALLEE_LOG_BYTES / MAX_STRING_BYTES;
        for address in 1..count {
            log.names
                .insert(address, "n".repeat(MAX_STRING_BYTES as usize));
        }
        log.names
            .insert(count, "n".repeat(MAX_STRING_BYTES as usize / 2));
        let remaining = limit - log.encode(graph.entry)?.len();
        log.names
            .get_mut(&count)
            .unwrap()
            .push_str(&"n".repeat(remaining));
        let mut bytes = log.encode(graph.entry)?;
        assert_eq!(bytes.len(), limit);
        assert_eq!(decode(&bytes)?, log);
        drop(log);

        // One slot at entry + 8 adds one byte to the prefix. The rest
        // remains a valid encoding of exactly the same answers.
        assert_eq!(&bytes[..2], &[LITERAL_VERSION, 0]);
        bytes[1] = 1;
        bytes.insert(2, zigzag(8) as u8);
        assert_eq!(bytes.len(), limit + 1);
        for error in [
            decode(&bytes).unwrap_err(),
            CalleeLog::decode(&bytes, graph.entry).unwrap_err(),
        ] {
            assert_eq!(
                error.to_string(),
                "serialized artifact exceeds storage limit"
            );
        }
        Ok(())
    }
}

pub(crate) use callee_log::{CalleeLog, Recording};

/// Everything one stored artifact holds, for comparing builds: the manifest,
/// every stored blob in hex, every pseudocode line page, and every semantic
/// document as served. `scripts/prototypes/compare_artifacts.py` reads it.
#[cfg(test)]
pub(crate) fn artifact_contents(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
) -> Result<serde_json::Value> {
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    let mut blobs = Vec::new();
    for blob in manifest.blobs() {
        let mut bytes = vec![0u8; usize::try_from(blob.bytes)?];
        storage.seek_blob(blob, 0)?.read_exact(&mut bytes)?;
        blobs.push(
            bytes
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
        );
    }
    let mut pages = Vec::new();
    let mut offset = Some(0);
    while let Some(at) = offset {
        let page = read_decompilation_page(
            root,
            binary_id,
            address,
            artifact_id,
            at,
            MAX_DECOMPILATION_PAGE_LINES,
        )?;
        offset = page.next_offset;
        pages.push(serde_json::to_value(page)?);
    }
    let mut documents = serde_json::Map::new();
    for (name, document) in [
        ("ir", SemanticDocument::Ir),
        ("ssa", SemanticDocument::Ssa),
        ("hir", SemanticDocument::Hir),
        ("go_recovery", SemanticDocument::GoRecovery),
        ("macho_cleanup", SemanticDocument::MachoCleanup),
    ] {
        let mut served = Vec::new();
        let mut offset = Some(0);
        while let Some(at) = offset {
            match read_semantic_document_page(
                root,
                binary_id,
                address,
                artifact_id,
                document,
                at,
                MAX_SEMANTIC_PAGE_BYTES,
            ) {
                Ok(page) => {
                    offset = page.next_offset;
                    served.push(serde_json::to_value(page)?);
                }
                Err(error) => {
                    served.push(serde_json::json!({ "error": format!("{error:#}") }));
                    offset = None;
                }
            }
        }
        documents.insert(name.to_owned(), serde_json::Value::Array(served));
    }
    Ok(serde_json::json!({
        "artifact_id": artifact_id,
        "manifest": serde_json::to_value(&*manifest)?,
        "blobs": blobs,
        "pages": pages,
        "documents": documents,
    }))
}

#[cfg(test)]
mod callee_log_tests {
    use super::*;
    use crate::decompile::calls::{Callee, CalleeSource, ObjcArcRegister, Prototype, Start};

    /// The unwind-parts layer's answers replay from the log, in one section
    /// after every earlier optional one; either kind alone round-trips, and
    /// a log without an answer keeps its bytes.
    #[test]
    fn unwind_answers_round_trip_and_leave_other_logs_alone() -> Result<()> {
        use crate::decompile::unwind_parts::{OwnerRow, PartEvidence, UnwindEntry};
        struct Tables;
        impl CalleeSource for Tables {
            fn unwind_entry(&self, entry: u64) -> Option<Arc<UnwindEntry>> {
                (entry == 0x4030).then(|| {
                    Arc::new(UnwindEntry {
                        start: 0x4030,
                        end: 0x4037,
                        record: Some(0x8b8),
                        record_file_offset: Some(0x8b8),
                        part: Some(PartEvidence::ElfMidFrame {
                            rule: "DW_CFA_def_cfa rbp+16".to_owned(),
                            pad_owner: None,
                            pad_owner_unread: None,
                            branch_owner: None,
                            branch_owner_unread: None,
                        }),
                        exceptions: None,
                    })
                })
            }

            fn unwind_owner(&self, address: u64) -> Option<OwnerRow> {
                (address == 0x402b).then_some(OwnerRow {
                    start: 0x4020,
                    end: 0x402d,
                    record: 0x898,
                })
            }
        }
        let recording = Recording::new(&Tables);
        assert!(recording.unwind_entry(0x4030).is_some());
        assert!(recording.unwind_entry(0x4000).is_none());
        assert!(recording.unwind_owner(0x402b).is_some());
        assert!(recording.unwind_owner(0x4031).is_none());
        let log = recording.into_log();
        let bytes = log.encode(0x4030)?;
        let replay = CalleeLog::decode(&bytes, 0x4030)?;
        assert_eq!(replay, log);
        assert_eq!(replay.unwind_entry(0x4030), Tables.unwind_entry(0x4030));
        assert_eq!(replay.unwind_owner(0x402b), Tables.unwind_owner(0x402b));
        assert_eq!(replay.unwind_entry(0x4000), None);
        assert_eq!(replay.unwind_owner(0x4031), None);
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x4030).is_err());
        // An owner answer alone.
        let recording = Recording::new(&Tables);
        assert!(recording.unwind_owner(0x402b).is_some());
        let log = recording.into_log();
        assert_eq!(CalleeLog::decode(&log.encode(0)?, 0)?, log);
        // A log a run without an answer wrote keeps its encoding.
        let recording = Recording::new(&Tables);
        assert!(recording.unwind_entry(0x4000).is_none());
        assert_eq!(
            recording.into_log().encode(0)?,
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        Ok(())
    }

    /// The call-boundaries layer's answers replay from the log, in one
    /// section after the unwind answers, which are then written even when
    /// empty; either kind alone round-trips, and a log without an answer
    /// keeps its bytes.
    #[test]
    fn call_boundaries_answers_round_trip_and_leave_other_logs_alone() -> Result<()> {
        use crate::decompile::stack_arguments::StackReads;
        use crate::ir::CallConvention;
        struct Tables;
        impl CalleeSource for Tables {
            fn exported_entry(&self, entry: u64) -> bool {
                entry == 0x4030
            }

            fn stack_argument_reads(
                &self,
                address: u64,
                _convention: CallConvention,
            ) -> Option<StackReads> {
                (address == 0x4100).then_some(StackReads {
                    registers: 0b1,
                    slots: 0b101,
                })
            }
        }
        let x64 = CallConvention::MicrosoftX64;
        let recording = Recording::new(&Tables);
        assert!(recording.exported_entry(0x4030));
        assert!(!recording.exported_entry(0x4000));
        assert!(recording.stack_argument_reads(0x4100, x64).is_some());
        assert!(recording.stack_argument_reads(0x4200, x64).is_none());
        let log = recording.into_log();
        let bytes = log.encode(0x4030)?;
        let replay = CalleeLog::decode(&bytes, 0x4030)?;
        assert_eq!(replay, log);
        assert!(replay.exported_entry(0x4030));
        assert!(!replay.exported_entry(0x4000));
        assert_eq!(
            replay.stack_argument_reads(0x4100, x64),
            Tables.stack_argument_reads(0x4100, x64)
        );
        assert_eq!(replay.stack_argument_reads(0x4200, x64), None);
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x4030).is_err());
        // A stack answer alone.
        let recording = Recording::new(&Tables);
        assert!(recording.stack_argument_reads(0x4100, x64).is_some());
        let log = recording.into_log();
        assert_eq!(CalleeLog::decode(&log.encode(0)?, 0)?, log);
        // A log a run without an answer wrote keeps its encoding.
        let recording = Recording::new(&Tables);
        assert!(!recording.exported_entry(0x4000));
        assert_eq!(
            recording.into_log().encode(0)?,
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        Ok(())
    }

    #[test]
    fn stack_width_answers_replay_only_when_queried() -> Result<()> {
        use crate::decompile::stack_arguments::StackWidths;
        use crate::ir::CallConvention;
        struct Tables;
        impl CalleeSource for Tables {
            fn stack_argument_widths(
                &self,
                address: u64,
                _: CallConvention,
            ) -> Option<StackWidths> {
                let mut widths = StackWidths {
                    exact: address == 0x4040,
                    ..Default::default()
                };
                widths.bytes[0] = 4;
                widths.bytes[11] = 8;
                (address != 0).then_some(widths)
            }
        }
        let recording = Recording::new(&Tables);
        let abi = CallConvention::MicrosoftX64;
        for address in [0x4040, 0x4030, 0] {
            assert_eq!(
                recording.stack_argument_widths(address, abi),
                Tables.stack_argument_widths(address, abi)
            );
        }
        let log = recording.into_log();
        let mut bytes = log.encode(0x4040)?;
        let replay = CalleeLog::decode(&bytes, 0x4040)?;
        assert_eq!(replay, log);
        for address in [0x4040, 0x4030, 0] {
            assert_eq!(
                replay.stack_argument_widths(address, abi),
                Tables.stack_argument_widths(address, abi)
            );
        }
        *bytes.last_mut().unwrap() = 9;
        assert!(CalleeLog::decode(&bytes, 0x4040).is_err());
        Ok(())
    }

    #[test]
    fn string_slots_replay_the_exact_text_only_for_the_requesting_profile() -> Result<()> {
        use crate::decompile::pipeline;
        struct Slots;
        impl CalleeSource for Slots {
            fn string_slots(&self, _: u64) -> u8 {
                1
            }
        }
        const ENTRY: u64 = 0x4000;
        let graph =
            crate::analysis::test_x64_graph(&[0x48, 0x8b, 7, 0x48, 0x89, 0x37, 0xc3], ENTRY, ENTRY);
        let run = |profile, source: &dyn CalleeSource| {
            pipeline::run_with(&graph, &pipeline::Context::for_profile(profile), source)
                .decompilation
                .text()
        };
        let old = profile::before_string_slots();
        let now = profile::current();
        let after = Recording::for_profile(&Slots, now);
        let current = run(now, &after);
        let bytes = after.into_log().encode(ENTRY)?;
        assert!(bytes.ends_with(&[0, 0, 1, 0, 1]));
        let replay = CalleeLog::decode(&bytes, ENTRY)?;
        assert_eq!(run(now, &replay), current);
        assert!(current.contains("char **rdi"), "{current}");
        let before = Recording::for_profile(&Slots, old);
        let previous = run(old, &before);
        assert_eq!(run(old, &replay), previous);
        assert!(previous.contains("uint64_t *rdi"), "{previous}");
        let log = before.into_log();
        assert_eq!(log.string_slots(ENTRY), 0);
        assert_eq!(
            run(old, &CalleeLog::decode(&log.encode(ENTRY)?, ENTRY)?),
            previous
        );
        Ok(())
    }

    #[test]
    fn elf_i386_stack_entry_answers_are_bound_to_the_profile_and_function() -> Result<()> {
        use crate::decompile::callees::source_digest_for_profile;

        const ENTRY: u64 = 0x4000;
        struct Source(Option<Start>);
        impl CalleeSource for Source {
            fn start(&self, _: u64) -> Option<Start> {
                self.0
            }
            fn elf_i386_stack_entry(&self, entry: u64) -> bool {
                entry != ENTRY + 1
            }
        }
        let before = profile::before_elf_i386_stack_words();
        let now = profile::with_elf_i386_stack_words(before);
        let mut hash = Sha256::new();
        hash.update(source_digest_for_profile(before.id).as_bytes());
        hash.update(b"\0elf-i386-stack-entry/v1");
        assert_eq!(
            source_digest_for_profile(now.id),
            format!("sha256:{:x}", hash.finalize())
        );

        let source = Source(Some(Start::Function));
        let old = Recording::for_profile(&source, before);
        assert!(!old.elf_i386_stack_entry(ENTRY));
        let empty = old.into_log().encode(ENTRY)?;
        assert_eq!(empty, [4, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let missing = CalleeLog::decode_for_profile(&empty, ENTRY, now.id, "i386", "elf")?;
        assert!(!missing.elf_i386_stack_entry(ENTRY));
        assert_eq!(missing.encode(ENTRY)?, empty);
        let no = Recording::for_profile(&source, now);
        for address in [0, ENTRY + 1, 1 << 32] {
            assert!(!no.elf_i386_stack_entry(address));
        }
        assert_eq!(no.into_log().encode(ENTRY)?, empty);
        for role in [None, Some(Start::Go), Some(Start::Fragment)] {
            assert!(!Recording::for_profile(&Source(role), now).elf_i386_stack_entry(ENTRY));
        }
        let recording = Recording::for_profile(&source, now);
        assert!(recording.elf_i386_stack_entry(ENTRY));
        let log = recording.into_log();
        assert!(log.encode(ENTRY + 1).is_err());
        let bytes = log.encode(ENTRY)?;
        assert!(bytes.ends_with(&[0, 0x80, 0x80, 1]));
        let replay = CalleeLog::decode_for_profile(&bytes, ENTRY, now.id, "i386", "elf")?;
        assert_eq!(replay, log);
        assert!(replay.elf_i386_stack_entry(ENTRY));
        assert!(!replay.elf_i386_stack_entry(ENTRY + 1));
        assert_eq!(replay.encode(ENTRY)?, bytes);
        for (id, arch, format, entry) in [
            (before.id, "i386", "elf", ENTRY),
            (now.id, "i386", "pe", ENTRY),
            (now.id, "x86_64", "elf", ENTRY),
            (now.id, "i386", "elf", ENTRY + 1),
        ] {
            assert!(CalleeLog::decode_for_profile(&bytes, entry, id, arch, format).is_err());
        }
        for tail in [
            &[][..],
            &[0],
            &[0x80],
            &[0x80, 0x80, 0x81, 0],
            &[0x80, 0x80, 1, 0],
        ] {
            let mut bad = bytes[..bytes.len() - 3].to_vec();
            bad.extend(tail);
            assert!(CalleeLog::decode(&bad, ENTRY).is_err(), "{tail:x?}");
        }
        // Version, empty names, empty slot names, one start at delta 0.
        assert_eq!(bytes[..6], [4, 0, 0, 1, 0, 0]);
        for kind in [1, 2] {
            let mut contradictory = bytes.clone();
            contradictory[5] = kind;
            assert!(CalleeLog::decode(&contradictory, ENTRY).is_err());
        }
        Ok(())
    }

    /// Bit 98's answers follow the forwarded pointers, which are then
    /// written even when empty; logs without them keep their bytes.
    #[test]
    fn itanium_names_are_a_record_after_the_forwarded_pointers() -> Result<()> {
        use crate::decompile::calls::{CallerStructs, TableName};
        const ENTRY: u64 = 0x4000;
        const SLOT: u64 = 0x8000;
        const COLD: &str = "_ZN3fooIiE3barEv_cold";
        const PUSH: &str = "_ZNSt6vectorIiSaIiEE9push_backEOi";
        struct Source(bool);
        fn forwarded() -> CallerStructs {
            let mut answer = CallerStructs::default();
            answer.0[0] = Some((300, 0));
            answer
        }
        impl CalleeSource for Source {
            fn forwarded_pointers(&self, address: u64) -> CallerStructs {
                if self.0 && address == ENTRY {
                    forwarded()
                } else {
                    CallerStructs::default()
                }
            }
            fn itanium_name(&self, which: TableName, shown: &str) -> Option<String> {
                match (which, shown) {
                    (TableName::Function(ENTRY), COLD) => Some("foo_int::bar_cold".to_owned()),
                    (TableName::Slot(SLOT), PUSH) => {
                        Some("std::vector_int_std::allocator_int::push_back".to_owned())
                    }
                    (TableName::Data(ENTRY), "_ZTV3Foo") => Some("vtable_for_Foo".to_owned()),
                    _ => None,
                }
            }
        }
        let old = profile::before_itanium_names();
        let now = profile::current();
        for with_pointers in [true, false] {
            let source = Source(with_pointers);
            // The earlier profile's log, when it has one.
            let previous = Recording::for_profile(&source, old);
            let _ = previous.forwarded_pointers(ENTRY);
            let prefix = match with_pointers {
                true => previous.into_log().encode(ENTRY)?,
                false => Vec::new(),
            };
            let recording = Recording::for_profile(&source, now);
            let _ = recording.forwarded_pointers(ENTRY);
            // Answers are kept; a question answered with nothing is not.
            assert_eq!(
                recording
                    .itanium_name(TableName::Function(ENTRY), COLD)
                    .as_deref(),
                Some("foo_int::bar_cold")
            );
            assert_eq!(
                recording.itanium_name(TableName::Function(SLOT), PUSH),
                None
            );
            assert!(
                recording
                    .itanium_name(TableName::Slot(SLOT), PUSH)
                    .is_some()
            );
            assert!(
                recording
                    .itanium_name(TableName::Data(ENTRY), "_ZTV3Foo")
                    .is_some()
            );
            let bytes = recording.into_log().encode(ENTRY)?;
            if with_pointers {
                assert_eq!(&bytes[..prefix.len()], prefix);
                assert_eq!(bytes[prefix.len()], 3, "three names");
            }
            let replay = CalleeLog::decode(&bytes, ENTRY)?;
            assert_eq!(replay.encode(ENTRY)?, bytes);
            assert_eq!(
                replay
                    .itanium_name(TableName::Function(ENTRY), COLD)
                    .as_deref(),
                Some("foo_int::bar_cold")
            );
            assert_eq!(
                replay.itanium_name(TableName::Slot(SLOT), PUSH).as_deref(),
                Some("std::vector_int_std::allocator_int::push_back")
            );
            assert_eq!(
                replay
                    .itanium_name(TableName::Data(ENTRY), "_ZTV3Foo")
                    .as_deref(),
                Some("vtable_for_Foo")
            );
            // Another printed name, table or key was answered with nothing.
            assert_eq!(replay.itanium_name(TableName::Function(ENTRY), PUSH), None);
            assert_eq!(replay.itanium_name(TableName::Slot(ENTRY), COLD), None);
            assert_eq!(
                replay.itanium_name(TableName::DataSlot(ENTRY), "_ZTV3Foo"),
                None
            );
            assert_eq!(replay.itanium_name(TableName::Function(SLOT), PUSH), None);
            assert_eq!(
                replay.forwarded_pointers(ENTRY),
                source.forwarded_pointers(ENTRY)
            );
            assert_eq!(
                CalleeLog::decode_for_profile(&bytes, ENTRY, now.id, "x86_64", "elf")?,
                replay
            );
            // Only the Itanium-names profile on an ELF x86-64 graph reads it.
            for (id, arch, format) in [
                (old.id, "x86_64", "elf"),
                (now.id, "x86_64", "pe"),
                (now.id, "aarch64", "elf"),
            ] {
                assert!(
                    CalleeLog::decode_for_profile(&bytes, ENTRY, id, arch, format).is_err(),
                    "{arch} {format}"
                );
            }
            // A cut section, an empty one and names out of order are refused.
            assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], ENTRY).is_err());
            if with_pointers {
                let mut empty = prefix.clone();
                empty.push(0);
                assert!(CalleeLog::decode(&empty, ENTRY).is_err());
            }
        }
        Ok(())
    }

    /// A name the source did not decode is no answer, whatever the reason
    /// (a bound of the image among them): nothing is recorded for it, and
    /// a section that spells a name as the empty text is refused.
    #[test]
    fn a_name_left_mangled_is_not_recorded() -> Result<()> {
        use crate::decompile::calls::TableName;
        const ENTRY: u64 = 0x4000;
        const BAR: &str = "_ZN3fooIiE3barEv";
        struct Source;
        impl CalleeSource for Source {
            fn itanium_name(&self, which: TableName, shown: &str) -> Option<String> {
                (which == TableName::Function(ENTRY) && shown == BAR)
                    .then(|| "foo_int::bar".to_owned())
            }
        }
        let now = profile::current();
        let asked_nothing = Recording::for_profile(&Source, now)
            .into_log()
            .encode(ENTRY)?;
        let recording = Recording::for_profile(&Source, now);
        for which in [TableName::Function(ENTRY + 16), TableName::Slot(ENTRY)] {
            assert_eq!(recording.itanium_name(which, BAR), None);
        }
        assert_eq!(recording.into_log().encode(ENTRY)?, asked_nothing);
        let recording = Recording::for_profile(&Source, now);
        assert!(
            recording
                .itanium_name(TableName::Function(ENTRY), BAR)
                .is_some()
        );
        let bytes = recording.into_log().encode(ENTRY)?;
        let spelled = "foo_int::bar";
        assert!(bytes.ends_with(spelled.as_bytes()));
        assert!(CalleeLog::decode(&bytes, ENTRY).is_ok());
        // The same name without a spelling.
        let mut empty = bytes[..bytes.len() - spelled.len() - 1].to_vec();
        empty.push(0);
        assert!(CalleeLog::decode(&empty, ENTRY).is_err());
        Ok(())
    }

    /// One table name asked about by two printed forms is two answers: a
    /// replay answers each form as the source did, whatever the order of
    /// the questions, and the bytes do not depend on that order.
    #[test]
    fn a_name_asked_about_by_two_printed_forms_replays_each() -> Result<()> {
        use crate::decompile::calls::TableName;
        const ENTRY: u64 = 0x4000;
        const PRINTED: &str = "_Zab::";
        const IDENTIFIER: &str = "_Zab";
        struct Source;
        impl CalleeSource for Source {
            fn itanium_name(&self, which: TableName, shown: &str) -> Option<String> {
                match (which, shown) {
                    (TableName::Function(ENTRY), PRINTED | IDENTIFIER) => {
                        Some("_Zab::f_1b9c04e7".to_owned())
                    }
                    (TableName::Slot(ENTRY), IDENTIFIER) => Some("other".to_owned()),
                    _ => None,
                }
            }
        }
        let now = profile::current();
        let questions = [
            (TableName::Function(ENTRY), PRINTED),
            (TableName::Function(ENTRY), IDENTIFIER),
            (TableName::Function(ENTRY), "_Zab_"),
            (TableName::Slot(ENTRY), PRINTED),
            (TableName::Slot(ENTRY), IDENTIFIER),
        ];
        let ask = |source: &dyn CalleeSource, order: &[usize]| {
            let mut answers = vec![None; questions.len()];
            for &index in order {
                let (which, shown) = questions[index];
                answers[index] = source.itanium_name(which, shown);
            }
            answers
        };
        let all = [0, 1, 2, 3, 4];
        let expected = ask(&Source, &all);
        assert!(expected[0].is_some() && expected[0] == expected[1]);
        let mut logs = Vec::new();
        for order in [[0, 1, 2, 3, 4], [1, 0, 2, 4, 3], [4, 3, 2, 1, 0]] {
            let recording = Recording::for_profile(&Source, now);
            assert_eq!(ask(&recording, &order), expected);
            // A form asked about again is the one answer.
            assert_eq!(ask(&recording, &order), expected);
            let bytes = recording.into_log().encode(ENTRY)?;
            let replay = CalleeLog::decode_for_profile(&bytes, ENTRY, now.id, "x86_64", "elf")?;
            assert_eq!(replay.encode(ENTRY)?, bytes);
            for replayed in [[0, 1, 2, 3, 4], [1, 0, 2, 4, 3]] {
                assert_eq!(ask(&replay, &replayed), expected, "{order:?}");
            }
            logs.push(bytes);
        }
        assert!(logs.iter().all(|bytes| *bytes == logs[0]));
        // A run that asked about one form answers the other with nothing.
        let recording = Recording::for_profile(&Source, now);
        let _ = ask(&recording, &[1]);
        let one = recording.into_log().encode(ENTRY)?;
        assert!(one.len() < logs[0].len());
        let replay = CalleeLog::decode(&one, ENTRY)?;
        assert_eq!(
            ask(&replay, &all),
            [None, expected[1].clone(), None, None, None]
        );
        // The forms of a name are in order and no form is given twice:
        // the two forms of the function, swapped or repeated, are refused.
        let spelled = expected[0].as_deref().unwrap();
        let form = |shown: &str| {
            let mut bytes = vec![0, 0, shown.len() as u8];
            bytes.extend_from_slice(shown.as_bytes());
            bytes.push(spelled.len() as u8);
            bytes.extend_from_slice(spelled.as_bytes());
            bytes
        };
        let (first, second) = (form(IDENTIFIER), form(PRINTED));
        let both = [first.clone(), second.clone()].concat();
        let at = logs[0]
            .windows(both.len())
            .position(|window| window == both)
            .expect("the two forms, in their order");
        for forms in [
            [second.clone(), first.clone()],
            [first.clone(), first.clone()],
            [second.clone(), second.clone()],
        ] {
            let mut bad = logs[0][..at].to_vec();
            bad.extend(forms.concat());
            bad.extend_from_slice(&logs[0][at + both.len()..]);
            assert!(CalleeLog::decode(&bad, ENTRY).is_err());
        }
        Ok(())
    }

    /// The names of a table through the questions that print one, as a
    /// run records them and a log alone replays them: clone suffixes, a
    /// symbol version, an import slot, a data name, and a name whose
    /// printed form ends in `::`, which `name` and `function_start` ask
    /// about by two texts. The replay is byte for byte the run.
    #[test]
    fn decoded_names_replay_byte_for_byte_from_the_log_alone() -> Result<()> {
        use crate::decompile::callees::{CalleeNames, c_identifier};
        use crate::decompile::calls::TableName;
        use crate::decompile::itanium_names::ItaniumNames;
        use crate::decompile::pipeline;
        const ENTRY: u64 = 0x4000;
        const COLD: u64 = 0x5000;
        const CONSTPROP: u64 = 0x5010;
        const VERSIONED: u64 = 0x5020;
        const SCOPED: u64 = 0x5030;
        const SLOT: u64 = 0x8000;
        const DATA: u64 = 0x9000;
        // `f` in an unnamed namespace of a namespace named `_Zaa..a`, 157
        // bytes: every released profile prints the name-only decoding,
        // `_Zaa..a::(anonymous namespace)::f`, cut at the printed bound
        // after the `::`, and that text still starts as a mangled name.
        let scope = format!("_Z{}", "a".repeat(155));
        let scoped = format!("_ZN{}{scope}12_GLOBAL__N_11fEv", scope.len());
        let table = CalleeNames::of_table_names(
            &[
                (COLD, "_ZN3fooIiE3barEv.cold"),
                (CONSTPROP, "_ZN3fooIiE3bazEv.constprop.0"),
                (VERSIONED, "_ZN3fooIiE3quxEv@@V2"),
                (SCOPED, &scoped),
            ],
            &[(SLOT, "_ZNSt6vectorIiSaIiEE9push_backEOi@GLIBCXX_3.4")],
            &[(DATA, "_ZTV3Foo")],
        );
        // Calls of the four functions, the addresses of two of them as
        // arguments of a call through the slot, and a read of the data.
        let mut code = Vec::new();
        let mut rip = |opcode: &[u8], target: u64| {
            code.extend_from_slice(opcode);
            let next = ENTRY + code.len() as u64 + 4;
            code.extend_from_slice(&(target.wrapping_sub(next) as u32).to_le_bytes());
        };
        for target in [COLD, CONSTPROP, VERSIONED, SCOPED] {
            rip(&[0xe8], target);
        }
        rip(&[0x48, 0x8d, 0x3d], COLD);
        rip(&[0x48, 0x8d, 0x35], SCOPED);
        rip(&[0xff, 0x15], SLOT);
        rip(&[0x48, 0x8b, 0x05], DATA);
        code.push(0xc3);
        let graph = crate::analysis::test_x64_graph(&code, ENTRY, ENTRY);
        let now = profile::current();
        let selected = profile::for_graph(now, &graph);
        assert!(selected.has_itanium_names());
        let run = |source: &dyn CalleeSource| {
            let context = pipeline::Context::for_profile(now);
            let output = pipeline::run_with(&graph, &context, source).decompilation;
            (output.text(), serde_json::to_string(&output).unwrap())
        };
        // Every question that prints a name, of every address.
        let ask = |source: &dyn CalleeSource| {
            let names = ItaniumNames::for_profile(now, source).unwrap();
            let mut answers = Vec::new();
            for address in [COLD, CONSTPROP, VERSIONED, SCOPED, SLOT, DATA, ENTRY] {
                answers.push(format!(
                    "{address:#x}: {:?}",
                    (
                        names.name(address),
                        names.defined_name(address),
                        names.function_start(address),
                        names.address_name(address),
                        names.slot_name(address),
                        names.delay_target(address, address),
                        names.data_name(address),
                        names.data_slot_name(address),
                    )
                ));
            }
            answers
        };
        // The log of the run alone, and the log of the questions.
        let recording = Recording::for_graph(&table, selected, &graph);
        let (text, document) = run(&recording);
        let bytes = recording.into_log().encode(ENTRY)?;
        let recording = Recording::for_graph(&table, selected, &graph);
        let answers = ask(&recording);
        let asked = recording.into_log().encode(ENTRY)?;
        // What the run printed: the decoded names, by every path.
        let names = ItaniumNames::for_profile(now, &table).unwrap();
        let printed = table.name(SCOPED).unwrap();
        let spelled = names.name(SCOPED).unwrap();
        assert_eq!(printed, format!("{scope}::"));
        assert_ne!(spelled, printed);
        assert_eq!(names.function_start(SCOPED).unwrap().0, spelled);
        for name in [
            "foo_int::bar_cold(",
            "foo_int::baz_constprop_0(",
            "foo_int::qux(",
            "std::vector_int_std::allocator_int::push_back(",
            &format!("{spelled}("),
        ] {
            assert!(text.contains(name), "{name}:\n{text}");
        }
        assert!(!text.contains("_ZN3foo"), "{text}");
        assert!(!text.contains(&format!("{printed}(")), "{text}");
        // In a thread that has spelled no name, from the log alone.
        let (replayed, replayed_answers) = std::thread::scope(|threads| {
            let replay = || -> Result<_> {
                let decode = |bytes: &[u8]| {
                    CalleeLog::decode_for_profile(bytes, ENTRY, selected.id, "x86_64", "elf")
                };
                Ok((run(&decode(&bytes)?), ask(&decode(&asked)?)))
            };
            threads.spawn(replay).join().unwrap()
        })?;
        assert_eq!(replayed.0, text);
        assert_eq!(replayed.1, document);
        assert_eq!(replayed_answers, answers);
        // The name with two printed forms is asked about by both in the
        // one run, and its log answers both: `name` by the printed text,
        // `function_start` by its identifier.
        let identifier = c_identifier(&printed);
        assert_ne!(identifier, printed);
        for bytes in [&bytes, &asked] {
            let log = CalleeLog::decode(bytes, ENTRY)?;
            for shown in [&printed, &identifier] {
                assert_eq!(
                    log.itanium_name(TableName::Function(SCOPED), shown),
                    Some(spelled.clone()),
                    "{shown}"
                );
            }
        }
        // The other names have one printed form.
        for address in [COLD, CONSTPROP, VERSIONED] {
            let printed = table.name(address).unwrap();
            assert_eq!(c_identifier(&printed), printed);
        }
        Ok(())
    }

    /// Bit 96's answers follow the caller widths, which are then written
    /// even when empty; logs without them keep their bytes.
    #[test]
    fn forwarded_pointers_are_a_record_after_the_caller_widths() -> Result<()> {
        use crate::decompile::calls::CallerStructs;
        const ENTRY: u64 = 0x4000;
        const OTHER: u64 = 0x4040;
        struct Source;
        fn structs() -> CallerStructs {
            let mut answer = CallerStructs::default();
            answer.0[1] = Some((7, 1));
            answer
        }
        fn forwarded(address: u64) -> CallerStructs {
            let mut answer = CallerStructs::default();
            match address {
                ENTRY => answer.0[0] = Some((300, 0)),
                OTHER => {
                    answer.0[2] = Some((5, 2));
                    answer.0[5] = Some((70_000, 1));
                }
                _ => {}
            }
            answer
        }
        impl CalleeSource for Source {
            fn caller_structs(&self, address: u64) -> CallerStructs {
                if address == ENTRY {
                    structs()
                } else {
                    CallerStructs::default()
                }
            }
            fn forwarded_pointers(&self, address: u64) -> CallerStructs {
                forwarded(address)
            }
        }
        let old = profile::before_forwarded_pointers();
        let now = profile::current();
        // The earlier profile's log: structures only.
        let previous = Recording::for_profile(&Source, old);
        assert_eq!(previous.caller_structs(ENTRY), structs());
        let prefix = previous.into_log().encode(ENTRY)?;
        let replay = CalleeLog::decode(&prefix, ENTRY)?;
        assert!(replay.forwarded_pointers(ENTRY).is_empty());
        assert_eq!(replay.caller_structs(ENTRY), structs());
        assert_eq!(replay.encode(ENTRY)?, prefix);
        assert_eq!(
            CalleeLog::decode_for_profile(&prefix, ENTRY, old.id, "x86_64", "elf")?,
            replay
        );
        // The same answers and the forwarded types: an empty caller-width
        // section, then the new one.
        let recording = Recording::for_profile(&Source, now);
        assert_eq!(recording.caller_structs(ENTRY), structs());
        assert!(recording.forwarded_pointers(ENTRY + 8).is_empty());
        assert_eq!(recording.forwarded_pointers(ENTRY), forwarded(ENTRY));
        assert_eq!(recording.forwarded_pointers(OTHER), forwarded(OTHER));
        let bytes = recording.into_log().encode(ENTRY)?;
        assert_eq!(&bytes[..prefix.len()], prefix);
        let tail = &bytes[prefix.len()..];
        assert_eq!(tail[0], 0, "empty caller widths");
        assert_eq!(tail[1], 2, "two forwarded answers");
        let replay = CalleeLog::decode(&bytes, ENTRY)?;
        assert_eq!(replay.caller_structs(ENTRY), structs());
        assert_eq!(replay.caller_widths(ENTRY), 0);
        assert_eq!(replay.forwarded_pointers(ENTRY), forwarded(ENTRY));
        assert_eq!(replay.forwarded_pointers(OTHER), forwarded(OTHER));
        assert!(replay.forwarded_pointers(ENTRY + 8).is_empty());
        assert_eq!(replay.encode(ENTRY)?, bytes);
        assert_eq!(
            CalleeLog::decode_for_profile(&bytes, ENTRY, now.id, "x86_64", "elf")?,
            replay
        );
        // Only the forwarded-pointer profile on an ELF x86-64 graph reads it.
        for (id, arch, format) in [
            (old.id, "x86_64", "elf"),
            (now.id, "x86_64", "pe"),
            (now.id, "x86_64", "macho"),
            (now.id, "aarch64", "elf"),
            (now.id, "arm", "elf"),
        ] {
            assert!(
                CalleeLog::decode_for_profile(&bytes, ENTRY, id, arch, format).is_err(),
                "{arch} {format}"
            );
        }
        // Forwarded types alone: every earlier section is written empty.
        struct Alone;
        impl CalleeSource for Alone {
            fn forwarded_pointers(&self, address: u64) -> CallerStructs {
                forwarded(address)
            }
        }
        let recording = Recording::for_profile(&Alone, now);
        assert_eq!(recording.forwarded_pointers(OTHER), forwarded(OTHER));
        let alone = recording.into_log().encode(ENTRY)?;
        let replay = CalleeLog::decode(&alone, ENTRY)?;
        assert_eq!(replay.forwarded_pointers(OTHER), forwarded(OTHER));
        assert!(replay.caller_structs(ENTRY).is_empty());
        assert_eq!(replay.encode(ENTRY)?, alone);
        // A cut log, an empty or out-of-range mask, a parameter past the
        // sixth and an empty section all fail.
        for end in prefix.len() + 1..bytes.len() {
            assert!(CalleeLog::decode(&bytes[..end], ENTRY).is_err(), "{end}");
        }
        let section = prefix.len() + 1;
        let bad_tails: [Vec<u8>; 4] = [
            vec![0],
            vec![1, 0, 0],
            vec![1, 0, 0x40, 1, 0],
            vec![1, 0, 1, 1, 6],
        ];
        for tail in &bad_tails {
            let mut bad = bytes[..section].to_vec();
            bad.extend(tail);
            assert!(CalleeLog::decode(&bad, ENTRY).is_err(), "{tail:x?}");
        }
        Ok(())
    }

    #[test]
    fn string_slots_are_an_independent_canonical_record_after_widths() -> Result<()> {
        use crate::decompile::callees::source_digest_for_profile;
        const ENTRY: u64 = 0x4000;
        struct Source;
        impl CalleeSource for Source {
            fn string_slots(&self, address: u64) -> u8 {
                if address == ENTRY { 0x21 } else { 0 }
            }
            fn call_widths(&self, _: u64) -> u16 {
                0x000c
            }
        }
        let old = profile::before_string_slots();
        let now = profile::current();
        assert_ne!(
            source_digest_for_profile(now.id),
            source_digest_for_profile(old.id)
        );
        let previous = Recording::for_profile(&Source, old);
        assert_eq!(previous.call_widths(ENTRY), 12);
        let prefix = previous.into_log().encode(ENTRY)?;
        let replay = CalleeLog::decode(&prefix, ENTRY)?;
        assert_eq!(replay.string_slots(ENTRY), 0);
        assert_eq!(replay.encode(ENTRY)?, prefix);
        let recording = Recording::for_profile(&Source, now);
        assert_eq!(recording.string_slots(ENTRY + 1), 0);
        assert_eq!(recording.call_widths(ENTRY), 12);
        assert_eq!(recording.string_slots(ENTRY), 0x21);
        let bytes = recording.into_log().encode(ENTRY)?;
        assert_eq!(&bytes[..prefix.len()], prefix);
        assert_eq!(&bytes[prefix.len()..], [1, 0, 0x21]);
        let replay = CalleeLog::decode(&bytes, ENTRY)?;
        assert_eq!(replay.call_pointers(ENTRY), 0);
        assert_eq!(replay.call_widths(ENTRY), 12);
        assert_eq!(replay.string_slots(ENTRY), 0x21);
        assert_eq!(replay.encode(ENTRY)?, bytes);
        let decoded = CalleeLog::decode_for_profile(&bytes, ENTRY, now.id, "x86_64", "elf")?;
        assert_eq!(decoded, replay);
        for (id, arch, format) in [
            (old.id, "x86_64", "elf"),
            (now.id, "x86_64", "pe"),
            (now.id, "x86_64", "macho"),
            (now.id, "arm", "elf"),
            (now.id, "aarch64", "elf"),
        ] {
            assert!(CalleeLog::decode_for_profile(&bytes, ENTRY, id, arch, format).is_err());
            assert!(CalleeLog::decode_for_profile(&prefix, ENTRY, id, arch, format).is_ok());
        }
        for tail in [
            &[0][..],
            &[1, 0, 0],
            &[1, 0, 64],
            &[1, 0, 0x80],
            &[1, 0],
            &[2, 0, 1, 0, 2],
        ] {
            let mut bad = prefix.clone();
            bad.extend(tail);
            assert!(CalleeLog::decode(&bad, ENTRY).is_err(), "{tail:x?}");
        }
        Ok(())
    }

    #[test]
    fn call_pointer_answers_change_only_dependent_document_digests() -> Result<()> {
        use crate::decompile::callees::source_digest_for_profile;
        const ENTRY: u64 = 0x4000;
        const OTHER: u64 = 0x4020;
        struct Tables(u16, u16);
        impl CalleeSource for Tables {
            fn call_pointers(&self, address: u64) -> u16 {
                match address {
                    ENTRY => self.0,
                    OTHER => self.1,
                    _ => 0,
                }
            }
        }
        let prior = profile::before_call_pointers();
        let now = profile::with_call_pointers(prior);
        assert_ne!(
            source_digest_for_profile(now.id),
            source_digest_for_profile(prior.id)
        );
        let digest = |source: &Tables| -> Result<String> {
            let recording = Recording::for_profile(source, now);
            assert_eq!(recording.call_pointers(ENTRY), source.0);
            let log = recording.into_log();
            let bytes = log.encode(ENTRY)?;
            let replay = CalleeLog::decode(&bytes, ENTRY)?;
            assert_eq!(replay, log);
            assert_eq!(replay.call_pointers(ENTRY), source.0);
            assert_eq!(replay.call_pointers(OTHER), 0);
            let mut documents = DerivedDocuments::new();
            documents.add_callees(&bytes);
            Ok(documents.finish())
        };
        let first = digest(&Tables(0x2021, 1))?;
        assert_eq!(first, digest(&Tables(0x2021, 2))?);
        assert_ne!(first, digest(&Tables(0x0021, 1))?);
        assert_ne!(first, digest(&Tables(0, 1))?);
        let source = Tables(0x2021, 1);
        let old = Recording::for_profile(&source, prior)
            .into_log()
            .encode(ENTRY)?;
        assert_eq!(old, [4, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let recording = Recording::for_profile(&source, now);
        assert_eq!(recording.call_pointers(0), 0);
        assert_eq!(recording.into_log().encode(ENTRY)?, old);
        Ok(())
    }

    #[test]
    fn callee_log_round_trips_mips_gp_and_replays_r5900_gp_function() {
        struct GpSource(u64);
        impl CalleeSource for GpSource {
            fn mips_gp(&self) -> Option<u64> {
                Some(self.0)
            }
        }

        // Test encode/decode round-trip of mips_gp alone.
        let gp_val = 0x0041_8000_u64;
        let gp_source = GpSource(gp_val);
        let recording = Recording::new(&gp_source);
        assert_eq!(recording.mips_gp(), Some(gp_val));
        let bytes = recording.into_log().encode(0x100000).unwrap();
        let decoded = CalleeLog::decode(&bytes, 0x100000).unwrap();
        assert_eq!(decoded.mips_gp(), Some(gp_val));

        // Trailing bytes after mips_gp are rejected.
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(CalleeLog::decode(&bad, 0x100000).is_err());

        // Full R5900 `$gp`-relative function: `lw $v0, 0x100($gp); jr $ra; nop`.
        let graph = crate::analysis::FunctionGraph {
            schema_version: 1,
            stage: "reachable_disassembly".into(),
            entry: 0x100000,
            format: "elf".to_owned(),
            architecture: crate::mips::R5900_ARCHITECTURE.to_owned(),
            arm_mode: None,
            status: crate::analysis::AnalysisStatus::Complete,
            boundary_confidence: crate::analysis::BoundaryConfidence::Unknown,
            limits: crate::analysis::Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            instruction_count: 3,
            warnings: Vec::new(),
            call_targets: Vec::new(),
            exception_cleanup: None,
            blocks: vec![crate::analysis::Block {
                start: 0x100000,
                successors: Default::default(),
                instructions: vec![
                    crate::analysis::InstructionRecord {
                        address: 0x100000,
                        size: 4,
                        bytes: crate::analysis::RecordBytes::from_hex(&format!(
                            "{:08x}",
                            0x8f82_0100_u32.swap_bytes()
                        ))
                        .unwrap(), // lw $v0, 0x100($gp)
                        text: "lw $v0, 256($gp)".to_owned(),
                        flow: "next".into(),
                        successors: smallvec::smallvec![0x100004],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                    crate::analysis::InstructionRecord {
                        address: 0x100004,
                        size: 4,
                        bytes: crate::analysis::RecordBytes::from_hex(&format!(
                            "{:08x}",
                            0x03e0_0008_u32.swap_bytes()
                        ))
                        .unwrap(), // jr $ra
                        text: "jr $ra".to_owned(),
                        flow: crate::analysis::MIPS_BEFORE_SLOT.into(),
                        successors: smallvec::smallvec![0x100008],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                    crate::analysis::InstructionRecord {
                        address: 0x100008,
                        size: 4,
                        bytes: crate::analysis::RecordBytes::from_hex("00000000").unwrap(),
                        text: "nop".to_owned(),
                        flow: crate::analysis::MIPS_SLOT_END.into(),
                        successors: Default::default(),
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                ],
            }],
        };

        let gp_source = GpSource(gp_val);
        let live_recording = Recording::new(&gp_source);
        let ctx = crate::decompile::pipeline::Context::current();
        let live_out = crate::decompile::pipeline::run_with(&graph, &ctx, &live_recording);
        assert!(
            live_out.decompilation.text().contains("g_418100"),
            "expected resolved $gp+0x100 global in output:\n{}",
            live_out.decompilation.text()
        );

        let log_bytes = live_recording.into_log().encode(graph.entry).unwrap();
        let replay_log = CalleeLog::decode(&log_bytes, graph.entry).unwrap();
        let replay_out = crate::decompile::pipeline::run_with(&graph, &ctx, &replay_log);
        assert_eq!(
            serde_json::to_vec(live_out.ssa.hir().expect("pruned HIR")).unwrap(),
            serde_json::to_vec(replay_out.ssa.hir().expect("pruned HIR")).unwrap(),
            "SSA derived on replay must match recorded run byte-for-byte"
        );
    }

    #[test]
    fn callee_log_round_trips_power_small_data_and_replays_a_dol_function() {
        struct SdaSource(Option<u64>, Option<u64>, Option<u64>);
        impl CalleeSource for SdaSource {
            fn mips_gp(&self) -> Option<u64> {
                self.2
            }
            fn power_small_data(&self) -> (Option<u64>, Option<u64>) {
                (self.0, self.1)
            }
        }
        // Each base alone, both, and after a `mips_gp` answer.
        for source in [
            SdaSource(Some(0x8000_8000), None, None),
            SdaSource(None, Some(0x8000_6000), None),
            SdaSource(Some(0x8000_8000), Some(0x8000_6000), None),
            SdaSource(Some(0x8000_8000), Some(0x8000_6000), Some(0x41_8000)),
        ] {
            let recording = Recording::new(&source);
            assert_eq!(recording.power_small_data(), (source.0, source.1));
            assert_eq!(recording.mips_gp(), source.2);
            let bytes = recording.into_log().encode(0x1000).unwrap();
            let decoded = CalleeLog::decode(&bytes, 0x1000).unwrap();
            assert_eq!(decoded.power_small_data(), (source.0, source.1));
            assert_eq!(decoded.mips_gp(), source.2);
            let mut bad = bytes.clone();
            bad.push(0);
            assert!(CalleeLog::decode(&bad, 0x1000).is_err());
        }
        // A log without the answer still decodes as before: no bases.
        let empty = Recording::new(&SdaSource(None, None, Some(0x41_8000)));
        assert_eq!(empty.power_small_data(), (None, None));
        let bytes = empty.into_log().encode(0x1000).unwrap();
        assert_eq!(
            CalleeLog::decode(&bytes, 0x1000)
                .unwrap()
                .power_small_data(),
            (None, None)
        );

        // `lwz r3, -0x4000(r13); blr` in a DOL: r13 folds to its base.
        let record = |address: u64, word: u32, text: &str, flow: &'static str| {
            crate::analysis::InstructionRecord {
                address,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex(&format!("{word:08x}")).unwrap(),
                text: text.to_owned(),
                flow: flow.into(),
                successors: if flow == "return" {
                    Default::default()
                } else {
                    smallvec::smallvec![address + 4]
                },
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            }
        };
        let graph = crate::analysis::FunctionGraph {
            schema_version: 1,
            stage: "reachable_disassembly".into(),
            entry: 0x8000_3140,
            format: crate::dol::FORMAT.to_owned(),
            architecture: crate::power::PPC32_ARCHITECTURE.to_owned(),
            arm_mode: None,
            status: crate::analysis::AnalysisStatus::Complete,
            boundary_confidence: crate::analysis::BoundaryConfidence::Unknown,
            limits: crate::analysis::Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            instruction_count: 2,
            warnings: Vec::new(),
            call_targets: Vec::new(),
            exception_cleanup: None,
            blocks: vec![crate::analysis::Block {
                start: 0x8000_3140,
                successors: Default::default(),
                instructions: vec![
                    record(0x8000_3140, 0x806d_c000, "lwz r3, -16384(r13)", "next"),
                    record(0x8000_3144, 0x4e80_0020, "blr", "return"),
                ],
            }],
        };
        let source = SdaSource(Some(0x8000_8000), Some(0x8000_6000), None);
        let live = Recording::new(&source);
        let ctx = crate::decompile::pipeline::Context::current();
        let live_out = crate::decompile::pipeline::run_with(&graph, &ctx, &live);
        let text = live_out.decompilation.text();
        assert!(
            text.contains("80004000") && !text.contains("r13"),
            "expected r13-0x4000 folded to 0x80004000:\n{text}"
        );
        let log =
            CalleeLog::decode(&live.into_log().encode(graph.entry).unwrap(), graph.entry).unwrap();
        let replay_out = crate::decompile::pipeline::run_with(&graph, &ctx, &log);
        assert_eq!(
            serde_json::to_vec(live_out.ssa.hir().expect("pruned HIR")).unwrap(),
            serde_json::to_vec(replay_out.ssa.hir().expect("pruned HIR")).unwrap(),
            "replay must match the recorded run"
        );
        // Without the answer (an ELF, or an earlier profile) r13 stays a
        // register.
        let plain =
            crate::decompile::pipeline::run_with(&graph, &ctx, &crate::decompile::calls::NoCallees);
        assert!(
            plain.decompilation.text().contains("r13"),
            "{}",
            plain.decompilation.text()
        );
    }

    #[test]
    fn call_pointer_masks_follow_stack_widths_and_reject_invalid_evidence() -> Result<()> {
        use crate::decompile::stack_arguments::StackWidths;
        use crate::ir::CallConvention;
        struct Tables;
        impl CalleeSource for Tables {
            fn stack_argument_widths(&self, _: u64, _: CallConvention) -> Option<StackWidths> {
                Some(StackWidths::default())
            }

            fn call_pointers(&self, _: u64) -> u16 {
                0x0103
            }
        }
        let recording = Recording::new(&Tables);
        let abi = CallConvention::SysvAmd64;
        let widths = recording.stack_argument_widths(0x4040, abi);
        let mut prior = recording.into_log().encode(0x4030)?;
        let replay = CalleeLog::decode(&prior, 0x4030)?;
        assert_eq!(replay.call_pointers(0x4030), 0);
        assert_eq!(replay.encode(0x4030)?, prior);
        let recording = Recording::new(&Tables);
        assert_eq!(recording.stack_argument_widths(0x4040, abi), widths);
        assert_eq!(recording.call_pointers(0x4030), 0x0103);
        let bytes = recording.into_log().encode(0x4030)?;
        assert_eq!(&bytes[..prior.len()], prior);
        // One answer at the entry, encoded as a zero delta and a varint.
        assert_eq!(&bytes[prior.len()..], &[1, 0, 0x83, 2]);
        let replay = CalleeLog::decode(&bytes, 0x4030)?;
        assert_eq!(replay.stack_argument_widths(0x4040, abi), widths);
        assert_eq!(replay.call_pointers(0x4030), 0x0103);
        // The widths follow the pointers, whose section is then written
        // even when it is empty.
        struct Widths(u16);
        impl CalleeSource for Widths {
            fn call_pointers(&self, _: u64) -> u16 {
                self.0
            }

            fn call_widths(&self, _: u64) -> u16 {
                0x0c01
            }
        }
        for (mask, tail) in [
            (0, &[0, 1, 0, 0x81, 0x18][..]),
            (0x0103, &[1, 0, 0x83, 2, 1, 0, 0x81, 0x18]),
        ] {
            let source = Widths(mask);
            let recording = Recording::new(&source);
            assert_eq!(recording.call_pointers(0x4030), mask);
            assert_eq!(recording.call_widths(0x4030), 0x0c01);
            let log = recording.into_log();
            let bytes = log.encode(0x4030)?;
            assert!(bytes.ends_with(tail), "{bytes:x?}");
            let replay = CalleeLog::decode(&bytes, 0x4030)?;
            assert_eq!(replay, log);
            assert_eq!(replay.call_pointers(0x4030), mask);
            assert_eq!(replay.call_widths(0x4030), 0x0c01);
            assert_eq!(replay.call_widths(0x4031), 0);
            // Empty section, empty mask, seventh and ninth positions, truncation.
            let start = bytes.len() - 4;
            for bad in [
                &[0][..],
                &[1, 0, 0],
                &[1, 0, 0x80, 0x20],
                &[1, 0, 0x80, 0x80, 4],
                &[1, 0, 0x81],
            ] {
                let mut bytes = bytes[..start].to_vec();
                bytes.extend_from_slice(bad);
                assert!(CalleeLog::decode(&bytes, 0x4030).is_err(), "{bad:x?}");
            }
        }
        // Empty section, empty mask, seventh place, bytes of no pointer or of another one,
        // overflow, and truncation.
        let start = prior.len();
        for bad in [
            &[0][..],
            &[1, 0, 0],
            &[1, 0, 0x40],
            &[1, 0, 0x80, 2],
            &[1, 0, 0x82, 2],
            &[1, 0, 0x81, 0x80, 4],
            &[1, 0, 0x83],
        ] {
            prior.truncate(start);
            prior.extend_from_slice(bad);
            assert!(CalleeLog::decode(&prior, 0x4030).is_err());
        }
        use crate::decompile::profile::{
            AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET as A64,
            ARM32_CALL_ARGUMENTS_PROFILE_OFFSET as A32,
        };
        for (bit, arch, address, mask, widths) in [
            (A32, "arm", 0x4031, 0x0808, 0x80),
            (A64, "aarch64", 0x4030, 0x8080, 0x8000),
        ] {
            struct Masks(u16, u16);
            impl CalleeSource for Masks {
                fn call_pointers(&self, _: u64) -> u16 {
                    self.0
                }
                fn call_widths(&self, _: u64) -> u16 {
                    self.1
                }
            }
            let source = Masks(mask, widths);
            let recording = Recording::new(&source);
            recording.call_pointers(address);
            recording.call_widths(address);
            let log = recording.into_log();
            let bytes = log.encode(0x4030)?;
            let replay = CalleeLog::decode_for_profile(&bytes, 0x4030, bit, arch, "elf")?;
            assert_eq!(replay, log);
            assert_eq!(replay.call_pointers(address), mask);
            assert_eq!(replay.call_widths(address), widths);
            assert_eq!(replay.encode(0x4030)?, bytes);
        }
        // Position four fits ARM32. Five does not. Only a matching A64
        // profile on a supported image admits position eight.
        for (tail, arm32, x64, a64) in [
            (&[1, 0, 0x08][..], true, true, true),
            (&[1, 0, 0x10], false, true, true),
            (&[1, 0, 0x80, 1], false, false, true),
            (&[0, 1, 0, 0x40], true, true, true),
            (&[0, 1, 0, 0x80, 2], false, true, true),
            (&[0, 1, 0, 0x80, 0x80, 1], false, false, true),
            (&[0, 1, 0, 0x80, 0x80, 4], false, false, false),
        ] {
            prior.truncate(start);
            prior.extend_from_slice(tail);
            let valid = |profile, arch, format| {
                CalleeLog::decode_for_profile(&prior, 0x4030, profile, arch, format).is_ok()
            };
            assert_eq!(valid(A32, "arm", "elf"), arm32);
            assert_eq!(valid(0, "x86_64", "elf"), x64);
            assert_eq!(valid(A64, "x86_64", "elf"), x64);
            assert_eq!(valid(0, "aarch64", "elf"), x64);
            assert_eq!(valid(A64, "aarch64", "pe"), x64);
            assert_eq!(valid(A64, "aarch64", "elf"), a64);
            assert_eq!(valid(A64, "aarch64", "macho"), a64);
        }
        Ok(())
    }

    /// The floats-and-saves layer's answers replay from the log, in one
    /// section after the call-boundaries answers, which are then written
    /// even when empty; either kind alone round-trips (an empty save mask
    /// is an answer), and a log without an answer keeps its bytes.
    #[test]
    fn floats_and_saves_answers_round_trip_and_leave_other_logs_alone() -> Result<()> {
        use crate::ir::CallConvention;
        struct Tables;
        impl CalleeSource for Tables {
            fn float_argument_reads(
                &self,
                address: u64,
                _convention: CallConvention,
            ) -> Option<u8> {
                (address == 0x4100).then_some(0b11)
            }

            fn saved_vector_registers(&self, entry: u64) -> Option<u16> {
                match entry {
                    0x4030 => Some(0b1100_0000),
                    0x4040 => Some(0),
                    _ => None,
                }
            }
        }
        let sysv = CallConvention::SysvAmd64;
        let recording = Recording::new(&Tables);
        assert_eq!(recording.float_argument_reads(0x4100, sysv), Some(0b11));
        assert_eq!(recording.float_argument_reads(0x4200, sysv), None);
        assert_eq!(recording.saved_vector_registers(0x4030), Some(0b1100_0000));
        assert_eq!(recording.saved_vector_registers(0x4040), Some(0));
        assert_eq!(recording.saved_vector_registers(0x4050), None);
        let log = recording.into_log();
        let bytes = log.encode(0x4030)?;
        let replay = CalleeLog::decode(&bytes, 0x4030)?;
        assert_eq!(replay, log);
        assert_eq!(replay.float_argument_reads(0x4100, sysv), Some(0b11));
        assert_eq!(replay.float_argument_reads(0x4200, sysv), None);
        assert_eq!(replay.saved_vector_registers(0x4030), Some(0b1100_0000));
        assert_eq!(replay.saved_vector_registers(0x4040), Some(0));
        assert_eq!(replay.saved_vector_registers(0x4050), None);
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x4030).is_err());
        // A save answer alone.
        let recording = Recording::new(&Tables);
        assert_eq!(recording.saved_vector_registers(0x4040), Some(0));
        let log = recording.into_log();
        assert_eq!(CalleeLog::decode(&log.encode(0)?, 0)?, log);
        // A log a run without an answer wrote keeps its encoding.
        let recording = Recording::new(&Tables);
        assert_eq!(recording.float_argument_reads(0x4200, sysv), None);
        assert_eq!(
            recording.into_log().encode(0)?,
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        Ok(())
    }

    #[test]
    fn arm32_output_layout_needs_both_answers_and_the_selected_elf_profile() -> Result<()> {
        use crate::decompile::callees::{arm32_output_profile, source_digest_for_profile};
        struct Source(bool, bool);
        impl CalleeSource for Source {
            fn arm32_vfp_arguments(&self) -> bool {
                self.0
            }
            fn arm32_output_layout(&self) -> bool {
                self.1
            }
        }
        let mut graph = crate::analysis::test_x64_graph(&[0xc3], 0x8000, 0x8000);
        graph.format = "elf".into();
        graph.architecture = "arm".into();
        graph.arm_mode = Some(crate::arm32::ArmMode::Thumb);
        let old = profile::for_graph(profile::before_arm32_call_arguments(), &graph);
        // Bit 95 asks a question of its own and is checked on its own.
        let now = profile::for_graph(profile::before_arm32_caller_widths(), &graph);
        graph.architecture = "aarch64".into();
        graph.arm_mode = None;
        let a64 = profile::for_graph(profile::current(), &graph);
        assert!(arm32_output_profile(now));
        assert!(!arm32_output_profile(old));
        assert!(!arm32_output_profile(a64));
        let mut expected = source_digest_for_profile(old.id).to_owned();
        for suffix in [
            "\0call-pointers/v1",
            "\0call-widths/v1",
            "\0arm-call-arguments/v1",
            "\0arm32-output-layout/v1",
        ] {
            let mut hash = Sha256::new();
            hash.update(expected.as_bytes());
            hash.update(suffix.as_bytes());
            expected = format!("sha256:{:x}", hash.finalize());
        }
        assert_eq!(source_digest_for_profile(now.id), expected);

        let yes = Source(true, true);
        let early = Recording::for_profile(&yes, now);
        assert!(!early.arm32_output_layout());
        let empty = early.into_log().encode(0)?;
        assert_eq!(empty, [4, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(
            !CalleeLog::decode_for_profile(&empty, 0, now.id, "arm", "elf")?.arm32_output_layout()
        );
        let record = |p, source: &Source| {
            let rec = Recording::for_profile(source, p);
            assert_eq!(rec.arm32_vfp_arguments(), source.0);
            let can = rec.arm32_output_layout();
            let log = rec.into_log();
            assert_eq!(log.arm32_output_layout(), can);
            log
        };
        let missing = record(now, &Source(false, true));
        assert_eq!(missing.encode(0)?, empty);
        let earlier = record(old, &yes).encode(0)?;
        assert_eq!(earlier.last(), Some(&1));
        assert_eq!(record(now, &Source(true, false)).encode(0)?, earlier);
        assert_eq!(record(a64, &yes).encode(0)?, earlier);
        for id in [old.id, now.id, a64.id] {
            let log = CalleeLog::decode_for_profile(&earlier, 0, id, "arm", "elf")?;
            assert!(log.arm32_vfp_arguments());
            assert!(!log.arm32_output_layout());
            assert_eq!(log.encode(0)?, earlier);
        }
        let saved = record(now, &yes);
        let bytes = saved.encode(0)?;
        assert_eq!(bytes.last(), Some(&3));
        assert_eq!(bytes[..bytes.len() - 1], earlier[..earlier.len() - 1]);
        let replay = CalleeLog::decode_for_profile(&bytes, 0, now.id, "arm", "elf")?;
        assert!(replay.arm32_vfp_arguments() && replay.arm32_output_layout());
        assert_eq!(saved, replay);
        assert_eq!(bytes, replay.encode(0)?);
        assert!(CalleeLog::decode(&bytes, 0).is_err());
        for (id, arch, format) in [
            (old.id, "arm", "elf"),
            (a64.id, "aarch64", "elf"),
            (now.id, "arm", "raw_firmware"),
            (now.id, "aarch64", "elf"),
            (now.id, "arm", "macho"),
            (profile::ARM32_CALL_ARGUMENTS_PROFILE_OFFSET, "arm", "elf"),
            (
                now.id | profile::AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET,
                "arm",
                "elf",
            ),
        ] {
            assert!(CalleeLog::decode_for_profile(&bytes, 0, id, arch, format).is_err());
        }
        let mut invalid = bytes;
        for flag in 2..=u8::MAX {
            *invalid.last_mut().unwrap() = flag;
            assert!(CalleeLog::decode_for_profile(&invalid, 0, old.id, "arm", "elf").is_err());
            assert_eq!(
                CalleeLog::decode_for_profile(&invalid, 0, now.id, "arm", "elf").is_ok(),
                flag == 3
            );
        }
        Ok(())
    }

    /// The same-answers layer's answers (`void` results, strings, data
    /// names, handed-on unread results and the ARM32 VFP flag) replay from
    /// the log, in one section after the floats-and-saves answers, which
    /// are then written even when empty; each kind alone round-trips, an
    /// invalid one is refused, and a recording made for a profile before
    /// the layer is told nothing and keeps the bytes it wrote.
    #[test]
    fn same_answers_round_trip_under_the_same_answers_layer_only() -> Result<()> {
        use crate::decompile::return_uses::UnreadResult;
        struct Tables;
        impl CalleeSource for Tables {
            fn returns_void(&self, callee: &Callee<'_>) -> bool {
                matches!(callee, Callee::Address(0x4100) | Callee::Slot(0x8000))
            }

            fn string_at(&self, address: u64) -> Option<(String, bool)> {
                match address {
                    0x5000 => Some(("%s: %d\n".to_owned(), false)),
                    0x5100 => Some(("MUI".to_owned(), true)),
                    _ => None,
                }
            }

            fn data_name(&self, address: u64) -> Option<String> {
                (address == 0x6000).then(|| "runtime_debuglock".to_owned())
            }

            fn unread_result_handed_on(&self, address: u64) -> Option<Arc<UnreadResult>> {
                (address == 0x7000).then(|| {
                    Arc::new(UnreadResult {
                        calls: vec![0x7100],
                        jumps: Vec::new(),
                        float_handed_on: false,
                        reached_calls: Default::default(),
                        vector: None,
                        handed_on: vec![0x7200],
                        leftover: None,
                    })
                })
            }

            fn arm32_vfp_arguments(&self) -> bool {
                true
            }
        }
        let now = profile::current();
        assert!(now.has_same_callee_answers());
        let recording = Recording::for_profile(&Tables, now);
        assert!(recording.returns_void(&Callee::Address(0x4100)));
        assert!(!recording.returns_void(&Callee::Address(0x4200)));
        assert!(recording.returns_void(&Callee::Slot(0x8000)));
        // Asked by address, the slot's address is no answer.
        assert!(!recording.returns_void(&Callee::Address(0x8000)));
        assert_eq!(
            recording.string_at(0x5000),
            Some(("%s: %d\n".to_owned(), false))
        );
        assert_eq!(recording.string_at(0x5100), Some(("MUI".to_owned(), true)));
        assert_eq!(recording.string_at(0x5200), None);
        assert_eq!(
            recording.data_name(0x6000).as_deref(),
            Some("runtime_debuglock")
        );
        assert_eq!(recording.data_name(0x6100), None);
        let handed_on = recording.unread_result_handed_on(0x7000);
        assert_eq!(
            handed_on.as_ref().map(|unread| unread.handed_on.clone()),
            Some(vec![0x7200])
        );
        assert!(recording.unread_result_handed_on(0x7100).is_none());
        assert!(recording.arm32_vfp_arguments());
        let log = recording.into_log();
        let bytes = log.encode(0x4030)?;
        let replay = CalleeLog::decode(&bytes, 0x4030)?;
        assert_eq!(replay, log);
        assert!(replay.returns_void(&Callee::Address(0x4100)));
        assert!(!replay.returns_void(&Callee::Address(0x4200)));
        assert!(replay.returns_void(&Callee::Slot(0x8000)));
        assert!(!replay.returns_void(&Callee::Address(0x8000)));
        assert!(!replay.returns_void(&Callee::Slot(0x4100)));
        assert_eq!(
            replay.string_at(0x5000),
            Some(("%s: %d\n".to_owned(), false))
        );
        assert_eq!(replay.string_at(0x5100), Some(("MUI".to_owned(), true)));
        assert_eq!(replay.string_at(0x5200), None);
        assert_eq!(
            replay.data_name(0x6000).as_deref(),
            Some("runtime_debuglock")
        );
        assert_eq!(replay.data_name(0x6100), None);
        assert_eq!(replay.unread_result_handed_on(0x7000), handed_on);
        assert!(replay.unread_result_handed_on(0x7100).is_none());
        assert!(replay.arm32_vfp_arguments());
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x4030).is_err());
        // Each kind alone.
        for ask in [
            (|r: &Recording<'_>| assert!(r.returns_void(&Callee::Address(0x4100))))
                as fn(&Recording<'_>),
            |r| assert!(r.string_at(0x5100).is_some()),
            |r| assert!(r.data_name(0x6000).is_some()),
            |r| assert!(r.unread_result_handed_on(0x7000).is_some()),
            |r| assert!(r.arm32_vfp_arguments()),
        ] {
            let recording = Recording::for_profile(&Tables, now);
            ask(&recording);
            let log = recording.into_log();
            assert_eq!(CalleeLog::decode(&log.encode(0)?, 0)?, log);
        }
        // An empty kind set and an unknown string width are refused.
        let recording = Recording::for_profile(&Tables, now);
        assert!(recording.returns_void(&Callee::Address(0x4100)));
        let mut invalid = recording.into_log().encode(0)?;
        // ... the kind set, then no string, data name or handed-on result,
        // and no VFP flag.
        let at = invalid.len() - 5;
        assert_eq!(invalid[at], 1);
        invalid[at] = 0;
        assert!(CalleeLog::decode(&invalid, 0).is_err());
        let recording = Recording::for_profile(&Tables, now);
        assert!(recording.string_at(0x5100).is_some());
        let mut invalid = recording.into_log().encode(0)?;
        // ... the width, the text "MUI", then no data name or handed-on
        // result, and no VFP flag.
        let at = invalid.len() - 8;
        assert_eq!(invalid[at], 1);
        invalid[at] = 2;
        assert!(CalleeLog::decode(&invalid, 0).is_err());
        // A VFP flag other than 0 or 1, and a section with nothing in it.
        let recording = Recording::for_profile(&Tables, now);
        assert!(recording.arm32_vfp_arguments());
        let mut invalid = recording.into_log().encode(0)?;
        assert_eq!(invalid.last(), Some(&1));
        *invalid.last_mut().unwrap() = 2;
        assert!(CalleeLog::decode(&invalid, 0).is_err());
        *invalid.last_mut().unwrap() = 0;
        assert!(CalleeLog::decode(&invalid, 0).is_err());
        // A recording for the profile before the layer, and the default
        // one, are told nothing and write the bytes they wrote before.
        let before = profile::before_same_callee_answers();
        assert!(!before.has_same_callee_answers());
        for recording in [
            Recording::for_profile(&Tables, before),
            Recording::new(&Tables),
        ] {
            assert!(!recording.returns_void(&Callee::Address(0x4100)));
            assert!(!recording.returns_void(&Callee::Slot(0x8000)));
            assert_eq!(recording.string_at(0x5000), None);
            assert_eq!(recording.data_name(0x6000), None);
            assert!(recording.unread_result_handed_on(0x7000).is_none());
            assert!(!recording.arm32_vfp_arguments());
            assert_eq!(
                recording.into_log().encode(0)?,
                vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            );
        }
        Ok(())
    }

    /// The part of an unread-result answer that semantic bit 91 reads is
    /// recorded with the answer and replayed with it.
    #[test]
    fn unread_results_round_trip_with_the_calls_they_reach() -> Result<()> {
        use crate::decompile::return_uses::{
            ReachedCalls, UnreadResult, UnreadView, visible_unread_result,
        };
        struct Index;
        impl Index {
            fn answer(address: u64) -> Option<Arc<UnreadResult>> {
                (address == 0x7000).then(|| {
                    Arc::new(UnreadResult {
                        calls: vec![0x7100],
                        jumps: Vec::new(),
                        float_handed_on: false,
                        reached_calls: ReachedCalls {
                            float: true,
                            float_read: true,
                            float_callees: Vec::new(),
                            second: true,
                        },
                        vector: None,
                        handed_on: Vec::new(),
                        leftover: None,
                    })
                })
            }
        }
        impl CalleeSource for Index {
            fn unread_result(&self, address: u64) -> Option<Arc<UnreadResult>> {
                visible_unread_result(Self::answer(address), UnreadView::default())
            }

            fn unread_result_viewed(
                &self,
                address: u64,
                view: UnreadView,
            ) -> Option<Arc<UnreadResult>> {
                visible_unread_result(Self::answer(address), view)
            }

            fn unread_result_handed_on(&self, address: u64) -> Option<Arc<UnreadResult>> {
                visible_unread_result(Self::answer(address), UnreadView::default())
            }

            fn unread_result_handed_on_viewed(
                &self,
                address: u64,
                view: UnreadView,
            ) -> Option<Arc<UnreadResult>> {
                visible_unread_result(Self::answer(address), view)
            }
        }
        let now = profile::current();
        let view = now.unread_view();
        assert!(view.float_calls);
        let recording = Recording::for_profile(&Index, now);
        let plain = recording
            .unread_result_viewed(0x7000, view)
            .expect("unread");
        let handed_on = recording
            .unread_result_handed_on_viewed(0x7000, view)
            .expect("unread");
        assert!(plain.reached_calls.float && handed_on.reached_calls.float);
        assert!(plain.reached_calls.second && handed_on.reached_calls.second);
        assert!(recording.unread_result_viewed(0x7100, view).is_none());
        // The plain question, asked after it about the same entry, is
        // answered as ever and leaves the fuller answer in the log.
        let stripped = recording.unread_result(0x7000).expect("unread");
        assert!(stripped.reached_calls.is_empty());
        let log = recording.into_log();
        let replay = CalleeLog::decode(&log.encode(0x4030)?, 0x4030)?;
        assert_eq!(replay, log);
        // The run asked with the view; the replay answers either question
        // with what the run was told.
        assert_eq!(
            replay.unread_result_viewed(0x7000, view),
            Some(plain.clone())
        );
        assert_eq!(replay.unread_result(0x7000), Some(plain));
        assert_eq!(
            replay.unread_result_handed_on_viewed(0x7000, view),
            Some(handed_on)
        );
        assert!(replay.unread_result_viewed(0x7100, view).is_none());
        // A profile before the bit asks the plain question and records the
        // answer it recorded before.
        let before = profile::before_float_result_calls();
        assert!(!before.unread_view().float_calls);
        let recording = Recording::for_profile(&Index, before);
        let plain = recording.unread_result(0x7000).expect("unread");
        assert!(plain.reached_calls.is_empty());
        let log = recording.into_log();
        let replay = CalleeLog::decode(&log.encode(0)?, 0)?;
        assert_eq!(replay.unread_result(0x7000), Some(plain));
        Ok(())
    }

    #[test]
    fn callee_logs_around_bits_91_and_92_answer_their_own_profiles_only() -> Result<()> {
        use crate::decompile::callees::source_digest_for_profile;
        use crate::decompile::profile::SemanticProfile;
        use crate::decompile::return_uses::{
            ReachedCalls, UnreadResult, UnreadView, unread_result_for, visible_unread_result,
        };
        use std::path::Path;
        const GRAPH_ID: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        struct Index;
        impl Index {
            fn answer(address: u64) -> Option<Arc<UnreadResult>> {
                (address == 0x7000).then(|| {
                    Arc::new(UnreadResult {
                        calls: vec![0x7100],
                        jumps: Vec::new(),
                        float_handed_on: false,
                        reached_calls: ReachedCalls {
                            float: true,
                            float_read: true,
                            float_callees: Vec::new(),
                            second: true,
                        },
                        vector: None,
                        handed_on: Vec::new(),
                        leftover: None,
                    })
                })
            }
        }
        impl CalleeSource for Index {
            fn unread_result(&self, address: u64) -> Option<Arc<UnreadResult>> {
                visible_unread_result(Self::answer(address), UnreadView::default())
            }

            fn unread_result_viewed(
                &self,
                address: u64,
                view: UnreadView,
            ) -> Option<Arc<UnreadResult>> {
                visible_unread_result(Self::answer(address), view)
            }
        }
        // The dispatchers with bit 90 alone, with 90 and 91, and with all
        // three.
        let aliases = profile::before_float_result_calls();
        let floats = profile::before_pair_result_calls();
        let now = profile::current();
        // What a run of each is told, and so what its log replays.
        let replayed = |requested: &'static SemanticProfile| -> Result<ReachedCalls> {
            let recording = Recording::for_profile(&Index, requested);
            let told =
                unread_result_for(&recording, 0x7000, requested.unread_view()).expect("unread");
            let log = recording.into_log();
            let replay = CalleeLog::decode(&log.encode(0x4030)?, 0x4030)?;
            let again =
                unread_result_for(&replay, 0x7000, requested.unread_view()).expect("unread");
            assert_eq!(again, told);
            // A replay answers with what its run was told, whatever view a
            // later profile asks with: the log is its own profile's.
            assert_eq!(
                unread_result_for(&replay, 0x7000, now.unread_view()),
                Some(told.clone())
            );
            Ok(told.reached_calls.clone())
        };
        // A profile asks first without the calls a floating-point register
        // reaches, then with them, then (the pair-results layer) without
        // again: the log keeps the fuller answer, and its replay gives each
        // question the parts it asked for.
        let recording = Recording::for_profile(&Index, now);
        let view = now.unread_view();
        let cheap = view.without_float_calls();
        let first = unread_result_for(&recording, 0x7000, cheap).expect("unread");
        let full = unread_result_for(&recording, 0x7000, view).expect("unread");
        let last = unread_result_for(&recording, 0x7000, cheap).expect("unread");
        assert_eq!(first, last);
        assert!(!first.reached_calls.float_read && first.reached_calls.second);
        assert!(full.reached_calls.float_read && full.reached_calls.second);
        let replay = CalleeLog::decode(&recording.into_log().encode(0x4030)?, 0x4030)?;
        assert_eq!(unread_result_for(&replay, 0x7000, cheap), Some(first));
        assert_eq!(unread_result_for(&replay, 0x7000, view), Some(full));
        let (old, middle, new) = (replayed(aliases)?, replayed(floats)?, replayed(now)?);
        assert!(old.is_empty());
        assert!(middle.float && middle.float_read && !middle.second);
        assert!(new.float && new.float_read && new.second);
        // So the three do not share a callee source digest: a log of one,
        // and the output saved with it, is not found for another. Bit 90
        // reads nothing more of the callers and keeps the digest.
        let digest = |requested: &SemanticProfile| source_digest_for_profile(requested.id);
        assert_eq!(
            digest(profile::before_frame_index_aliases()),
            digest(aliases)
        );
        assert_ne!(digest(aliases), digest(floats));
        assert_ne!(digest(floats), digest(now));
        assert_ne!(digest(aliases), digest(now));
        for (one, other) in [(aliases, floats), (floats, now), (aliases, now)] {
            assert_ne!(native_dependencies(one.id), native_dependencies(other.id));
            let directory = Path::new("cache");
            assert_ne!(
                cache_path(directory, GRAPH_ID, one),
                cache_path(directory, GRAPH_ID, other)
            );
            // The digest alone separates them, apart from the profile id
            // in the name.
            let suffix = |requested: &SemanticProfile| {
                let name = cache_path(directory, GRAPH_ID, requested);
                let name = name.to_string_lossy().into_owned();
                name[name.rfind('-').unwrap()..].to_owned()
            };
            assert_ne!(suffix(one), suffix(other));
        }
        Ok(())
    }

    #[test]
    fn arc_callee_answers_round_trip_with_the_pinned_graph() -> Result<()> {
        struct ArcCallees;
        impl CalleeSource for ArcCallees {
            fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
                match address {
                    0x4088 => Some(ObjcArcRegister {
                        index: 22,
                        retain: false,
                    }),
                    0x4138 => Some(ObjcArcRegister {
                        index: 2,
                        retain: true,
                    }),
                    _ => None,
                }
            }
        }
        let recording = Recording::new(&ArcCallees);
        let targets = [0x4088, 0x4138, 0x4000];
        let answers = targets.map(|target| recording.objc_arc_register(target));
        let log = recording.into_log();
        let bytes = log.encode(0x139c)?;
        let replay = CalleeLog::decode(&bytes, 0x139c)?;
        assert_eq!(replay, log);
        assert_eq!(
            targets.map(|target| replay.objc_arc_register(target)),
            answers
        );
        let mut invalid = bytes;
        *invalid.last_mut().unwrap() = 16;
        assert!(CalleeLog::decode(&invalid, 0x139c).is_err());
        Ok(())
    }

    /// The callee-types layer's signatures replay from the log, after the
    /// resource notes written empty; an invalid one is refused.
    #[test]
    fn callee_signatures_round_trip_after_an_empty_resource_section() -> Result<()> {
        use crate::decompile::library_types::BodySignature;
        use std::sync::Arc;
        const JSON: &str = r#"{"name":"sub_7000","params":[{"spelling":"const char *","canon":"char","c_type":"char","bytes":8,"class":{"pointer":{"type":{"spelling":"char","canon":"char","c_type":"char","bytes":1,"class":"signed"}}}},null],"returns":{"typed":{"spelling":"size_t","canon":"size_t","c_type":"size_t","bytes":8,"class":"unsigned"}}}"#;
        struct Bodies(BodySignature);
        impl CalleeSource for Bodies {
            fn body_signature(
                &self,
                address: u64,
                _profile: &'static profile::SemanticProfile,
            ) -> Option<Arc<BodySignature>> {
                (address == 0x7000).then(|| Arc::new(self.0.clone()))
            }
        }
        let signature: BodySignature = serde_json::from_str(JSON)?;
        let source = Bodies(signature.clone());
        let recording = Recording::new(&source);
        let current = profile::current();
        assert!(recording.body_signature(0x6000, current).is_none());
        assert_eq!(
            recording.body_signature(0x7000, current).as_deref(),
            Some(&signature)
        );
        let log = recording.into_log();
        let bytes = log.encode(0x1000)?;
        let replay = CalleeLog::decode(&bytes, 0x1000)?;
        assert_eq!(replay, log);
        assert_eq!(
            replay.body_signature(0x7000, current).as_deref(),
            Some(&signature)
        );
        assert!(replay.body_signature(0x6000, current).is_none());
        let mut invalid = bytes;
        *invalid.last_mut().unwrap() = b'[';
        assert!(CalleeLog::decode(&invalid, 0x1000).is_err());
        Ok(())
    }

    /// Row 81's Control Flow Guard answers replay from the log; a log
    /// without them keeps its bytes.
    #[test]
    fn guard_dispatch_answers_round_trip_and_leave_other_logs_alone() -> Result<()> {
        struct Guards;
        impl CalleeSource for Guards {
            fn guard_dispatch_start(&self, address: u64) -> bool {
                address == 0x102b2d30
            }
            fn guard_dispatch_slot(&self, slot: u64) -> bool {
                slot == 0x10001000
            }
        }
        let recording = Recording::new(&Guards);
        assert!(recording.guard_dispatch_start(0x102b2d30));
        assert!(!recording.guard_dispatch_start(0x10001000));
        assert!(recording.guard_dispatch_slot(0x10001000));
        let log = recording.into_log();
        let bytes = log.encode(0x10040000)?;
        let replay = CalleeLog::decode(&bytes, 0x10040000)?;
        assert_eq!(replay, log);
        assert!(replay.guard_dispatch_start(0x102b2d30) && !replay.guard_dispatch_slot(0x102b2d30));
        assert!(replay.guard_dispatch_slot(0x10001000) && !replay.guard_dispatch_start(0x10001000));
        let mut invalid = bytes.clone();
        *invalid.last_mut().unwrap() = 2;
        assert!(CalleeLog::decode(&invalid, 0x10040000).is_err());
        // A log a run without guard answers wrote keeps its encoding.
        let recording = Recording::new(&Guards);
        let _ = recording.guard_dispatch_start(0x4000);
        assert_eq!(
            recording.into_log().encode(0)?,
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        Ok(())
    }

    /// The use-types layer's run-time routine answers replay from the log,
    /// after every earlier optional section; a log without them keeps its
    /// bytes.
    #[test]
    fn msvc_x64_helper_answers_round_trip_and_leave_other_logs_alone() -> Result<()> {
        use crate::decompile::calls::MsvcX64Helper;
        struct Helpers;
        impl CalleeSource for Helpers {
            fn msvc_x64_helper(&self, address: u64) -> Option<MsvcX64Helper> {
                match address {
                    0x1400019f0 => Some(MsvcX64Helper::CookieCheck),
                    0x140027338 => Some(MsvcX64Helper::GsHandlerCheckCommon),
                    0x140027440 => Some(MsvcX64Helper::StackProbe),
                    _ => None,
                }
            }
        }
        let recording = Recording::new(&Helpers);
        for address in [0x140027440, 0x1400019f0, 0x140027338] {
            assert!(recording.msvc_x64_helper(address).is_some());
        }
        assert!(recording.msvc_x64_helper(0x140001000).is_none());
        let log = recording.into_log();
        let bytes = log.encode(0x140007570)?;
        let replay = CalleeLog::decode(&bytes, 0x140007570)?;
        assert_eq!(replay, log);
        for address in [0x140027440, 0x1400019f0, 0x140027338, 0x140001000] {
            assert_eq!(
                replay.msvc_x64_helper(address),
                Helpers.msvc_x64_helper(address)
            );
        }
        // The last entry ends with the probe's code; a truncated section
        // and an unknown code are refused.
        assert_eq!(bytes.last(), Some(&MsvcX64Helper::StackProbe.code()));
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x140007570).is_err());
        let mut invalid = bytes.clone();
        *invalid.last_mut().unwrap() = 0x7f;
        assert!(CalleeLog::decode(&invalid, 0x140007570).is_err());
        // A log a run without such answers wrote keeps its encoding.
        let recording = Recording::new(&Helpers);
        let _ = recording.msvc_x64_helper(0x4000);
        assert_eq!(
            recording.into_log().encode(0)?,
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        Ok(())
    }

    /// The called-starts layer's answers replay from the log, after every
    /// earlier optional section; a `false` answer is not written, and a log
    /// without a `true` one keeps its bytes.
    #[test]
    fn called_start_answers_round_trip_and_leave_other_logs_alone() -> Result<()> {
        use crate::arm32::ArmMode;
        struct Calls;
        impl CalleeSource for Calls {
            fn called_start(&self, address: u64, mode: ArmMode) -> bool {
                matches!(
                    (address, mode),
                    (0x8000_1000, ArmMode::Thumb) | (0x8000_2000, ArmMode::Arm) | (0x8000_3000, _)
                )
            }
        }
        let recording = Recording::new(&Calls);
        for (address, mode) in [
            (0x8000_3000, ArmMode::Arm),
            (0x8000_1000, ArmMode::Thumb),
            (0x8000_2000, ArmMode::Arm),
            (0x8000_3000, ArmMode::Thumb),
        ] {
            assert!(recording.called_start(address, mode));
        }
        assert!(!recording.called_start(0x8000_1000, ArmMode::Arm));
        assert!(!recording.called_start(0x8000_4000, ArmMode::Thumb));
        let log = recording.into_log();
        let bytes = log.encode(0x8000_0800)?;
        let replay = CalleeLog::decode(&bytes, 0x8000_0800)?;
        assert_eq!(replay, log);
        for address in [0x8000_1000, 0x8000_2000, 0x8000_3000, 0x8000_4000] {
            for mode in [ArmMode::Thumb, ArmMode::Arm] {
                assert_eq!(
                    replay.called_start(address, mode),
                    Calls.called_start(address, mode),
                    "{address:#x} {mode:?}"
                );
            }
        }
        // The last entry ends with both sets; a truncated section and an
        // empty set are refused.
        assert_eq!(bytes.last(), Some(&3));
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x8000_0800).is_err());
        let mut invalid = bytes.clone();
        *invalid.last_mut().unwrap() = 0;
        assert!(CalleeLog::decode(&invalid, 0x8000_0800).is_err());
        // A log a run without a `true` answer wrote keeps its encoding.
        let recording = Recording::new(&Calls);
        assert!(!recording.called_start(0x4000, ArmMode::Thumb));
        assert_eq!(
            recording.into_log().encode(0)?,
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        Ok(())
    }

    #[test]
    fn discovered_arm32_tail_entries_replay_separately_from_called_entries() -> Result<()> {
        use crate::arm32::ArmMode;
        struct Discovered;
        impl CalleeSource for Discovered {
            fn called_start(&self, address: u64, mode: ArmMode) -> bool {
                (address, mode) == (0x1200, ArmMode::Thumb)
            }

            fn discovered_arm32_tail_entry(&self, address: u64, mode: ArmMode) -> bool {
                (address, mode) == (0x1200, ArmMode::Arm)
            }
        }
        let recording = Recording::new(&Discovered);
        assert!(recording.called_start(0x1200, ArmMode::Thumb));
        assert!(recording.discovered_arm32_tail_entry(0x1200, ArmMode::Arm));
        let bytes = recording.into_log().encode(0x1000)?;
        assert_eq!(bytes.last(), Some(&2));
        let replay = CalleeLog::decode(&bytes, 0x1000)?;
        assert!(replay.called_start(0x1200, ArmMode::Thumb));
        assert!(!replay.called_start(0x1200, ArmMode::Arm));
        assert!(replay.discovered_arm32_tail_entry(0x1200, ArmMode::Arm));
        assert!(!replay.discovered_arm32_tail_entry(0x1200, ArmMode::Thumb));
        Ok(())
    }

    /// Row 84's PE32 import thunk answers replay from the log, after every
    /// earlier optional section; a log without them keeps its bytes.
    #[test]
    fn pe32_thunk_answers_round_trip_and_leave_other_logs_alone() -> Result<()> {
        use crate::decompile::calls::Pe32ImportThunk;
        struct Thunks;
        impl CalleeSource for Thunks {
            fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
                match address {
                    0x401040 => Some(Pe32ImportThunk {
                        slot: 0x402064,
                        library: "KERNEL32.dll".to_owned(),
                        name: Some("CloseHandle".to_owned()),
                        ordinal: None,
                    }),
                    0x401050 => Some(Pe32ImportThunk {
                        slot: 0x402068,
                        library: "WS2_32.dll".to_owned(),
                        name: None,
                        ordinal: Some(115),
                    }),
                    _ => None,
                }
            }
        }
        let recording = Recording::new(&Thunks);
        assert!(recording.pe32_import_thunk(0x401040).is_some());
        assert!(recording.pe32_import_thunk(0x401050).is_some());
        assert!(recording.pe32_import_thunk(0x401000).is_none());
        let log = recording.into_log();
        let bytes = log.encode(0x401000)?;
        let replay = CalleeLog::decode(&bytes, 0x401000)?;
        assert_eq!(replay, log);
        assert_eq!(
            replay.pe32_import_thunk(0x401040),
            Thunks.pe32_import_thunk(0x401040)
        );
        assert_eq!(
            replay.pe32_import_thunk(0x401050),
            Thunks.pe32_import_thunk(0x401050)
        );
        assert_eq!(replay.pe32_import_thunk(0x401000), None);
        // A truncated section, and an invalid presence flag, are refused.
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x401000).is_err());
        // The last entry ends with the ordinal's presence flag (1) and the
        // ordinal 115 in one byte.
        assert_eq!(bytes[bytes.len() - 2..], [1, 115]);
        let mut invalid = bytes.clone();
        let flag = invalid.len() - 2;
        invalid[flag] = 2;
        assert!(CalleeLog::decode(&invalid, 0x401000).is_err());
        // A log a run without thunk answers wrote keeps its encoding.
        let recording = Recording::new(&Thunks);
        let _ = recording.pe32_import_thunk(0x4000);
        assert_eq!(
            recording.into_log().encode(0)?,
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        Ok(())
    }

    /// A table of answers written out by hand.
    struct Table;

    const PUTS: Prototype = Prototype {
        parameters: 1,
        variadic: false,
        row: 7,
    };
    const PRINTF: Prototype = Prototype {
        parameters: 1,
        variadic: true,
        row: 300_000,
    };

    impl CalleeSource for Table {
        fn name(&self, address: u64) -> Option<String> {
            match address {
                0x1000 => Some("main".to_owned()),
                0x0ff0 => Some("helper::run".to_owned()),
                _ => None,
            }
        }

        fn slot_name(&self, slot: u64) -> Option<String> {
            (slot == 0x9000).then(|| "puts".to_owned())
        }

        fn start(&self, address: u64) -> Option<Start> {
            match address {
                0x1000 => Some(Start::Function),
                0x0ff0 => Some(Start::Go),
                0x2000 => Some(Start::Fragment),
                _ => None,
            }
        }

        fn objc_selector(&self, slot: u64) -> Option<String> {
            (slot == 0x9010).then(|| "initWithFrame:".to_owned())
        }

        fn objc_class_ref(&self, slot: u64) -> Option<String> {
            (slot == 0x9018).then(|| "NSView".to_owned())
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            match *callee {
                Callee::Address(0x1000) => Some(PUTS),
                Callee::Slot(0x9000) => Some(PUTS),
                Callee::Import {
                    library: "msvcrt.dll",
                    name: Some("printf"),
                    ordinal: None,
                } => Some(PRINTF),
                Callee::Import {
                    library: "ws2_32.dll",
                    name: None,
                    ordinal: Some(23),
                } => Some(PUTS),
                _ => None,
            }
        }

        fn argument_reads(
            &self,
            address: u64,
            _convention: crate::ir::CallConvention,
        ) -> Option<u32> {
            match address {
                0x1000 => Some(0b101),
                0x2000 => Some(0),
                _ => None,
            }
        }
    }

    fn ask(source: &dyn CalleeSource) -> Vec<String> {
        let mut answers = Vec::new();
        for address in [0x1000, 0x0ff0, 0x1234, 0x2000, 0x1000] {
            answers.push(format!("{:?}", source.name(address)));
            answers.push(format!("{:?}", source.start(address)));
            answers.push(format!("{:?}", source.prototype(&Callee::Address(address))));
            answers.push(format!(
                "{:?}",
                source.argument_reads(address, crate::ir::CallConvention::MicrosoftX64)
            ));
        }
        for slot in [0x9000, 0x9008, 0x9010, 0x9018] {
            answers.push(format!("{:?}", source.objc_selector(slot)));
            answers.push(format!("{:?}", source.objc_class_ref(slot)));
            answers.push(format!("{:?}", source.slot_name(slot)));
            answers.push(format!("{:?}", source.prototype(&Callee::Slot(slot))));
        }
        for (library, name, ordinal) in [
            ("msvcrt.dll", Some("printf"), None),
            ("msvcrt.dll", Some("puts"), None),
            ("ws2_32.dll", None, Some(23)),
            ("ws2_32.dll", None, Some(24)),
        ] {
            answers.push(format!(
                "{:?}",
                source.prototype(&Callee::Import {
                    library,
                    name,
                    ordinal,
                })
            ));
        }
        answers
    }

    /// The recorded answers replay what the source said, and nothing for a
    /// question that was answered with nothing, after a round trip through
    /// their stored encoding.
    #[test]
    fn recorded_callee_answers_replay_after_storage() {
        let recording = Recording::new(&Table);
        let expected = ask(&recording);
        assert_eq!(expected, ask(&Table));
        let log = recording.into_log();
        let bytes = log.encode(0x1000).unwrap();
        let decoded = CalleeLog::decode(&bytes, 0x1000).unwrap();
        assert_eq!(decoded, log);
        assert_eq!(ask(&decoded), expected);
        // Version 4, two names: 0x0ff0 (zigzag(-16) = 31) then 0x1000 (+16 = 32).
        assert_eq!(&bytes[..3], &[4, 2, 31]);
        // The starts: 0x0ff0 a Go function, 0x1000 a function and 0x2000 a
        // fragment (delta 0x1000, zigzag 0x2000 = [0x80, 0x40]), after the
        // version, the names (count; 31, "helper::run"; 32, "main") and the
        // slot name (count; delta 0x8000, zigzag 0x10000 = three bytes;
        // "puts").
        let starts = 1 + (1 + (1 + 1 + 11) + (1 + 1 + 4)) + (1 + 3 + (1 + 4));
        assert_eq!(
            &bytes[starts..starts + 8],
            &[3, 31, 1, 32, 0, 0x80, 0x40, 2]
        );
        // Then the selector at slot 0x9010 (delta 0x8010 from the entry,
        // zigzag 0x10020 = [0xa0, 0x80, 0x04]) and the class at 0x9018
        // (delta 0x8018, zigzag 0x10030 = [0xb0, 0x80, 0x04]).
        let objc = starts + 8;
        assert_eq!(&bytes[objc..objc + 5], &[1, 0xa0, 0x80, 0x04, 14]);
        assert_eq!(&bytes[objc + 5..objc + 5 + 14], b"initWithFrame:");
        let class = objc + 5 + 14;
        assert_eq!(&bytes[class..class + 5], &[1, 0xb0, 0x80, 0x04, 6]);
        assert_eq!(&bytes[class + 5..class + 11], b"NSView");
        // The argument reads close the log: two functions, 0x1000 (delta 0
        // from the entry) reads the first and third registers (0b101), and
        // 0x2000 (delta 0x1000, zigzag 0x2000 = [0x80, 0x40]) reads none.
        assert_eq!(&bytes[bytes.len() - 6..], &[2, 0, 5, 0x80, 0x40, 0]);
        // Version 1, 2 and 3 logs, written before the starts, the
        // Objective-C references or the argument reads were recorded, are
        // refused.
        for version in [1, 2, 3] {
            let mut older = bytes.clone();
            older[0] = version;
            assert!(CalleeLog::decode(&older, 0x1000).is_err());
        }
        // Another entry spells other deltas, not other answers.
        let elsewhere = log.encode(0x400000).unwrap();
        assert_eq!(CalleeLog::decode(&elsewhere, 0x400000).unwrap(), log);
        // An empty log is one version byte and nine empty sections.
        assert_eq!(
            CalleeLog::default().encode(0).unwrap(),
            [4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    /// An inferred name (a vtable slot's) is a tenth section, after the
    /// argument reads, written only when there is one: a log without any
    /// keeps its bytes.
    #[test]
    fn inferred_callee_names_replay_and_leave_other_logs_unchanged() {
        struct Inferred;
        impl CalleeSource for Inferred {
            fn inferred_name(&self, address: u64) -> Option<String> {
                (address == 0x1010).then(|| "vtable_5000::vfunc_1".to_owned())
            }
        }
        let recording = Recording::new(&Inferred);
        assert_eq!(recording.inferred_name(0x1020), None);
        assert_eq!(
            recording.inferred_name(0x1010).as_deref(),
            Some("vtable_5000::vfunc_1")
        );
        let log = recording.into_log();
        let bytes = log.encode(0x1000).unwrap();
        // Nine empty sections, then one name at delta 0x10 (zigzag 0x20).
        let mut expected = vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0x20, 20];
        expected.extend_from_slice(b"vtable_5000::vfunc_1");
        assert_eq!(bytes, expected);
        let decoded = CalleeLog::decode(&bytes, 0x1000).unwrap();
        assert_eq!(decoded, log);
        assert_eq!(
            decoded.inferred_name(0x1010).as_deref(),
            Some("vtable_5000::vfunc_1")
        );
        assert_eq!(decoded.name(0x1010), None);
        // A present but empty section has a second encoding: refused.
        assert!(CalleeLog::decode(&[4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 0).is_err());
    }

    #[test]
    fn callee_names_v7_answers_follow_an_empty_inferred_section() {
        struct V7;
        impl CalleeSource for V7 {
            fn defined_name(&self, address: u64) -> Option<String> {
                (address == 0x1000).then(|| "RtlInitUnicodeString".to_owned())
            }
            fn name_evidence(&self, address: u64) -> Option<String> {
                (address == 0x1040).then(|| "libid:msvc_atexit".to_owned())
            }
            fn data_slot_name(&self, slot: u64) -> Option<String> {
                (slot == 0x9000).then(|| "obstack_alloc_failed_handler".to_owned())
            }
            fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
                (entry == 0x1000).then_some((0x2000, 0x9010))
            }
            fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
                (merge == 0x2000 && row == 0x9010).then(|| "GetOpenFileNameW".to_owned())
            }
        }
        let recording = Recording::new(&V7);
        assert!(recording.defined_name(0x1000).is_some());
        assert!(recording.name_evidence(0x1040).is_some());
        assert!(recording.data_slot_name(0x9000).is_some());
        assert_eq!(recording.delay_thunk(0x1000), Some((0x2000, 0x9010)));
        assert!(recording.delay_target(0x2000, 0x9010).is_some());
        assert_eq!(recording.delay_target(0x2008, 0x9010), None);
        let log = recording.into_log();
        let bytes = log.encode(0x1000).unwrap();
        // Nine empty sections, the inferred names written empty, then the
        // extension.
        assert_eq!(bytes[..11], [4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let decoded = CalleeLog::decode(&bytes, 0x1000).unwrap();
        assert_eq!(decoded, log);
        assert_eq!(
            decoded.defined_name(0x1000).as_deref(),
            Some("RtlInitUnicodeString")
        );
        assert_eq!(
            decoded.name_evidence(0x1040).as_deref(),
            Some("libid:msvc_atexit")
        );
        assert_eq!(
            decoded.data_slot_name(0x9000).as_deref(),
            Some("obstack_alloc_failed_handler")
        );
        assert_eq!(decoded.delay_thunk(0x1000), Some((0x2000, 0x9010)));
        assert_eq!(
            decoded.delay_target(0x2000, 0x9010).as_deref(),
            Some("GetOpenFileNameW")
        );
        // The merge is part of the answer.
        assert_eq!(decoded.delay_target(0x2008, 0x9010), None);
        // A log without any v7 answer keeps its encoding.
        assert_eq!(
            CalleeLog::default().encode(0).unwrap(),
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn damaged_callee_answers_are_rejected_without_panicking() {
        let recording = Recording::new(&Table);
        ask(&recording);
        let bytes = recording.into_log().encode(0x1000).unwrap();
        for cut in 0..bytes.len() {
            assert!(CalleeLog::decode(&bytes[..cut], 0x1000).is_err());
        }
        for at in 0..bytes.len() {
            for value in [0, 1, 0x7f, 0x80, 0xff] {
                let mut damaged = bytes.clone();
                damaged[at] = value;
                let _ = CalleeLog::decode(&damaged, 0x1000);
            }
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(CalleeLog::decode(&trailing, 0x1000).is_err());
        // Two names at the same address are not one log's encoding.
        assert!(
            CalleeLog::decode(&[4, 2, 0, 1, b'a', 0, 1, b'b', 0, 0, 0, 0, 0, 0, 0, 0], 0).is_err()
        );
        // An unknown start kind is refused.
        assert!(CalleeLog::decode(&[4, 0, 0, 1, 0, 3, 0, 0, 0, 0, 0, 0], 0).is_err());
        assert!(CalleeLog::decode(&[4, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0], 0).is_ok());
        // An argument read mask wider than 32 bits is refused.
        assert!(
            CalleeLog::decode(
                &[
                    4, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0x80, 0x80, 0x80, 0x80, 0x10
                ],
                0
            )
            .is_err()
        );
        // A count beyond the bytes that follow fails before allocating.
        assert!(CalleeLog::decode(&[4, 0xff, 0xff, 0xff, 0xff, 0x0f], 0).is_err());
    }

    /// A batch 4 build wrote version 3 logs (no argument reads); this build
    /// refuses them, and a profile-36 artifact holding one is reported as
    /// stale (re-run the sweep), not as a generic error. A frozen profile
    /// would keep the error: there a mismatch is a defect.
    #[test]
    fn a_callee_log_of_another_build_makes_an_unfrozen_artifact_stale() {
        let recording = Recording::new(&Table);
        ask(&recording);
        let mut bytes = recording.into_log().encode(0x1000).unwrap();
        assert!(!super::callee_log::other_version(&bytes));
        bytes[0] = 3;
        assert!(super::callee_log::other_version(&bytes));
        let error = CalleeLog::decode(&bytes, 0x1000).unwrap_err();
        let stale = super::stale_unless_frozen(36, error);
        let stale = stale
            .downcast_ref::<super::StaleArtifact>()
            .expect("a stale artifact");
        assert_eq!(stale.semantic_profile, 36);
        assert!(
            stale
                .to_string()
                .contains("run the sweep (or decompile) again"),
            "{stale}"
        );
        let error = CalleeLog::decode(&bytes, 0x1000).unwrap_err();
        assert!(
            super::stale_unless_frozen(35, error)
                .downcast_ref::<super::StaleArtifact>()
                .is_none()
        );
    }
}

#[cfg(test)]
#[path = "decomp_store"]
mod tests {
    mod ir_cache_tests;
    mod literal_replay_tests;
    mod mixed_status_tests;

    use std::fs::OpenOptions;
    use std::sync::Barrier;
    use std::thread;

    use super::*;
    use crate::decompile::{self, SourceSpan};
    use crate::ir::IR_SCHEMA_VERSION;
    use crate::ssa;

    const BINARY_ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const GRAPH_ID: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const ENTRY: u64 = 0x401000;

    struct TestStore(PathBuf);

    impl TestStore {
        fn new() -> Result<Self> {
            let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            #[cfg(windows)]
            let base = PathBuf::from(std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA")?);
            #[cfg(not(windows))]
            let base = std::env::temp_dir();
            let path = base.join(format!(
                "zword-semantics-test-{}-{now}-{id}",
                std::process::id()
            ));
            crate::store::private_directory_builder(false).create(&path)?;
            #[cfg(windows)]
            crate::windows_path_trust::windows_profile::admit_or_protect_empty_confidential_directory(
                &path,
            )?;
            Ok(Self(path))
        }
    }

    impl Drop for TestStore {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn semantic_fixture() -> (FunctionIr, FunctionSsa, Decompilation) {
        let ir = FunctionIr {
            schema_version: IR_SCHEMA_VERSION,
            source_schema_version: 1,
            entry: ENTRY,
            status: AnalysisStatus::Partial,
            boundary_confidence: BoundaryConfidence::Inferred,
            blocks: Vec::new(),
            exact_count: 0,
            partial_count: 0,
            opaque_count: 0,
            lift_coverage: Vec::new(),
        };
        let ssa = ssa::build_ssa(&ir);
        let mut result = decompile::render(&ir, &ssa);
        result.lines.extend((0..260).map(|index| SourceLine {
            text: format!("line {index}"),
            source: Some(SourceSpan {
                address: ENTRY + index,
                bytes: "90".to_owned(),
                size: 1,
            }),
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens: Vec::new(),
        }));
        (ir, ssa, result)
    }

    fn change_pack_byte(path: &Path, offset: u64) -> Result<()> {
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        let mut byte = [0];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut byte)?;
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(&[byte[0] ^ 1])?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn semantic_stage_file_is_private_before_pseudocode_bytes() -> Result<()> {
        let root = TestStore::new()?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        crate::store::ensure_store_directory(&root.0, &directory)?;
        let (temporary, mut file) = temporary_file(&directory)?;
        crate::windows_path_trust::windows_profile::verify_private_file(&file)?;
        file.write_all(b"private pseudocode")?;
        file.sync_all()?;
        assert_eq!(fs::read(&temporary.0)?, b"private pseudocode");
        drop(file);
        drop(temporary);
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn semantic_stage_refuses_public_function_directory() -> Result<()> {
        let root = TestStore::new()?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        crate::store::ensure_store_directory(&root.0, &directory)?;
        fs::write(directory.join("existing"), b"fixture")?;
        let grant = std::process::Command::new("icacls")
            .arg(&directory)
            .arg("/grant")
            .arg("*S-1-1-0:(OI)(CI)(R)")
            .output()?;
        ensure!(
            grant.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&grant.stderr)
        );
        let (ir, ssa, result) = semantic_fixture();
        assert!(save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result).is_err());
        assert_eq!(fs::read_dir(&directory)?.count(), 1);
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn public_semantic_pack_is_not_served_as_local_cache() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let pack = pack_path(&directory, &saved.artifact_id);
        let grant = std::process::Command::new("icacls")
            .arg(&pack)
            .arg("/grant")
            .arg("*S-1-1-0:(R)")
            .output()?;
        ensure!(
            grant.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&grant.stderr)
        );
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        let refused = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 1)
            .unwrap_err();
        assert!(
            refused.is::<crate::store::trust::UnsafeLocalCache>(),
            "{refused:#}"
        );
        Ok(())
    }

    #[test]
    fn durable_lookup_requires_matching_graph_and_profile() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, mut result) = semantic_fixture();
        let other_graph = "c".repeat(64);
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());

        result.schema_version += 1;
        let incompatible = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert_eq!(
            read_decompilation_page(&root.0, BINARY_ID, ENTRY, &incompatible.artifact_id, 0, 1)?
                .lines
                .len(),
            1
        );

        result.schema_version -= 1;
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let cached = cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
            .context("expected durable cache hit")?;
        assert_eq!(cached.artifact_id, saved.artifact_id);
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, &other_graph)?.is_none());

        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        remove_cache_hint(&directory, GRAPH_ID)?;
        fs::write(
            cache_path(
                &directory,
                &other_graph,
                profile::legacy_for_ir(IR_SCHEMA_VERSION),
            ),
            &saved.artifact_id,
        )?;
        // A hint naming another graph's or profile's artifact is no hit:
        // it is dropped as a repaired entry, and the lookup is a miss.
        let other_hint = cache_path(
            &directory,
            &other_graph,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, &other_graph)?.is_none());
        assert!(!other_hint.exists());
        let hint = cache_path(
            &directory,
            GRAPH_ID,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        fs::write(&hint, incompatible.artifact_id)?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(!hint.exists());
        Ok(())
    }

    /// Security review M1: a link planted in place of `functions` or of a
    /// function directory must not receive a semantic pack.
    #[test]
    fn semantic_writers_do_not_follow_links_planted_below_the_object_directory() -> Result<()> {
        let (ir, ssa, result) = semantic_fixture();
        for planted in ["functions", "function"] {
            let root = TestStore::new()?;
            let outside = TestStore::new()?;
            let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
            let link = match planted {
                "functions" => directory.parent().context("function directory")?.to_owned(),
                _ => directory.clone(),
            };
            crate::store::private_directory_builder(true)
                .create(link.parent().context("link parent")?)?;
            assert!(
                crate::store::test_links::plant(&outside.0, &link),
                "this host could not create a directory link"
            );
            let refusal = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)
                .err()
                .with_context(|| format!("{planted}: the writer went through the link"))?;
            assert!(
                format!("{refusal:#}").contains("redirected"),
                "{planted}: {refusal:#}"
            );
            assert_eq!(
                fs::read_dir(&outside.0)?.count(),
                0,
                "{planted}: entries were created behind the link"
            );
        }
        Ok(())
    }

    /// Security review H1(b): pseudocode of a store this installation did
    /// not produce is served with its provenance by default and not at all
    /// under the recompute policy, where only what this process rendered is.
    #[test]
    fn decompilations_of_a_received_store_are_labelled_or_recomputed() -> Result<()> {
        use crate::store::trust;
        let (ir, ssa, mut result) = semantic_fixture();
        // The store as it arrives: already filled when first opened here.
        let received = TestStore::new()?;
        crate::store::private_directory_builder(false).create(received.0.join("objects"))?;
        let planted = save_decompilation(&received.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(trust::origin(&received.0), trust::Origin::Unknown);
        assert!(!trust::provenance(&received.0).authenticated);
        let served = cached_decompilation(&received.0, BINARY_ID, ENTRY, GRAPH_ID)?
            .context("the default policy serves and labels")?;
        assert_eq!(served.artifact_id, planted.artifact_id);

        let _policy = trust::tests::recompute_policy();
        assert!(
            cached_decompilation(&received.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none(),
            "unauthenticated pseudocode was served as a cache hit"
        );
        let refusal =
            read_decompilation_page(&received.0, BINARY_ID, ENTRY, &planted.artifact_id, 0, 1)
                .err()
                .context("unauthenticated pseudocode was read by its pin")?;
        assert!(
            refusal
                .downcast_ref::<trust::UnauthenticatedCache>()
                .is_some(),
            "{refusal:#}"
        );
        // Rendered again by this process (another result, so another ID).
        result.lines[0].text.push_str(" /* rendered here */");
        let rendered = save_decompilation(&received.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_ne!(rendered.artifact_id, planted.artifact_id);
        let page =
            read_decompilation_page(&received.0, BINARY_ID, ENTRY, &rendered.artifact_id, 0, 1)?;
        assert!(page.lines[0].text.ends_with("/* rendered here */"));
        let cached = cached_decompilation(&received.0, BINARY_ID, ENTRY, GRAPH_ID)?
            .context("what this process rendered is served")?;
        assert_eq!(cached.artifact_id, rendered.artifact_id);
        assert!(
            read_decompilation_page(&received.0, BINARY_ID, ENTRY, &planted.artifact_id, 0, 1)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn rebuilds_missing_cache_hint_without_losing_pinned_artifact() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        remove_cache_hint(&directory, GRAPH_ID)?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        let page = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 1)?;
        assert_eq!(page.lines[0].text, "line 0");

        let resaved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(resaved.artifact_id, saved.artifact_id);
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected recovered cache hit")?
                .artifact_id,
            saved.artifact_id
        );
        Ok(())
    }

    fn remove_cache_hint(directory: &Path, graph_id: &str) -> Result<()> {
        let path = cache_path(
            directory,
            graph_id,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        #[cfg(windows)]
        match fs::remove_file(path.with_extension("packref")) {
            Ok(()) => return Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        match fs::remove_file(path.with_extension("link")) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(fs::remove_file(path)?),
            Err(error) => Err(error.into()),
        }
    }

    #[cfg(windows)]
    #[test]
    fn pack_hint_resolves_only_verified_canonical_content() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let pointer = cache_path(
            &directory,
            GRAPH_ID,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        let hint = pointer.with_extension("packref");
        let canonical = pack_path(&directory, &saved.artifact_id);

        assert!(hint.is_file());
        assert!(!pointer.exists());
        // The hint is a second name of the pack: with the canonical name
        // gone it still opens, but names no canonical artifact. It is a miss
        // and dropped (WINDOWS-FILETYPE-QUEUE #12).
        let backup = canonical.with_extension("backup");
        fs::rename(&canonical, &backup)?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(!hint.exists());
        fs::rename(&backup, &canonical)?;

        fs::write(&hint, b"invalid hint")?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(!hint.exists());
        fs::write(&pointer, &saved.artifact_id)?;
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected regular cache hint")?
                .artifact_id,
            saved.artifact_id
        );
        fs::write(&pointer, "f".repeat(64))?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(!pointer.exists());

        save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected rebuilt pack hint")?
                .artifact_id,
            saved.artifact_id
        );
        fs::write(&pointer, &saved.artifact_id)?;
        save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(fs::read_to_string(&pointer)?, saved.artifact_id);

        change_pack_byte(&canonical, 0)?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(!pointer.exists() && !hint.exists());
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn pack_hint_falls_back_when_hardlinks_are_denied() -> Result<()> {
        let root = TestStore::new()?;
        let pointer = root.0.join("cache.ref");
        let hint = pointer.with_extension("packref");
        let digest = Sha256::digest(b"directory is not a hardlink source");

        assert!(publish_windows_pack_hint(&root.0, &hint, &digest).is_err());
        assert!(!hint.exists());
        // Native Windows denies hardlinks to directories. Use a directory as
        // the source to exercise the permission fallback without changing ACLs.
        fs::create_dir(pack_path(&root.0, &format!("{digest:x}")))?;
        publish_cache_entry(&root.0, &pointer, &digest)?;
        assert_eq!(fs::read_to_string(pointer)?, format!("{digest:x}"));
        assert!(!hint.exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn cache_link_rejects_paths_and_an_old_regular_hint_still_resolves() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let hint = cache_path(
            &directory,
            GRAPH_ID,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        let link = hint.with_extension("link");
        remove_cache_hint(&directory, GRAPH_ID)?;
        symlink(pack_path(&directory, &saved.artifact_id), &link)?;
        // A link to a path is no hint: dropped, and a miss.
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(link.symlink_metadata().is_err());
        fs::write(&hint, &saved.artifact_id)?;
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected legacy cache hit")?
                .artifact_id,
            saved.artifact_id
        );
        fs::remove_file(&hint)?;
        save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected repaired cache hit")?
                .artifact_id,
            saved.artifact_id
        );
        Ok(())
    }

    #[test]
    fn durable_lookup_rejects_corrupted_manifest_and_blobs() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let path = pack_path(&directory, &saved.artifact_id);
        let (_, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
        let manifest_start = manifest.blobs().map(|blob| blob.bytes).sum();
        let chunk_start = manifest.chunks[0].blob.pack_offset;
        let read_lines =
            || read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 1);
        let read_ir = || {
            read_semantic_document_page(
                &root.0,
                BINARY_ID,
                ENTRY,
                &saved.artifact_id,
                SemanticDocument::Ir,
                0,
                1,
            )
        };
        assert_eq!(read_lines()?.lines.len(), 1);
        assert_eq!(read_ir()?.page_bytes, 1);
        for offset in [manifest_start, chunk_start] {
            change_pack_byte(&path, offset)?;
            assert!(read_lines().is_err());
            // Same-size corruption fails verification: the hint is dropped
            // and the lookup is a miss, so the caller renders again.
            assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
            let repairs = repairs_under(&root.0);
            assert!(
                repairs
                    .iter()
                    .any(|repair| repair.reason.contains("SHA-256")),
                "{repairs:?}"
            );
            // Publishing the same result verifies the colliding pack and
            // replaces it, as damaged, with the one just written.
            let resaved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
            assert_eq!(resaved.artifact_id, saved.artifact_id);
            assert!(repairs_under(&root.0).iter().any(|repair| {
                repair.path == path && repair.reason.starts_with("replaced a damaged pack")
            }));
            assert_eq!(read_lines()?.lines.len(), 1);
            assert_eq!(
                cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                    .context("the repaired entry is a hit")?
                    .artifact_id,
                saved.artifact_id
            );
        }
        change_pack_byte(&path, manifest.ir.as_ref().unwrap().pack_offset)?;
        assert!(read_ir().is_err());
        change_pack_byte(&path, manifest.ir.as_ref().unwrap().pack_offset)?;
        let initial = fs::read(&path)?;
        let mut inserted = initial.clone();
        inserted.insert(usize::try_from(manifest_start)?, 0);
        fs::write(&path, inserted)?;
        let error = read_ir().expect_err("the cached index must match the current payload length");
        assert!(error.to_string().contains("payload size"));
        fs::write(&path, initial)?;
        assert_eq!(read_lines()?.lines.len(), 1);
        assert_eq!(read_ir()?.page_bytes, 1);
        let file = OpenOptions::new().write(true).open(&path)?;
        file.set_len(file.metadata()?.len() - 1)?;
        drop(file);
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        Ok(())
    }

    /// Take the repairs recorded below `root`, leaving those of other
    /// tests of this process.
    fn repairs_under(root: &Path) -> Vec<CacheRepair> {
        let mut repairs = CACHE_REPAIRS.lock().unwrap();
        let (ours, others) = std::mem::take(&mut *repairs)
            .into_iter()
            .partition(|repair| repair.path.starts_with(root));
        *repairs = others;
        ours
    }
    /// WINDOWS-FILETYPE-QUEUE #12: a store copied by a tool that stops at
    /// MAX_PATH lost one pack. The hint that names it is a cache miss, is
    /// dropped and reported, and the next save makes the entry whole. The
    /// store root is deep enough that every path in it passes 260 UTF-16
    /// units, which the standard library opens through `\\?\` paths.
    #[test]
    fn a_hint_whose_pack_is_missing_is_a_repaired_miss_under_a_long_root() -> Result<()> {
        let store = TestStore::new()?;
        let mut root = store.0.clone();
        while root.as_os_str().len() < 200 {
            root.push("deep-directory-name-for-a-long-store-path");
        }
        crate::store::private_directory_builder(true).create(&root)?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root, BINARY_ID, ENTRY)?;
        let pack = pack_path(&directory, &saved.artifact_id);
        let hint = cache_path(
            &directory,
            GRAPH_ID,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        assert!(pack.as_os_str().len() > 260 && hint.as_os_str().len() > 260);
        assert!(cached_decompilation(&root, BINARY_ID, ENTRY, GRAPH_ID)?.is_some());

        fs::remove_file(&pack)?;
        assert!(cached_decompilation(&root, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        // Other tests of this process repair their own stores meanwhile.
        let ours = |repairs: Vec<CacheRepair>| -> Vec<CacheRepair> {
            repairs
                .into_iter()
                .filter(|repair| repair.path == hint)
                .collect()
        };
        let repairs = ours(repairs_under(&root));
        assert_eq!(repairs.len(), 1, "{repairs:?}");
        assert!(repairs[0].reason.starts_with("dropped a lookup hint"));
        // A second lookup is an ordinary miss: nothing is left to repair.
        assert!(cached_decompilation(&root, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(ours(repairs_under(&root)).is_empty());

        let resaved = save_decompilation(&root, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(resaved.artifact_id, saved.artifact_id);
        assert_eq!(
            cached_decompilation(&root, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("the rebuilt entry is a hit")?
                .artifact_id,
            saved.artifact_id
        );
        Ok(())
    }

    /// A read that fails for a reason that says nothing about the bytes
    /// (here a directory where the pack should be) is an error and removes
    /// nothing.
    #[test]
    fn a_transient_failure_keeps_the_hint() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let hint = cache_path(
            &directory,
            GRAPH_ID,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        let error = io::Error::from(io::ErrorKind::PermissionDenied);
        assert!(is_transient(&anyhow::Error::from(error)));
        assert!(!is_transient(&anyhow::anyhow!(
            "SHA-256 verification failed"
        )));
        assert!(!is_transient(&anyhow::Error::from(io::Error::from(
            io::ErrorKind::NotFound
        ))));
        let error = repair_cache_hint(
            &hint,
            Some(&saved.artifact_id),
            io::Error::from(io::ErrorKind::PermissionDenied).into(),
        )
        .expect_err("a transient error is returned");
        assert!(error.downcast_ref::<io::Error>().is_some());
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_some());
        Ok(())
    }
    #[test]
    fn buffered_json_blob_enforces_the_limit_on_the_final_batch() -> Result<()> {
        let value = vec![0; DOCUMENT_STORAGE_PAGE_BYTES / 2];
        let expected = serde_json::to_vec(&value)?;
        let limit = expected.len() as u64;
        let mut encoded = Vec::new();
        let blob = encode_json_blob(&mut encoded, &value, limit, true)?;
        assert_eq!(encoded, expected);
        assert_eq!(blob.bytes, limit);
        assert_eq!(blob.sha256, format!("{:x}", Sha256::digest(&expected)));
        let expected_hashes: Vec<_> = expected
            .chunks(DOCUMENT_STORAGE_PAGE_BYTES)
            .map(|page| format!("{:x}", Sha256::digest(page)))
            .collect();
        assert_eq!(blob.page_hashes, expected_hashes);

        encoded.clear();
        let error = encode_json_blob(&mut encoded, &value, limit - 1, true).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("serialized artifact exceeds storage limit")
        );
        assert_eq!(encoded, expected[..DOCUMENT_STORAGE_PAGE_BYTES]);
        Ok(())
    }

    #[test]
    fn document_ranges_verify_intersecting_pages_and_legacy_whole_hashes() -> Result<()> {
        let root = TestStore::new()?;
        let value = "δ".repeat(MAX_SEMANTIC_PAGE_BYTES);
        let mut encoded = Vec::new();
        let mut blob = write_json_blob(&mut encoded, &value)?;
        let mut storage = BlobStorage::Loose {
            root: root.0.clone(),
            directory: root.0.clone(),
        };
        let boundary = MAX_SEMANTIC_PAGE_BYTES as u64;
        assert_eq!(blob.page_hashes.len(), 3);
        let from = boundary - 1;
        let end = boundary + 5;
        let path = content_path(&root.0, "semantic", &blob.sha256);
        fs::write(&path, &encoded)?;
        assert_eq!(
            read_blob_range(&mut storage, &blob, from, end)?,
            encoded[from as usize..end as usize]
        );
        let mut corrupted = encoded.clone();
        corrupted[2 * MAX_SEMANTIC_PAGE_BYTES] ^= 1;
        fs::write(&path, corrupted)?;
        assert_eq!(
            read_blob_range(&mut storage, &blob, from, end)?,
            encoded[from as usize..end as usize]
        );
        assert!(read_blob_range(&mut storage, &blob, 2 * boundary, 2 * boundary + 1).is_err());
        blob.page_hashes.clear();
        assert!(read_blob_range(&mut storage, &blob, from, end).is_err());
        fs::write(&path, &encoded)?;
        assert_eq!(
            read_blob_range(&mut storage, &blob, from, end)?,
            encoded[from as usize..end as usize]
        );
        let mut corrupted = encoded.clone();
        corrupted[2 * MAX_SEMANTIC_PAGE_BYTES] ^= 1;
        fs::write(path, corrupted)?;
        assert_eq!(
            read_blob_range(&mut storage, &blob, from, end)?,
            encoded[from as usize..end as usize]
        );
        assert!(read_blob_range(&mut storage, &blob, 2 * boundary, 2 * boundary + 1).is_err());
        Ok(())
    }

    #[test]
    fn packed_ranges_seek_relative_to_the_blob_and_verify_only_requested_pages() -> Result<()> {
        let root = TestStore::new()?;
        let path = root.0.join("payload.pack");
        let (mut encoded, prefix) = (b"first document".to_vec(), 14u64);
        let value = "δ".repeat(MAX_SEMANTIC_PAGE_BYTES);
        let mut blob = write_json_blob(&mut encoded, &value)?;
        blob.pack_offset = prefix;
        fs::write(&path, &encoded)?;
        let mut storage = BlobStorage::Pack(File::open(&path)?);
        let boundary = MAX_SEMANTIC_PAGE_BYTES as u64;
        let (from, end) = (boundary - 1, boundary + 5);
        let expected = &encoded[(prefix + from) as usize..(prefix + end) as usize];
        assert_eq!(read_blob_range(&mut storage, &blob, from, end)?, expected);
        change_pack_byte(&path, prefix + 2 * boundary)?;
        assert_eq!(read_blob_range(&mut storage, &blob, from, end)?, expected);
        assert!(read_blob_range(&mut storage, &blob, 2 * boundary, 2 * boundary + 1).is_err());
        Ok(())
    }

    #[test]
    fn loose_artifacts_remain_readable_and_never_mask_a_corrupt_pack() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let path = pack_path(&directory, &saved.artifact_id);
        let (mut storage, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
        for blob in manifest.blobs() {
            let mut bytes = vec![0; blob.bytes as usize];
            storage.seek_blob(blob, 0)?.read_exact(&mut bytes)?;
            fs::write(content_path(&directory, "semantic", &blob.sha256), bytes)?;
        }
        drop(storage);
        fs::write(
            content_path(&directory, "decompilation", &saved.artifact_id),
            serde_json::to_vec(manifest.as_ref())?,
        )?;
        change_pack_byte(&path, manifest.chunks[0].blob.pack_offset)?;
        // The loose copy does not mask the damaged pack: the hint is a miss.
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        fs::remove_file(&path)?;
        fs::write(
            cache_path(
                &directory,
                GRAPH_ID,
                profile::legacy_for_ir(IR_SCHEMA_VERSION),
            ),
            &saved.artifact_id,
        )?;
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("missing legacy cache hit")?
                .artifact_id,
            saved.artifact_id
        );
        let page = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 1)?;
        assert_eq!(page.lines[0].text, "line 0");
        Ok(())
    }

    #[test]
    fn pages_stay_pinned_and_preserve_provenance() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, mut result) = semantic_fixture();
        result.unknowns = vec![
            Unknown {
                address: Some(ENTRY),
                reason: "unresolved effect".to_owned(),
            },
            Unknown {
                address: Some(ENTRY + 1),
                reason: "unresolved edge".to_owned(),
            },
        ];
        let first = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(first.line_count, 260);
        assert_eq!(first.status, result.status);
        assert_eq!(first.graph_artifact_id, GRAPH_ID);

        result.lines[0].text = "replacement".to_owned();
        result.unknowns[1].reason = "revised".to_owned();
        let second = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_ne!(first.artifact_id, second.artifact_id);

        let page = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, 0, 1)?;
        assert_eq!(page.lines[0].text, "line 0");
        assert_eq!(page.next_offset, Some(1));

        let mut next = Some(126);
        let mut observed = 126;
        while let Some(offset) = next {
            let page =
                read_decompilation_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, offset, 17)?;
            assert_eq!(page.artifact.artifact_id, first.artifact_id);
            for line in page.lines {
                assert_eq!(line.text, format!("line {observed}"));
                let source = line.source.context("missing source provenance")?;
                assert_eq!(source.address, ENTRY + observed);
                assert_eq!(source.size, 1);
                assert_eq!(source.bytes, "90");
                observed += 1;
            }
            next = page.next_offset;
        }
        assert_eq!(observed, 260);
        let unknowns =
            read_decompilation_diagnostics(&root.0, BINARY_ID, ENTRY, &first.artifact_id)?;
        assert_eq!(unknowns.len(), result.unknowns.len());
        let page = read_diagnostic_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, 0, 1)?;
        assert_eq!(page.next_offset, Some(1));
        let page = read_diagnostic_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, 1, 1)?;
        assert_eq!(page.unknowns[0].address, Some(ENTRY + 1));
        assert_eq!(page.unknowns[0].reason, "unresolved edge");
        assert_eq!(page.next_offset, None);
        let document = read_semantic_document_page(
            &root.0,
            BINARY_ID,
            ENTRY,
            &first.artifact_id,
            SemanticDocument::Ir,
            0,
            MAX_SEMANTIC_PAGE_BYTES,
        )?;
        let bytes = STANDARD.decode(document.data_base64)?;
        assert_eq!(bytes, serde_json::to_vec(&ir)?);
        assert_eq!(
            document.document_sha256,
            format!("{:x}", Sha256::digest(&bytes))
        );
        assert_eq!(document.next_offset, None);
        assert!(
            read_decompilation_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, 261, 1).is_err()
        );
        assert!(
            read_decompilation_page(
                &root.0,
                BINARY_ID,
                ENTRY,
                &first.artifact_id,
                0,
                MAX_DECOMPILATION_PAGE_LINES + 1,
            )
            .is_err()
        );

        let (mut storage, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &first.artifact_id)?;
        let stored_ir: FunctionIr = storage.read_blob_json(manifest.ir.as_ref().unwrap())?;
        assert_eq!(stored_ir.entry, ir.entry);
        let stored_ssa: FunctionSsa = storage.read_blob_json(&manifest.ssa)?;
        assert_eq!(stored_ssa.status, ssa.status);
        drop(storage);
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let path = pack_path(&directory, &first.artifact_id);
        change_pack_byte(&path, manifest.chunks[0].blob.pack_offset)?;
        let error = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, 0, 1)
            .expect_err("corrupt pseudocode chunk must fail");
        assert!(error.to_string().contains("SHA-256"));
        Ok(())
    }

    #[test]
    fn compact_chunk_bound_preserves_json_cuts_and_rejects_unknown_sizes() -> Result<()> {
        use crate::decompile::SourceSpan;
        use crate::decompile::origin::Basis;
        use crate::decompile::tokens::{EntityRef, Token, TokenKind};
        use crate::decompile::{StackAccess, StackAccessKind, StackRegister};

        let line = SourceLine {
            text: "\0\\\"é".to_owned(),
            source: Some(SourceSpan {
                address: u64::MAX,
                size: u32::MAX,
                bytes: "\0\\\"é".to_owned(),
            }),
            call_sites: Vec::new(),
            stack_accesses: vec![StackAccess {
                kind: StackAccessKind::Write,
                width_bits: u16::MAX,
                entry_register: StackRegister::MipsR29,
                displacement: i64::MIN,
                base_definition: u32::MAX,
            }],
            tokens: vec![Token {
                start: u32::MAX,
                len: u16::MAX,
                kind: TokenKind::Unknown,
                origin: u32::MAX,
                basis: Basis::Unknown,
                origin_truncated: true,
                entity: Some(EntityRef::Address { address: u64::MAX }),
                assumption: Some(u32::MAX),
            }],
        };
        // The bound holds for the longest record of each kind, in every
        // combination of the lists a line may carry.
        let call_site = crate::decompile::CallSiteEvidence {
            source: SourceSpan {
                address: u64::MAX,
                size: u32::MAX,
                bytes: "\0\\\"é".to_owned(),
            },
            indirect: false,
            tail: false,
        };
        for parts in 0..16u8 {
            let mut longest = line.clone();
            if parts & 1 == 0 {
                longest.stack_accesses.clear();
            }
            if parts & 2 == 0 {
                longest.tokens.clear();
            }
            if parts & 4 != 0 {
                longest.call_sites = vec![call_site.clone(); 2];
            }
            if parts & 8 == 0 {
                longest.source = None;
            }
            let json = serde_json::to_vec(&longest)?;
            assert!(
                json.len() <= line_json_bound(&longest),
                "{} bytes of JSON over a bound of {}",
                json.len(),
                line_json_bound(&longest)
            );
        }
        let mut lines = vec![line; MAX_DECOMPILATION_PAGE_LINES + 1];
        assert!(compact_chunks_are_line_limited(&lines));

        // The original count-only writer would accept each whole group with
        // room for delimiters, so its only split is the same line-count cut.
        for chunk in lines.chunks(MAX_DECOMPILATION_PAGE_LINES) {
            let json = serde_json::to_vec(chunk)?;
            assert!(json.len() <= MAX_CHUNK_BYTES);
        }

        lines.truncate(2);
        lines[0].text = "x".repeat(MAX_CHUNK_BYTES / 6);
        assert!(!compact_chunks_are_line_limited(&lines));
        assert!(serde_json::to_vec(&lines)?.len() <= MAX_CHUNK_BYTES);
        lines[0].text = "\0".repeat(MAX_CHUNK_BYTES / 6);
        assert!(!compact_chunks_are_line_limited(&lines));
        assert!(serde_json::to_vec(&lines[0])?.len() > MAX_CHUNK_BYTES - 2);
        Ok(())
    }

    #[test]
    fn page_byte_limit_preserves_follow_up_lines() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, mut result) = semantic_fixture();
        result.lines.truncate(2);
        for line in &mut result.lines {
            line.text = "x".repeat(MAX_CHUNK_BYTES * 2 / 3);
        }
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let first = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 2)?;
        assert_eq!(first.lines.len(), 1);
        assert_eq!(first.next_offset, Some(1));
        let second = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 1, 2)?;
        assert_eq!(second.lines.len(), 1);
        assert_eq!(second.next_offset, None);
        assert_eq!(second.lines[0].text, result.lines[1].text);
        Ok(())
    }

    #[test]
    fn concurrent_writes_publish_the_same_artifact() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let barrier = Barrier::new(4);
        thread::scope(|scope| -> Result<()> {
            let mut workers = Vec::new();
            for _ in 0..4 {
                let (root, ir, ssa, result, barrier) = (&root.0, &ir, &ssa, &result, &barrier);
                workers.push(scope.spawn(move || -> Result<_> {
                    barrier.wait();
                    let saved = save_decompilation(root, BINARY_ID, GRAPH_ID, ir, ssa, result)?;
                    let page =
                        read_decompilation_page(root, BINARY_ID, ENTRY, &saved.artifact_id, 0, 1)?;
                    assert_eq!(page.lines[0].text, "line 0");
                    Ok(saved.artifact_id)
                }));
            }
            let mut ids = Vec::new();
            for worker in workers {
                ids.push(worker.join().expect("semantic storage worker panicked")?);
            }
            assert!(ids.windows(2).all(|pair| pair[0] == pair[1]));
            Ok(())
        })?;

        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        for entry in fs::read_dir(directory)? {
            let name = entry?.file_name();
            assert!(!name.to_string_lossy().ends_with(".tmp"));
        }
        Ok(())
    }

    // Recorded by saving `semantic_fixture` on commit eb1c2e4, the last tree
    // before the semantic profile table and the optional manifest blobs.
    const GOLDEN_ARTIFACT: &str =
        "28aa2fd2dd0d938278b75798185327c832bccc762cd22df6eb2b31b4f0024961";
    const GOLDEN_PACK_SHA256: &str =
        "1ff35da86a9c4df82a3af4e7b6a5c2037f1ffbc277d808ddd357d0526d01fba1";
    const GOLDEN_PACK_BYTES: usize = 20_366;
    /// Pack offset and length of the IR, SSA, diagnostics and line chunks.
    const GOLDEN_BLOBS: [(u64, u64); 6] = [
        (0, 178),
        (178, 187),
        (365, 84),
        (449, 8979),
        (9428, 9089),
        (18517, 285),
    ];
    const GOLDEN_CACHE_NAME: &str = "semantic-cache-1-0.1.0-35-32-8-10-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.ref";
    const GOLDEN_MANIFEST: &str = r#"{"store_version":1,"analyzer_version":"0.1.0","semantic_profile":35,"binary_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","address":4198400,"graph_artifact_id":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","schema_version":10,"ir_schema_version":32,"ssa_schema_version":8,"status":"failed","ir_status":"partial","ssa_status":"failed","boundary_confidence":"inferred","coverage":{"blocks":0,"recorded_instructions":0,"rendered_instructions":0,"rendered_exact":0,"rendered_partial":0,"rendered_opaque":0,"structured_diamonds":0,"structured_loops":0,"stack_accesses":0,"output_limited":false},"line_count":260,"unknown_count":1,"omitted_unknowns":0,"ir":{"sha256":"b9b5d28e89fc79e0dc736e89ed73c665e936397c01f417921935dfd6960137dc","bytes":178,"page_hashes":["b9b5d28e89fc79e0dc736e89ed73c665e936397c01f417921935dfd6960137dc"]},"ssa":{"sha256":"3e270f584e18100e4e46a1006ee212640b0d388ced56eadac6ef6a9b183e8643","bytes":187,"page_hashes":["3e270f584e18100e4e46a1006ee212640b0d388ced56eadac6ef6a9b183e8643"]},"diagnostics":{"sha256":"ccb3cb187a84433eb7959a4714ccb043d0516e13f54d74a6a712f24d877a60cc","bytes":84},"chunks":[{"offset":0,"line_count":128,"blob":{"sha256":"41bb6be73a2a6e221297e7e795200c89815be8d33893e0a268ea6351cb15e496","bytes":8979}},{"offset":128,"line_count":128,"blob":{"sha256":"3f95385438cc61c6a4186caef8f3fdcad28298bb52d9c615f6b6ef8cae54a12b","bytes":9089}},{"offset":256,"line_count":4,"blob":{"sha256":"19ad0b222116adfb11f7299d26a01f4b1d9ee8c182374c15439f1f9a4346a2fc","bytes":285}}]}"#;

    fn pack_layout(root: &Path, artifact_id: &str) -> Result<(Vec<u8>, String, Vec<(u64, u64)>)> {
        let directory = function_dir(root, BINARY_ID, ENTRY)?;
        let pack = fs::read(pack_path(&directory, artifact_id))?;
        let (_storage, manifest) = read_manifest(root, BINARY_ID, ENTRY, artifact_id)?;
        let blobs = manifest
            .blobs()
            .map(|blob| (blob.pack_offset, blob.bytes))
            .collect();
        Ok((pack, serde_json::to_string(&*manifest)?, blobs))
    }

    #[test]
    fn legacy_manifest_pack_and_cache_name_match_the_recorded_baseline() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let (pack, manifest, blobs) = pack_layout(&root.0, &saved.artifact_id)?;
        // Blob bytes and offsets do not depend on the package version.
        assert_eq!(blobs, GOLDEN_BLOBS);
        assert_eq!(pack.len(), GOLDEN_PACK_BYTES);
        // Unit tests derive every stored name under the version the baseline
        // was recorded with (`identity_version!` in `src/lib.rs`), so the
        // recorded manifest, cache name, artifact ID and pack digest are
        // compared as they are under any package version.
        assert_eq!(ANALYZER_VERSION, crate::RECORDED_UNDER);
        assert_eq!(manifest, GOLDEN_MANIFEST);
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let cache_name = |profile: &SemanticProfile| {
            cache_path(&directory, GRAPH_ID, profile)
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
        };
        assert_eq!(
            cache_name(profile::legacy_for_ir(IR_SCHEMA_VERSION)),
            Some(GOLDEN_CACHE_NAME.to_owned())
        );
        // The artifact ID is the SHA-256 of the manifest, which embeds the
        // version the baseline was recorded with.
        assert_eq!(saved.artifact_id, GOLDEN_ARTIFACT);
        assert_eq!(format!("{:x}", Sha256::digest(&pack)), GOLDEN_PACK_SHA256);
        // The pipeline's entry point writes the same bytes for a legacy run.
        let output = Output {
            profile: profile::legacy_for_ir(IR_SCHEMA_VERSION),
            ir,
            ssa: SsaDocument::Legacy(ssa),
            hir: None,
            decompilation: result,
            side: None,
            fallback: None,
            stats: None,
            simplify: None,
            emitted: None,
            provenance: None,
            go_recovery: None,
            macho_cleanup: None,
            before_unwind_parts: None,
        };
        let other = TestStore::new()?;
        let through_pipeline = save_output(&other.0, BINARY_ID, GRAPH_ID, &output)?;
        assert_eq!(through_pipeline.artifact_id, saved.artifact_id);
        assert_eq!(pack_layout(&other.0, &saved.artifact_id)?.0, pack);
        assert_eq!(
            cached_decompilation(&other.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected a cache hit")?
                .artifact_id,
            saved.artifact_id
        );
        // Every legacy profile keeps the cache name of its IR schema: the
        // profile is the IR schema plus three, with SSA 8 and pseudocode 10.
        for ir_schema in 7..=32 {
            assert_eq!(
                cache_name(profile::legacy_for_ir(ir_schema)),
                Some(format!(
                    "semantic-cache-1-{ANALYZER_VERSION}-{}-{ir_schema}-8-10-{GRAPH_ID}.ref",
                    ir_schema + 3
                ))
            );
        }
        Ok(())
    }

    /// A two-instruction function run through the native pipeline.
    fn native_output(work_budget: Option<u64>) -> Output {
        use crate::decompile::pipeline;
        use crate::decompile::ssa_build::BuildOptions;
        use crate::ir::{
            BinaryOp, Effect, InstructionIr, IrBlock, LiftStatus, Location, RegisterSlice, Value,
        };

        let register = |root: &str| Location::Register {
            slice: RegisterSlice {
                root: root.into(),
                low_bit: 0,
                bits: 64,
            },
        };
        let instruction = |address: u64, bytes: &str, effects: Vec<Effect>| InstructionIr {
            address,
            size: (bytes.len() / 2) as u32,
            bytes: bytes.into(),
            status: LiftStatus::Exact,
            effects,
            pe_import: None,
        };
        let ir = FunctionIr {
            schema_version: profile::native().ir_schema,
            source_schema_version: 1,
            entry: ENTRY,
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Inferred,
            blocks: vec![IrBlock {
                start: ENTRY,
                successors: Vec::new(),
                instructions: vec![
                    // lea rax, [rdi + 1]
                    instruction(
                        ENTRY,
                        "488d4701",
                        vec![Effect::Write {
                            destination: register("rax"),
                            value: Value::Binary {
                                op: BinaryOp::Add,
                                left: Box::new(Value::Read {
                                    location: Box::new(register("rdi")),
                                }),
                                right: Box::new(Value::Constant { value: 1, bits: 64 }),
                                bits: 64,
                            },
                            zero_extend_upper: false,
                        }],
                    ),
                    instruction(ENTRY + 4, "c3", vec![Effect::Return { stack_pop_bytes: 0 }]),
                ],
            }],
            exact_count: 2,
            partial_count: 0,
            opaque_count: 0,
            lift_coverage: Vec::new(),
        };
        let options = BuildOptions {
            work_budget: work_budget.unwrap_or(BuildOptions::default().work_budget),
            ..BuildOptions::default()
        };
        pipeline::native(
            ir,
            None,
            profile::native(),
            &options,
            &crate::decompile::calls::NoCallees,
        )
    }

    fn read_whole_document(
        root: &Path,
        artifact_id: &str,
        document: SemanticDocument,
    ) -> Result<(u128, Vec<u8>)> {
        let mut bytes = Vec::new();
        let mut offset = 0;
        loop {
            let page = read_semantic_document_page(
                root,
                BINARY_ID,
                ENTRY,
                artifact_id,
                document,
                offset,
                MAX_SEMANTIC_PAGE_BYTES,
            )?;
            bytes.extend(STANDARD.decode(&page.data_base64)?);
            match page.next_offset {
                Some(next) => offset = next,
                None => return Ok((page.schema_version, bytes)),
            }
        }
    }

    #[test]
    fn go_recovery_document_is_directly_verified_in_a_derived_pack() -> Result<()> {
        use crate::decompile::pipeline;

        let root = TestStore::new()?;
        let graph = go_recovery::tests::fixture();
        let owner = graph.entry;
        let recovery_profile = profile::profile(profile::GO_PANIC_RECOVERY_PROFILE).unwrap();
        let context = pipeline::Context::for_profile(recovery_profile);
        let mut output = pipeline::run(&graph, &context);
        let expected = serde_json::to_vec(
            output
                .go_recovery
                .as_deref()
                .context("expected a Go recovery document")?,
        )?;
        output.profile = profile::native();
        assert!(save_output(&root.0, BINARY_ID, GRAPH_ID, &output).is_err());
        output.profile = recovery_profile;

        let log = CalleeLog::default();
        let saved = save_output_for_sweep(&root.0, BINARY_ID, GRAPH_ID, &output, Some(&log))?;
        assert!(saved.go_recovery_available);
        let (_, manifest) = read_manifest(&root.0, BINARY_ID, owner, &saved.artifact_id)?;
        assert!(manifest.ir.as_ref().is_some_and(|ir| ir.derived));
        let blob = manifest
            .go_recovery
            .as_ref()
            .context("expected a Go recovery blob")?;
        assert!(!blob.derived);
        assert_eq!(blob.sha256, format!("{:x}", Sha256::digest(&expected)));
        assert_eq!(
            manifest.callees.as_ref().unwrap().pack_offset,
            blob.pack_offset + blob.bytes
        );

        // The fixture has no graph on disk, so a derived page would fail here.
        let read = || {
            read_semantic_document_page(
                &root.0,
                BINARY_ID,
                owner,
                &saved.artifact_id,
                SemanticDocument::GoRecovery,
                0,
                MAX_SEMANTIC_PAGE_BYTES,
            )
        };
        let page = read()?;
        assert_eq!(page.schema_version, u128::from(go_recovery::SCHEMA_VERSION));
        assert_eq!(page.document_sha256, blob.sha256);
        assert_eq!(STANDARD.decode(page.data_base64)?, expected);
        assert!(page.next_offset.is_none());
        let directory = function_dir(&root.0, BINARY_ID, owner)?;
        change_pack_byte(
            &pack_path(&directory, &saved.artifact_id),
            blob.pack_offset + 1,
        )?;
        assert!(read().is_err());
        Ok(())
    }

    #[test]
    fn macho_cleanup_document_has_verified_pages_in_standalone_and_batch_packs() -> Result<()> {
        verify_macho_cleanup_layouts(profile::MACHO_CLEANUP_PROFILE)?;
        verify_macho_cleanup_layouts(profile::MACHO_CLEANUP_MEMORY_PROFILE)?;
        verify_macho_cleanup_layouts(profile::MACHO_CLEANUP_BRANCH_PROFILE)
    }

    fn verify_macho_cleanup_layouts(profile_id: ProfileId) -> Result<()> {
        use crate::decompile::pipeline;

        let graph = if profile_id == profile::MACHO_CLEANUP_BRANCH_PROFILE {
            macho_cleanup::tests::conditional_fixture()
        } else {
            macho_cleanup::tests::fixture()
        };
        let owner = graph.entry;
        let cleanup_profile = profile::profile(profile_id).unwrap();
        let schema = profile::macho_cleanup_schema(profile_id).unwrap();
        let mut output = pipeline::run(&graph, &pipeline::Context::for_profile(cleanup_profile));
        let expected = serde_json::to_vec(
            output
                .macho_cleanup
                .as_deref()
                .context("expected a Mach-O cleanup document")?,
        )?;
        let expected_digest = format!("{:x}", Sha256::digest(&expected));

        let files = TestStore::new()?;
        output.profile = profile::native();
        assert!(save_output(&files.0, BINARY_ID, GRAPH_ID, &output).is_err());
        output.profile = cleanup_profile;
        let separate = save_output(&files.0, BINARY_ID, GRAPH_ID, &output)?;
        let log = CalleeLog::default();
        let sweep = save_output_for_sweep(&files.0, BINARY_ID, GRAPH_ID, &output, Some(&log))?;

        let containers = TestStore::new()?;
        let (batch, staged) =
            stage_output_batch(&containers.0, BINARY_ID, GRAPH_ID, &output, Some(&log))?;
        let mut writer = batch_pack::BatchWriter::new(&containers.0, BINARY_ID)?;
        writer.append(staged.context("expected a staged Mach-O cleanup pack")?)?;
        writer.commit()?;
        assert_eq!(batch.artifact_id, sweep.artifact_id);

        let read = |root: &Path, pin: &str, offset| {
            read_semantic_document_page(
                root,
                BINARY_ID,
                owner,
                pin,
                SemanticDocument::MachoCleanup,
                offset,
                128,
            )
        };
        // None of these stores contains the source graph or binary snapshot.
        // The detached document must be served independently of ordinary IR.
        for (root, saved) in [
            (&files.0, &separate),
            (&files.0, &sweep),
            (&containers.0, &batch),
        ] {
            assert!(saved.macho_cleanup_available);
            let mut offset = 0;
            let mut bytes = Vec::new();
            loop {
                let page = read(root, &saved.artifact_id, offset)?;
                assert_eq!(page.schema_version, u128::from(schema));
                assert_eq!(page.document_sha256, expected_digest);
                assert_eq!(page.document_bytes, expected.len() as u64);
                assert_eq!(page.offset, offset);
                bytes.extend(STANDARD.decode(&page.data_base64)?);
                let Some(next) = page.next_offset else {
                    break;
                };
                assert_eq!(next, bytes.len() as u64);
                offset = next;
            }
            assert_eq!(bytes, expected);
        }

        let (_, manifest) = read_manifest(&files.0, BINARY_ID, owner, &sweep.artifact_id)?;
        assert!(manifest.ir.as_ref().is_some_and(|ir| ir.derived));
        let blob = manifest
            .macho_cleanup
            .as_ref()
            .context("expected a stored Mach-O cleanup blob")?;
        assert!(!blob.derived);
        assert_eq!(
            manifest.callees.as_ref().unwrap().pack_offset,
            blob.pack_offset + blob.bytes
        );
        let directory = function_dir(&files.0, BINARY_ID, owner)?;
        change_pack_byte(
            &pack_path(&directory, &sweep.artifact_id),
            blob.pack_offset + 1,
        )?;
        assert!(read(&files.0, &sweep.artifact_id, 0).is_err());
        Ok(())
    }

    #[test]
    fn unreadable_native_hint_does_not_block_a_current_pin_miss() -> Result<()> {
        use crate::decompile::pipeline;

        let root = TestStore::new()?;
        let graph = go_recovery::tests::fixture();
        let owner = graph.entry;
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let directory = function_dir(&root.0, BINARY_ID, owner)?;
        let output = pipeline::run(&graph, &pipeline::Context::current());
        let lookup = || pipeline::cached_current_for_pin(&root.0, BINARY_ID, owner, &graph_id);
        for native in [
            profile::native(),
            profile::with_call_site_evidence(profile::native()),
        ] {
            assert_ne!(output.profile.id, native.id);
            // A directory in place of the hint cannot be read or repaired
            // as a regular file. A direct lookup must still report the error.
            let hint = cache_path(&directory, &graph_id, native);
            fs::create_dir(&hint)?;
            assert!(
                cached_decompilation_for_profile(&root.0, BINARY_ID, owner, &graph_id, native)
                    .is_err()
            );
            assert!(lookup()?.is_none());
            fs::remove_dir(hint)?;
        }
        Ok(())
    }

    #[test]
    fn malformed_legacy_hint_does_not_hide_a_verified_go_recovery_artifact() -> Result<()> {
        use crate::decompile::pipeline;

        let root = TestStore::new()?;
        let graph = go_recovery::tests::fixture();
        let owner = graph.entry;
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let lookup = || pipeline::cached_current_for_pin(&root.0, BINARY_ID, owner, &graph_id);
        let directory = function_dir(&root.0, BINARY_ID, owner)?;
        crate::store::private_directory_builder(true).create(&directory)?;
        let legacy = cache_path(&directory, &graph_id, profile::native());
        fs::write(&legacy, b"damaged lookup")?;
        // Current lookup skips unrelated hints. Looking up the native
        // profile itself still repairs the damaged native hint.
        assert!(lookup()?.is_none());
        assert_eq!(fs::read(&legacy)?, b"damaged lookup");
        assert!(
            cached_decompilation_for_profile(
                &root.0,
                BINARY_ID,
                owner,
                &graph_id,
                profile::native()
            )?
            .is_none()
        );
        assert!(!legacy.exists());
        fs::write(&legacy, b"damaged lookup")?;

        let output = pipeline::run(&graph, &pipeline::Context::current());
        assert!(output.profile.has_objc_arc_contracts());
        let current = save_output(&root.0, BINARY_ID, &graph_id, &output)?;
        let saved = lookup()?.context("expected a verified current cache hit")?;
        assert_eq!(saved.artifact_id, current.artifact_id);
        assert!(saved.go_recovery_available);
        assert_eq!(fs::read(&legacy)?, b"damaged lookup");

        let (_, manifest) = read_manifest(&root.0, BINARY_ID, owner, &current.artifact_id)?;
        let go_recovery = manifest
            .go_recovery
            .as_ref()
            .context("missing recovery blob")?;
        change_pack_byte(
            &pack_path(&directory, &current.artifact_id),
            go_recovery.pack_offset,
        )?;
        // A damaged current pack is a miss too: the caller renders again.
        assert!(lookup()?.is_none());
        let rerendered = pipeline::run(&graph, &pipeline::Context::current());
        let repaired = save_output(&root.0, BINARY_ID, &graph_id, &rerendered)?;
        assert_eq!(repaired.artifact_id, current.artifact_id);
        assert_eq!(lookup()?.unwrap().artifact_id, repaired.artifact_id);
        assert_eq!(fs::read(&legacy)?, b"damaged lookup");
        Ok(())
    }

    /// A Go panic-recovery or Mach-O cleanup function rendered under the
    /// current dispatcher stores its IR, SSA and HIR documents as derived:
    /// each one is rendered again on read, and its digest checked. Every
    /// one of them derives to the bytes the run recorded, the lazy layers
    /// of the dispatcher included.
    #[test]
    fn go_recovery_and_macho_cleanup_documents_derive_under_the_current_dispatcher() -> Result<()> {
        use crate::decompile::pipeline;

        // The cleanup fixture with `and x2, x0, x1; orr x3, x0, x1;
        // add x0, x2, x3` before its `ret`: an addition the mixed
        // Boolean-arithmetic layer folds, so the layers change its documents.
        let mut folded = crate::decompile::macho_cleanup::tests::fixture();
        let entry = folded.entry;
        let template = folded.blocks[0].instructions[0].clone();
        let mut instructions = Vec::new();
        for (index, bytes) in ["0200018a", "030001aa", "4000038b", "c0035fd6"]
            .iter()
            .enumerate()
        {
            let mut record = template.clone();
            record.address = entry + 4 * index as u64;
            record.bytes =
                crate::analysis::RecordBytes::from_hex(bytes).context("fixture bytes")?;
            record.flow = if index == 3 { "return" } else { "next" }.into();
            record.successors = if index == 3 {
                crate::analysis::Successors::new()
            } else {
                smallvec::smallvec![record.address + 4]
            };
            instructions.push(record);
        }
        folded.instruction_count += instructions.len() - folded.blocks[0].instructions.len();
        folded.blocks[0].instructions = instructions;
        for graph in [
            go_recovery::tests::fixture(),
            crate::decompile::macho_cleanup::tests::fixture(),
            folded,
        ] {
            let root = TestStore::new()?;
            let owner = graph.entry;
            let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
            let output = pipeline::run(&graph, &pipeline::Context::current());
            assert!(output.go_recovery.is_some() || output.macho_cleanup.is_some());
            let saved = save_output_for_sweep(
                &root.0,
                BINARY_ID,
                &graph_id,
                &output,
                Some(&CalleeLog::default()),
            )?;
            let (_, manifest) = read_manifest(&root.0, BINARY_ID, owner, &saved.artifact_id)?;
            // Today's profile reads callee signatures from `Current` graphs
            // (bit 51), whose sweep packs record no IR (storage layout
            // v140); any recorded IR is derived.
            match &manifest.ir {
                Some(ir) => assert!(ir.derived),
                None => assert!(!records_ir(manifest.semantic_profile)),
            }
            // The recorded profile carries the layers 0.2.2 added (explicit
            // operands, called starts and entry-spill types: twin bits 46
            // to 48), and the ordinary documents are derived under every
            // one of them.
            let recorded =
                profile::profile(manifest.semantic_profile).context("the recorded profile")?;
            let ordinary = profile::ordinary_with_layers(recorded);
            assert_ne!(ordinary.id, recorded.id);
            // Every twin offset of the recorded profile (bits 12 and up of
            // its id), a layer added later included.
            let offsets = recorded.id & !0xfff;
            assert_eq!(
                ordinary.id & offsets,
                offsets,
                "{:#x} derives under {:#x}",
                recorded.id,
                ordinary.id
            );
            for selected in [recorded, ordinary] {
                assert!(
                    selected.has_explicit_operands()
                        && selected.has_called_starts()
                        && selected.has_entry_spill_types(),
                    "{:#x}",
                    selected.id
                );
            }
            let documents = [
                SemanticDocument::Ir,
                SemanticDocument::Ssa,
                SemanticDocument::Hir,
            ];
            for document in documents.into_iter().filter(|document| {
                !matches!(document, SemanticDocument::Hir) || manifest.hir.is_some()
            }) {
                let mut offset = 0;
                loop {
                    let page = read_semantic_document_page(
                        &root.0,
                        BINARY_ID,
                        owner,
                        &saved.artifact_id,
                        document,
                        offset,
                        MAX_SEMANTIC_PAGE_BYTES,
                    )
                    .with_context(|| format!("{document:?} of {owner:#x}"))?;
                    match page.next_offset {
                        Some(next) => offset = next,
                        None => break,
                    }
                }
            }
        }
        Ok(())
    }

    /// One graph and one signature, but two distinct semantic pins. Read
    /// both after the newer answer has been saved, including their pages
    /// with no header and their unmodified evidence lines.
    #[test]
    fn aapcs32_parameter_names_follow_the_decompilation_pin() -> Result<()> {
        use crate::annotations::{self, Edit, Source, WriteOptions, present::finish_with};
        use crate::decompile::pipeline;
        use crate::types::{builtin::Platform, c, model::Abi, store as types};
        use serde_json::json;

        // GCC's Thumb mul_add is an MLA and BX LR. Its raw text is
        // identical across the two profiles in the absence of callees.
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/arm32_gcc/m4-hard-O2.elf");
        let image = crate::image::Image::open(&path)?;
        let entry = 0x8000030;
        let graph = crate::analysis::analyze_function_with_profile(
            &image,
            entry,
            crate::analysis::Limits {
                max_instructions: 32,
                max_blocks: 8,
            },
            crate::analysis::AnalysisProfile::Current,
            Some(crate::arm32::ArmMode::Thumb),
        )?;
        let root = TestStore::new()?;
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let before = profile::before_arm32_call_arguments();
        let after = profile::with_arm32_call_arguments(before);
        let old = pipeline::run(&graph, &pipeline::Context::for_profile(before));
        let new = pipeline::run(&graph, &pipeline::Context::for_profile(after));
        assert_eq!(
            old.profile.id ^ new.profile.id,
            profile::ARM32_CALL_ARGUMENTS_PROFILE_OFFSET
        );
        assert_eq!(old.decompilation.text(), new.decompilation.text());
        let previous = save_output_for_sweep(
            &root.0,
            BINARY_ID,
            &graph_id,
            &old,
            Some(&CalleeLog::default()),
        )?;
        let current = save_output(&root.0, BINARY_ID, &graph_id, &new)?;
        assert_ne!(previous.artifact_id, current.artifact_id);

        let abi = Abi::AAPCS32;
        let proto = "uint32_t combine(uint32_t x, uint32_t y, uint32_t z)";
        let (name, sig) = c::parse_prototype(proto, &abi, &c::NoTypes).unwrap();
        let edits = [
            Edit::set(
                types::CONFIG,
                types::CONFIG_KEY,
                types::config_value(&abi, Platform::Posix, "elf", "arm"),
            ),
            Edit::set(
                types::SIGNATURE,
                annotations::address_key(entry),
                types::signature_to_json(Some(&name), &sig, types::DECLARED),
            ),
        ];
        let options = WriteOptions {
            by: Source::Agent,
            author: None,
            expected_revision: None,
        };
        let saved = annotations::apply(&root.0, BINARY_ID, &edits, &options)?;
        assert!(
            matches!(saved, annotations::Applied::Applied { .. }),
            "{saved:?}"
        );
        let raw = &new.decompilation.lines;
        let header = raw
            .iter()
            .position(|line| line.text.contains("sub_8000030("))
            .context("mul_add header")?;
        let body = raw
            .iter()
            .position(|line| line.text.trim() == "return arm_r1 * arm_r0 + arm_r2;")
            .context("mul_add expression")?;
        let page = |pin: &SavedDecompilation,
                    offset: usize,
                    count: usize,
                    typed: bool,
                    evidence: bool,
                    budget: Option<usize>| {
            let lines = &raw[offset..offset + count];
            let mut answer = json!({
                "binary_id": BINARY_ID, "address": annotations::address_key(entry),
                "decompilation": pin, "offset": offset, "lines_returned": count,
                "complete_text": count == raw.len(),
            });
            if evidence {
                answer["lines"] = json!(lines);
            } else {
                answer["pseudocode"] = json!(
                    lines
                        .iter()
                        .map(|line| format!("{}\n", line.text))
                        .collect::<String>()
                );
            }
            finish_with(&root.0, BINARY_ID, answer, budget, typed, |value| value)
        };
        for (pin, modern) in [(&previous, false), (&current, true), (&previous, false)] {
            let mut expected: Vec<_> = raw.iter().map(|line| line.text.clone()).collect();
            if modern {
                for line in &mut expected {
                    *line = line
                        .replace("sub_8000030", "combine")
                        .replace("arm_r0", "x")
                        .replace("arm_r1", "y")
                        .replace("arm_r2", "z");
                }
            } else {
                // Historical behavior replaced only the header, leaving
                // its body with the original register spellings.
                expected[header] = format!("{proto} {{");
            }
            let single = page(pin, body, 1, true, false, None);
            assert_eq!(single["pseudocode"], format!("{}\n", expected[body]));
            let whole = page(pin, 0, raw.len(), true, false, None);
            assert_eq!(whole["pseudocode"], format!("{}\n", expected.join("\n")));
            let plain = page(pin, 0, raw.len(), false, false, None);
            let stored: String = raw.iter().map(|line| format!("{}\n", line.text)).collect();
            assert_eq!(plain["pseudocode"], stored);
            let evidence = page(pin, body, 1, true, true, None);
            assert_eq!(evidence["lines"][0]["text"], raw[body].text);
            if modern {
                assert_eq!(evidence["lines"][0]["annotated_text"], expected[body]);
            } else {
                assert!(evidence["lines"][0]["annotated_text"].is_null());
            }
            let short = page(pin, 0, raw.len(), true, false, Some(1));
            assert_eq!(short["pseudocode"], format!("{}\n", expected[0]));
            assert_eq!(short["next_offset"], 1);
        }
        let rename = Edit::set(
            annotations::VARIABLE_NAME,
            annotations::variable_key(entry, "arm_r0"),
            json!({"name": "chosen", "pin": current.artifact_id}),
        );
        let applied = annotations::apply(&root.0, BINARY_ID, &[rename], &options)?;
        assert!(
            matches!(applied, annotations::Applied::Applied { .. }),
            "{applied:?}"
        );
        let chosen = page(&current, 0, raw.len(), true, false, None);
        let text = chosen["pseudocode"].as_str().context("typed answer")?;
        assert!(text.contains("return y * chosen + z;"), "{text}");
        assert_eq!(text.matches("chosen").count(), 2);
        let stale = page(&previous, body, 1, true, false, None);
        assert_eq!(stale["pseudocode"], format!("{}\n", raw[body].text));
        // The post-write signature check must use this pin too. An older
        // answer shows the declared void result despite the returned value.
        let (_, mismatch) = c::parse_prototype(
            "void combine(uint32_t x, uint32_t y, uint32_t z)",
            &abi,
            &c::NoTypes,
        )
        .unwrap();
        let change = Edit::set(
            types::SIGNATURE,
            annotations::address_key(entry),
            types::signature_to_json(Some(&name), &mismatch, types::DECLARED),
        );
        let changed = annotations::apply(&root.0, BINARY_ID, &[change], &options)?;
        assert!(
            matches!(changed, annotations::Applied::Applied { .. }),
            "{changed:?}"
        );
        let set = annotations::load(&root.0, BINARY_ID)?;
        let open = || -> Result<(PathBuf, crate::lookup::OpenedImage)> {
            panic!("a display check opened the image")
        };
        let session = crate::onecall::Session::new(&root.0, BINARY_ID, &open);
        for (pin, shown) in [(&previous, true), (&current, false)] {
            let (actual, reason) = crate::types::tools::signature_shown(
                &set,
                &session,
                entry,
                &pin.artifact_id,
                raw,
                true,
                crate::types::tools::Budgets::cli(),
            );
            assert_eq!(actual, shown, "{reason}");
            if !shown {
                assert!(reason.contains("AAPCS32"), "{reason}");
            }
        }
        let missing = "d".repeat(64);
        for id in [missing.as_str(), "invalid"] {
            let unconfirmed =
                crate::types::present::PinnedTypes::stored(&root.0, BINARY_ID, &set, entry, id);
            let reason = unconfirmed
                .err()
                .context("a missing pin was treated as verified")?;
            let (shown, message) = crate::types::tools::signature_shown(
                &set,
                &session,
                entry,
                id,
                raw,
                true,
                crate::types::tools::Budgets::cli(),
            );
            assert!(!shown);
            assert_eq!(message, reason);
            // The unpinned public API still uses its historical behavior.
            let old =
                crate::types::present::apply(&set, BINARY_ID, entry, id, raw, &[], true).unwrap();
            assert_eq!(
                old.edits[header][0].text,
                "void combine(uint32_t x, uint32_t y, uint32_t z)"
            );
            assert!(old.edits[body].is_empty());
        }
        Ok(())
    }

    /// The session kept the verified lines, but the pack becomes unavailable
    /// before the read-time layer can check the profile. A retry must not
    /// reuse either set of typed edits or the failed answer.
    #[test]
    fn aapcs32_a_failed_profile_read_is_partial_and_retried() -> Result<()> {
        use crate::annotations::{self, Edit, Source, WriteOptions, present::finish_in};
        use crate::onecall::{self, DecompileOptions, Session, Subject};
        use crate::types::{builtin::Platform, c, model::Abi, store as types};
        use std::sync::atomic::AtomicBool;

        let root = TestStore::new()?;
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/arm32_gcc/m4-hard-O2.elf");
        let binary = crate::store::snapshot_input(&path, &root.0, 1 << 20)?.binary_id;
        let open = || {
            Ok((
                crate::store::open_snapshot(&root.0, &binary)?,
                crate::lookup::open_image_in_store(&root.0, &binary)?,
            ))
        };
        let unchecked = AtomicBool::new(false);
        let mut session = Session::new(&root.0, &binary, &open);
        session.unchecked_index = Some(&unchecked);
        let entry = 0x8000030;
        let answer = onecall::decompile(
            &session,
            &Subject::Address(entry),
            DecompileOptions::default(),
        )?;
        let pin = answer["decompilation"]["artifact_id"]
            .as_str()
            .context("decompilation pin")?;
        let count = answer["lines_returned"]
            .as_u64()
            .context("returned lines")? as usize;
        let kept = session
            .returned_lines(entry, pin, 0, count)
            .context("retained lines")?;
        let abi = Abi::AAPCS32;
        let (name, sig) = c::parse_prototype(
            "void combine(uint32_t x, uint32_t y, uint32_t z)",
            &abi,
            &c::NoTypes,
        )
        .unwrap();
        let edits = [
            Edit::set(
                types::CONFIG,
                types::CONFIG_KEY,
                types::config_value(&abi, Platform::Posix, "elf", "arm"),
            ),
            Edit::set(
                types::SIGNATURE,
                annotations::address_key(entry),
                types::signature_to_json(Some(&name), &sig, types::DECLARED),
            ),
        ];
        let options = WriteOptions {
            by: Source::Agent,
            author: None,
            expected_revision: None,
        };
        let saved = annotations::apply(&root.0, &binary, &edits, &options)?;
        assert!(
            matches!(saved, annotations::Applied::Applied { .. }),
            "{saved:?}"
        );
        let display = || finish_in(&session, answer.clone(), None, true, |value| value);
        unchecked.store(false, Ordering::Relaxed);
        let verified = display();
        assert!(
            verified["pseudocode"]
                .as_str()
                .is_some_and(|text| text.contains("return y * x + z;")),
            "{verified}"
        );
        assert!(verified["types"]["signature"]["header_partial"].is_string());
        assert!(!unchecked.load(Ordering::Relaxed));
        let directory = function_dir(&root.0, &binary, entry)?;
        let pack = pack_path(&directory, pin);
        let absent = pack.with_extension("absent");
        fs::rename(&pack, &absent)?;
        for _ in 0..2 {
            let failed = display();
            assert_eq!(failed["status"], "partial", "{failed}");
            assert_eq!(failed["types"]["status"], "unavailable");
            assert_eq!(failed["types"]["applied"], false);
            assert_eq!(failed["types"]["substitution_count"], 0);
            assert_eq!(failed["types"]["signature"]["header_rewritten"], false);
            assert_eq!(failed["pseudocode"], answer["pseudocode"]);
            assert!(failed["partial_reasons"].as_array().is_some_and(|reasons| {
                reasons.iter().any(|reason| {
                    reason
                        .as_str()
                        .is_some_and(|s| s.contains("profile could not be verified"))
                })
            }));
            assert!(unchecked.swap(false, Ordering::Relaxed));
            assert!(
                session
                    .returned_lines(entry, pin, 0, kept.lines.len())
                    .is_some()
            );
        }
        fs::rename(&absent, &pack)?;
        assert_eq!(display(), verified);
        assert!(!unchecked.load(Ordering::Relaxed));

        // A readable file under the wrong digest is a verification error,
        // not evidence for the historical profile.
        let wrong = "e".repeat(64);
        fs::copy(&pack, pack_path(&directory, &wrong))?;
        let mut mismatch = answer.clone();
        mismatch["decompilation"]["artifact_id"] = serde_json::json!(wrong);
        let failed = finish_in(&session, mismatch, None, true, |value| value);
        assert_eq!(failed["types"]["status"], "unavailable");
        assert_eq!(failed["pseudocode"], answer["pseudocode"]);
        assert!(unchecked.swap(false, Ordering::Relaxed));
        assert_eq!(display(), verified);
        assert!(!unchecked.load(Ordering::Relaxed));
        Ok(())
    }

    #[test]
    fn dit_profile_supersedes_an_opaque_cache_and_reopens_both_pins() -> Result<()> {
        use crate::decompile::pipeline;

        let root = TestStore::new()?;
        let mut graph = go_recovery::tests::fixture();
        let entry = graph.entry;
        graph.exception_cleanup = None;
        graph.status = AnalysisStatus::Complete;
        graph.instruction_count = 2;
        let mut return_instruction = graph.blocks[0].instructions.pop().unwrap();
        return_instruction.address = entry + 4;
        graph.blocks[0].instructions = vec![
            crate::analysis::InstructionRecord {
                address: entry,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex("a0423bd5").unwrap(),
                text: "mrs x0, dit".to_owned(),
                flow: "next".into(),
                successors: smallvec::smallvec![entry + 4],
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            },
            return_instruction,
        ];
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let old = pipeline::run(&graph, &pipeline::Context::for_profile(profile::native()));
        assert_eq!(old.ir.opaque_count, 1);
        let previous = save_output(&root.0, BINARY_ID, &graph_id, &old)?;
        let lookup = || pipeline::cached_current_for_pin(&root.0, BINARY_ID, entry, &graph_id);
        assert!(lookup()?.is_none());

        let new = pipeline::run(&graph, &pipeline::Context::current());
        assert_eq!(
            profile::base_profile_id(new.profile.id),
            profile::SYSTEM_FLOAT_VALUES_PROFILE
        );
        assert!(new.profile.has_call_site_evidence());
        assert_eq!(new.ir.opaque_count, 0);
        assert!(new.decompilation.text().contains("dit"));
        let log = CalleeLog::default();
        let saved = save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &new, Some(&log))?;
        assert_ne!(previous.artifact_id, saved.artifact_id);
        assert_eq!(lookup()?.unwrap().artifact_id, saved.artifact_id);
        for (artifact, expected) in [(&previous, &old.ir), (&saved, &new.ir)] {
            let page = read_semantic_document_page(
                &root.0,
                BINARY_ID,
                entry,
                &artifact.artifact_id,
                SemanticDocument::Ir,
                0,
                MAX_SEMANTIC_PAGE_BYTES,
            )?;
            assert_eq!(page.schema_version, u128::from(expected.schema_version));
            assert!(page.next_offset.is_none());
            assert_eq!(
                STANDARD.decode(page.data_base64)?,
                serde_json::to_vec(expected)?
            );
        }
        Ok(())
    }

    #[test]
    fn leavew_profile_supersedes_the_previous_cache_and_reopens_both_pins() -> Result<()> {
        use crate::decompile::pipeline;

        let root = TestStore::new()?;
        let mut graph = go_recovery::tests::fixture();
        let entry = graph.entry;
        graph.architecture = "x86_64".into();
        graph.format = "elf".into();
        graph.exception_cleanup = None;
        graph.status = AnalysisStatus::Complete;
        graph.instruction_count = 2;
        graph.blocks.truncate(1);
        graph.call_targets.clear();
        graph.warnings.clear();
        let first = graph.blocks.first_mut().context("fixture has no entry")?;
        first.successors.clear();
        let record = |address, bytes: &[u8], text: &str, flow: &'static str| {
            crate::analysis::InstructionRecord {
                address,
                size: bytes.len() as u32,
                bytes: crate::analysis::RecordBytes::new(bytes),
                text: text.to_owned(),
                flow: flow.into(),
                successors: smallvec::SmallVec::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            }
        };
        first.instructions = vec![
            record(entry, &[0x66, 0xc9], "leavew", "next"),
            record(entry + 2, &[0xc3], "ret", "return"),
        ];
        first.instructions[0].successors.push(entry + 2);
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let before = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_leavew()),
        );
        assert_eq!(before.ir.opaque_count, 1);
        let lookup = || pipeline::cached_current_for_pin(&root.0, BINARY_ID, entry, &graph_id);
        let log = CalleeLog::default();
        let previous = save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &before, Some(&log))?;
        assert!(lookup()?.is_none());
        let leavew = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_x64_call_evidence()),
        );
        assert_eq!(leavew.profile.id ^ before.profile.id, 1 << 53);
        let intermediate =
            save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &leavew, Some(&log))?;
        assert!(lookup()?.is_none());
        let evidence = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_code_addresses()),
        );
        assert_eq!(evidence.profile.id ^ leavew.profile.id, 1 << 76);
        let old = save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &evidence, Some(&log))?;
        assert!(lookup()?.is_none());
        let replay = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_frame_types()),
        );
        assert_eq!(
            replay.profile.id ^ evidence.profile.id,
            (1 << 77) | (1 << 78) | (1 << 79)
        );
        let expressions =
            save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &replay, Some(&log))?;
        assert!(lookup()?.is_none());
        let frames = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_spill_pointers()),
        );
        assert_eq!(frames.profile.id ^ replay.profile.id, 1 << 80);
        let declared = save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &frames, Some(&log))?;
        assert!(lookup()?.is_none());
        let pointers = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_frame_index_aliases()),
        );
        assert_eq!(pointers.profile.id ^ frames.profile.id, 1 << 81);
        let spilled = save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &pointers, Some(&log))?;
        assert!(lookup()?.is_none());
        let after = pipeline::run(&graph, &pipeline::Context::current());
        assert!(after.profile.has_leavew());
        let prior = profile::for_graph(profile::before_ssa_provenance(), &graph);
        let status = profile::for_graph(profile::before_individual_frame_declarations(), &graph);
        assert_eq!(status.id ^ prior.id, 1 << 105);
        // Bits 93, 94, 96, 98 and 106 to 108 all select an ELF x86-64 graph.
        assert_eq!(
            after.profile.id ^ status.id,
            (1 << 93) | (1 << 94) | (1 << 96) | (1 << 98) | (1 << 106) | (1 << 107) | (1 << 108)
        );
        // Bits 90 to 92, the tail jump bits, the unwind-owners bit and
        // the argument layers stand over the pointer layer.
        assert_eq!(
            prior.id ^ frames.profile.id,
            (1 << 81)
                | (7 << 90)
                | (7 << 100)
                | (1 << 110)
                | (1 << 113)
                | (1 << 115)
                | (3 << 120)
                | profile::X64_LOCAL_TYPE_OFFSETS
                | profile::CALL_POINTERS_PROFILE_OFFSET
        );
        assert_eq!(
            prior.id ^ pointers.profile.id,
            (7 << 90)
                | (7 << 100)
                | (1 << 110)
                | (1 << 113)
                | (1 << 115)
                | (3 << 120)
                | profile::X64_LOCAL_TYPE_OFFSETS
                | profile::CALL_POINTERS_PROFILE_OFFSET
        );
        let reach = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_repeated_tail_jumps()),
        );
        assert_eq!(reach.profile.id ^ pointers.profile.id, 7 << 90);
        let tails = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_unwind_owners()),
        );
        assert_eq!(tails.profile.id ^ reach.profile.id, 7 << 100);
        let owners = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_frame_cursors()),
        );
        assert_eq!(owners.profile.id ^ tails.profile.id, 1 << 110);
        let arguments = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_call_pointers()),
        );
        assert_eq!(
            arguments.profile.id ^ owners.profile.id,
            (3 << 120) | profile::X64_LOCAL_TYPE_OFFSETS
        );
        assert_eq!(
            prior.id ^ arguments.profile.id,
            (1 << 113) | (1 << 115) | profile::CALL_POINTERS_PROFILE_OFFSET
        );
        let saved_tails = save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &tails, Some(&log))?;
        let saved_owners =
            save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &owners, Some(&log))?;
        let saved_arguments =
            save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &arguments, Some(&log))?;
        assert!(lookup()?.is_none());
        for prior in [
            &evidence, &replay, &frames, &pointers, &reach, &tails, &owners, &arguments,
        ] {
            assert_eq!(prior.decompilation.status, leavew.decompilation.status);
            assert_eq!(prior.decompilation.text(), leavew.decompilation.text());
        }
        assert_eq!(after.decompilation.status, leavew.decompilation.status);
        assert_eq!(after.decompilation.text(), leavew.decompilation.text());
        assert_eq!(after.ir.schema_version, before.ir.schema_version);
        assert_eq!(after.ir.opaque_count, 0);
        assert_ne!(before.decompilation.text(), after.decompilation.text());
        let current = save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &after, Some(&log))?;
        assert_ne!(current.artifact_id, previous.artifact_id);
        assert_eq!(
            lookup()?.context("current pinned cache entry")?.artifact_id,
            current.artifact_id
        );
        for (saved, expected) in [
            (&previous, &before),
            (&intermediate, &leavew),
            (&old, &evidence),
            (&expressions, &replay),
            (&declared, &frames),
            (&spilled, &pointers),
            (&saved_tails, &tails),
            (&saved_owners, &owners),
            (&saved_arguments, &arguments),
            (&current, &after),
        ] {
            assert_eq!(
                stored_semantic_profile(&root.0, BINARY_ID, entry, &saved.artifact_id)?,
                expected.profile.id,
            );
            let read = |document| {
                read_semantic_document_page(
                    &root.0,
                    BINARY_ID,
                    entry,
                    &saved.artifact_id,
                    document,
                    0,
                    MAX_SEMANTIC_PAGE_BYTES,
                )
            };
            let ir = read(SemanticDocument::Ir)?;
            assert_eq!(ir.schema_version, u128::from(expected.ir.schema_version));
            assert!(ir.next_offset.is_none());
            assert_eq!(
                STANDARD.decode(ir.data_base64)?,
                serde_json::to_vec(&expected.ir)?
            );
            assert!(!read(SemanticDocument::Ssa)?.data_base64.is_empty());
            let hir = read(SemanticDocument::Hir);
            if let Some(expected_hir) = &expected.hir {
                assert_eq!(
                    STANDARD.decode(hir?.data_base64)?,
                    serde_json::to_vec(expected_hir)?,
                );
            } else {
                assert!(format!("{:#}", hir.unwrap_err()).contains("has no HIR document"));
            }
        }
        Ok(())
    }

    /// Bit 110 asks the callee source one more question: which function's
    /// direct jumps enter an unwind part. The recorded answer differs from
    /// the one the profile before records for the same part, and a replay
    /// reads whatever its log holds. A log is therefore replayed only
    /// under the profile that recorded it: the two profiles have their own
    /// callee source digest, cache name and artifact, and neither is found
    /// for the other.
    #[test]
    fn an_unwind_owner_log_is_replayed_only_under_the_profile_that_recorded_it() -> Result<()> {
        use crate::decompile::callees::source_digest_for_profile;
        use crate::decompile::pipeline;
        use crate::decompile::unwind_parts::{PAD_LIMITS, owner_tests};

        let before = profile::before_unwind_owners();
        // Bit 108 asks the callee source a question of its own.
        let now = profile::before_caller_structs();
        assert_eq!(profile::before_loop_counter_names().id ^ now.id, 1 << 108);
        // Bits 93, 94, 97 and 99 ask the callee source nothing; bits 95,
        // 96 and 98 each ask a question of their own.
        assert_eq!(
            profile::before_console().id ^ now.id,
            (1 << 93)
                | (1 << 94)
                | (1 << 95)
                | (1 << 96)
                | (1 << 97)
                | (1 << 98)
                | (1 << 99)
                | (1 << 108)
        );
        assert_eq!(
            source_digest_for_profile(profile::before_itanium_names().id),
            source_digest_for_profile(profile::before_arm32_apcs_frames().id)
        );
        assert_ne!(
            source_digest_for_profile(profile::current().id),
            source_digest_for_profile(now.id)
        );
        let previous = profile::before_call_pointers();
        let owners = profile::before_frame_cursors();
        assert_eq!(owners.id ^ before.id, 1 << 110);
        assert_eq!(
            previous.id ^ owners.id,
            (7 << 120) | profile::X64_LOCAL_TYPE_OFFSETS
        );
        assert_eq!(
            profile::before_elf_i386_stack_words().id ^ previous.id,
            (1 << 103) | (127 << 113) | profile::CALL_POINTERS_PROFILE_OFFSET
        );
        assert_eq!(
            profile::before_ssa_provenance().id ^ previous.id,
            (1 << 103) | (1 << 104) | (127 << 113) | profile::CALL_POINTERS_PROFILE_OFFSET
        );
        let prior = profile::before_ssa_provenance();
        let status = profile::before_individual_frame_declarations();
        assert_eq!(status.id ^ prior.id, 1 << 105);
        assert_eq!(now.id ^ status.id, (1 << 106) | (1 << 107));
        assert_eq!(
            source_digest_for_profile(now.id),
            source_digest_for_profile(status.id)
        );
        assert_eq!(
            source_digest_for_profile(now.id),
            source_digest_for_profile(prior.id)
        );
        assert_eq!(
            source_digest_for_profile(owners.id),
            source_digest_for_profile(previous.id)
        );
        assert_ne!(
            source_digest_for_profile(previous.id),
            source_digest_for_profile(now.id)
        );
        assert_ne!(
            source_digest_for_profile(previous.id),
            source_digest_for_profile(before.id)
        );
        assert_ne!(
            source_digest_for_profile(now.id),
            source_digest_for_profile(before.id)
        );
        // Every earlier layer keeps the digest it had without the bit. The
        // layer an ELF x86-64 graph has below bit 110 is the spill-pointer
        // one (bits 82 to 87 are ARM's, and bit 85 has a digest of its own).
        let pointers = profile::before_float_compare_operands();
        assert_eq!(
            source_digest_for_profile(profile::before_spill_pointers().id),
            source_digest_for_profile(pointers.id)
        );
        assert_ne!(
            source_digest_for_profile(profile::with_unwind_owners(pointers).id),
            source_digest_for_profile(pointers.id)
        );

        let (_scratch, image) = owner_tests::open();
        let rows = owner_tests::rows(&image);
        let part = owner_tests::P1;
        let graph = crate::analysis::analyze_function(&image, part, PAD_LIMITS)?;
        let record = |profile: &'static SemanticProfile| {
            let recording = Recording::new(&rows);
            let output =
                pipeline::run_with(&graph, &pipeline::Context::for_profile(profile), &recording);
            (output, recording.into_log())
        };
        let (earlier, earlier_log) = record(before);
        let (current, current_log) = record(now);
        let (before_status, prior_log) = record(prior);
        let (status_output, status_log) = record(status);
        assert_eq!(
            before_status.profile.id ^ status_output.profile.id,
            1 << 105
        );
        assert_eq!(
            status_output.profile.id ^ current.profile.id,
            (1 << 106) | (1 << 107)
        );
        assert_eq!(status_log, current_log);
        assert_eq!(
            status_output.decompilation.text(),
            current.decompilation.text()
        );
        assert_eq!(prior_log, current_log);
        assert_eq!(
            before_status.decompilation.text(),
            current.decompilation.text()
        );
        let (arguments, arguments_log) = record(previous);
        let (with_owners, owners_log) = record(owners);
        assert_eq!(earlier.profile.id ^ with_owners.profile.id, 1 << 110);
        assert_eq!(
            with_owners.profile.id ^ arguments.profile.id,
            (3 << 120) | profile::X64_LOCAL_TYPE_OFFSETS
        );
        assert_eq!(
            arguments.profile.id ^ before_status.profile.id,
            (1 << 113) | (1 << 115) | profile::CALL_POINTERS_PROFILE_OFFSET
        );
        assert_eq!(
            with_owners.decompilation.text(),
            current.decompilation.text()
        );
        assert_eq!(owners_log, arguments_log);
        assert_eq!(owners_log, current_log);
        let text = |output: &pipeline::Output| output.decompilation.text();
        assert_eq!(text(&arguments), text(&current));
        assert_ne!(text(&earlier), text(&current));
        // The two logs hold different answers for the part's row.
        assert_ne!(earlier_log, current_log);
        assert_ne!(earlier_log, arguments_log);
        // Each log replays its own run.
        let replay = |profile: &'static SemanticProfile, log: &CalleeLog| {
            pipeline::run_with(&graph, &pipeline::Context::for_profile(profile), log)
        };
        assert_eq!(text(&replay(before, &earlier_log)), text(&earlier));
        assert_eq!(text(&replay(previous, &arguments_log)), text(&arguments));
        assert_eq!(text(&replay(now, &current_log)), text(&current));
        // The earlier log does not hold the answer the bit asks for: a
        // replay of it under the bit would not give the bit's text.
        assert_ne!(text(&replay(now, &earlier_log)), text(&current));
        assert_ne!(text(&replay(previous, &earlier_log)), text(&arguments));

        // The profiles selected for this graph, which the artifacts name.
        let (before, previous, now) = (earlier.profile, arguments.profile, current.profile);
        let root = TestStore::new()?;
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let lookup = |profile: &'static SemanticProfile| {
            cached_decompilation_for_profile(&root.0, BINARY_ID, part, &graph_id, profile)
        };
        let directory = function_dir(&root.0, BINARY_ID, part)?;
        assert_ne!(
            cache_path(&directory, &graph_id, before),
            cache_path(&directory, &graph_id, now)
        );
        // Only the earlier artifact is stored: nothing answers the bit.
        let old =
            save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &earlier, Some(&earlier_log))?;
        assert!(lookup(now)?.is_none());
        assert!(pipeline::cached_current_for_pin(&root.0, BINARY_ID, part, &graph_id)?.is_none());
        assert_eq!(
            lookup(before)?.context("the earlier artifact")?.artifact_id,
            old.artifact_id
        );
        let prior = save_output_for_sweep(
            &root.0,
            BINARY_ID,
            &graph_id,
            &arguments,
            Some(&arguments_log),
        )?;
        assert!(lookup(now)?.is_none());
        assert!(pipeline::cached_current_for_pin(&root.0, BINARY_ID, part, &graph_id)?.is_none());
        // With all three stored, each profile finds its own.
        let new =
            save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &current, Some(&current_log))?;
        assert_ne!(new.artifact_id, old.artifact_id);
        assert_ne!(new.artifact_id, prior.artifact_id);
        assert_eq!(
            lookup(previous)?
                .context("the previous artifact")?
                .artifact_id,
            prior.artifact_id
        );
        assert_eq!(
            lookup(before)?.context("the earlier artifact")?.artifact_id,
            old.artifact_id
        );
        assert_eq!(
            lookup(now)?.context("the current artifact")?.artifact_id,
            new.artifact_id
        );
        for (saved, output) in [(&old, &earlier), (&prior, &arguments), (&new, &current)] {
            assert_eq!(
                stored_semantic_profile(&root.0, BINARY_ID, part, &saved.artifact_id)?,
                output.profile.id
            );
            // The derived document replays the artifact's own log under
            // the artifact's own profile and checks the recorded digest.
            let ir = read_semantic_document_page(
                &root.0,
                BINARY_ID,
                part,
                &saved.artifact_id,
                SemanticDocument::Ir,
                0,
                MAX_SEMANTIC_PAGE_BYTES,
            )?;
            assert_eq!(
                STANDARD.decode(ir.data_base64)?,
                serde_json::to_vec(&output.ir)?
            );
        }
        // An artifact relabelled with the other profile's id is refused:
        // its recorded callee source digest is not that profile's.
        for (saved, other) in [
            (&old, now),
            (&new, before),
            (&prior, now),
            (&new, previous),
            (&old, previous),
            (&prior, before),
        ] {
            let (_, manifest) = read_manifest(&root.0, BINARY_ID, part, &saved.artifact_id)?;
            let mut manifest: Manifest = serde_json::from_slice(&serde_json::to_vec(&*manifest)?)?;
            assert!(!manifest.matches_profile(other));
            manifest.semantic_profile = other.id;
            assert!(!manifest.matches_profile(other));
        }
        Ok(())
    }

    #[test]
    fn fileset_ldg_overlay_cache_never_matches_the_prior_manifest() -> Result<()> {
        use crate::decompile::pipeline;
        let root = TestStore::new()?;
        let graph = crate::ir::arm64e_x1_tests::graph(0xd960_0129, ENTRY, "next");
        let prior = profile::with_aarch64_call_arguments(profile::with_arm64e_x1(
            profile::aarch64_system_dispatch(),
        ));
        let request = profile::with_aarch64_ldg(prior);
        let previous = pipeline::run(&graph, &pipeline::Context::for_profile(prior));
        let trial = pipeline::run(&graph, &pipeline::Context::for_profile(request));
        let (old, new) = (previous.profile, trial.profile);
        assert!(profile::fileset_ldg_overlay(new.id));
        assert_eq!(new.id ^ old.id, 1 << 109);
        let before = save_output(&root.0, BINARY_ID, GRAPH_ID, &previous)?;
        let after = save_output(&root.0, BINARY_ID, GRAPH_ID, &trial)?;
        assert_ne!(before.artifact_id, after.artifact_id);
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        for (selected, other, saved) in [(old, new, &before), (new, old, &after)] {
            let (_, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
            assert!(manifest.matches_profile(selected));
            assert!(!manifest.matches_profile(other));
            let name = cache_path(&directory, GRAPH_ID, selected);
            let component = format!("-{}-{}-", selected.id, selected.document_ir_schema());
            assert!(name.to_string_lossy().contains(&component));
            let cached =
                cached_decompilation_for_profile(&root.0, BINARY_ID, ENTRY, GRAPH_ID, selected)?
                    .context("missing pinned schema")?;
            assert_eq!(cached.artifact_id, saved.artifact_id);
        }
        let (_, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &before.artifact_id)?;
        let mut stale: Manifest = serde_json::from_slice(&serde_json::to_vec(&*manifest)?)?;
        stale.semantic_profile = new.id;
        assert!(!stale.matches_profile(new));
        let bytes = serde_json::to_vec(&stale)?;
        let hash = format!("{:x}", Sha256::digest(&bytes));
        assert!(decode_manifest(&bytes, &hash, BINARY_ID, ENTRY).is_err());
        Ok(())
    }

    fn check_relabelled_ldg_document(sweep: bool) -> Result<()> {
        use crate::decompile::pipeline;
        use crate::ir::arm64e_x1_tests::graph;

        let root = TestStore::new()?;
        let mut body = graph(0xd960_0129, ENTRY, "next");
        let mut ret = graph(0xd65f_03c0, ENTRY + 4, "return");
        ret.blocks[0].instructions[0].successors.clear();
        body.blocks[0]
            .instructions
            .extend(ret.blocks.remove(0).instructions);
        body.instruction_count += 1;
        let pin = crate::store::save_function(&root.0, BINARY_ID, &body)?.artifact_id;
        let prior = profile::with_aarch64_call_arguments(profile::with_arm64e_x1(
            profile::aarch64_system_dispatch(),
        ));
        let run = |p| pipeline::run(&body, &pipeline::Context::for_profile(p));
        let valid = run(profile::with_aarch64_ldg(prior));
        assert!(profile::fileset_ldg_overlay(valid.profile.id));
        assert!(crate::ir::aarch64_ldg_partial(
            &valid.ir.blocks[0].instructions[0]
        ));

        // The same graph under row 83 has an IR 60 header but no tag effect.
        let mut ordinary = run(profile::with_aarch64_call_arguments(
            profile::system_float_values(),
        ));
        assert_eq!(ordinary.ir.schema_version, valid.ir.schema_version);
        assert_eq!(ordinary.profile.ssa_schema, valid.profile.ssa_schema);
        assert_eq!(
            ordinary.ir.blocks[0].instructions[0].status,
            crate::ir::LiftStatus::Opaque
        );
        ordinary.profile = valid.profile;
        let publish = |out: &pipeline::Output| {
            if sweep {
                save_output_for_sweep(&root.0, BINARY_ID, &pin, out, Some(&CalleeLog::default()))
            } else {
                save_output(&root.0, BINARY_ID, &pin, out)
            }
        };
        let hit =
            || cached_decompilation_for_profile(&root.0, BINARY_ID, ENTRY, &pin, valid.profile);
        let attempted = publish(&ordinary);
        let stale = hit()?;
        assert!(
            attempted.is_err() && stale.is_none(),
            "sweep={sweep}, published={}, cached={}",
            attempted.is_ok(),
            stale.is_some()
        );
        let saved = publish(&valid)?;
        assert_eq!(hit()?.unwrap().artifact_id, saved.artifact_id);
        Ok(())
    }

    #[test]
    fn fileset_ldg_overlay_rejects_relabelled_direct_ir_60() -> Result<()> {
        check_relabelled_ldg_document(false)
    }

    #[test]
    fn fileset_ldg_overlay_rejects_relabelled_derived_ir_60() -> Result<()> {
        check_relabelled_ldg_document(true)
    }

    #[test]
    fn fileset_ldg_overlay_needs_a_log_only_for_derived_documents() -> Result<()> {
        use crate::decompile::pipeline;
        let root = TestStore::new()?;
        let graph = crate::ir::arm64e_x1_tests::graph(0xd960_0129, ENTRY, "next");
        let pin = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let old = profile::with_aarch64_call_arguments(profile::with_arm64e_x1(
            profile::aarch64_system_dispatch(),
        ));
        let current = profile::with_aarch64_ldg(old);
        let output = pipeline::run(&graph, &pipeline::Context::for_profile(current));
        let id = output.profile.id;
        assert!(profile::fileset_ldg_overlay(id));
        require_recorded_answers(old.id, true, false)?;
        require_recorded_answers(id, false, false)?;
        require_recorded_answers(id, true, true)?;
        let attempt = save_output_for_sweep(&root.0, BINARY_ID, &pin, &output, None);
        let cached =
            cached_decompilation_for_profile(&root.0, BINARY_ID, ENTRY, &pin, output.profile)?;
        assert!(
            attempt.is_err() && cached.is_none(),
            "no log, saved={}, cache hit={}",
            attempt.is_ok(),
            cached.is_some()
        );
        assert!(require_recorded_answers(id, true, false).is_err());
        let correct = save_output_for_sweep(
            &root.0,
            BINARY_ID,
            &pin,
            &output,
            Some(&CalleeLog::default()),
        )?;
        let (_, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &correct.artifact_id)?;
        assert!(manifest.callees.is_some());
        assert!(manifest.matches_profile(output.profile));
        Ok(())
    }

    #[test]
    fn fileset_ldg_overlay_refuses_mismatched_cache_lookup() -> Result<()> {
        use crate::decompile::pipeline;
        let root = TestStore::new()?;
        let graph = crate::ir::arm64e_x1_tests::graph(0xd960_0129, ENTRY, "next");
        let prior = profile::with_aarch64_call_arguments(profile::with_arm64e_x1(
            profile::aarch64_system_dispatch(),
        ));
        let request = profile::with_aarch64_ldg(prior);
        let previous = pipeline::run(&graph, &pipeline::Context::for_profile(prior));
        let trial = pipeline::run(&graph, &pipeline::Context::for_profile(request));
        let (old, new) = (previous.profile, trial.profile);
        assert!(profile::fileset_ldg_overlay(new.id));
        assert_eq!(new.id ^ old.id, 1 << 109);
        let before = save_output(&root.0, BINARY_ID, GRAPH_ID, &previous)?;
        let after = save_output(&root.0, BINARY_ID, GRAPH_ID, &trial)?;
        assert_ne!(before.artifact_id, after.artifact_id);
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        assert!(directory.is_dir());
        let mut forged = *new;
        forged.ir_schema = trial.ir.schema_version;
        assert_ne!(profile::profile(forged.id), Some(&forged));
        let hint = cache_path(&directory, GRAPH_ID, new);
        // Compare the actual hint before and after the rejected lookup.
        // Windows may use a hard link to the pack. Unix uses link text.
        let snapshot = || -> Result<_> {
            assert_eq!(
                read_cache_entry(&root.0, &hint)?.as_ref(),
                Some(&after.artifact_id)
            );
            let mut entries = Vec::new();
            for ext in ["ref", "link", "packref"] {
                let path = hint.with_extension(ext);
                let meta = match fs::symlink_metadata(&path) {
                    Ok(m) => m,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e.into()),
                };
                let (target, bytes) = if meta.file_type().is_symlink() {
                    assert_eq!(ext, "link");
                    (Some(fs::read_link(&path)?), Vec::new())
                } else {
                    assert!(meta.is_file() && ext != "link");
                    (None, fs::read(&path)?)
                };
                entries.push((ext, target, bytes));
            }
            assert_eq!(entries.len(), 1);
            Ok(entries)
        };
        let original = snapshot()?;
        assert!(
            cached_decompilation_for_profile(&root.0, BINARY_ID, ENTRY, GRAPH_ID, &forged,)?
                .is_none()
        );
        assert_eq!(snapshot()?, original);
        let genuine = cached_decompilation_for_profile(&root.0, BINARY_ID, ENTRY, GRAPH_ID, new)?;
        assert_eq!(genuine.unwrap().artifact_id, after.artifact_id);

        Ok(())
    }

    #[test]
    fn fileset_ldg_overlay_refuses_relabelled_batch_output() -> Result<()> {
        use crate::decompile::pipeline;
        let root = TestStore::new()?;
        let graph = crate::ir::arm64e_x1_tests::graph(0xd960_0129, ENTRY, "next");
        let prior = profile::with_aarch64_call_arguments(profile::with_arm64e_x1(
            profile::aarch64_system_dispatch(),
        ));
        let request = profile::with_aarch64_ldg(prior);
        let previous = pipeline::run(&graph, &pipeline::Context::for_profile(prior));
        let trial = pipeline::run(&graph, &pipeline::Context::for_profile(request));
        let (old, new) = (previous.profile, trial.profile);
        assert!(profile::fileset_ldg_overlay(new.id));
        assert_eq!(new.id ^ old.id, 1 << 109);
        let before = save_output(&root.0, BINARY_ID, GRAPH_ID, &previous)?;
        let after = save_output(&root.0, BINARY_ID, GRAPH_ID, &trial)?;
        assert_ne!(before.artifact_id, after.artifact_id);
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        assert!(directory.is_dir());
        let mut relabelled = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::with_aarch64_call_arguments(
                profile::system_float_values(),
            )),
        );
        assert_eq!(relabelled.ir.schema_version, trial.ir.schema_version);
        assert_eq!(
            relabelled.ir.blocks[0].instructions[0].status,
            crate::ir::LiftStatus::Opaque
        );
        relabelled.profile = new;
        assert!(
            stage_output_in_batch(
                &root.0,
                BINARY_ID,
                GRAPH_ID,
                &relabelled,
                Some(&CalleeLog::default()),
                false,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn native_profile_artifacts_round_trip_under_their_own_cache_name() -> Result<()> {
        use crate::decompile::provenance::Provenance;

        let root = TestStore::new()?;
        let output = native_output(None);
        assert!(output.fallback.is_none());
        assert_eq!(output.decompilation.status, DecompilationStatus::Complete);
        let saved = save_output(&root.0, BINARY_ID, GRAPH_ID, &output)?;
        assert_eq!(
            (
                saved.schema_version,
                saved.ir_schema_version,
                saved.ssa_schema_version
            ),
            (11, 36, 9)
        );
        // Indexed under profile 39, beside and apart from profile 35.
        let native = profile::native();
        let hit = cached_decompilation_for_profile(&root.0, BINARY_ID, ENTRY, GRAPH_ID, native)?
            .context("expected a native cache hit")?;
        assert_eq!(hit.artifact_id, saved.artifact_id);
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        assert_eq!(
            cache_path(&directory, GRAPH_ID, native)
                .file_name()
                .and_then(|name| name.to_str()),
            Some(
                format!(
                    "semantic-cache-1-{ANALYZER_VERSION}-39-36-9-11-{GRAPH_ID}-{}.ref",
                    &crate::decompile::callees::source_digest()["sha256:".len()..][..16]
                )
                .as_str()
            )
        );
        // The manifest names the callee name rules it was rendered under,
        // and a manifest under other rules does not match the profile.
        let (_, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
        assert_eq!(
            manifest
                .dependencies
                .as_ref()
                .and_then(|dependencies| dependencies.get("callee_sources"))
                .map(String::as_str),
            Some(crate::decompile::callees::source_digest())
        );
        assert!(manifest.matches_profile(native));
        let mut other = serde_json::from_value::<Manifest>(serde_json::to_value(&*manifest)?)?;
        other.dependencies = Some(std::collections::BTreeMap::from([(
            "callee_sources".to_owned(),
            "sha256:0".to_owned(),
        )]));
        assert!(!other.matches_profile(native));
        other.dependencies = None;
        assert!(!other.matches_profile(native));
        let (ir, ssa, result) = semantic_fixture();
        let legacy = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let cached = |profile: &SemanticProfile| -> Result<Option<String>> {
            Ok(
                cached_decompilation_for_profile(&root.0, BINARY_ID, ENTRY, GRAPH_ID, profile)?
                    .map(|saved| saved.artifact_id),
            )
        };
        assert_eq!(
            cached(profile::legacy_for_ir(IR_SCHEMA_VERSION))?,
            Some(legacy.artifact_id)
        );
        assert_eq!(cached(native)?, Some(saved.artifact_id.clone()));

        // Lines come back with their text, source bytes and tokens.
        let page = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 64)?;
        assert_eq!(page.lines.len(), output.decompilation.lines.len());
        for (read, written) in page.lines.iter().zip(&output.decompilation.lines) {
            assert_eq!(read.text, written.text);
            assert_eq!(read.tokens, written.tokens);
        }
        // `lea rax, [rdi + 1]; ret` is one statement. Its source is the
        // lower of the two instructions it cites.
        let add = page
            .lines
            .iter()
            .find(|line| line.text == "    return rdi + 1;")
            .context("expected the addition")?;
        let source = add.source.as_ref().context("expected a source span")?;
        assert_eq!((source.address, source.bytes.as_str()), (ENTRY, "488d4701"));

        // The `ssa` slot holds the provenance document, schema 9: the
        // instruction table and the origin sets the tokens cite. It is
        // enough to resolve every token of the stored lines.
        let (schema, bytes) =
            read_whole_document(&root.0, &saved.artifact_id, SemanticDocument::Ssa)?;
        assert_eq!(schema, 9);
        let document: Provenance = serde_json::from_slice(&bytes)?;
        assert_eq!((document.schema_version, document.entry), (9, ENTRY));
        assert_eq!(
            Some(&document),
            output.provenance.as_deref(),
            "the stored document is the one the pipeline produced"
        );
        // Two instructions, both lowered (fate code 0).
        assert_eq!(document.instructions, [(ENTRY, 4, 0), (ENTRY + 4, 1, 0)]);
        assert_eq!(document.uncited(&page.lines), None);
        let cited = |text: &str| -> Result<Vec<u64>> {
            let token = add
                .tokens
                .iter()
                .find(|token| {
                    let start = token.start as usize;
                    add.text.get(start..start + usize::from(token.len)) == Some(text)
                })
                .with_context(|| format!("expected a token {text:?}"))?;
            Ok(document
                .members(token.origin)
                .iter()
                .map(|&instruction| document.instructions[instruction as usize].0)
                .collect())
        };
        // The sum and its constant come from the LEA, the return from the
        // RET; the register is the function's entry state and cites none.
        assert_eq!(cited("+")?, [ENTRY]);
        assert_eq!(cited("1")?, [ENTRY]);
        assert_eq!(cited("return")?, [ENTRY + 4]);
        assert!(cited("rdi")?.is_empty());
        // The SSA values are not stored: far fewer bytes than the function.
        let function = output.ssa.hir().context("expected pruned SSA")?;
        assert!(bytes.len() < serde_json::to_vec(function)?.len());
        // No pass has produced a separate HIR document yet.
        assert!(
            read_semantic_document_page(
                &root.0,
                BINARY_ID,
                ENTRY,
                &saved.artifact_id,
                SemanticDocument::Hir,
                0,
                16
            )
            .is_err()
        );
        assert!(matches!("hir".parse(), Ok(SemanticDocument::Hir)));
        assert!(matches!(
            "go_recovery".parse(),
            Ok(SemanticDocument::GoRecovery)
        ));
        assert!(matches!(
            "macho_cleanup".parse(),
            Ok(SemanticDocument::MachoCleanup)
        ));
        assert!("types".parse::<SemanticDocument>().is_err());
        Ok(())
    }

    #[test]
    fn optional_blobs_follow_the_line_chunks_in_the_pack() -> Result<()> {
        let root = TestStore::new()?;
        let without = native_output(None);
        let mut with = native_output(None);
        with.hir = with.ssa.hir().cloned();
        let plain = save_output(&root.0, BINARY_ID, GRAPH_ID, &without)?;
        let extended = save_output(&root.0, BINARY_ID, GRAPH_ID, &with)?;
        assert_ne!(plain.artifact_id, extended.artifact_id);
        let (_, plain_manifest, plain_blobs) = pack_layout(&root.0, &plain.artifact_id)?;
        let (_, extended_manifest, extended_blobs) = pack_layout(&root.0, &extended.artifact_id)?;
        // IR, SSA, diagnostics and line chunks keep their offsets; the HIR
        // blob starts where they end.
        assert_eq!(extended_blobs.len(), plain_blobs.len() + 1);
        assert_eq!(extended_blobs[..plain_blobs.len()], plain_blobs[..]);
        let (last_offset, last_bytes) = plain_blobs[plain_blobs.len() - 1];
        let expected = serde_json::to_vec(with.hir.as_ref().context("expected HIR")?)?;
        assert_eq!(
            extended_blobs[plain_blobs.len()],
            (last_offset + last_bytes, expected.len() as u64)
        );
        assert!(!plain_manifest.contains("\"hir\""));
        assert!(extended_manifest.contains("\"hir\":{\"sha256\""));
        for absent in ["origins", "types", "names", "summary"] {
            assert!(!extended_manifest.contains(&format!("\"{absent}\"")));
        }
        // The one dependency of a native profile: the callee name rules.
        for manifest in [&plain_manifest, &extended_manifest] {
            assert!(manifest.contains(&format!(
                "\"dependencies\":{{\"callee_sources\":\"{}\"}}",
                crate::decompile::callees::source_digest()
            )));
        }
        // The second status axis is in every manifest of the profile: the
        // fixture has no call and hides no register save.
        for manifest in [&plain_manifest, &extended_manifest] {
            assert!(manifest.contains(
                "\"confidence\":{\"abi_assumed_calls\":0,\"prototype_calls\":0,\
                 \"summary_calls\":0,\"heuristic_arity_calls\":0,\"alias_assumptions\":0,\
                 \"live_unknown_values\":0,\"unstructured_edges\":0,\"min\":\"high\"}"
            ));
        }
        let (schema, bytes) =
            read_whole_document(&root.0, &extended.artifact_id, SemanticDocument::Hir)?;
        assert_eq!(schema, 39);
        assert_eq!(bytes, expected);
        // The optional blob is verified like the others.
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let hint = cached_decompilation_for_profile(
            &root.0,
            BINARY_ID,
            ENTRY,
            GRAPH_ID,
            profile::native(),
        )?
        .context("expected a native cache hit")?;
        assert_eq!(hint.artifact_id, extended.artifact_id);
        change_pack_byte(
            &pack_path(&directory, &extended.artifact_id),
            last_offset + last_bytes + 1,
        )?;
        assert!(
            cached_decompilation_for_profile(
                &root.0,
                BINARY_ID,
                ENTRY,
                GRAPH_ID,
                profile::native()
            )?
            .is_none()
        );
        assert!(
            read_whole_document(&root.0, &extended.artifact_id, SemanticDocument::Hir).is_err()
        );
        Ok(())
    }

    /// The mirror of `Manifest` as a build with `u64` ids reads it.
    #[derive(Debug, Deserialize)]
    struct U64Manifest {
        #[serde(default)]
        semantic_profile: u64,
    }

    /// A manifest written when the id was a `u64`, with the top bit of
    /// that id set (arm64e.x1), reads back and writes the same bytes, and
    /// its cache name the same digits. A manifest with a bit above 63 has
    /// the string form, reads back and writes the same bytes, and a build
    /// with `u64` ids refuses it rather than reads part of the id.
    #[test]
    fn manifests_and_cache_names_keep_u64_ids_and_old_readers_refuse_wider_ones() -> Result<()> {
        let x1 = profile::before_darwin_exit();
        let narrow = u64::try_from(x1.id)?;
        assert_eq!(narrow >> 63, 1);
        let old = GOLDEN_MANIFEST.replace(
            "\"semantic_profile\":35,",
            &format!("\"semantic_profile\":{narrow},"),
        );
        let manifest: Manifest = serde_json::from_str(&old)?;
        assert_eq!(manifest.semantic_profile, x1.id);
        assert_eq!(serde_json::to_string(&manifest)?, old);
        assert_eq!(
            serde_json::from_str::<U64Manifest>(&old)?.semantic_profile,
            narrow
        );
        let root = TestStore::new()?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let name = cache_path(&directory, GRAPH_ID, x1);
        let name = name.to_string_lossy();
        assert!(
            name.contains(&format!("-{narrow}-{}-", x1.ir_schema)),
            "{name}"
        );

        // Bits 64 to 74 are the Darwin `exit`, TCHANGE, floating-point
        // slice, X1-past-branches, slot-call, A64 gaps, tail-pointer,
        // landing pad, caller call-read, guarded clamp and SIMD conversion
        // layers. The ARM32 subtract-to-zero select (62) and Linux exit
        // (59) layers are also part of the current dispatcher.
        assert_eq!(
            profile::before_elf_i386_stack_words().id,
            x1.id
                | 1 << 59
                | 1 << 62
                | 1 << 64
                | 1 << 65
                | 1 << 66
                | 1 << 67
                | 1 << 68
                | 1 << 69
                | 1 << 70
                | 1 << 71
                | 1 << 72
                | 1 << 73
                | 1 << 74
                | 1 << 75
                | 1 << 76
                | 1 << 77
                | 1 << 78
                | 1 << 79
                | 1 << 80
                | 1 << 81
                | 1 << 82
                | 1 << 83
                | 1 << 84
                | 1 << 85
                | 1 << 86
                | 1 << 87
                | 1 << 90
                | 1 << 91
                | 1 << 92
                | 1 << 100
                | 1 << 101
                | 1 << 102
                | 1 << 103
                | 1 << 110
                | 1 << 111
                | 1 << 112
                | 1 << 113
                | 1 << 114
                | 1 << 115
                | 1 << 116
                | 1 << 117
                | 1 << 118
                | 1 << 119
                | 1 << 120
                | 1 << 121
                | 1 << 122
                | profile::CALL_POINTERS_PROFILE_OFFSET
                | profile::X64_LOCAL_TYPE_OFFSETS
        );
        assert_eq!(
            profile::before_ssa_provenance().id,
            profile::before_elf_i386_stack_words().id | (1 << 104)
        );
        assert_eq!(
            profile::before_individual_frame_declarations().id,
            profile::before_ssa_provenance().id | (1 << 105)
        );
        assert_eq!(
            profile::before_wrapper_struct_pointers().id,
            profile::before_individual_frame_declarations().id | (1 << 106)
        );
        assert_eq!(
            profile::before_caller_structs().id,
            profile::before_wrapper_struct_pointers().id | (1 << 107)
        );
        assert_eq!(
            profile::before_loop_counter_names().id,
            profile::before_caller_structs().id | (1 << 108)
        );
        assert_eq!(
            profile::before_pointer_evidence().id,
            profile::before_loop_counter_names().id | (1 << 93)
        );
        assert_eq!(
            profile::before_arm32_caller_widths().id,
            profile::before_pointer_evidence().id | (1 << 94)
        );
        assert_eq!(
            profile::before_forwarded_pointers().id,
            profile::before_arm32_caller_widths().id | (1 << 95)
        );
        assert_eq!(
            profile::before_arm32_apcs_frames().id,
            profile::before_forwarded_pointers().id | (1 << 96)
        );
        assert_eq!(
            profile::before_explicit_returns().id,
            profile::before_itanium_names().id | (1 << 98)
        );
        assert_eq!(
            profile::before_itanium_names().id,
            profile::before_arm32_apcs_frames().id | (1 << 97)
        );
        assert_eq!(
            profile::before_console().id,
            profile::before_explicit_returns().id | (1 << 99)
        );
        let name = cache_path(&directory, GRAPH_ID, profile::current());
        assert!(
            name.to_string_lossy()
                .contains(&format!("-{}-", profile::current().id)),
            "{}",
            name.display()
        );
        let wide = x1.id | 1 << 88;
        let new = GOLDEN_MANIFEST.replace(
            "\"semantic_profile\":35,",
            &format!("\"semantic_profile\":\"{wide}\","),
        );
        let manifest: Manifest = serde_json::from_str(&new)?;
        assert_eq!(manifest.semantic_profile, wide);
        assert_eq!(serde_json::to_string(&manifest)?, new);
        let error = serde_json::from_str::<U64Manifest>(&new).unwrap_err();
        assert!(
            error.to_string().contains("invalid type: string"),
            "{error}"
        );
        // A wide id no layer of this build claims names no profile, so the
        // artifact is refused as unsupported, not served under another.
        assert!(profile::profile(wide).is_none());
        Ok(())
    }

    #[test]
    fn manifests_and_cache_names_keep_u32_ids_and_take_wider_ones() -> Result<()> {
        use crate::decompile::pipeline;

        // A manifest written when the id was a `u32`, with the top bit of
        // that id set (`current()`'s then), reads back and writes the same
        // bytes.
        let current = profile::before_callee_types();
        let narrow = u32::try_from(current.id)?;
        assert!(narrow > i32::MAX as u32);
        let old = GOLDEN_MANIFEST.replace(
            "\"semantic_profile\":35,",
            &format!("\"semantic_profile\":{narrow},"),
        );
        let manifest: Manifest = serde_json::from_str(&old)?;
        assert_eq!(manifest.semantic_profile, current.id);
        assert_eq!(serde_json::to_string(&manifest)?, old);
        let manifest: Manifest = serde_json::from_str(GOLDEN_MANIFEST)?;
        assert_eq!(manifest.semantic_profile, 35);
        assert_eq!(serde_json::to_string(&manifest)?, GOLDEN_MANIFEST);

        // The cache name writes the id's digits, as before.
        let root = TestStore::new()?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let name = |profile: &SemanticProfile| {
            cache_path(&directory, GRAPH_ID, profile)
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
                .unwrap()
        };
        assert!(name(current).contains(&format!("-{narrow}-{}-", current.ir_schema)));

        // A profile id above 32 bits (the callee-types layer, today's) is
        // saved, read back, and found again by its cache name.
        let graph = go_recovery::tests::fixture();
        let owner = graph.entry;
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let output = pipeline::run(&graph, &pipeline::Context::for_profile(current));
        let probe = profile::with_callee_types(output.profile);
        assert!(probe.id > ProfileId::from(u32::MAX));
        let old = pipeline::run(
            &graph,
            &pipeline::Context::for_profile(profile::before_code_addresses()),
        );
        assert_eq!(
            profile::with_aarch64_call_arguments(profile::with_slot_layers(
                profile::with_tail_jumps(profile::with_arm_operands(profile::with_expressions(
                    old.profile
                )))
            )),
            pipeline::run(&graph, &pipeline::Context::current()).profile
        );
        assert_eq!(
            profile::with_same_callee_answers(profile::with_source_conditions(
                profile::with_floats_and_saves(profile::with_current_signature_reads(
                    profile::with_call_boundaries(profile::with_unwind_parts(
                        profile::with_source_expressions(profile::with_entry_spill_types(
                            profile::with_called_starts(profile::with_explicit_operands(
                                profile::with_loads_read_once(profile::with_mba_carry_add(
                                    profile::with_unoptimized_switches(
                                        profile::with_source_returns(
                                            profile::with_source_structure(profile::with_valid_c(
                                                profile::with_pair_results(profile::with_mba_add(
                                                    profile::with_use_types(
                                                        profile::with_return_types(
                                                            profile::with_names(
                                                                profile::with_cast_types(
                                                                    profile::with_array_types(
                                                                        probe
                                                                    )
                                                                )
                                                            )
                                                        )
                                                    )
                                                ))
                                            ))
                                        )
                                    )
                                ))
                            ))
                        ))
                    ))
                ))
            )),
            profile::without_arm32_tail_entries(old.profile)
        );
        let mut wide = pipeline::run(&graph, &pipeline::Context::for_profile(probe));
        // Store the HIR document too: its page reports the profile id.
        if wide.hir.is_none() {
            wide.hir = wide.ssa.hir().cloned();
        }
        assert!(wide.hir.is_some());
        assert_eq!(wide.profile, probe);
        // With no stored image there is no callee text to read: the same
        // text as its base profile.
        assert_eq!(wide.decompilation.text(), output.decompilation.text());
        let saved = save_output(&root.0, BINARY_ID, &graph_id, &wide)?;
        assert_eq!(
            stored_semantic_profile(&root.0, BINARY_ID, owner, &saved.artifact_id)?,
            probe.id
        );
        let (_storage, manifest) = read_manifest(&root.0, BINARY_ID, owner, &saved.artifact_id)?;
        assert!(
            serde_json::to_string(&*manifest)?
                .contains(&format!("\"semantic_profile\":{},", probe.id))
        );
        let cached = cached_decompilation_for_profile(&root.0, BINARY_ID, owner, &graph_id, probe)?
            .context("expected a cache hit under the wide profile")?;
        assert_eq!(cached.artifact_id, saved.artifact_id);
        let base = save_output(&root.0, BINARY_ID, &graph_id, &output)?;
        assert_ne!(base.artifact_id, saved.artifact_id);
        assert_eq!(
            stored_semantic_profile(&root.0, BINARY_ID, owner, &base.artifact_id)?,
            output.profile.id
        );
        let page = read_semantic_document_page(
            &root.0,
            BINARY_ID,
            owner,
            &saved.artifact_id,
            SemanticDocument::Hir,
            0,
            MAX_SEMANTIC_PAGE_BYTES,
        )?;
        assert_eq!(page.schema_version, probe.id);
        Ok(())
    }

    #[test]
    fn resource_fallback_is_cached_under_the_native_profile() -> Result<()> {
        let root = TestStore::new()?;
        let output = native_output(Some(1));
        assert!(output.fallback.is_some());
        assert!(output.ssa.legacy().is_some());
        let saved = save_output(&root.0, BINARY_ID, GRAPH_ID, &output)?;
        // The legacy SSA and renderer, under the current native profile.
        assert_eq!((saved.schema_version, saved.ssa_schema_version), (10, 8));
        let (_storage, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
        assert_eq!(manifest.semantic_profile, profile::MIPS_O32_PROFILE);
        let cached = cached_decompilation_for_profile(
            &root.0,
            BINARY_ID,
            ENTRY,
            GRAPH_ID,
            profile::native(),
        )?
        .context("expected a native cache hit")?;
        assert_eq!(cached.artifact_id, saved.artifact_id);
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        let unknowns =
            read_decompilation_diagnostics(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
        assert!(
            unknowns
                .iter()
                .any(|unknown| unknown.reason.starts_with("resource limit in "))
        );
        Ok(())
    }

    /// Artifact IDs of semantic profile 36 for the fixture functions, as
    /// a PE x86-64 image. A shipped profile's output is frozen: a change
    /// that moves any of these belongs under a new profile.
    const PROFILE_36_PINS: &[(&str, &str)] = &[
        (
            "straight_line_read_uses_last_definition",
            "d07f44a21ee7b9b29d47742194c3be0de011d94b2462eea9125709a8b35b14e1",
        ),
        (
            "arm32_return_restores_r0_in_the_same_instruction",
            "a35e753f7785ff926660ecf448551c6daf0484ecf3e86065e85d4cb364fdb525",
        ),
        (
            "xmm_writes_read_the_prior_root_only_when_preserving_lanes",
            "d2515aa6d70a8692c9f4df897f63db255c6bae5a02d43d383adae86dd0540e7c",
        ),
        (
            "instruction_effects_read_pre_instruction_state",
            "33a2d448fb7f6c48cfa4dea18c6fd9b82473137d393c613a1ea47d33891a1500",
        ),
        (
            "x86_bit_and_multiply_effects",
            "a4d3f95932e663ff2389961e33398010a03506e5bf1f522a4628d2e705994a6e",
        ),
        (
            "diamond_uses_predecessor_specific_phi_inputs",
            "695d80b6b47d79c3998a2238239e1ae161a026da7bec4747904e262a421220cc",
        ),
        (
            "opaque_barrier_clobbers_registers_and_memory",
            "5b04d909b703a4fcbbd0e1fd391a420e6cbedf5608d36a93b48e5fcf3370ea32",
        ),
        (
            "x86_call_clobbers_microsoft_x64_rdi",
            "670edaf298bbcec22188046c3665a5c1ffba3c9ac324d56fd2be08391d4f1710",
        ),
        (
            "x86_call_clobbers_sysv_amd64_rdi",
            "16ab5d431211a33d4830d3158e2e362c440f02afd63db7520d70e647f8e18f09",
        ),
        (
            "x86_call_clobbers_microsoft_x64_xmm6",
            "bbd318ead21dc3f7e5503a920ca65f59f024f0ea99fcd8e028912555b2e8454f",
        ),
        (
            "x86_call_clobbers_sysv_amd64_xmm6",
            "754adf66ea57dc42e8420fde234b2bf355a9da9c8260af156bcfc1f707c139cf",
        ),
        (
            "x86_call_clobbers_microsoft_x64_xmm5",
            "0ddcd75359bcdcb5a71c6846f3b99d4fd0ecc9b365d0878ab98e2c5c7cf660e0",
        ),
        (
            "aapcs64_call_and_vector_v7",
            "ecc45e39baf2265496797f5e47bec4447ba810433f909e34fbc975bd158cdb67",
        ),
        (
            "aapcs64_call_and_vector_v8",
            "d0298d0f27ea7c9dc1b6d39c2118c0fd0a5b03406396d30f6a49933654a5ef37",
        ),
        (
            "aapcs64_call_and_vector_v15",
            "44cc636e5e3d46ede4ee24b9218d443ab168bb85078f3e59bdc1264f2dff14a3",
        ),
        (
            "aapcs64_call_and_vector_v16",
            "cc387a5c3316f87851827842a7d110cdf8765e6fb09f1fd26a85cbcdd85baffe",
        ),
        (
            "go_call_0_go_internal_amd64",
            "70b9d522737da56eec4e0fcf178486c0282fc3040e483692a71943124803bb42",
        ),
        (
            "go_call_1_go_internal_arm64",
            "7a5b5e2174c62bd62d99f962eb21a2bae23cefa13447b19eb92ac5cdc6a6d990",
        ),
        (
            "go_call_2_go_unresolved",
            "cd32bf328063a87c32d038508af4ff7516c74014e6e60ca8d41bcfe6e2f08afc",
        ),
        (
            "go_call_3_go_unresolved",
            "0b90e8ff2d91799cb53f3152d7962094bc87ba73ce0af184c30eb0fd9963ff01",
        ),
        (
            "entry_loop_phi_includes_external_state_and_backedge",
            "5e2c2f846623cc1cc9fca8e6d5be4dfafc893470427ef2562a0b69e79d7373f1",
        ),
        (
            "bounded_opaque_clobbers_only_its_listed_state",
            "7ac87f2f6600b58fcab747b8a4e33efb4bbc83af011c2fa8b91162941c76e894",
        ),
        (
            "bounded_opaque_with_an_unbounded_effect",
            "61b2fcd53ee2eb7655283cd087d0e90215c3c241a63c29eed812449de0e28a71",
        ),
        (
            "bounded_instruction_keeps_its_modeled_writes",
            "83533fa7a2843a68989be64178372b078e3f29a1a18c693941b4917d80789673",
        ),
        (
            "x86_core_effects_bind_reads_and_ordered_outputs",
            "28d18dbc4ee299a5d21ee4c7ed12d044c3f67b4617e610ce4451ce82a549ea8b",
        ),
        (
            "counted_loop_with_store",
            "040615363105d4a205c58e811b043b85c8d8e86cea82eb6b25ef4f4b0a769777",
        ),
        (
            "diamond_with_dead_variable_and_call",
            "fedf6e8d6088127b0d2eb4c8c0c0f843dffe92d8a76211ed133e65a570448a8c",
        ),
        (
            "nested_loops_and_leaving_edge",
            "61b97e03e6cc81ea399ec66da27106eaa031c1e41755d54bfc028d1397d9b0f1",
        ),
        (
            "emit_diamond",
            "09fef1250aa091643b16d7178fc3b2032e3915c633f13d52c8279771621299a3",
        ),
        (
            "emit_while",
            "50d2f14bf91c3ef827c15ba9060efe9e0db8f35e4e299d71cda1413b06860f0d",
        ),
        (
            "emit_do_while",
            "c8d446b772c0e58f78113a93baddd3b5d3af8b8e377992d094a8dd6a264b7bed",
        ),
    ];

    #[test]
    fn profile_36_pins_the_artifact_of_every_fixture() -> Result<()> {
        use crate::decompile::emit::tests::{
            diamond, latch_tested_loop, run_profile, side, while_loop,
        };
        use crate::decompile::ssa_build::tests::{
            compare, constant, legacy_fixtures, read, shaped_fixtures,
        };

        let mut fixtures = legacy_fixtures();
        fixtures.extend(shaped_fixtures());
        fixtures.push(("emit_diamond".to_owned(), diamond()));
        fixtures.push(("emit_while".to_owned(), while_loop()));
        fixtures.push((
            "emit_do_while".to_owned(),
            latch_tested_loop(compare(read("rax"), constant(100)), "b"),
        ));
        let root = TestStore::new()?;
        let profile = profile::profile(profile::NATIVE_HIR_PROFILE).expect("frozen native profile");
        let compile =
            |ir: &crate::ir::FunctionIr| run_profile(ir, Some(side("pe", "x86_64")), profile);
        let mut actual = Vec::new();
        for (index, (name, ir)) in fixtures.iter().enumerate() {
            // Keep the fixtures on the historical profile and its IR schema.
            let mut ir = ir.clone();
            ir.schema_version = crate::ir::NATIVE_COVERAGE_IR_SCHEMA_VERSION;
            let ir = &ir;
            let output = compile(ir);
            assert_eq!(output.profile.id, profile::NATIVE_HIR_PROFILE);
            assert!(output.fallback.is_none(), "{name}: {:?}", output.fallback);
            // One graph identifier per fixture keeps their cache entries
            // apart; every fixture starts at address zero.
            let graph_id = format!("{:064x}", index + 1);
            let saved = save_output(&root.0, BINARY_ID, &graph_id, &output)?;
            // The same input gives the same artifact, and the cache finds it.
            let again = save_output(&root.0, BINARY_ID, &graph_id, &compile(ir))?;
            assert_eq!(saved.artifact_id, again.artifact_id, "{name}");
            let hit =
                cached_decompilation_for_profile(&root.0, BINARY_ID, ir.entry, &graph_id, profile)?
                    .with_context(|| format!("{name}: expected a cache hit"))?;
            assert_eq!(hit.artifact_id, saved.artifact_id, "{name}");
            actual.push((name.clone(), saved.artifact_id));
        }
        assert_eq!(actual.len(), 31);
        // `ZWORD_ARTIFACT_DUMP=<file>` writes every artifact's contents for
        // `scripts/prototypes/compare_artifacts.py`.
        if let Some(dump) = std::env::var_os("ZWORD_ARTIFACT_DUMP") {
            let mut artifacts = serde_json::Map::new();
            for (index, (name, id)) in actual.iter().enumerate() {
                let address = fixtures[index].1.entry;
                artifacts.insert(
                    name.clone(),
                    artifact_contents(&root.0, BINARY_ID, address, id)?,
                );
            }
            let report = serde_json::json!({
                "proto_db_digest": crate::decompile::protos::PROTO_DB_DIGEST,
                "callee_sources": crate::decompile::callees::source_digest_for_profile(profile.id),
                "artifacts": artifacts,
            });
            fs::write(dump, serde_json::to_vec_pretty(&report)?)?;
        }
        // The artifact ID is the SHA-256 of the manifest, which embeds the
        // version the pins were recorded with; unit tests derive it under
        // that version (`identity_version!` in `src/lib.rs`), so the pins
        // are compared under any package version.
        assert_eq!(ANALYZER_VERSION, crate::RECORDED_UNDER);
        let listing = actual
            .iter()
            .map(|(name, id)| format!("        (\"{name}\", \"{id}\"),"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(
            actual.len(),
            PROFILE_36_PINS.len(),
            "the artifacts are:\n{listing}"
        );
        for ((name, id), (pinned_name, pinned_id)) in actual.iter().zip(PROFILE_36_PINS) {
            assert_eq!(
                (name.as_str(), id.as_str()),
                (*pinned_name, *pinned_id),
                "profile 36 output moved; the artifacts are now:\n{listing}"
            );
        }
        Ok(())
    }

    /// Bytes one manifest stores as a JSON chunk are not lines of the
    /// compact encoding: a manifest that declares encoding 1 for the same
    /// digest is decoded as encoding 1, and a JSON array fails there (its
    /// first byte, `[`, is not version 1), even right after a JSON read of
    /// the same bytes filled the shared cache.
    #[test]
    fn a_cached_json_chunk_is_not_served_under_the_compact_encoding() -> Result<()> {
        let lines: Vec<SourceLine> = serde_json::from_str(
            r#"[{"text":"cache key test 7f3a","source":null},{"text":"}","source":null}]"#,
        )?;
        let bytes = serde_json::to_vec(&lines)?;
        let blob = SemanticBlob {
            sha256: format!("{:x}", Sha256::digest(&bytes)),
            bytes: bytes.len() as u64,
            page_hashes: Vec::new(),
            derived: false,
            pack_offset: 0,
        };
        let json = decode_line_chunk(&blob, None, bytes.clone())?;
        assert_eq!(json.len(), 2);
        assert_eq!(json[0].source.text, "cache key test 7f3a");
        assert!(decode_line_chunk(&blob, Some(line_codec::LINE_ENCODING), bytes.clone()).is_err());
        // The JSON entry is still served to its own encoding.
        assert_eq!(decode_line_chunk(&blob, None, bytes)?.len(), 2);
        Ok(())
    }

    #[test]
    fn saved_call_evidence_survives_compaction_and_token_projection() -> Result<()> {
        let root = TestStore::new()?;
        let old = native_output(None);
        let historical = save_output(&root.0, BINARY_ID, GRAPH_ID, &old)?;
        let historical_sweep = save_output_for_sweep(&root.0, BINARY_ID, GRAPH_ID, &old, None)?;
        let original_lines = serde_json::to_value(&old.decompilation.lines)?;
        let mut current = old.clone();
        current.profile = profile::with_call_site_evidence(old.profile);
        current.decompilation.schema_version = current.profile.decompilation_schema;
        let line = current
            .decompilation
            .lines
            .iter_mut()
            .find(|line| line.source.is_some())
            .unwrap();
        let site = decompile::CallSiteEvidence {
            source: SourceSpan {
                address: ENTRY + 6,
                size: 2,
                bytes: "ffd0".to_owned(),
            },
            indirect: true,
            tail: false,
        };
        line.call_sites.push(site.clone());

        let standalone = save_output(&root.0, BINARY_ID, GRAPH_ID, &current)?;
        let compact = save_output_for_sweep(&root.0, BINARY_ID, GRAPH_ID, &current, None)?;
        assert_ne!(historical.artifact_id, standalone.artifact_id);
        assert_ne!(historical_sweep.artifact_id, compact.artifact_id);

        for saved in [historical, historical_sweep] {
            let page =
                read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 64)?;
            assert_eq!(serde_json::to_value(page.lines)?, original_lines);
        }
        for saved in [standalone, compact] {
            let page = read_decompilation_page_with_tokens(
                &root.0,
                BINARY_ID,
                ENTRY,
                &saved.artifact_id,
                0,
                64,
                false,
            )?;
            let line = page
                .lines
                .iter()
                .find(|line| !line.call_sites.is_empty())
                .unwrap();
            assert_eq!(line.call_sites, [site.clone()]);
            assert_ne!(line.source.as_ref(), Some(&site.source));
            assert!(line.tokens.is_empty());
            assert_eq!(
                serde_json::to_value(&line.call_sites[0])?,
                serde_json::json!({"address": ENTRY + 6, "size": 2, "bytes": "ffd0",
                                   "indirect": true, "tail": false}),
            );
        }
        Ok(())
    }

    #[test]
    fn elf_i386_stack_entry_requires_a_log_only_for_derived_documents() -> Result<()> {
        let root = TestStore::new()?;
        let mut output = native_output(None);
        let old = save_output_for_sweep(&root.0, BINARY_ID, GRAPH_ID, &output, None)?;
        let (_, bytes, _) = pack_layout(&root.0, &old.artifact_id)?;
        let mut manifest = decode_manifest(bytes.as_bytes(), &old.artifact_id, BINARY_ID, ENTRY)?;
        output.profile = profile::with_elf_i386_stack_words(output.profile);
        assert!(output.profile.has_elf_i386_stack_words());
        manifest.semantic_profile = output.profile.id;
        let changed = serde_json::to_vec(&manifest)?;
        let digest = format!("{:x}", Sha256::digest(&changed));
        let error = decode_manifest(&changed, &digest, BINARY_ID, ENTRY).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("require recorded callee answers")
        );
        assert!(save_output_for_sweep(&root.0, BINARY_ID, GRAPH_ID, &output, None).is_err());
        save_output_for_sweep(
            &root.0,
            BINARY_ID,
            GRAPH_ID,
            &output,
            Some(&CalleeLog::default()),
        )?;
        save_output(&root.0, BINARY_ID, GRAPH_ID, &output)?;
        Ok(())
    }

    #[test]
    fn sweep_output_stores_lines_and_records_documents_by_digest() -> Result<()> {
        let root = TestStore::new()?;
        let output = native_output(None);
        let full = save_output(&root.0, BINARY_ID, GRAPH_ID, &output)?;
        let swept = save_output_for_sweep(&root.0, BINARY_ID, GRAPH_ID, &output, None)?;
        assert_ne!(full.artifact_id, swept.artifact_id);
        let (full_pack, _, full_blobs) = pack_layout(&root.0, &full.artifact_id)?;
        let (swept_pack, manifest, swept_blobs) = pack_layout(&root.0, &swept.artifact_id)?;
        // The documents are recorded with the size of the bytes the
        // pipeline produced and flagged derived; one digest covers their
        // bytes in slot order. Only diagnostics and line chunks are stored.
        let ir = serde_json::to_vec(&output.ir)?;
        let ssa = serde_json::to_vec(&output.provenance)?;
        for (name, bytes) in [("ir", &ir), ("ssa", &ssa)] {
            let expected = format!("\"{name}\":{{\"bytes\":{},\"derived\":true}}", bytes.len());
            assert!(manifest.contains(&expected), "{manifest}");
        }
        let both = [ir.as_slice(), ssa.as_slice()].concat();
        assert!(
            manifest.ends_with(&format!(
                ",\"documents_sha256\":\"{:x}\",\"line_encoding\":1}}",
                Sha256::digest(&both)
            )),
            "{manifest}"
        );
        assert_eq!(full_blobs.len(), 2 + swept_blobs.len());
        assert!(swept_pack.len() < full_pack.len());
        // The lines read back exactly as the full artifact's.
        let full_page =
            read_decompilation_page(&root.0, BINARY_ID, ENTRY, &full.artifact_id, 0, 64)?;
        let swept_page =
            read_decompilation_page(&root.0, BINARY_ID, ENTRY, &swept.artifact_id, 0, 64)?;
        assert_eq!(
            serde_json::to_value(&swept_page.lines)?,
            serde_json::to_value(&full_page.lines)?
        );
        assert_eq!(
            read_decompilation_diagnostics(&root.0, BINARY_ID, ENTRY, &swept.artifact_id)?.len(),
            full.unknown_count
        );
        // A derived document needs its pinned graph, which this store does
        // not hold: the read fails and says why.
        let error = read_whole_document(&root.0, &swept.artifact_id, SemanticDocument::Ir)
            .expect_err("no graph to derive from");
        assert!(format!("{error:#}").contains("pinned graph"), "{error:#}");
        // A stored line chunk is still verified against its digest.
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let (chunk_offset, _) = swept_blobs[1];
        change_pack_byte(&pack_path(&directory, &swept.artifact_id), chunk_offset + 3)?;
        assert!(
            read_decompilation_page(&root.0, BINARY_ID, ENTRY, &swept.artifact_id, 0, 64).is_err()
        );
        // A manifest that marks a stored blob derived is refused.
        let tampered =
            manifest.replacen("\"diagnostics\":{", "\"diagnostics\":{\"derived\":true,", 1);
        let id = format!("{:x}", Sha256::digest(tampered.as_bytes()));
        assert!(decode_manifest(tampered.as_bytes(), &id, BINARY_ID, ENTRY).is_err());
        Ok(())
    }

    /// A sweep records what the callee source said starts where
    /// (`CalleeSource::start`), and a document derived from the store
    /// replays it: for a jump to a Go function's start (a tail call under
    /// Go's convention) and to a split-off cold fragment (followed as part
    /// of the function), the derived IR, SSA and HIR documents are the
    /// bytes the sweep produced. Another start answer derives other
    /// documents, so the recorded answers are what makes them agree.
    #[test]
    fn a_sweep_and_a_replay_from_the_store_agree_on_go_and_fragment_starts() -> Result<()> {
        use crate::decompile::calls::{CalleeSource, Start};
        use crate::decompile::pipeline;

        /// The name table of a binary: one function at the jump's target.
        struct Table(Start);

        impl CalleeSource for Table {
            fn name(&self, address: u64) -> Option<String> {
                (address == ENTRY + 0x10).then(|| "target".to_owned())
            }

            fn start(&self, address: u64) -> Option<Start> {
                (address == ENTRY + 0x10).then_some(self.0)
            }
        }

        // ENTRY: mov ecx, 7; jmp ENTRY+0x10 (e9 rel32 = 0x10 - 0x0a = 6);
        // int3 padding; ENTRY+0x10: lea eax, [rcx+1]; ret.
        let mut bytes = vec![0xb9, 7, 0, 0, 0, 0xe9, 6, 0, 0, 0];
        bytes.resize(0x10, 0xcc);
        bytes.extend([0x8d, 0x41, 0x01, 0xc3]);
        let graph = crate::analysis::test_x64_graph(&bytes, ENTRY, ENTRY);
        assert_eq!(graph.blocks.len(), 2, "the jump is followed in the graph");
        let mut derived = Vec::new();
        for start in [Start::Go, Start::Fragment] {
            let root = TestStore::new()?;
            let saved_graph = crate::store::save_function(&root.0, BINARY_ID, &graph)?;
            // The sweep's call: the native profile, the binary's table,
            // every answer recorded.
            let context = pipeline::Context::for_profile(profile::native());
            let table = Table(start);
            let recording = Recording::new(&table);
            let output = pipeline::run_owned_with(graph.clone(), &context, &recording);
            let log = recording.into_log();
            let side = output.side.as_ref().context("a native side")?;
            match start {
                Start::Go => {
                    assert_eq!(side.tail_targets, vec![ENTRY + 0x10]);
                    assert_eq!(side.go_tail_targets, vec![ENTRY + 0x10]);
                }
                _ => assert!(side.tail_targets.is_empty()),
            }
            let encoded = log.encode(ENTRY)?;
            assert_eq!(CalleeLog::decode(&encoded, ENTRY)?, log);
            assert_eq!(
                CalleeLog::decode(&encoded, ENTRY)?.start(ENTRY + 0x10),
                Some(start)
            );
            let swept = save_output_for_sweep(
                &root.0,
                BINARY_ID,
                &saved_graph.artifact_id,
                &output,
                Some(&log),
            )?;
            let expected = [
                (SemanticDocument::Ir, serde_json::to_vec(&output.ir)?),
                (
                    SemanticDocument::Ssa,
                    serde_json::to_vec(&output.provenance)?,
                ),
            ];
            let mut documents = Vec::new();
            for (document, bytes) in expected {
                batch_pack::clear_caches();
                let (_, read) = read_whole_document(&root.0, &swept.artifact_id, document)?;
                assert_eq!(read, bytes, "{start:?} {}", document_name(document));
                documents.push(read);
            }
            // Had the table called the start a function under the image's
            // convention (what `CalleeSource::start` says by default for a
            // named start), the function would be another.
            let replayed =
                pipeline::run_owned_with(graph.clone(), &context, &Table(Start::Function));
            assert_ne!(
                serde_json::to_vec(&replayed.provenance)?,
                documents[1],
                "{start:?}"
            );
            derived.push(documents);
        }
        // The two starts give different functions.
        assert_ne!(derived[0], derived[1]);
        Ok(())
    }

    /// Storage layout v140: sweep output under the current-signature-reads
    /// key records no IR document. Its manifest says so, the documents
    /// digest covers the recorded documents alone, and the IR is served
    /// from the run that derives them once they verify: the bytes the
    /// sweep's run produced. The same output under a key without the layer,
    /// and every one-function artifact, keep the IR document.
    #[test]
    fn a_v140_sweep_pack_records_no_ir_and_derives_it_on_request() -> Result<()> {
        use crate::decompile::pipeline;

        let bytes = [0x8d, 0x47, 0x01, 0xc3]; // lea eax, [rdi+1]; ret
        let graph = crate::analysis::test_x64_graph(&bytes, ENTRY, ENTRY);
        let latest = profile::current();
        assert!(latest.has_current_signature_reads() && !records_ir(latest.id));
        let before = profile::without_current_signature_reads(latest);
        assert!(records_ir(before.id) && records_ir(profile::native().id));
        let root = TestStore::new()?;
        let saved_graph = crate::store::save_function(&root.0, BINARY_ID, &graph)?;
        let run = |profile| {
            let context = pipeline::Context::for_profile(profile);
            let recording = Recording::new(&crate::decompile::calls::NoCallees);
            let output = pipeline::run_owned_with(graph.clone(), &context, &recording);
            (output, recording.into_log())
        };
        let (output, log) = run(latest);
        let swept = save_output_for_sweep(
            &root.0,
            BINARY_ID,
            &saved_graph.artifact_id,
            &output,
            Some(&log),
        )?;
        let (_, manifest_json, _) = pack_layout(&root.0, &swept.artifact_id)?;
        assert!(!manifest_json.contains("\"ir\":"), "{manifest_json}");
        assert!(manifest_json.contains("\"layout\":140"), "{manifest_json}");
        let (_, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &swept.artifact_id)?;
        assert!(manifest.ir.is_none());
        assert_eq!(
            manifest
                .derived_documents()
                .map(|(kind, _)| kind as u8)
                .collect::<Vec<_>>(),
            [SemanticDocument::Ssa as u8]
        );
        let ir = serde_json::to_vec(&output.ir)?;
        for document in [
            SemanticDocument::Ir,
            SemanticDocument::Ssa,
            SemanticDocument::Ir,
        ] {
            clear_derived_documents();
            let (schema, read) = read_whole_document(&root.0, &swept.artifact_id, document)?;
            if matches!(document, SemanticDocument::Ir) {
                assert_eq!(read, ir);
                assert_eq!(schema, u128::from(output.ir.schema_version));
            } else {
                assert_eq!(read, serde_json::to_vec(&output.provenance)?);
            }
        }
        // The layout marker is required to leave the IR out, and only the
        // profiles that take it may carry it.
        let id = |json: &str| format!("{:x}", Sha256::digest(json.as_bytes()));
        let unmarked = manifest_json.replace(",\"layout\":140", "");
        assert!(decode_manifest(unmarked.as_bytes(), &id(&unmarked), BINARY_ID, ENTRY).is_err());
        let other = manifest_json.replace("\"layout\":140", "\"layout\":141");
        assert!(decode_manifest(other.as_bytes(), &id(&other), BINARY_ID, ENTRY).is_err());
        let stored = profile::profile(manifest.semantic_profile).context("a known profile")?;
        assert!(!records_ir(stored.id));
        // The wire representation switches to a decimal string above u64.
        let key = |id| serde_json::to_string(&profile::id_serde::Json(id));
        let earlier = manifest_json.replacen(
            &format!("\"semantic_profile\":{}", key(stored.id)?),
            &format!(
                "\"semantic_profile\":{}",
                key(profile::without_current_signature_reads(stored).id)?
            ),
            1,
        );
        assert_ne!(earlier, manifest_json);
        assert!(decode_manifest(earlier.as_bytes(), &id(&earlier), BINARY_ID, ENTRY).is_err());

        // A key without the layer keeps the IR document, as before.
        let (output, log) = run(before);
        let swept = save_output_for_sweep(
            &root.0,
            BINARY_ID,
            &saved_graph.artifact_id,
            &output,
            Some(&log),
        )?;
        let (_, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &swept.artifact_id)?;
        assert!(manifest.ir.as_ref().is_some_and(|ir| ir.derived) && manifest.layout.is_none());
        Ok(())
    }

    /// Where a cold pinned page read spends its time. Run with
    /// `ZWORD_READ_BENCH=<store>,<binary>,<hex address>,<artifact> cargo
    /// test --release --lib read_path_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn read_path_timing() -> Result<()> {
        use std::time::Instant;
        let Ok(spec) = std::env::var("ZWORD_READ_BENCH") else {
            return Ok(());
        };
        let parts: Vec<&str> = spec.split(',').collect();
        let (root, binary, id) = (PathBuf::from(parts[0]), parts[1], parts[3]);
        let address = u64::from_str_radix(parts[2].trim_start_matches("0x"), 16)?;
        let clear = || {
            batch_pack::clear_caches();
            PACK_MANIFESTS.clear();
            LINE_CHUNKS.clear();
        };
        let rounds = 400;
        let time = |label: &str, work: &mut dyn FnMut() -> Result<()>| -> Result<()> {
            work()?;
            let start = Instant::now();
            for _ in 0..rounds {
                work()?;
            }
            println!(
                "{label:40} {:8.1} us",
                start.elapsed().as_secs_f64() * 1e6 / f64::from(rounds)
            );
            Ok(())
        };
        time("whole page, cold", &mut || {
            clear();
            read_decompilation_page(&root, binary, address, id, 0, 128).map(|_| ())
        })?;
        time("manifest, cold", &mut || {
            clear();
            read_manifest(&root, binary, address, id).map(|_| ())
        })?;
        time("index lookup, cold", &mut || {
            clear();
            let packs = batch_pack::directory(&root, binary)?;
            batch_pack::find(&packs, address, batch_pack::Kind::Semantic, None).map(|_| ())
        })?;
        time("manifest and chunk bytes, cold", &mut || {
            clear();
            let (mut storage, manifest) = read_manifest(&root, binary, address, id)?;
            for chunk in &manifest.chunks {
                storage.read_blob(&chunk.blob)?;
            }
            Ok(())
        })?;
        let (mut storage, manifest) = read_manifest(&root, binary, address, id)?;
        let bytes = storage.read_blob(&manifest.chunks[0].blob)?;
        time("decode first chunk", &mut || {
            line_codec::decode(&bytes, MAX_DECOMPILATION_PAGE_LINES).map(|_| ())
        })?;
        time("page, warm caches", &mut || {
            read_decompilation_page(&root, binary, address, id, 0, 128).map(|_| ())
        })?;
        Ok(())
    }

    /// Storage breakdown of a swept store, by container column, with the
    /// bytes of every other file kind. Run with `ZWORD_DISK_STATS=<store>
    /// cargo test --release --lib disk_breakdown -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn disk_breakdown() -> Result<()> {
        use std::collections::BTreeMap;
        let Some(root) = std::env::var_os("ZWORD_DISK_STATS") else {
            return Ok(());
        };
        let root = PathBuf::from(root);
        let mut files: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        let mut pending = vec![root.clone()];
        while let Some(directory) = pending.pop() {
            for entry in fs::read_dir(&directory)? {
                let entry = entry?;
                let path = entry.path();
                if entry.file_type()?.is_dir() {
                    pending.push(path);
                    continue;
                }
                let name = entry.file_name().to_string_lossy().into_owned();
                let kind = if name.ends_with(".zwb") {
                    "container".to_owned()
                } else if name.ends_with(".batch") || name.ends_with(".zbatch") {
                    "result batch".to_owned()
                } else if name.starts_with("inventory-") {
                    "sweep inventory".to_owned()
                } else {
                    name.clone()
                };
                let slot = files.entry(kind).or_default();
                slot.0 += 1;
                slot.1 += entry.metadata()?.len();
            }
        }
        println!("files:");
        for (kind, (count, bytes)) in &files {
            println!("  {kind:24} {count:8} {bytes:12}");
        }
        const NAMES: [&str; 11] = [
            "manifest",
            "general",
            "text",
            "structure",
            "origins",
            "values",
            "source",
            "bytes",
            "extra",
            "graph text",
            "graph struct",
        ];
        for prefix in fs::read_dir(root.join("objects"))? {
            for object in fs::read_dir(prefix?.path())? {
                let object = object?.path();
                let packs = batch_pack::directory_in(&object);
                let (columns, counts, index_bytes) = batch_pack::column_sizes(&packs)?;
                println!(
                    "binary {}: {} derived graphs, {} stored graphs, {} semantic packs, index and footers {index_bytes}",
                    object.file_name().unwrap().to_string_lossy(),
                    counts[0],
                    counts[1],
                    counts[2]
                );
                for (name, (raw, stored)) in NAMES.iter().zip(columns) {
                    println!("  column {name:10} raw {raw:12} stored {stored:12}");
                }
                if let Some(dump) = std::env::var_os("ZWORD_DUMP") {
                    for (container, columns) in batch_pack::column_streams(&packs)? {
                        for (name, bytes) in NAMES.iter().zip(columns) {
                            fs::write(
                                PathBuf::from(&dump).join(format!("{container}.{name}")),
                                bytes,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn stale_unless_frozen_matches_unfrozen_twins_but_keeps_frozen_profiles_strict() {
        let r5900_base = profile::R5900_QUADWORD_MEMORY_PROFILE;
        let r5900_twin = profile::with_call_site_evidence(profile::r5900_quadword_memory()).id;
        assert_ne!(r5900_twin, r5900_base);
        assert!(
            stale_unless_frozen(r5900_base, anyhow::anyhow!("mismatch"))
                .downcast_ref::<StaleArtifact>()
                .is_some()
        );
        assert!(
            stale_unless_frozen(r5900_twin, anyhow::anyhow!("mismatch"))
                .downcast_ref::<StaleArtifact>()
                .is_some()
        );
        let frozen_base = profile::MIPS_HI_LO_PROFILE;
        let frozen_twin = profile::with_call_site_evidence(profile::pre_ppu_condition()).id;
        assert!(
            stale_unless_frozen(frozen_base, anyhow::anyhow!("mismatch"))
                .downcast_ref::<StaleArtifact>()
                .is_none()
        );
        assert!(
            stale_unless_frozen(frozen_twin, anyhow::anyhow!("mismatch"))
                .downcast_ref::<StaleArtifact>()
                .is_none()
        );
    }
}
