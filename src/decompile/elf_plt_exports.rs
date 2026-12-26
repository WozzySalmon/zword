//! Names of the PLT stubs of an ELF image's own exports (issue #25).
//!
//! An ELF shared object calls its own default-visibility functions through
//! the PLT, like an import: the stub jumps through a slot whose relocation
//! names a symbol the same object defines. The callee table names a stub
//! after an import only, so such a call printed as `sub_<stub>(...)` beside
//! `malloc(...)` and `strdup(...)`.
//!
//! The graph of a function says which of its direct calls and jumps go to
//! such a stub (`analysis::PLT_EXPORT_WARNING_PREFIX`: the stub's jump and
//! the relocation are observed, and the symbol's definition in the image).
//! [`ElfPltExports`] shows the call under the symbol's name. The call is a
//! call to the symbol: where the symbol has default visibility, another
//! object's definition may answer it at run time, and the graph's evidence
//! says so.
//!
//! Only graphs made under `AnalysisProfile::Current` for ELF x86-64 and
//! AArch64 carry that evidence (sweep profiles v132 and v133, one-function
//! commands), so every earlier sweep keeps its text byte for byte.

use super::calls::{Callee, CalleeSource, ObjcArcRegister, Pe32ImportThunk, Prototype, Start};
use super::profile::SemanticProfile;
use super::protos::{self, DataModel, Family, TypeKind, TypeRef};
use crate::analysis::FunctionGraph;
use crate::ir::CallConvention;

/// A callee source that also names the PLT stubs of the image's own
/// exports that the graph's evidence lists. An address the inner source
/// already names keeps its name.
pub(crate) struct ElfPltExports<'a> {
    inner: &'a dyn CalleeSource,
    /// `(stub, symbol)` in stub order.
    stubs: Vec<(u64, String)>,
    /// Where the image defines each stub's symbol, in the same order.
    definitions: Vec<u64>,
    /// Wrapper, stub and their matching declarations. Only the wrapper's
    /// declaration counts arguments in calls::forwarded_arguments.
    forwarding: Option<(u64, u64, Prototype, protos::RowId)>,
}

impl<'a> ElfPltExports<'a> {
    /// The wrapper, for a graph with evidence of such stubs.
    pub(crate) fn for_graph(graph: &FunctionGraph, inner: &'a dyn CalleeSource) -> Option<Self> {
        let mut stubs: Vec<(u64, String, u64)> = graph
            .warnings
            .iter()
            .filter_map(|warning| crate::analysis::parse_plt_export(warning))
            .map(|export| (export.stub, export.name.to_owned(), export.definition))
            .collect();
        stubs.sort();
        stubs.dedup_by_key(|stub| stub.0);
        let definitions = stubs.iter().map(|stub| stub.2).collect();
        let stubs: Vec<(u64, String)> = stubs
            .into_iter()
            .map(|(stub, name, _)| (stub, name))
            .collect();
        (!stubs.is_empty()).then_some(Self {
            inner,
            stubs,
            definitions,
            forwarding: None,
        })
    }

    pub(crate) fn for_profile(
        graph: &FunctionGraph,
        inner: &'a dyn CalleeSource,
        profile: &SemanticProfile,
    ) -> Option<Self> {
        let mut names = Self::for_graph(graph, inner)?;
        if forwards_arguments(profile)
            && let Some(export) = tail_export(graph)
            && names.export(export.stub) == Some(export.name)
            && let Some((own, target)) = agreement(inner, graph.entry, &export)
        {
            names.forwarding = Some((graph.entry, export.stub, own, target));
        }
        Some(names)
    }

    /// The symbol of the stub at `address`, when the inner source gives
    /// the address no name of its own.
    fn export(&self, address: u64) -> Option<&str> {
        let index = self
            .stubs
            .binary_search_by_key(&address, |stub| stub.0)
            .ok()?;
        if self.inner.name(address).is_some() || self.inner.inferred_name(address).is_some() {
            return None;
        }
        Some(&self.stubs[index].1)
    }

    /// Where the image defines the symbol of the stub `which`, when the
    /// stub is named `shown` here.
    fn definition_of(&self, which: super::calls::TableName, shown: &str) -> Option<u64> {
        let super::calls::TableName::Function(address) = which else {
            return None;
        };
        self.export(address).filter(|symbol| *symbol == shown)?;
        let index = self
            .stubs
            .binary_search_by_key(&address, |stub| stub.0)
            .ok()?;
        Some(self.definitions[index])
    }
}

fn forwards_arguments(profile: &SemanticProfile) -> bool {
    profile.has_plt_arguments()
        && profile.has_x64_call_evidence()
        && profile.has_readable_declarations()
        && profile.has_library_types()
}

/// A retained typing can be printed under a different profile. Require
/// the same declaration layers and register-thunk note on each printing.
/// Ordinary profiles skip the instruction check.
pub(super) fn prints_parameters(
    profile: &SemanticProfile,
    ir: &crate::ir::FunctionIr,
    convention: Option<CallConvention>,
) -> bool {
    forwards_arguments(profile)
        && profile.has_exact_casts()
        && profile.has_readable_text()
        && profile.has_named_types()
        && profile.has_propagated_types()
        && profile.has_array_types()
        && profile.has_use_types()
        && convention == Some(CallConvention::SysvAmd64)
        && super::xmm_results::thunk_note(profile, ir, convention)
}

/// A single direct jump, optionally after ENDBR64. Read the evidence before
/// display-name deduplication. A second binding, even at the same stub,
/// disqualifies the graph. The ordinary tail-position and entry-register
/// checks in calls still apply.
pub(super) fn tail_export(graph: &FunctionGraph) -> Option<crate::analysis::PltExport<'_>> {
    let [first, second] = graph.blocks.as_slice() else {
        return None;
    };
    if graph.format != "elf" || graph.architecture != "x86_64" || graph.exception_cleanup.is_some()
    {
        return None;
    }
    let mut bindings = graph
        .warnings
        .iter()
        .filter(|w| w.starts_with(crate::analysis::PLT_EXPORT_WARNING_PREFIX));
    let export = crate::analysis::parse_plt_export(bindings.next()?)?;
    let (entry, stub) = if first.start == graph.entry {
        (first, second)
    } else {
        (second, first)
    };
    if bindings.next().is_some()
        || entry.start != graph.entry
        || stub.start != export.stub
        || entry.successors.as_slice() != [stub.start]
        || !stub.successors.is_empty()
    {
        return None;
    }
    let branch = jump(entry)?;
    let indirect = jump(stub)?;
    if branch.flow != "branch"
        || indirect.flow != "indirect_branch"
        || indirect.pe_import.as_ref().is_some_and(|transfer| {
            transfer.target.slot_address != export.slot
                || transfer.use_site.slot_address != export.slot
                || transfer.target.name.as_ref().map(|name| name.text.as_str()) != Some(export.name)
        })
    {
        return None;
    }
    let next = branch.address.checked_add(u64::from(branch.size))?;
    let after = indirect.address.checked_add(u64::from(indirect.size))?;
    let delta = match branch.bytes.as_slice() {
        [0xe9, a, b, c, d] => i64::from(i32::from_le_bytes([*a, *b, *c, *d])),
        [0xeb, byte] => i64::from(*byte as i8),
        _ => return None,
    };
    let displacement = match indirect.bytes.as_slice() {
        [0xff, 0x25, a, b, c, d] | [0xf2, 0xff, 0x25, a, b, c, d] => {
            i32::from_le_bytes([*a, *b, *c, *d])
        }
        _ => return None,
    };
    let ranges = [
        entry.start..next,
        stub.start..after,
        export.slot..export.slot.checked_add(8)?,
    ];
    for (i, range) in ranges.iter().enumerate() {
        if range.contains(&export.definition)
            || ranges[..i]
                .iter()
                .any(|other| other.start < range.end && range.start < other.end)
        {
            return None;
        }
    }
    (next.checked_add_signed(delta)? == stub.start
        && branch.successors.as_slice() == [stub.start]
        && after.checked_add_signed(i64::from(displacement))? == export.slot
        && indirect.successors.is_empty())
    .then_some(export)
}

fn jump(block: &crate::analysis::Block) -> Option<&crate::analysis::InstructionRecord> {
    let (jump, address) = match block.instructions.as_slice() {
        [jump] => (jump, block.start),
        [landing, jump]
            if landing.address == block.start
                && landing.size == 4
                && landing.bytes.as_slice() == [0xf3, 0x0f, 0x1e, 0xfa] =>
        {
            (jump, block.start.checked_add(4)?)
        }
        _ => return None,
    };
    (jump.address == address
        && jump.bytes.byte_len() == jump.size as usize
        && jump.go_call.is_none()
        && jump.jump_table.is_none())
    .then_some(jump)
}

/// The LP64 integer typedefs of two declarations can differ in spelling.
/// Pointers must agree down to the pointee. No vector, floating-point,
/// aggregate, hidden-result or split-register positions.
fn compatible(a: TypeRef, b: TypeRef) -> bool {
    match (a.resolved().kind(), b.resolved().kind()) {
        (TypeKind::Pointer { .. }, TypeKind::Pointer { .. }) => a.resolved() == b.resolved(),
        (TypeKind::Int(a), TypeKind::Int(b)) => {
            a.bytes(DataModel::Lp64) <= 8
                && a.bytes(DataModel::Lp64) == b.bytes(DataModel::Lp64)
                && a.signedness() == b.signedness()
        }
        _ => false,
    }
}

fn agreement(
    inner: &dyn CalleeSource,
    entry: u64,
    export: &crate::analysis::PltExport<'_>,
) -> Option<(Prototype, protos::RowId)> {
    let declared = |address| {
        if inner.name_evidence(address).as_deref() != Some(super::callees::EXACT_ELF_EXPORT) {
            return None;
        }
        let row = protos::lookup_exact(Family::Posix, &inner.defined_name(address)?)?;
        (matches!(
            row.convention(),
            protos::DeclaredConvention::C | protos::DeclaredConvention::SysvAbi
        ) && row.noreturn() == protos::NoReturn::Returns
            && !row.is_variadic()
            && !row.is_unprototyped()
            && (1..=6).contains(&row.param_count()))
        .then_some(row)
    };
    let own = declared(entry)?;
    let target = declared(export.definition)?;
    if inner.name_evidence(export.slot)? != super::callees::plt_slot_evidence(export.definition) {
        return None;
    }
    if target.symbol() != export.name
        || own.param_count() != target.param_count()
        || !compatible(own.return_type(), target.return_type())
        || !own
            .params()
            .zip(target.params())
            .all(|(a, b)| compatible(a.ty, b.ty))
    {
        return None;
    }
    super::callees::convert(target, "elf", "x86_64")?;
    Some((
        super::callees::convert(own, "elf", "x86_64")?,
        target.row_id(),
    ))
}

impl CalleeSource for ElfPltExports<'_> {
    fn mips_gp(&self) -> Option<u64> {
        self.inner.mips_gp()
    }

    fn power_small_data(&self) -> (Option<u64>, Option<u64>) {
        self.inner.power_small_data()
    }

    fn arm32_vfp_arguments(&self) -> bool {
        self.inner.arm32_vfp_arguments()
    }

    fn name(&self, address: u64) -> Option<String> {
        self.inner
            .name(address)
            .or_else(|| self.export(address).map(str::to_owned))
    }

    fn inferred_name(&self, address: u64) -> Option<String> {
        self.inner.inferred_name(address)
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        self.inner.slot_name(slot)
    }

    fn guard_dispatch_start(&self, address: u64) -> bool {
        self.inner.guard_dispatch_start(address)
    }

    fn guard_dispatch_slot(&self, slot: u64) -> bool {
        self.inner.guard_dispatch_slot(slot)
    }

    fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
        self.inner.pe32_import_thunk(address)
    }

    fn darwin_stack_check_slot(&self, slot: u64) -> bool {
        self.inner.darwin_stack_check_slot(slot)
    }

    fn name_evidence(&self, address: u64) -> Option<String> {
        self.inner.name_evidence(address)
    }

    fn defined_name(&self, address: u64) -> Option<String> {
        // A stub's name is the symbol's, not the stub's own.
        self.inner.defined_name(address)
    }

    fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
        self.inner.delay_target(merge, row)
    }

    fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
        self.inner.delay_thunk(entry)
    }

    fn data_slot_name(&self, slot: u64) -> Option<String> {
        self.inner.data_slot_name(slot)
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        self.inner.prototype(callee)
    }

    fn forwarding_prototype(&self, entry: u64, target: Option<u64>) -> Option<Prototype> {
        self.inner.forwarding_prototype(entry, target).or_else(|| {
            let (wrapper, stub, own, _) = self.forwarding?;
            (entry == wrapper && target == Some(stub)).then_some(own)
        })
    }

    fn plt_forwarded_rows(&self, entry: u64, stub: u64) -> Option<(protos::RowId, protos::RowId)> {
        let (wrapper, target, own, row) = self.forwarding?;
        (entry == wrapper
            && stub == target
            && self.inner.forwarding_prototype(entry, Some(stub)).is_none())
        .then_some((protos::RowId(own.row), row))
    }

    fn returns_void(&self, callee: &Callee<'_>) -> bool {
        self.inner.returns_void(callee)
    }

    fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
        self.inner.objc_arc_register(address)
    }

    fn start(&self, address: u64) -> Option<Start> {
        self.inner
            .start(address)
            .or_else(|| self.export(address).map(|_| Start::Function))
    }

    fn elf_i386_stack_entry(&self, entry: u64) -> bool {
        self.inner.elf_i386_stack_entry(entry)
    }

    fn called_start(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.inner.called_start(address, mode)
    }

    fn discovered_arm32_tail_entry(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.inner.discovered_arm32_tail_entry(address, mode)
    }

    fn unwind_entry(&self, entry: u64) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.inner.unwind_entry(entry)
    }

    fn unwind_entry_for(
        &self,
        entry: u64,
        x64_evidence: bool,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.inner.unwind_entry_for(entry, x64_evidence)
    }

    fn unwind_entry_with(
        &self,
        entry: u64,
        x64_evidence: bool,
        branch_owner: bool,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.inner
            .unwind_entry_with(entry, x64_evidence, branch_owner)
    }

    fn unwind_owner(&self, address: u64) -> Option<super::unwind_parts::OwnerRow> {
        self.inner.unwind_owner(address)
    }

    fn exported_entry(&self, entry: u64) -> bool {
        self.inner.exported_entry(entry)
    }

    fn stack_argument_reads(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::stack_arguments::StackReads> {
        self.inner.stack_argument_reads(address, convention)
    }

    fn stack_argument_reads_for(
        &self,
        address: u64,
        convention: CallConvention,
        cover_stores: bool,
    ) -> Option<super::stack_arguments::StackReads> {
        self.inner
            .stack_argument_reads_for(address, convention, cover_stores)
    }

    fn stack_argument_widths(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::stack_arguments::StackWidths> {
        self.inner.stack_argument_widths(address, convention)
    }

    fn float_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u8> {
        self.inner.float_argument_reads(address, convention)
    }

    fn saved_vector_registers(&self, entry: u64) -> Option<u16> {
        self.inner.saved_vector_registers(entry)
    }

    fn landing_pad_graph(
        &self,
        pad: u64,
    ) -> Option<std::sync::Arc<crate::analysis::FunctionGraph>> {
        self.inner.landing_pad_graph(pad)
    }

    fn objc_selector(&self, slot: u64) -> Option<String> {
        self.inner.objc_selector(slot)
    }

    fn objc_class_ref(&self, slot: u64) -> Option<String> {
        self.inner.objc_class_ref(slot)
    }

    fn argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
        self.inner.argument_reads(address, convention)
    }

    fn call_pointers(&self, address: u64) -> u16 {
        self.inner.call_pointers(address)
    }

    fn string_slots(&self, address: u64) -> u8 {
        self.inner.string_slots(address)
    }

    fn call_widths(&self, address: u64) -> u16 {
        self.inner.call_widths(address)
    }

    fn caller_structs(&self, address: u64) -> super::calls::CallerStructs {
        self.inner.caller_structs(address)
    }

    fn forwarded_pointers(&self, address: u64) -> super::calls::CallerStructs {
        self.inner.forwarded_pointers(address)
    }

    fn itanium_name(&self, which: super::calls::TableName, shown: &str) -> Option<String> {
        self.inner.itanium_name(which, shown).or_else(|| {
            // A stub named here carries the symbol's own spelling, as the
            // graph's evidence quotes it from the relocation, and the
            // evidence says where the image defines the symbol. What the
            // symbol prints is the table's to say (`itanium_names`, "A
            // symbol named from elsewhere"): the stub asks it for the
            // symbol at the definition, and takes the name the table
            // prints there when the symbol is the table's own, or one
            // spelled alike, and keeps the mangled name otherwise.
            let definition = self.definition_of(which, shown)?;
            self.inner
                .itanium_name(super::calls::TableName::Function(definition), shown)
        })
    }

    fn imported_name(&self, slot: u64, symbol: &str) -> Option<String> {
        self.inner.imported_name(slot, symbol)
    }

    fn stub_name(&self, address: u64) -> Option<String> {
        self.inner.stub_name(address)
    }

    fn itanium_questions(&self) -> super::calls::ItaniumQuestions<'_> {
        self.inner.itanium_questions()
    }

    fn caller_widths(&self, address: u64) -> u16 {
        self.inner.caller_widths(address)
    }

    fn body_signature(
        &self,
        address: u64,
        profile: &'static SemanticProfile,
    ) -> Option<std::sync::Arc<super::library_types::BodySignature>> {
        self.inner.body_signature(address, profile)
    }

    fn unread_result(
        &self,
        address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result(address)
    }

    fn unread_result_viewed(
        &self,
        address: u64,
        view: super::return_uses::UnreadView,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result_viewed(address, view)
    }

    fn second_result(
        &self,
        address: u64,
        view: super::pair_results::SecondResultView,
    ) -> Option<std::sync::Arc<super::pair_results::SecondResult>> {
        // The PLT wrapper historically supplied no second-register
        // answers. Only expose RDX forwarding for the bit 52 export check.
        if !view.call_boundaries {
            return None;
        }
        self.inner.second_result(address, view)
    }

    fn string_at(&self, address: u64) -> Option<(String, bool)> {
        self.inner.string_at(address)
    }

    fn data_name(&self, address: u64) -> Option<String> {
        self.inner.data_name(address)
    }

    fn function_start(&self, address: u64) -> Option<(String, bool)> {
        self.inner.function_start(address)
    }

    fn constant_literals(&self) -> Option<&dyn super::literals::LiteralSource> {
        self.inner.constant_literals()
    }

    fn address_name(&self, address: u64) -> Option<super::names::AddressName> {
        self.inner.address_name(address)
    }

    fn resource_note(&self, query: u64) -> Option<String> {
        self.inner.resource_note(query)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, BoundaryConfidence, Limits};
    use crate::decompile::calls::NoCallees;

    fn graph(warnings: &[&str]) -> FunctionGraph {
        FunctionGraph {
            schema_version: 2,
            stage: "reachable_disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x10c0,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 0,
            blocks: Vec::new(),
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: warnings.iter().map(|text| (*text).to_owned()).collect(),
        }
    }

    // Reuse the ELF fixture's PLT and relocations. Turn obj_new into
    // getc(FILE *), with an unconditional jump to fgetc(FILE *).
    fn forwarding_image(alias: bool) -> Vec<u8> {
        named_image("getc", "fgetc", alias)
    }

    fn named_image(own: &str, target: &str, alias: bool) -> Vec<u8> {
        let mut bytes = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/elf_plt/libplt-gcc-O2.x64.so"
        ))
        .to_vec();
        for (old, new) in [
            (b"obj_new\0".as_slice(), own),
            (b"obj_release\0".as_slice(), target),
        ] {
            assert!(new.len() < old.len());
            let starts: Vec<_> = bytes
                .windows(old.len())
                .enumerate()
                .filter_map(|(i, chunk)| (chunk == old).then_some(i))
                .collect();
            assert_eq!(starts.len(), 2);
            for start in starts {
                if !alias || start < 0x1000 || new == target {
                    bytes[start..start + new.len()].copy_from_slice(new.as_bytes());
                    bytes[start + new.len()] = 0;
                }
            }
        }
        bytes[0x10d4..0x10d9].copy_from_slice(&[0xe9, 0x87, 0xff, 0xff, 0xff]);
        bytes
    }

    #[test]
    fn exact_exports_forward_arguments_only_under_the_new_layer() {
        use crate::decompile::{callees, pipeline, profile};
        use crate::strings::{fixtures, import_fixture};
        let root = fixtures::Scratch::new("plt-fixed-forwarding");
        for case in [
            "exact",
            "alias",
            "duplicate",
            "import",
            "reserved",
            "weak",
            "ifunc",
            "absolute",
            "object",
        ] {
            let mut bytes = forwarding_image(case == "alias");
            match case {
                // A later relocation overwrites the same slot. The graph
                // still names the first row, but the prototype is refused.
                "duplicate" => {
                    bytes[0x3c0..0x3c8].copy_from_slice(&0x4008u64.to_le_bytes());
                    // A second export (dynsym 5), so the earlier resolver
                    // cannot fall back to an unrelated import name.
                    bytes[0x3cc..0x3d0].copy_from_slice(&5u32.to_le_bytes());
                }
                // When the later row is an actual import, keep the
                // existing import-stub name and its own argument recovery.
                "import" => bytes[0x3c0..0x3c8].copy_from_slice(&0x4008u64.to_le_bytes()),
                // DT_PLTGOT would put GOT[2] on top of this relocation.
                "reserved" => bytes[0x2f50..0x2f58].copy_from_slice(&0x3ff8u64.to_le_bytes()),
                // The matching .symtab function record is still present.
                "weak" => bytes[0x304] = 0x22,
                "ifunc" => bytes[0x304] = 0x1a,
                "absolute" => bytes[0x306..0x308].copy_from_slice(&0xfff1u16.to_le_bytes()),
                "object" => bytes[0x30e4] = 0x11,
                _ => {}
            }
            let binary = import_fixture(&root.0, &bytes);
            let snapshot = crate::store::open_snapshot(&root.0, &binary).unwrap();
            let image = crate::image::Image::open(&snapshot).unwrap();
            let names = callees::for_binary(&root.0, &binary, Some(&image));
            let graph = crate::analysis::analyze_function_with_profile(
                &image,
                0x10d0,
                Limits {
                    max_instructions: 64,
                    max_blocks: 16,
                },
                crate::analysis::AnalysisProfile::Current,
                None,
            )
            .unwrap();
            assert_eq!(tail_export(&graph).unwrap().name, "fgetc");
            let run =
                |p| pipeline::run_with(&graph, &pipeline::Context::for_profile(p), names.as_ref());
            let old = run(profile::before_plt_arguments());
            let now = run(profile::current());
            let prior = pipeline::run_with(
                &graph,
                &pipeline::Context::for_profile(profile::before_ssa_provenance()),
                names.as_ref(),
            );
            assert_eq!(old.profile.id ^ prior.profile.id, 1 << 103);
            // Bit 98 selects every ELF x86-64 graph; these names are C's.
            assert_eq!(now.profile.id ^ prior.profile.id, (1 << 105) | (1 << 98));
            assert_eq!(prior.decompilation.text(), now.decompilation.text());
            let old_text = old.decompilation.text();
            if case == "import" {
                assert!(old_text.contains("strdup(rdi)"), "{old_text}");
            } else {
                assert!(
                    old_text.contains("fgetc(/* unknown arguments */)"),
                    "{old_text}"
                );
            }
            let text = now.decompilation.text();
            if case != "exact" {
                assert_eq!(text, old_text, "{case}");
            } else {
                assert!(
                    text.contains("getc(FILE *rdi)")
                        && text.contains("fgetc(/*?*/ rdi)")
                        && text.contains("arguments inferred"),
                    "{text}"
                );
                assert!(
                    now.decompilation
                        .library_types
                        .as_ref()
                        .unwrap()
                        .variables
                        .iter()
                        .any(|v| v.name == "rdi" && v.source == "symbol" && v.kind == "parameter")
                );
                let recorded =
                    crate::decomp_store::Recording::for_profile(names.as_ref(), now.profile);
                let context = pipeline::Context::for_profile(now.profile);
                let saved = pipeline::run_with(&graph, &context, &recorded);
                let bytes = recorded.into_log().encode(graph.entry).unwrap();
                let log = crate::decomp_store::CalleeLog::decode(&bytes, graph.entry).unwrap();
                let replay = pipeline::run_with(&graph, &context, &log);
                assert_eq!(saved.decompilation.text(), text);
                assert_eq!(replay.decompilation.text(), text);
                let owned = pipeline::run_owned_with(
                    graph.clone(),
                    &pipeline::Context::current(),
                    names.as_ref(),
                );
                assert_eq!(text, owned.decompilation.text());
            }
            assert_eq!(
                run(profile::before_plt_arguments()).decompilation.text(),
                old_text
            );
        }
    }

    #[test]
    fn forwarding_declares_the_int32_parameter_but_hands_on_the_whole_register() {
        use crate::decompile::calls::{ArgPlace, Source};
        use crate::decompile::confidence::Confidence;
        use crate::decompile::{callees, hir, pipeline, profile};
        use crate::strings::{fixtures, import_fixture};

        let root = fixtures::Scratch::new("plt-forwarded-integers");
        for (own, target, index, ty, c_type) in [
            ("fseek", "fseeko", 2, "int", Some("int32_t")),
            ("putc", "fputc", 0, "int", Some("int32_t")),
            ("htonl", "ntohl", 0, "uint32_t", Some("uint32_t")),
            ("htons", "ntohs", 0, "uint64_t", None),
        ] {
            let bytes = named_image(own, target, false);
            let binary = import_fixture(&root.0, &bytes);
            let snapshot = crate::store::open_snapshot(&root.0, &binary).unwrap();
            let image = crate::image::Image::open(&snapshot).unwrap();
            let names = callees::for_binary(&root.0, &binary, Some(&image));
            let graph = crate::analysis::analyze_function_with_profile(
                &image,
                0x10d0,
                Limits {
                    max_instructions: 64,
                    max_blocks: 16,
                },
                crate::analysis::AnalysisProfile::Current,
                None,
            )
            .unwrap();
            let context = pipeline::Context::current();
            let recorded =
                crate::decomp_store::Recording::for_profile(names.as_ref(), profile::current());
            let now = pipeline::run_with(&graph, &context, &recorded);
            let old = pipeline::run_with(
                &graph,
                &pipeline::Context::for_profile(profile::before_plt_arguments()),
                names.as_ref(),
            );
            let prior = pipeline::run_with(
                &graph,
                &pipeline::Context::for_profile(profile::before_ssa_provenance()),
                names.as_ref(),
            );
            assert_eq!(old.profile.id ^ prior.profile.id, 1 << 103);
            // Bit 98 selects every ELF x86-64 graph; these names are C's.
            assert_eq!(now.profile.id ^ prior.profile.id, (1 << 105) | (1 << 98));
            assert_eq!(prior.decompilation.text(), now.decompilation.text());
            let old_text = old.decompilation.text();
            assert!(
                old_text.contains(&format!("{target}(/* unknown arguments */)")),
                "{old_text}"
            );

            let emitted = now.emitted.as_ref().unwrap();
            let function = now.ssa.hir().unwrap();
            let call = emitted.calls.of_block(0).unwrap();
            assert!(call.tail && call.arity == Source::Heuristic);
            let arg = &call.args[index];
            assert_eq!(arg.confidence, Confidence::Low);
            let ArgPlace::Register(var) = arg.place else {
                panic!("expected a register")
            };
            let register = function.var_name(var);
            assert_eq!(function.value(arg.value).op, hir::Op::LiveIn(var));
            assert_eq!(function.value(arg.value).bits, 64);
            let text = now.decompilation.text();
            assert!(text.contains(&format!("{ty} {register}")), "{text}");
            assert!(text.contains(&format!("/*?*/ {register}")), "{text}");
            assert!(
                text.contains("arguments inferred") && text.contains("passes through unchanged"),
                "{text}"
            );

            let report = now.decompilation.library_types.as_ref().unwrap();
            let row = report.variables.iter().find(|v| v.name == register);
            assert_eq!(report.basis, "inferred");
            assert!(!report.inferred.iter().any(|v| v.name == register));
            if let Some(c_type) = c_type {
                let row = row.unwrap();
                assert_eq!(row.kind, "parameter");
                assert_eq!(row.source, "symbol");
                assert_eq!((&*row.ty, &*row.c_type), (ty, c_type));
                assert!(row.via.iter().any(|name| name == own));
                assert!(row.via.iter().any(|name| name == target));
                let types = emitted.types.as_ref().unwrap();
                let (params, _) = types.body_types(function, CallConvention::SysvAmd64);
                assert!(params[index].is_none());

                // An earlier printer can reuse this call table and typing.
                // It still sees the arguments, but not the PLT declarations.
                let reprint = |profile| {
                    use crate::decompile::emit_text;
                    use crate::decompile::limits::{Budget, WORK_BUDGET};

                    let direct = emit_text::emit_typed(
                        &now.ir,
                        function,
                        &emitted.calls,
                        &emitted.summary,
                        profile,
                        &[],
                        Budget::new(WORK_BUDGET),
                        Some(types),
                    )
                    .unwrap()
                    .decompilation;
                    let (recorded, _) = emit_text::emit_recorded(
                        &now.ir,
                        function,
                        &emitted.calls,
                        &emitted.summary,
                        profile,
                        &[],
                        Budget::new(WORK_BUDGET),
                        Some(types),
                    )
                    .unwrap();
                    assert_eq!(direct.text(), recorded.decompilation.text());
                    assert_eq!(direct.library_types, recorded.decompilation.library_types);
                    direct
                };
                let current = reprint(now.profile);
                assert_eq!(current.text(), text);
                assert_eq!(current.library_types, now.decompilation.library_types);
                let wide = format!("uint64_t {register}");
                let wide_text = text.replace(&format!("{ty} {register}"), &wide);
                // Both unselected dispatchers omit the thunk note. A
                // partial profile may also lack the declaration layers.
                let plain = wide_text.replace(
                    "/* tail call: thunk; every register, floating-point included, passes through unchanged */",
                    "/* tail call */",
                );
                let partial = profile::with_plt_arguments(profile::before_use_types());
                for (profile, expected) in [
                    (old.profile, Some(&wide_text)),
                    (profile::before_plt_arguments(), Some(&plain)),
                    (profile::current(), Some(&plain)),
                    (partial, None),
                ] {
                    let earlier = reprint(profile);
                    let printed = earlier.text();
                    assert!(printed.contains(&wide), "{printed}");
                    if let Some(expected) = expected {
                        assert_eq!(&printed, expected);
                    }
                    if let Some(prior) = earlier.library_types {
                        assert_eq!(
                            prior.counts.typed_parameters + 1,
                            report.counts.typed_parameters
                        );
                        assert!(
                            !prior
                                .variables
                                .iter()
                                .chain(&prior.inferred)
                                .any(|v| v.name == register)
                        );
                    } else {
                        assert_eq!(report.counts.typed_parameters, 1);
                    }
                }
            } else {
                assert_eq!(row, None);
            }
            let bytes = recorded.into_log().encode(graph.entry).unwrap();
            let log = crate::decomp_store::CalleeLog::decode(&bytes, graph.entry).unwrap();
            let replay =
                pipeline::run_owned_with(graph, &pipeline::Context::for_profile(now.profile), &log);
            assert_eq!(replay.decompilation.text(), text);
            assert_eq!(
                replay.decompilation.library_types,
                now.decompilation.library_types
            );
        }
    }

    struct Exports(&'static str, &'static str);
    impl CalleeSource for Exports {
        fn defined_name(&self, addr: u64) -> Option<String> {
            match addr {
                0x1000 => Some(self.0.to_owned()),
                0x1090 => Some(self.1.to_owned()),
                _ => None,
            }
        }

        fn name_evidence(&self, addr: u64) -> Option<String> {
            if addr == 0x4008 {
                return Some(super::super::callees::plt_slot_evidence(0x1090));
            }
            self.defined_name(addr)
                .map(|_| super::super::callees::EXACT_ELF_EXPORT.to_owned())
        }
    }

    #[test]
    fn plt_arguments_require_one_stub_and_two_matching_fixed_signatures() {
        use crate::decompile::profile;
        let evidence = "plt export: stub 0x1060 jumps through slot 0x4008, bound to the symbol fgetc, which this image defines at 0x1090; the call is a call to the symbol: another object's definition may answer it at run time";
        let proof = |graph: &FunctionGraph, source: &dyn CalleeSource, profile| {
            ElfPltExports::for_profile(graph, source, profile).and_then(|wrapped| {
                assert_eq!(wrapped.prototype(&Callee::Address(0x1000)), None);
                assert_eq!(wrapped.forwarding_prototype(0x1000, Some(0x1070)), None);
                assert_eq!(wrapped.plt_forwarded_rows(0x1000, 0x1070), None);
                assert_eq!(wrapped.plt_forwarded_rows(0x1090, 0x1060), None);
                let own = wrapped.forwarding_prototype(0x1000, Some(0x1060));
                let pair = wrapped.plt_forwarded_rows(0x1000, 0x1060);
                assert_eq!(pair.map(|(row, _)| row.0), own.map(|p| p.row));
                own
            })
        };
        let mut bytes = vec![0xeb, 0x5e];
        bytes.resize(0x60, 0xcc);
        bytes.extend([0xff, 0x25, 0xa2, 0x2f, 0, 0]);
        let mut valid = crate::analysis::test_x64_graph(&bytes, 0x1000, 0x1000);
        valid.warnings.push(evidence.to_owned());
        let good = Exports("getc", "fgetc");
        let current = profile::for_graph(profile::current(), &valid);
        assert!(current.has_plt_arguments());
        assert_eq!(proof(&valid, &good, current).unwrap().parameters, 1);
        assert_eq!(proof(&valid, &NoCallees, current), None);
        for partial in [
            profile::before_library_types(),
            profile::before_readable_declarations(),
        ] {
            assert_eq!(
                proof(&valid, &good, profile::with_plt_arguments(partial)),
                None
            );
        }
        for (own, target) in [
            ("getc", "ferror"),
            ("printf", "fgetc"),
            ("strlen", "fgetc"),
            ("fputs", "fgetc"),
            ("close", "fgetc"),
            ("puts", "fgetc"),
            ("_getc", "fgetc"),
        ] {
            assert_eq!(
                proof(&valid, &Exports(own, target), current),
                None,
                "{own} {target}"
            );
        }
        let mut two = valid.clone();
        *two.warnings.last_mut().unwrap() = evidence.replace("fgetc", "fputc");
        assert_eq!(
            proof(&two, &Exports("putc", "fputc"), current)
                .unwrap()
                .parameters,
            2
        );
        for (own, target) in [
            // Identical return and argument widths, opposite argument signs.
            ("abs", "iswalpha"),
            ("printf", "scanf"),
            ("floor", "fabs"),
            ("rewind", "clearerr"),
        ] {
            let mut changed = valid.clone();
            *changed.warnings.last_mut().unwrap() = evidence.replace("fgetc", target);
            assert_eq!(proof(&changed, &Exports(own, target), current), None);
        }
        for change in 0..7 {
            let mut changed = valid.clone();
            match change {
                0 => changed.warnings.push(evidence.replace("fgetc", "ferror")),
                1 => changed.warnings.clear(),
                2 => changed.format = "pe".to_owned(),
                3 => changed.architecture = "aarch64".to_owned(),
                4 => changed.blocks.push(changed.blocks[0].clone()),
                5 => changed.warnings = vec![evidence.replace("0x1060", "0x1061")],
                _ => {
                    bytes[..4].copy_from_slice(&[0x31, 0xff, 0xeb, 0x5c]);
                    changed = crate::analysis::test_x64_graph(&bytes, 0x1000, 0x1000);
                    changed.warnings.push(evidence.to_owned());
                }
            }
            assert!(tail_export(&changed).is_none(), "{change}");
            assert_eq!(proof(&changed, &good, current), None, "{change}");
            assert!(!profile::for_graph(profile::current(), &changed).has_plt_arguments());
        }
    }

    /// A source that names 0x1050 itself.
    struct Named;

    impl CalleeSource for Named {
        fn name(&self, address: u64) -> Option<String> {
            (address == 0x1050).then(|| "malloc".to_owned())
        }
    }

    #[test]
    fn a_stub_the_graph_lists_takes_the_symbol_name_and_nothing_else_changes() {
        let evidence = "plt export: stub 0x1060 jumps through slot 0x4008, bound to the symbol \
                        obj_release, which this image defines at 0x1090; the call is a call to \
                        the symbol: another object's definition may answer it at run time";
        let listed = graph(&[
            "unresolved indirect call at 0x10d0",
            evidence,
            // The inner source's own name wins over the evidence.
            "plt export: stub 0x1050 jumps through slot 0x4000, bound to the symbol other, \
             which this image defines at 0x2000; the symbol's visibility binds the call to \
             that definition",
        ]);
        let names = ElfPltExports::for_graph(&listed, &Named).expect("the graph has evidence");
        assert_eq!(names.name(0x1060).as_deref(), Some("obj_release"));
        assert_eq!(names.start(0x1060), Some(Start::Function));
        assert_eq!(names.defined_name(0x1060), None);
        assert_eq!(names.prototype(&Callee::Address(0x1060)), None);
        assert_eq!(names.name(0x1050).as_deref(), Some("malloc"));
        assert_eq!(names.name(0x1090), None);
        assert_eq!(names.start(0x1090), None);
        // A graph without the evidence gets no wrapper: every earlier
        // sweep's graph, whatever profile renders it.
        assert!(ElfPltExports::for_graph(&graph(&[]), &NoCallees).is_none());
        assert!(
            ElfPltExports::for_graph(&graph(&["noreturn: call at 0x10d0 to 0x1060"]), &NoCallees)
                .is_none()
        );
        let parsed = crate::analysis::parse_plt_export(evidence).unwrap();
        assert_eq!(
            (parsed.stub, parsed.slot, parsed.name, parsed.definition),
            (0x1060, 0x4008, "obj_release", 0x1090)
        );
    }

    /// Only `AnalysisProfile::Current` graphs carry the evidence, on both
    /// architectures: the profiles of sweeps v130 and v131 and of every
    /// earlier sweep analyze the same function without it, so their text
    /// keeps `sub_<stub>`.
    #[test]
    fn only_current_graphs_carry_the_evidence() {
        use crate::analysis::{AnalysisProfile, analyze_function_with_profile};
        use crate::strings::{fixtures, import_fixture};

        // `obj_new` of the fixtures of issue #25, its stub, slot and the
        // definition of `obj_release`.
        let cases: [(&str, &[u8], u64, u64, u64, u64); 2] = [
            (
                "x64",
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/elf_plt/libplt-gcc-O2.x64.so"
                )),
                0x10d0,
                0x1060,
                0x4008,
                0x1090,
            ),
            (
                "a64",
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/elf_plt/libplt-clang-O2.a64.so"
                )),
                0x103bc,
                0x10480,
                0x30598,
                0x10378,
            ),
        ];
        for (name, bytes, obj_new, stub, slot, definition) in cases {
            let root = fixtures::Scratch::new(&format!("plt-export-profiles-{name}"));
            let binary_id = import_fixture(&root.0, bytes);
            let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
            let image = crate::image::Image::open(&snapshot).unwrap();
            let exports = |profile| -> Vec<(u64, u64, String, u64)> {
                let graph = analyze_function_with_profile(
                    &image,
                    obj_new,
                    Limits {
                        max_instructions: 256,
                        max_blocks: 64,
                    },
                    profile,
                    None,
                )
                .unwrap();
                graph
                    .warnings
                    .iter()
                    .filter_map(|warning| crate::analysis::parse_plt_export(warning))
                    .map(|export| {
                        (
                            export.stub,
                            export.slot,
                            export.name.to_owned(),
                            export.definition,
                        )
                    })
                    .collect()
            };
            assert_eq!(
                exports(AnalysisProfile::Current),
                [(stub, slot, "obj_release".to_owned(), definition)],
                "{name}"
            );
            for earlier in [
                AnalysisProfile::PreElfPltExports,
                AnalysisProfile::PreXbeKernelImports,
                AnalysisProfile::PrePeUnwindInCode,
            ] {
                assert!(exports(earlier).is_empty(), "{name}");
            }
        }
    }

    /// Under the current-signature-reads layer the callee-types layer reads
    /// a callee from its `Current` graph, the graph a sweep of `Current`
    /// makes: a run of `obj_new`, whose graph names the PLT stub of the
    /// image's own `obj_release`, answers the read of its own signature
    /// with the read's answer (`pipeline::SignatureFork`). Before the layer
    /// the read's graph names no stub, so the run answers nothing.
    #[test]
    fn a_run_naming_its_own_exports_answers_the_current_signature_read() {
        use crate::analysis::{AnalysisProfile, analyze_function_with_profile};
        use crate::decompile::{callee_reads, callees, pipeline, profile};
        use crate::strings::{fixtures, import_fixture};

        let root = fixtures::Scratch::new("plt-export-signature-fork");
        let binary_id = import_fixture(
            &root.0,
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/elf_plt/libplt-gcc-O2.x64.so"
            )),
        );
        let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
        let image = crate::image::Image::open(&snapshot).unwrap();
        let names = callees::for_binary(&root.0, &binary_id, Some(&image));
        let obj_new = 0x10d0;
        let graph = analyze_function_with_profile(
            &image,
            obj_new,
            callee_reads::SIGNATURE_LIMITS,
            AnalysisProfile::Current,
            None,
        )
        .unwrap();
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| crate::analysis::parse_plt_export(warning).is_some())
        );
        for (requested, answers) in [
            (profile::current(), true),
            (profile::before_current_signature_reads(), false),
        ] {
            let selected = profile::for_graph_with_callees(requested, &graph, names.as_ref());
            let shadow = profile::without_callee_types(selected);
            assert_eq!(shadow.has_current_signature_reads(), answers);
            // `AnalysisProfile` has no `Debug`.
            assert!(
                callee_reads::signature_analysis_profile(&image, shadow)
                    == if answers {
                        AnalysisProfile::Current
                    } else {
                        callee_reads::pinned_analysis_profile(&image)
                    }
            );
            let context = pipeline::Context::for_profile(selected);
            let plain = pipeline::run_owned_with(graph.clone(), &context, names.as_ref());
            let mut fork = pipeline::SignatureFork::new(shadow, names.as_ref());
            let forked = pipeline::run_owned_with_signature(
                graph.clone(),
                &context,
                names.as_ref(),
                Some(&mut fork),
            );
            // The run's own output is the same with or without the fork.
            assert_eq!(format!("{forked:?}"), format!("{plain:?}"));
            let read = callee_reads::body_signature(&image, obj_new, shadow, names.as_ref());
            match fork.answer() {
                Some(answer) => {
                    assert!(answers);
                    assert_eq!(answer, read);
                    assert!(read.is_some());
                }
                None => assert!(!answers),
            }
        }
    }
}
