//! Names of PE32 i386 import thunks (semantic row 84, tester report H6).
//!
//! A 32-bit Windows linker (MinGW's `ld`, and MSVC for a function declared
//! without `__declspec(dllimport)`) calls an import through a thunk: a
//! function of the image whose one instruction is `jmp dword ptr [slot]`
//! through the import's slot of the import address table. A direct call of
//! such a thunk is a call of the import. [`Pe32ImportThunks`] shows it under
//! the import's name and with the import's declared prototype, as the
//! x86-64 callee table does for a `jmp [rip+slot]` thunk
//! (`callees::Builder::pe_thunks`).
//!
//! The thunk's bytes and the slot's import table row are observed; that the
//! call reaches the import is the thunk's one instruction. Only row 84 and
//! its twins wrap their callee source with it, so every earlier profile keeps
//! its text byte for byte.

use super::calls::{Callee, CalleeSource, ObjcArcRegister, Pe32ImportThunk, Prototype, Start};
use super::profile::SemanticProfile;
use crate::ir::CallConvention;

/// A callee source that also names the PE32 import thunks the inner source
/// reports (`CalleeSource::pe32_import_thunk`). An address the inner source
/// already names keeps its name.
pub(crate) struct Pe32ImportThunks<'a> {
    inner: &'a dyn CalleeSource,
}

impl<'a> Pe32ImportThunks<'a> {
    /// The wrapper, for a profile that names PE32 import thunks.
    pub(crate) fn for_profile(
        profile: &SemanticProfile,
        inner: &'a dyn CalleeSource,
    ) -> Option<Self> {
        profile.names_pe32_import_thunks().then_some(Self { inner })
    }

    /// The import of the thunk at `address`, when the inner source gives
    /// the address no name of its own.
    fn thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
        if self.inner.name(address).is_some() || self.inner.inferred_name(address).is_some() {
            return None;
        }
        self.inner.pe32_import_thunk(address)
    }
}

/// The name a thunk's import is shown under: its name, or for an import by
/// ordinal the library's stem and the ordinal, as an x86-64 import slot of
/// the callee table is named.
pub(crate) fn display_name(thunk: &Pe32ImportThunk) -> Option<String> {
    match (&thunk.name, thunk.ordinal) {
        (Some(name), _) if !name.is_empty() => Some(name.clone()),
        (_, Some(ordinal)) => {
            let stem = thunk
                .library
                .rsplit_once('.')
                .map_or(thunk.library.as_str(), |(stem, _)| stem);
            Some(format!("{stem}_ordinal_{ordinal}"))
        }
        _ => None,
    }
}

impl CalleeSource for Pe32ImportThunks<'_> {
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
            .or_else(|| self.thunk(address).as_ref().and_then(display_name))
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

    fn msvc_x64_helper(&self, address: u64) -> Option<super::calls::MsvcX64Helper> {
        self.inner.msvc_x64_helper(address)
    }

    fn darwin_stack_check_slot(&self, slot: u64) -> bool {
        self.inner.darwin_stack_check_slot(slot)
    }

    fn name_evidence(&self, address: u64) -> Option<String> {
        self.inner.name_evidence(address)
    }

    fn defined_name(&self, address: u64) -> Option<String> {
        // A thunk's name is the import's, not the function's own.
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
        if let Callee::Address(address) = *callee
            && let Some(thunk) = self.thunk(address)
        {
            return self.inner.prototype(&Callee::Import {
                library: &thunk.library,
                name: thunk.name.as_deref(),
                ordinal: thunk.ordinal,
            });
        }
        self.inner.prototype(callee)
    }

    fn returns_void(&self, callee: &Callee<'_>) -> bool {
        self.inner.returns_void(callee)
    }

    fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
        self.inner.objc_arc_register(address)
    }

    fn start(&self, address: u64) -> Option<Start> {
        self.inner.start(address).or_else(|| {
            self.thunk(address)
                .and_then(|thunk| display_name(&thunk))
                .map(|_| Start::Function)
        })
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

    fn closed_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
        self.inner.closed_argument_reads(address, convention)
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
        self.inner.itanium_name(which, shown)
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
        self.inner.second_result(address, view)
    }

    fn unread_result_handed_on(
        &self,
        address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result_handed_on(address)
    }

    fn unread_result_handed_on_viewed(
        &self,
        address: u64,
        view: super::return_uses::UnreadView,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result_handed_on_viewed(address, view)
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
    use crate::decompile::calls::NoCallees;

    /// A source with one PE32 thunk at 0x401040 through CloseHandle's slot,
    /// and an ordinal thunk at 0x401050.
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

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            match *callee {
                Callee::Import {
                    library: "KERNEL32.dll",
                    name: Some("CloseHandle"),
                    ..
                } => Some(Prototype {
                    parameters: 1,
                    variadic: false,
                    row: 7,
                }),
                _ => None,
            }
        }
    }

    #[test]
    fn only_row_84_names_a_pe32_thunk_with_its_import_and_prototype() {
        let row = super::super::profile::pe_i386_import_thunks();
        assert!(Pe32ImportThunks::for_profile(row, &Thunks).is_some());
        for earlier in [
            super::super::profile::i386_abi(),
            super::super::profile::system_float_values(),
            super::super::profile::native(),
        ] {
            assert!(Pe32ImportThunks::for_profile(earlier, &Thunks).is_none());
        }
        let names = Pe32ImportThunks::for_profile(row, &Thunks).unwrap();
        assert_eq!(names.name(0x401040).as_deref(), Some("CloseHandle"));
        assert_eq!(names.start(0x401040), Some(Start::Function));
        assert_eq!(
            names.prototype(&Callee::Address(0x401040)),
            Some(Prototype {
                parameters: 1,
                variadic: false,
                row: 7,
            })
        );
        assert_eq!(names.name(0x401050).as_deref(), Some("WS2_32_ordinal_115"));
        assert_eq!(names.prototype(&Callee::Address(0x401050)), None);
        // Another address, and a source without thunks, name nothing.
        assert_eq!(names.name(0x401000), None);
        assert_eq!(names.start(0x401000), None);
        let none = Pe32ImportThunks::for_profile(row, &NoCallees).unwrap();
        assert_eq!(none.name(0x401040), None);
    }
}
